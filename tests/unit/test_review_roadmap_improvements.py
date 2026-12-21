"""Tests covering the architecture, performance, atomicity, fuzzy TM, and resilience upgrades."""

from __future__ import annotations

import asyncio
import json
import os
import stat
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx
import pytest
from PIL import Image

from ubt.api.helpers import render_pdf_page_png
from ubt.core import parse_pages_spec
from ubt.engine import OpenAICompatibleClient, Settings, TranslationEngine
from ubt.formats.pdf.codec import PdfCodec
from ubt.formats.pdf.vlm_driver import PageTranscript, StructuredVlmDriver, VlmLine
from ubt.ir import BlobStore
from ubt.mcp.server import ubt_create_job, ubt_run_llm_job

pytestmark = pytest.mark.fast


# ---------------------------------------------------------------------------
# 1. OpenAICompatibleClient: pooling, fallback, retries, truncation, sanitize
# ---------------------------------------------------------------------------


def _chat_completion_json(content: str, finish_reason: str = "stop") -> dict[str, Any]:
    return {
        "id": "chatcmpl-test",
        "choices": [
            {
                "index": 0,
                "finish_reason": finish_reason,
                "message": {"role": "assistant", "content": content},
            }
        ],
    }


_REAL_ASYNC_CLIENT = httpx.AsyncClient


def _patch_async_client(
    monkeypatch: pytest.MonkeyPatch,
    handler: Any,
    created_clients: list[httpx.AsyncClient],
) -> None:
    transport = httpx.MockTransport(handler)

    def _factory(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        kwargs["transport"] = transport
        client = _REAL_ASYNC_CLIENT(*args, **kwargs)
        created_clients.append(client)
        return client

    monkeypatch.setattr(httpx, "AsyncClient", _factory)


def test_openai_client_reuses_pool_and_sanitizes_control_chars(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_auth: list[str] = []
    created: list[httpx.AsyncClient] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_auth.append(request.headers.get("authorization", ""))
        payload = json.loads(request.content.decode("utf-8"))
        assert payload["response_format"]["type"] == "json_schema"
        user_obj = json.loads(payload["messages"][1]["content"])
        items = [
            {"block_id": b["block_id"], "text": f"译文\x00：{b['source']}"}
            for b in user_obj["blocks"]
        ]
        return httpx.Response(200, json=_chat_completion_json(json.dumps({"translations": items})))

    _patch_async_client(monkeypatch, handler, created)

    async def _run() -> None:
        async with OpenAICompatibleClient(
            model="test-model", api_base="http://127.0.0.1:9999/v1", api_key="sk-secret"
        ) as llm:
            out1 = await llm.translate_batch(
                system_prefix="sys", blocks=[("b00001", "Hello")], context_before=["prev"]
            )
            out2 = await llm.translate_batch(
                system_prefix="sys",
                blocks=[("b00002", "World")],
                repair_feedback={"b00002": ["fix"]},
            )
            assert out1 == {"b00001": "译文：Hello"}
            assert out2 == {"b00002": "译文：World"}
        assert len(created) == 1
        assert created[0].is_closed
        assert seen_auth == ["Bearer sk-secret", "Bearer sk-secret"]

    asyncio.run(_run())


def test_openai_client_falls_back_from_json_schema_to_json_object(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rf_types: list[str] = []
    created: list[httpx.AsyncClient] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        rf_type = payload["response_format"]["type"]
        rf_types.append(rf_type)
        if rf_type == "json_schema":
            return httpx.Response(400, json={"error": "json_schema unsupported"})
        return httpx.Response(
            200,
            json=_chat_completion_json(
                json.dumps({"translations": [{"block_id": "b1", "text": "译文"}]})
            ),
        )

    _patch_async_client(monkeypatch, handler, created)

    async def _run() -> dict[str, str]:
        async with OpenAICompatibleClient(model="local-llm", api_base="http://127.0.0.1/v1") as llm:
            return await llm.translate_batch(system_prefix="sys", blocks=[("b1", "Hello")])

    assert asyncio.run(_run()) == {"b1": "译文"}
    assert rf_types == ["json_schema", "json_object"]


def test_openai_client_retries_429_503_and_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    attempts = 0
    created: list[httpx.AsyncClient] = []

    async def _fast_sleep(_delay: float) -> None:
        return None

    monkeypatch.setattr(asyncio, "sleep", _fast_sleep)

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, headers={"retry-after": "0"})
        if attempts == 2:
            raise httpx.ReadTimeout("simulated timeout")
        if attempts == 3:
            return httpx.Response(503, text="overloaded")
        return httpx.Response(
            200,
            json=_chat_completion_json(
                json.dumps({"translations": [{"block_id": "b1", "text": "恢复成功"}]})
            ),
        )

    _patch_async_client(monkeypatch, handler, created)

    async def _run() -> dict[str, str]:
        async with OpenAICompatibleClient(model="m", api_base="http://127.0.0.1/v1") as llm:
            return await llm.translate_batch(system_prefix="sys", blocks=[("b1", "Hi")])

    assert asyncio.run(_run()) == {"b1": "恢复成功"}
    assert attempts == 4


def test_openai_client_raises_on_length_truncation_and_exhausted_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: list[httpx.AsyncClient] = []

    async def _fast_sleep(_delay: float) -> None:
        return None

    monkeypatch.setattr(asyncio, "sleep", _fast_sleep)

    def trunc_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=_chat_completion_json('{"translations": [', finish_reason="length"),
        )

    _patch_async_client(monkeypatch, trunc_handler, created)

    async def _run_trunc() -> None:
        async with OpenAICompatibleClient(model="m", api_base="http://127.0.0.1/v1") as llm:
            await llm.translate_batch(system_prefix="sys", blocks=[("b1", "Hi")])

    with pytest.raises(RuntimeError, match="truncated"):
        asyncio.run(_run_trunc())

    def timeout_handler(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("down")

    _patch_async_client(monkeypatch, timeout_handler, created)
    with pytest.raises(httpx.TimeoutException):
        asyncio.run(_run_trunc())


# ---------------------------------------------------------------------------
# 2. Store AST Cache, 0600 permissions, Atomic Submit, Fuzzy TM (sqlite-vec)
# ---------------------------------------------------------------------------


def test_store_ast_lru_cache_permissions_and_event_pubsub(tmp_path: Path) -> None:
    src = tmp_path / "doc.md"
    src.write_text("# Chapter One\n\nTransformers scale with attention.\n", encoding="utf-8")
    eng = TranslationEngine(Settings(data_dir=tmp_path / "data"))
    events_notified: list[str] = []
    eng.store.add_event_listener(events_notified.append)
    try:
        if os.name == "posix":
            mode = stat.S_IMODE(eng.store.db_path.stat().st_mode)
            assert mode == 0o600

        summary = eng.create_job(src, target_lang="zh")
        jid = summary.job.job_id
        assert jid in events_notified

        doc1 = eng.store.get_document(jid)
        doc2 = eng.store.get_document(jid)
        bmap = eng.store.get_document_block_map(jid)
        assert doc1 is not None
        assert doc1 is doc2
        assert bmap is not None and len(bmap) == len(doc1.blocks)

        assert eng.delete_job(jid) is True
        assert eng.store.get_document(jid) is None
    finally:
        eng.store.remove_event_listener(events_notified.append)
        eng.close()


def test_fuzzy_tm_sqlite_vec_and_work_package_tm_hints(tmp_path: Path) -> None:
    eng = TranslationEngine(Settings(data_dir=tmp_path / "tm_data"))
    try:
        assert eng.store.vec_enabled is True
        e1 = eng.store.put_tm_entry(
            source_lang="auto",
            target_lang="zh",
            source_text="Multi-head self-attention allows the model to jointly attend to information.",
            target_text="多头自注意力允许模型联合关注不同表示子空间的信息。",
        )
        eng.store.put_tm_entry(
            source_lang="auto",
            target_lang="ja",
            source_text="Multi-head self-attention allows the model to jointly attend to information.",
            target_text="マルチヘッド自己注意により情報を統合的に参照できます。",
        )

        # Near-duplicate sentence should match zh entry with high cosine similarity
        matches = eng.store.lookup_tm_fuzzy(
            source_lang="auto",
            target_lang="zh",
            source_text="Multi-head self-attention allows the model to jointly attend to rich information.",
            limit=3,
            min_similarity=0.70,
        )
        assert len(matches) == 1
        assert matches[0][0].id == e1.id
        assert matches[0][1] >= 0.70

        # Exact match must be excluded from fuzzy lookup
        exact_fuzzy = eng.store.lookup_tm_fuzzy(
            source_lang="auto",
            target_lang="zh",
            source_text=e1.source_text,
            limit=3,
            min_similarity=0.70,
        )
        assert exact_fuzzy == []

        # Claiming a job with a similar paragraph surfaces tm_hints automatically
        src = tmp_path / "near.md"
        src.write_text(
            "Multi-head self-attention allows the model to jointly attend to rich information.\n",
            encoding="utf-8",
        )
        summary = eng.create_job(src, target_lang="zh")
        pkgs = eng.claim_work(summary.job.job_id, worker_id="w1", limit=1)
        assert len(pkgs) == 1
        assert len(pkgs[0].tm_hints) == 1
        assert pkgs[0].tm_hints[0].target_text == e1.target_text

        # Deleting / bulk-evicting keeps tm_vec cleanly synchronized
        assert eng.store.delete_tm_entry(e1.id) is True
        assert (
            eng.store.lookup_tm_fuzzy(
                source_lang="auto",
                target_lang="zh",
                source_text="Multi-head self-attention allows the model to jointly attend to rich information.",
                min_similarity=0.70,
            )
            == []
        )
    finally:
        eng.close()


def test_atomic_submit_rejects_bad_token_without_partial_writes(tmp_path: Path) -> None:
    src = tmp_path / "atomic.md"
    src.write_text("# Heading\n\nParagraph one.\n", encoding="utf-8")
    eng = TranslationEngine(Settings(data_dir=tmp_path / "atomic_data"))
    try:
        summary = eng.create_job(src, target_lang="zh")
        jid = summary.job.job_id
        pkg = eng.claim_work(jid, worker_id="w1", limit=1)[0]
        with pytest.raises(PermissionError):
            eng.submit_work(
                jid,
                work_unit_id=pkg.work_unit_id,
                claim_token="wrong-token",
                translations={b.block_id: f"译文：{b.source_text}" for b in pkg.blocks},
            )
        # Zero blocks or TM entries mutated on failed lease verification
        assert eng.store.get_translations_map(jid) == {}
        assert eng.store.list_tm_entries() == []
    finally:
        eng.close()


# ---------------------------------------------------------------------------
# 3. Worker Isolation, Lease Release, Concurrent Repair, Provider Parity
# ---------------------------------------------------------------------------


def test_worker_isolates_unit_error_releases_lease_and_repairs_concurrently(tmp_path: Path) -> None:
    src = tmp_path / "sections.md"
    src.write_text(
        "# Section A\n\nAlpha content here.\n\n# Section B\n\nBeta content here.\n",
        encoding="utf-8",
    )
    eng = TranslationEngine(Settings(data_dir=tmp_path / "iso_data"))
    try:
        summary = eng.create_job(src, target_lang="zh", work_unit_max_chars=200)
        jid = summary.job.job_id
        assert summary.total_work_units >= 2

        failed_once = False

        class _FlakyOnceLlm:
            async def translate_batch(
                self,
                *,
                system_prefix: str,
                blocks: Sequence[tuple[str, str]],
                context_before: Sequence[str] = (),
                repair_feedback: dict[str, list[str]] | None = None,
            ) -> dict[str, str]:
                del system_prefix, context_before, repair_feedback
                nonlocal failed_once
                if not failed_once:
                    failed_once = True
                    raise RuntimeError("transient JSON glitch")
                return {bid: f"译文：{txt}" for bid, txt in blocks}

        done = asyncio.run(
            eng.run_llm_worker(jid, llm_client=_FlakyOnceLlm(), concurrency=2, max_repair_rounds=1)
        )
        # Released lease was re-claimed/rescued and all blocks completed cleanly
        assert done.verified_blocks == done.translatable_blocks
        events = eng.store.list_events(jid)
        assert any(e.kind == "work_released" for e in events)

        # Fatal 401 auth error aborts cleanly and releases lease
        summary2 = eng.create_job(tmp_path / "sections.md", target_lang="ja")
        jid2 = summary2.job.job_id

        class _AuthFailLlm:
            async def translate_batch(
                self,
                *,
                system_prefix: str,
                blocks: Sequence[tuple[str, str]],
                context_before: Sequence[str] = (),
                repair_feedback: dict[str, list[str]] | None = None,
            ) -> dict[str, str]:
                del system_prefix, blocks, context_before, repair_feedback
                req = httpx.Request("POST", "http://127.0.0.1/v1/chat/completions")
                resp = httpx.Response(401, request=req)
                raise httpx.HTTPStatusError("Unauthorized", request=req, response=resp)

        with pytest.raises(httpx.HTTPStatusError):
            asyncio.run(eng.run_llm_worker(jid2, llm_client=_AuthFailLlm(), concurrency=2))
        wus = eng.store.list_work_units(jid2)
        assert all(w.status == "pending" for w in wus)
    finally:
        eng.close()


def test_resolve_llm_client_honors_default_and_named_providers_across_mcp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "prov_data"
    monkeypatch.setenv("UBT_DATA_DIR", str(data_dir))
    monkeypatch.setenv("UBT_ALLOWED_DIRS", str(tmp_path))

    eng = TranslationEngine(Settings(data_dir=data_dir))
    try:
        eng.store.upsert_provider(
            name="local-vllm",
            api_base="http://127.0.0.1:8001/v1",
            model="qwen-32b",
            api_key="tok-123",
            max_concurrency=6,
            is_default=True,
        )
        client, conc = eng.resolve_llm_client(target_lang="zh")
        assert isinstance(client, OpenAICompatibleClient)
        assert conc == 6
        assert client._model == "qwen-32b"  # noqa: SLF001

        src = tmp_path / "p.md"
        src.write_text("# Hello\n\nSimple paragraph.\n", encoding="utf-8")
        created = ubt_create_job(str(src), target_lang="zh")
        res = asyncio.run(ubt_run_llm_job(created["job"]["job_id"], dry_run=True))
        assert res["verified_blocks"] == res["translatable_blocks"]
    finally:
        eng.close()


# ---------------------------------------------------------------------------
# 4. Concurrent PDF Vision Parsing, VLM Driver, Page Spec, PNG LRU Cache
# ---------------------------------------------------------------------------


def _make_multipage_pdf(path: Path, pages: int = 4) -> Path:
    import pymupdf

    doc = pymupdf.open()
    for i in range(1, pages + 1):
        pg = doc.new_page(width=400, height=500)
        pg.insert_text((50, 80), f"Page {i} original text", fontsize=14)
    doc.save(str(path))
    doc.close()
    return path


def test_pdf_vision_parses_pages_concurrently_in_deterministic_order(tmp_path: Path) -> None:
    pdf_path = _make_multipage_pdf(tmp_path / "multi.pdf", pages=4)
    active = 0
    peak_active = 0
    lock = threading.Lock()
    page_counter = 0

    class _ConcurrentFakeVlm:
        def recognize(
            self,
            image: Image.Image,
            page_size_pt: tuple[float, float],
            scale: float,
            rotation: int = 0,
        ) -> PageTranscript:
            del image, page_size_pt, scale, rotation
            nonlocal active, peak_active, page_counter
            with lock:
                page_counter += 1
                idx = page_counter
                active += 1
                peak_active = max(peak_active, active)
            time.sleep(0.05)
            with lock:
                active -= 1
            return PageTranscript(
                lines=(VlmLine(text=f"Recognized content token {idx}"),),
                engine="vlm:fake",
            )

    codec = PdfCodec(parser="vision", vlm_driver=_ConcurrentFakeVlm(), vlm_concurrency=4)
    doc = codec.parse(pdf_path, BlobStore(tmp_path / "blobs"))
    assert peak_active >= 2
    pages = [b.anchor.page for b in doc.blocks if b.anchor is not None]
    assert pages == [1, 2, 3, 4]


def test_vlm_driver_rejects_remote_by_default_and_pools_loopback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    driver_remote = StructuredVlmDriver(endpoint="https://example.com/v1", model="ocr")
    img = Image.new("RGB", (64, 64), color="white")
    with pytest.raises(PermissionError, match="UBT_ALLOW_PAGE_UPLOAD"):
        driver_remote.recognize(img, (400.0, 500.0), 2.0)

    created: list[httpx.Client] = []
    real_client = httpx.Client
    transport = httpx.MockTransport(
        lambda _req: httpx.Response(
            200,
            json=_chat_completion_json("# Title\n\nParsed paragraph text."),
        )
    )

    def _factory(*args: Any, **kwargs: Any) -> httpx.Client:
        kwargs["transport"] = transport
        c = real_client(*args, **kwargs)
        created.append(c)
        return c

    monkeypatch.setattr(httpx, "Client", _factory)
    driver = StructuredVlmDriver(endpoint="http://127.0.0.1:9090/v1", model="xiaomi-ocr-0")
    try:
        t1 = driver.recognize(img, (400.0, 500.0), 2.0)
        t2 = driver.recognize(img, (400.0, 500.0), 2.0)
        assert len(t1.lines) == 2
        assert len(t2.lines) == 2
        assert len(created) == 1
    finally:
        driver.close()
    assert created[0].is_closed


def test_parse_pages_spec_and_pdf_page_png_cache(tmp_path: Path) -> None:
    assert parse_pages_spec(None) is None
    assert parse_pages_spec("1-3, 5") == {1, 2, 3, 5}
    with pytest.raises(ValueError):
        parse_pages_spec("5-2")
    with pytest.raises(ValueError):
        parse_pages_spec("1-20000")

    pdf_path = _make_multipage_pdf(tmp_path / "preview.pdf", pages=2)
    b1 = render_pdf_page_png(pdf_path, 1, dpi=96)
    b2 = render_pdf_page_png(pdf_path, 1, dpi=96)
    assert b1 == b2
    assert b1.startswith(b"\x89PNG")


def test_glossary_candidate_mining_excludes_existing_terms(tmp_path: Path) -> None:
    src = tmp_path / "paper.md"
    src.write_text(
        "# FlashAttention Scaling\n\n"
        "We optimize FlashAttention and KV-Cache for Multi-Head Attention in LLM training.\n\n"
        "Both FlashAttention and Multi-Head Attention reduce HBM traffic alongside KV-Cache.\n",
        encoding="utf-8",
    )
    eng = TranslationEngine(Settings(data_dir=tmp_path / "gm_data"))
    try:
        eng.store.upsert_glossary_term(source_term="KV-Cache", target_term="键值缓存", strict=True)
        summary = eng.create_job(src, target_lang="zh")
        candidates = eng.suggest_glossary_candidates(summary.job.job_id, min_occurrences=2)
        terms = {c.term for c in candidates}
        assert "FlashAttention" in terms
        assert "Multi-Head Attention" in terms
        assert "KV-Cache" not in terms
    finally:
        eng.close()
