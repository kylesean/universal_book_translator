"""Unit tests for Milestone C: modular store/engine + content-addressed incremental recompile."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from ubt.api.app import create_app
from ubt.cli.main import app as cli_app
from ubt.engine.config import Settings
from ubt.engine.fingerprint import compute_job_fingerprints
from ubt.engine.llm import MockLlmClient
from ubt.engine.session import TranslationEngine
from ubt.mcp import server as mcp_server
from ubt.store import SCHEMA_VERSION, BookMemoryRecord, ChapterMemory, EntityEntry, GlossaryTerm
from ubt.store.memory_qe_repo import MemoryQeRepositoryMixin
from ubt.store.tm_repo import TmRepositoryMixin

pytestmark = pytest.mark.fast

SAMPLE_MD = """# Introduction

A transformer processes each Token sequentially with attention heads.

## Architecture

Residual connections stabilize gradient propagation across deep layers.

## Evaluation

We measure throughput in Token latency per millisecond on benchmark datasets.
"""


def _make_source(tmp_path: Path) -> Path:
    src = tmp_path / "book.md"
    src.write_text(SAMPLE_MD, encoding="utf-8")
    return src


def test_store_modularization_and_schema_v6(tmp_path: Path) -> None:
    """SqliteJobStore composes focused repository mixins and runs schema v6."""
    assert SCHEMA_VERSION == 6
    engine = TranslationEngine(Settings(data_dir=tmp_path / "ubt"))
    try:
        assert isinstance(engine.store, TmRepositoryMixin)
        assert isinstance(engine.store, MemoryQeRepositoryMixin)
    finally:
        engine.close()


def test_fingerprint_precision_glossary_and_book_memory(tmp_path: Path) -> None:
    """Changing a glossary term or chapter summary only changes hashes of affected blocks."""
    engine = TranslationEngine(Settings(data_dir=tmp_path / "ubt"))
    try:
        summary = engine.create_job(_make_source(tmp_path), target_lang="zh")
        doc = engine.store.get_document(summary.job.job_id)
        assert doc is not None

        base_hashes, _ = compute_job_fingerprints(
            doc, target_lang="zh", profile="general", glossary=(), book_memory=None
        )
        assert len(base_hashes) == summary.translatable_blocks

        # Glossary change on "Token" should ONLY change blocks containing the word "Token"
        g1 = [
            GlossaryTerm(id=1, scope="global", source_term="Token", target_term="令牌", strict=True)
        ]
        g2 = [
            GlossaryTerm(id=1, scope="global", source_term="Token", target_term="词元", strict=True)
        ]
        h1, matched1 = compute_job_fingerprints(
            doc, target_lang="zh", profile="general", glossary=g1
        )
        h2, _ = compute_job_fingerprints(doc, target_lang="zh", profile="general", glossary=g2)

        changed_ids = {bid for bid in h1 if h1[bid] != h2[bid]}
        unchanged_ids = {bid for bid in h1 if h1[bid] == h2[bid]}
        assert len(changed_ids) == 2
        assert len(unchanged_ids) >= 3
        for bid in changed_ids:
            assert any(t.startswith("Token->") for t in matched1[bid])
        for bid in unchanged_ids:
            assert not any(t.startswith("Token->") for t in matched1[bid])

        # Book Memory entity change on "Residual" should ONLY change the Architecture paragraph
        m1 = BookMemoryRecord(
            job_id=summary.job.job_id,
            chapters=[
                ChapterMemory(
                    section_id=doc.sections[0].section_id,
                    title=doc.sections[0].title,
                    summary="Intro v1",
                )
            ],
            entities=[EntityEntry(source="Residual", target="残差", locked=True)],
        )
        m2 = BookMemoryRecord(
            job_id=summary.job.job_id,
            chapters=[
                ChapterMemory(
                    section_id=doc.sections[0].section_id,
                    title=doc.sections[0].title,
                    summary="Intro v1",
                )
            ],
            entities=[EntityEntry(source="Residual", target="残余连接", locked=True)],
        )
        hm1, _ = compute_job_fingerprints(doc, target_lang="zh", profile="general", book_memory=m1)
        hm2, _ = compute_job_fingerprints(doc, target_lang="zh", profile="general", book_memory=m2)
        entity_changed = {bid for bid in hm1 if hm1[bid] != hm2[bid]}
        assert len(entity_changed) == 1
        blk_map = {b.block_id: b for b in doc.blocks}
        only_bid = next(iter(entity_changed))
        assert "Residual" in blk_map[only_bid].source_text
    finally:
        engine.close()


def test_engine_incremental_recompile_reuses_unchanged_blocks(tmp_path: Path) -> None:
    """After a glossary update, only stale blocks invalidate, re-translate, and bump revision."""
    engine = TranslationEngine(Settings(data_dir=tmp_path / "ubt"))
    try:
        summary = engine.create_job(_make_source(tmp_path), target_lang="zh")
        job_id = summary.job.job_id

        # Seed initial glossary term & translate full book once
        engine.store.upsert_glossary_term(
            scope=job_id, source_term="Token", target_term="令牌", strict=False
        )
        asyncio.run(engine.run_llm_worker(job_id, llm_client=MockLlmClient("zh")))

        # Immediately after translation, 0 blocks should be stale
        clean_plan = engine.inspect_stale_blocks(job_id)
        assert clean_plan.stale_blocks == 0
        assert clean_plan.pending_blocks == 0
        assert clean_plan.unchanged_blocks == summary.translatable_blocks

        before_blocks = {b.block_id: b for b in engine.store.list_blocks(job_id)}
        assert all(b.content_hash for b in before_blocks.values())

        # Now update glossary term "Token": 令牌 -> 词元
        engine.store.upsert_glossary_term(
            scope=job_id, source_term="Token", target_term="词元", strict=False
        )
        diff_plan = engine.inspect_stale_blocks(job_id)
        assert diff_plan.stale_blocks == 2
        assert diff_plan.unchanged_blocks == summary.translatable_blocks - 2
        assert diff_plan.applied is False
        stale_set = set(diff_plan.stale_block_ids)

        # Plan surgical recompilation
        applied_plan = engine.plan_incremental_recompile(job_id)
        assert applied_plan.applied is True
        assert applied_plan.stale_blocks == 2
        assert applied_plan.scheduled_work_units >= 1

        # Verify SSE event was emitted
        events = engine.store.list_events(job_id, after_seq=0, limit=200)
        assert any(e.kind == "incremental_recompile_planned" for e in events)

        # Execute worker: ONLY stale blocks should be re-translated
        asyncio.run(engine.run_llm_worker(job_id, llm_client=MockLlmClient("zh")))
        after_blocks = {b.block_id: b for b in engine.store.list_blocks(job_id)}

        for bid, before in before_blocks.items():
            after = after_blocks[bid]
            if bid in stale_set:
                assert after.revision > before.revision
                assert after.content_hash != before.content_hash
            else:
                assert after.revision == before.revision
                assert after.content_hash == before.content_hash
                assert after.translated_text == before.translated_text

        # Post-recompile diff is clean again
        post_plan = engine.inspect_stale_blocks(job_id)
        assert post_plan.stale_blocks == 0
        assert post_plan.unchanged_blocks == summary.translatable_blocks
    finally:
        engine.close()


def test_rest_api_mcp_and_cli_incremental_recompile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """REST /stale + /recompile, MCP ubt_recompile_stale, and CLI ubt recompile work end-to-end."""
    data_dir = tmp_path / "ubt"
    src = _make_source(tmp_path)
    monkeypatch.setenv("UBT_DATA_DIR", str(data_dir))
    monkeypatch.setenv("UBT_ALLOWED_DIRS", str(tmp_path))

    # 1. Create & translate job via engine
    engine = TranslationEngine(Settings(data_dir=data_dir))
    try:
        summary = engine.create_job(src, target_lang="zh")
        job_id = summary.job.job_id
        asyncio.run(engine.run_llm_worker(job_id, llm_client=MockLlmClient("zh")))
        # Change glossary term so exactly 2 blocks become stale
        engine.store.upsert_glossary_term(
            scope=job_id, source_term="Token", target_term="词元", strict=False
        )
    finally:
        engine.close()

    # 2. MCP inspect
    mcp_res = asyncio.run(mcp_server.ubt_recompile_stale(job_id, action="inspect"))
    assert mcp_res["stale_blocks"] == 2
    assert mcp_res["applied"] is False

    # 3. REST API GET /stale & POST /recompile (plan only)
    app = create_app(Settings(data_dir=data_dir))
    with TestClient(app) as client:
        r_stale = client.get(f"/api/jobs/{job_id}/stale")
        assert r_stale.status_code == 200
        payload = r_stale.json()
        assert payload["stale_blocks"] == 2

        r_plan = client.post(
            f"/api/jobs/{job_id}/recompile",
            json={"block_ids": [payload["stale_block_ids"][0]], "execute": False},
        )
        assert r_plan.status_code == 200
        planned = r_plan.json()
        assert planned["applied"] is True
        assert planned["stale_blocks"] == 1
        assert planned["scheduled_work_units"] == 1

    # 4. CLI inspect + execute dry-run
    runner = CliRunner()
    res_inspect = runner.invoke(cli_app, ["recompile", job_id, "--json"])
    assert res_inspect.exit_code == 0, res_inspect.output
    inspect_data = json.loads(res_inspect.output)
    # 1 block is now pending from REST plan, 1 block is still stale
    assert inspect_data["pending_blocks"] == 1
    assert inspect_data["stale_blocks"] == 1

    res_exec = runner.invoke(cli_app, ["recompile", job_id, "--execute", "--dry-run", "--json"])
    assert res_exec.exit_code == 0, res_exec.output
    exec_data = json.loads(res_exec.output)
    assert exec_data["plan"]["applied"] is True
    assert exec_data["summary"]["verified_blocks"] == summary.translatable_blocks

    # 5. Confirm zero stale blocks remain via MCP
    final_mcp = asyncio.run(mcp_server.ubt_recompile_stale(job_id, action="inspect"))
    assert final_mcp["stale_blocks"] == 0
    assert final_mcp["pending_blocks"] == 0
