"""Regression tests for Phase 0 P0 correctness, security, and rendering fixes."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pikepdf
import pytest
from fastapi.testclient import TestClient

from ubt.adapters.codec_adapter import DocumentCodecAdapter
from ubt.adapters.factory import get_adapter_for_path
from ubt.adapters.pdf.artifact_gate import run_artifact_gate
from ubt.adapters.pdf.docling_ocr_guard import vlm_fallback_missing_pages
from ubt.adapters.pdf.docling_worker import DoclingWorkerPool
from ubt.api.app import create_app
from ubt.codecs.markdown.codec import MarkdownCodec
from ubt.core.config import UBTConfig
from ubt.core.ir.models import BlockType, BoundingBox, IRBlock, make_element
from ubt.core.memory.coreference import CoreferenceResolver
from ubt.core.memory.hierarchical_memory import EpochSnapshot, HierarchicalMemoryManager
from ubt.core.prompts.budget import estimate_prompt_tokens, truncate_text_to_budget
from ubt.core.router.prompts import build_rich_draft_prompt
from ubt.segment.placeholders import default_placeholder_engine

pytestmark = pytest.mark.fast


def test_truncate_text_to_budget_enforces_single_overlong_paragraph_and_cjk() -> None:
    single_en = "word " * 500
    trimmed_en = truncate_text_to_budget(single_en, max_tokens=60)
    assert "[... truncated to fit budget ...]" in trimmed_en
    assert estimate_prompt_tokens(trimmed_en) <= 65

    single_zh = "这是一段没有任何换行符的超长中文测试文本用于验证预算截断。" * 40
    trimmed_zh = truncate_text_to_budget(single_zh, max_tokens=60)
    assert "[... truncated to fit budget ...]" in trimmed_zh
    assert estimate_prompt_tokens(trimmed_zh) <= 65


def test_build_rich_draft_prompt_enforces_max_context_tokens() -> None:
    huge = "alpha beta gamma delta epsilon zeta " * 2000
    sys_p, user_p = build_rich_draft_prompt(
        source_text="Short source sentence.",
        glossary_table=huge,
        neighbor_context=huge,
        rolling_summary=huge,
        epoch_summary=huge,
        few_shot_reference=huge,
    )
    assert estimate_prompt_tokens(sys_p, user_p) <= 16500


def test_l3_summary_retains_anchor_and_newest_epochs() -> None:
    mgr = HierarchicalMemoryManager(max_l3_chars=1200)
    mgr._epochs = [
        EpochSnapshot(0, 0, 1, "ANCHOR_ZERO " + "a" * 300),
        EpochSnapshot(1, 2, 3, "MIDDLE_ONE " + "b" * 300),
        EpochSnapshot(2, 4, 5, "MIDDLE_TWO " + "c" * 300),
        EpochSnapshot(3, 6, 7, "RECENT_THREE " + "d" * 300),
        EpochSnapshot(4, 8, 9, "LATEST_FOUR " + "e" * 300),
    ]
    summary = mgr.get_l3_summary()
    assert summary.startswith("ANCHOR_ZERO")
    assert "LATEST_FOUR" in summary
    assert "RECENT_THREE" in summary
    assert "MIDDLE_ONE" not in summary
    assert len(summary) <= 1200


def test_coreference_raw_neighbor_and_target_lang_hint() -> None:
    mgr = HierarchicalMemoryManager()
    b0 = IRBlock(
        element=make_element(
            id="ch1#b0",
            spine_index=0,
            block_type=BlockType.NARRATIVE,
            source_text="Byzantine Fault Tolerant Protocol guarantees safety.",
        )
    )
    b1 = IRBlock(
        element=make_element(
            id="ch1#b1",
            spine_index=1,
            block_type=BlockType.NARRATIVE,
            source_text="It achieves consensus under failures.",
        )
    )
    raw_neighbor = mgr.get_l1_raw_text(b1, [b0, b1])
    assert "READ-ONLY" not in raw_neighbor
    assert "Reference Context" not in raw_neighbor

    resolver = CoreferenceResolver()
    mentions = resolver.resolve_mentions(
        text=b1.source_text,
        neighbor_text=raw_neighbor,
        chapter_title="Distributed Systems",
    )
    hint_fr = resolver.format_coreference_prompt_hint(mentions, target_lang="fr")
    assert "READ" not in hint_fr
    assert "建议译为" not in hint_fr
    assert "Byzantine Fault Tolerant Protocol" in hint_fr


def test_placeholder_engine_protects_n_rigid_anchors() -> None:
    engine = default_placeholder_engine()
    masked = engine.mask("See note <n1/> and equation <f2/> with x_0 = 1.")
    restored = engine.restore(masked.text, masked)
    assert all(rep.clean for _, rep in restored.reports)
    assert "<n1/>" in restored.text
    assert "<f2/>" in restored.text


def test_xhtml_adapter_and_markdown_gbk_decode(tmp_path: Path) -> None:
    xhtml_file = tmp_path / "chap.xhtml"
    xhtml_file.write_text(
        "<html><body><p>Hello XHTML world.</p></body></html>",
        encoding="utf-8",
    )
    adapter = get_adapter_for_path(xhtml_file)
    assert isinstance(adapter, DocumentCodecAdapter)

    gbk_md = tmp_path / "legacy_gbk.md"
    gbk_md.write_bytes("# 中文标题\n\n这是 GBK 编码的正文段落。\n".encode("gb18030"))
    codec = MarkdownCodec()
    _profile, units = codec.extract(gbk_md)
    combined = "\n".join(u.source_marked for u in units)
    assert "中文标题" in combined
    assert "\ufffd" not in combined


@pytest.mark.asyncio
async def test_codec_adapter_does_not_double_extract(tmp_path: Path) -> None:
    md_file = tmp_path / "note.md"
    md_file.write_text("# Heading\n\nBody paragraph.\n", encoding="utf-8")
    inner = MarkdownCodec()
    calls = 0

    class _CountingCodec:
        supported_suffixes = inner.supported_suffixes
        supports_page_selection = inner.supports_page_selection

        def inspect(self, path: Path) -> Any:
            return inner.inspect(path)

        def extract(self, path: Path, *, pages: set[int] | None = None) -> Any:
            nonlocal calls
            calls += 1
            return inner.extract(path, pages=pages)

        def apply(self, *args: Any, **kwargs: Any) -> Any:
            return inner.apply(*args, **kwargs)

        def render_page_preview(self, *args: Any, **kwargs: Any) -> bytes:
            return inner.render_page_preview(*args, **kwargs)

    adapter = DocumentCodecAdapter(md_file, codec=_CountingCodec())
    await adapter.extract_manifest(md_file)
    chapters = [ch async for ch in adapter.parse_stream(md_file)]
    assert calls == 1
    assert len(chapters) == 1


def test_docling_worker_pool_closes_on_timeout(tmp_path: Path) -> None:
    pool = DoclingWorkerPool()
    mock_executor = MagicMock()
    mock_future = MagicMock()
    mock_future.result.side_effect = TimeoutError("hung worker")
    mock_executor.submit.return_value = mock_future
    pool._executor = mock_executor

    with pytest.raises(TimeoutError, match="terminated"):
        pool.convert(
            tmp_path / "hung.pdf",
            page_range=None,
            enrich=False,
            device="cpu",
            formula_crop_margin=0.08,
            file_sha256="deadbeef",
            timeout=1.0,
        )
    assert pool._closed is True
    assert pool._executor is None


def test_mixed_text_and_scan_pdf_promotes_to_missing_ocr_under_auto(tmp_path: Path) -> None:
    fake_pdf = tmp_path / "mixed.pdf"
    fake_pdf.write_bytes(b"%PDF-1.4\n")
    page1_block = IRBlock(
        element=make_element(
            id="p1#1",
            spine_index=0,
            block_type=BlockType.NARRATIVE,
            source_text="Digital title page text.",
            bbox=BoundingBox(x0=10, y0=10, x1=200, y1=40, page=1),
        )
    )
    mock_page_obj = MagicMock()
    mock_page_obj.get_objects.return_value = [object()]
    mock_doc = MagicMock()
    mock_doc.__len__.return_value = 2
    mock_doc.__getitem__.return_value = mock_page_obj

    fake_driver = MagicMock()
    transcribed_p2 = IRBlock(
        element=make_element(
            id="p2#1",
            spine_index=1,
            block_type=BlockType.NARRATIVE,
            source_text="Transcribed scanned page 2.",
            bbox=BoundingBox(x0=10, y0=10, x1=200, y1=40, page=2),
        )
    )
    with (
        patch("pypdfium2.PdfDocument", return_value=mock_doc),
        patch(
            "ubt.adapters.pdf.vlm.registry.probe_effective_driver",
            return_value=("rapidocr", fake_driver),
        ),
        patch(
            "ubt.adapters.pdf.vlm.transcribe.transcribe_page_to_blocks",
            return_value=([transcribed_p2], {"driver": "rapidocr"}),
        ) as mock_transcribe,
    ):
        result = vlm_fallback_missing_pages(
            fake_pdf,
            [page1_block],
            ocr_mode="auto",
            ocr_fallback="off",
        )
    mock_transcribe.assert_called_once()
    assert len(result) == 2
    assert any("Transcribed scanned page 2." in b.source_text for b in result)


def test_artifact_gate_detects_blank_page_even_with_form_xobject(tmp_path: Path) -> None:
    pdf_path = tmp_path / "form_only.pdf"
    with pikepdf.new() as pdf:
        page = pdf.add_blank_page(page_size=(200, 200))
        xobj = pikepdf.Stream(pdf, b"")
        xobj["/Type"] = pikepdf.Name("/XObject")
        xobj["/Subtype"] = pikepdf.Name("/Form")
        xobj["/BBox"] = pikepdf.Array([0, 0, 10, 10])
        page["/Resources"] = pikepdf.Dictionary(
            {"/XObject": pikepdf.Dictionary({"/UBT_FX_0": xobj})}
        )
        pdf.save(pdf_path)

    res = run_artifact_gate(pdf_path)
    codes = {f.code for f in res.findings}
    assert "blank_page" in codes


def test_api_csrf_guard_and_model_profile_cookie_auth(tmp_path: Path) -> None:
    config = UBTConfig(
        db_dir=tmp_path / "db",
        allowed_dirs=str(tmp_path),
        service_api_key="test-secret-key",
    )
    app = create_app(config=config)
    client = TestClient(app)

    # Cross-site POST must be blocked before reaching handler.
    resp_csrf = client.post(
        "/assets/glossary/enable",
        headers={"Origin": "https://evil.example", "Sec-Fetch-Site": "cross-site"},
    )
    assert resp_csrf.status_code == 403

    # Exchange key for HttpOnly session cookie, then call /model-profiles via cookie only.
    sess_resp = client.post("/system/session", headers={"X-API-Key": "test-secret-key"})
    assert sess_resp.status_code == 200
    profile_resp = client.post(
        "/api/v1/model-profiles",
        json={"model_pattern": "custom-phase0-test-model"},
    )
    assert profile_resp.status_code in (200, 409)


def test_phase1_to_4_di_router_codec_and_form_xobject(tmp_path: Path) -> None:
    from ubt.app.bootstrap import get_services_container
    from ubt.app.container import EngineServicesContainer
    from ubt.codecs.pdf.stream_analyzer import analyze_page_stream
    from ubt.codecs.protocol import CodecOutputMode, DeliveryMode
    from ubt.core.router.provider import MockModelProvider
    from ubt.core.router.router import ModelRouter

    assert DeliveryMode is CodecOutputMode
    container = get_services_container()
    assert isinstance(container, EngineServicesContainer)

    primary = MockModelProvider()
    extra = MockModelProvider()
    router = ModelRouter(
        provider=primary,
        draft_model="m-draft",
        extra_providers={"m-flagship": extra},
    )
    assert router._provider_for("m-flagship") is extra
    assert router._provider_for("m-draft") is primary

    # Verify Do Form XObject recursion in stream_analyzer.
    pdf_path = tmp_path / "with_form.pdf"
    with pikepdf.new() as pdf:
        page = pdf.add_blank_page(page_size=(300, 300))
        font = pikepdf.Dictionary(
            {
                "/Type": pikepdf.Name("/Font"),
                "/Subtype": pikepdf.Name("/Type1"),
                "/BaseFont": pikepdf.Name("/Helvetica"),
            }
        )
        form = pikepdf.Stream(pdf, b"BT /F1 12 Tf 10 200 Td (Nested Form Text) Tj ET")
        form["/Type"] = pikepdf.Name("/XObject")
        form["/Subtype"] = pikepdf.Name("/Form")
        form["/BBox"] = pikepdf.Array([0, 0, 300, 300])
        form["/Resources"] = pikepdf.Dictionary({"/Font": pikepdf.Dictionary({"/F1": font})})
        page["/Resources"] = pikepdf.Dictionary({"/XObject": pikepdf.Dictionary({"/Fm0": form})})
        page["/Contents"] = pikepdf.Stream(pdf, b"q /Fm0 Do Q")
        pdf.save(pdf_path)

    with pikepdf.open(pdf_path) as pdf:
        ana = analyze_page_stream(pdf.pages[0], page_no=1)
    assert any("Nested Form Text" in op.text for op in ana.text_ops)


@pytest.mark.asyncio
async def test_mcp_ubt_propagate_term_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mcp.server.mcpserver.exceptions import ToolError

    from ubt.mcp.server import ubt_propagate_term

    monkeypatch.setenv("UBT_ALLOWED_DIRS", str(tmp_path))
    with pytest.raises(ToolError, match="no such job ledger"):
        await ubt_propagate_term(
            job_id="missing_job_1234",
            block_id="ch1#b1",
            surface="old",
            expected="new",
            scope="book",
            db_dir=str(tmp_path),
        )
