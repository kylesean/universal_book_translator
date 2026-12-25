"""Milestone B tests: single-source BabelDOC canonical IL, subprocess sandbox, and graceful reflow fallback."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pymupdf
import pytest

from ubt.engine.config import Settings
from ubt.engine.session import TranslationEngine
from ubt.formats import ExportOptions, PdfCodec
from ubt.ir import BlobStore, Block, Document, ParagraphPayload, Section
from ubt.render.facsimile import (
    FacsimileNotInstalledError,
    FacsimileSandboxError,
    MatchStats,
    UbtTranslationIndex,
    compile_facsimile_pdf,
    extract_babeldoc_paragraphs,
    strip_babeldoc_placeholders,
)
from ubt.render.typst.markup import render_typst_prose

pytestmark = pytest.mark.fast


def _make_simple_pdf(path: Path) -> Path:
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((72, 90), "1. Introduction", fontsize=14)
    page.insert_text(
        (72, 130),
        "Switch Transformers scale efficiently using sparse Mixture-of-Experts routing.",
        fontsize=11,
    )
    doc.save(str(path))
    doc.close()
    return path


def test_canonical_exact_stage0_matching_achieves_100_percent_hit_rate() -> None:
    raw_p1 = "Switch Transformers: Scaling to Trillion Parameter Models"
    raw_p2 = (
        "Mixture of Expert Routing. Takes token representation<b1>and routes to top-<b2>experts "
        "from set <b3>(<b4>)<b5>."
    )
    raw_p3 = "<b1>Scaling properties with 7x<b2>pre-training speedups."
    doc = Document(
        doc_id="pdf_canon",
        source_format="pdf",
        source_sha256="e" * 64,
        source_lang="en",
        title="Switch",
        sections=(Section(section_id="sec_0000", title="Intro", level=1, order=0),),
        blocks=(
            Block(
                block_id="b0",
                section_id="sec_0000",
                order=0,
                payload=ParagraphPayload(text=raw_p1),
                facsimile_source=raw_p1,
            ),
            Block(
                block_id="b1",
                section_id="sec_0000",
                order=1,
                payload=ParagraphPayload(text=raw_p2),
                facsimile_source=raw_p2,
            ),
            Block(
                block_id="b2",
                section_id="sec_0000",
                order=2,
                payload=ParagraphPayload(text=raw_p3),
                facsimile_source=raw_p3,
            ),
        ),
    )
    tmap = {
        "b0": "Switch Transformers：扩展至万亿参数模型",
        "b1": "专家混合路由。接收词元表示<b1>并路由至前<b2>个专家，选自集合<b3>(<b4>)<b5>。",
        "b2": "<b1>扩展特性实现 7 倍<b2>预训练加速。",
    }
    idx = UbtTranslationIndex(doc, tmap)
    assert idx.lookup(raw_p1) == tmap["b0"]
    assert idx.lookup(raw_p2) == tmap["b1"]
    assert idx.lookup(raw_p3) == tmap["b2"]
    assert idx.stats.canonical_exact_hits == 3
    assert idx.stats.hit_rate == 1.0
    assert idx.stats.misses == 0
    # MatchStats JSON roundtrip used across sandbox IPC
    rt = MatchStats.from_dict(idx.stats.to_dict())
    assert rt == idx.stats


def test_pdf_codec_facsimile_parse_builds_canonical_blocks_and_skips_symbols(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf_path = _make_simple_pdf(tmp_path / "paper.pdf")
    fake_paragraphs = [
        "1. Introduction",
        "Switch Transformers scale efficiently using <b1> sparse routing.",
        "<b1>,<b2>",  # non-translatable pure placeholder/punctuation
        "p <b1>.65",  # only 1 alpha char -> non-translatable chart label
    ]
    monkeypatch.setattr(
        "ubt.formats.pdf.codec.extract_babeldoc_paragraphs",
        lambda *_args, **_kwargs: fake_paragraphs,
    )
    codec = PdfCodec(parser="facsimile")
    doc = codec.parse(pdf_path, BlobStore(tmp_path / "blobs"))
    assert len(doc.blocks) == 4
    assert doc.blocks[0].facsimile_source == "1. Introduction"
    assert doc.blocks[0].translatable is True
    assert doc.blocks[1].facsimile_source == fake_paragraphs[1]
    assert doc.blocks[1].translatable is True
    assert doc.blocks[2].translatable is False
    assert doc.blocks[3].translatable is False
    # Typst markup cleanly strips opaque <bN> if exported to Reflow
    rendered = render_typst_prose("使用 <b1> 稀疏路由与 {v0} 公式。")
    assert "<b1>" not in rendered and "{v0}" not in rendered
    assert strip_babeldoc_placeholders("<b1>Hello {v0} world") == "Hello world"


def test_pdf_codec_export_falls_back_gracefully_to_reflow_on_sandbox_crash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf_path = _make_simple_pdf(tmp_path / "paper.pdf")
    blobs = BlobStore(tmp_path / "blobs")
    codec = PdfCodec(parser="fast")
    doc = codec.parse(pdf_path, blobs)
    tmap = {b.block_id: f"译文：{b.source_text}" for b in doc.blocks if b.translatable}

    def _boom(*_args: Any, **_kwargs: Any) -> Any:
        raise FacsimileSandboxError("simulated SIGSEGV in native child process")

    monkeypatch.setattr("ubt.formats.pdf.codec.compile_facsimile_pdf", _boom)
    out = tmp_path / "fallback_out.pdf"
    written = codec.export(
        doc,
        tmap,
        blobs,
        out,
        ExportOptions(
            target_lang="zh",
            layout="facsimile",
            source_pdf_path=str(pdf_path),
            fallback_to_reflow=True,
        ),
    )
    assert written.is_file() and written.stat().st_size > 500
    with pymupdf.open(str(written)) as out_pdf:
        assert len(out_pdf) >= 1
        assert "译文" in out_pdf[0].get_text()

    # When fallback_to_reflow=False, error propagates cleanly
    with pytest.raises(FacsimileSandboxError, match="SIGSEGV"):
        codec.export(
            doc,
            tmap,
            blobs,
            tmp_path / "no_fallback.pdf",
            ExportOptions(
                target_lang="zh",
                layout="facsimile",
                source_pdf_path=str(pdf_path),
                fallback_to_reflow=False,
            ),
        )

    # Missing optional babeldoc extra always raises actionable install hint (never silently masked)
    def _not_installed(*_args: Any, **_kwargs: Any) -> Any:
        raise FacsimileNotInstalledError("uv sync --extra facsimile")

    monkeypatch.setattr("ubt.formats.pdf.codec.compile_facsimile_pdf", _not_installed)
    with pytest.raises(FacsimileNotInstalledError, match="uv sync --extra facsimile"):
        codec.export(
            doc,
            tmap,
            blobs,
            tmp_path / "missing_extra.pdf",
            ExportOptions(
                target_lang="zh",
                layout="facsimile",
                source_pdf_path=str(pdf_path),
                fallback_to_reflow=True,
            ),
        )


def test_sandbox_extract_and_compile_wire_protocol_with_mocked_runner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf_path = _make_simple_pdf(tmp_path / "paper.pdf")
    paras = extract_babeldoc_paragraphs(
        pdf_path,
        _runner=lambda **_kw: ["Title", "Body paragraph."],
    )
    assert paras == ["Title", "Body paragraph."]

    # Verify engine auto-routes create_job(pdf_render_mode="facsimile") to parser="facsimile"
    monkeypatch.setattr("ubt.render.facsimile.babeldoc_available", lambda: True)
    monkeypatch.setattr(
        "ubt.formats.pdf.codec.extract_babeldoc_paragraphs",
        lambda *_a, **_k: ["1. Introduction", "Canonical single-source paragraph."],
    )
    eng = TranslationEngine(Settings(data_dir=tmp_path / "data"))
    try:
        summary = eng.create_job(pdf_path, target_lang="zh", pdf_render_mode="facsimile")
        assert summary.job.config["pdf_parser"] == "facsimile"
        ir_doc = eng.store.get_document(summary.job.job_id)
        assert ir_doc is not None
        assert any(
            b.facsimile_source == "Canonical single-source paragraph." for b in ir_doc.blocks
        )
    finally:
        eng.close()

    # Verify compile_facsimile_pdf invokes sandbox IPC when use_sandbox=True
    captured_ipc: dict[str, Any] = {}

    def _fake_sandbox(
        mode: str, payload: dict[str, Any], *, timeout_s: float = 600.0
    ) -> dict[str, Any]:
        del timeout_s
        captured_ipc["mode"] = mode
        captured_ipc["payload"] = payload
        out_p = Path(payload["output_path"])
        out_p.write_bytes(b"%PDF-1.4\n%fake-sandbox-output\n")
        return {
            "ok": True,
            "output_path": str(out_p),
            "stats": MatchStats(total_queries=2, canonical_exact_hits=2).to_dict(),
            "elapsed_s": 0.42,
        }

    monkeypatch.setattr("ubt.render.facsimile.babeldoc_engine.babeldoc_available", lambda: True)
    monkeypatch.setattr("ubt.render.facsimile.babeldoc_engine.run_sandbox_command", _fake_sandbox)
    doc = Document(
        doc_id="pdf_ipc",
        source_format="pdf",
        source_sha256="f" * 64,
        title="IPC",
        blocks=(),
    )
    out_pdf, stats = compile_facsimile_pdf(
        pdf_path,
        doc,
        {},
        tmp_path / "ipc_out.pdf",
        target_lang="zh",
        use_sandbox=True,
    )
    assert captured_ipc["mode"] == "compile"
    assert out_pdf.is_file()
    assert stats.canonical_exact_hits == 2
    assert stats.hit_rate == 1.0
