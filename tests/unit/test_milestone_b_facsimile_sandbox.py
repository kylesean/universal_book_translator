"""Milestone B tests: single-source BabelDOC canonical IL, subprocess sandbox, and graceful reflow fallback."""

from __future__ import annotations

import asyncio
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


def test_sandbox_real_subprocess_protocol_and_secret_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real subprocess execution of ubt.render.facsimile.sandbox verifies argv, errors & secret stripping."""
    import subprocess
    import sys

    from ubt.render.facsimile.sandbox import FacsimileSandboxError, run_sandbox_command

    # 1. Invalid argv returns exit code 2
    proc = subprocess.run(
        [sys.executable, "-m", "ubt.render.facsimile.sandbox", "invalid"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 2
    assert "Usage:" in proc.stderr

    # 2. Invalid mode via run_sandbox_command raises FacsimileSandboxError
    with pytest.raises(FacsimileSandboxError, match="exited with code 2"):
        run_sandbox_command("bogus_mode", {})

    # 3. Real subprocess failure propagates structured error from response.json
    with pytest.raises(FacsimileSandboxError, match="failed:"):
        run_sandbox_command(
            "extract",
            {"source_pdf": str(tmp_path / "does_not_exist.pdf"), "lang_in": "en", "lang_out": "zh"},
        )

    # 4. Parent secrets are stripped from sandbox child environment
    monkeypatch.setenv("UBT_API_KEY", "sk-secret-must-not-leak")
    monkeypatch.setenv("UBT_API_TOKEN", "tok-secret-must-not-leak")
    monkeypatch.setenv("PGPASSWORD", "pg-secret-must-not-leak")
    captured_env: dict[str, str] = {}

    def _capture_run(cmd: Any, **kwargs: Any) -> Any:
        captured_env.update(kwargs.get("env") or {})
        resp_p = Path(cmd[-1])
        resp_p.write_text('{"ok": true, "echo": 1}', encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr("ubt.render.facsimile.sandbox.subprocess.run", _capture_run)
    res = run_sandbox_command("extract", {"source_pdf": "x.pdf"})
    assert res["ok"] is True
    assert "UBT_API_KEY" not in captured_env
    assert "UBT_API_TOKEN" not in captured_env
    assert "PGPASSWORD" not in captured_env


def test_dry_run_never_triggers_real_cascade_and_qe_counts_info_advisories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MockLlmClient dry-run never fires strong-model HTTP calls; QE penalizes info advisories."""
    from ubt.engine.llm import MockLlmClient
    from ubt.engine.qe import score_block_heuristic
    from ubt.store.models import BlockRecord, GateResultRecord

    src = tmp_path / "sample.md"
    src.write_text("# Title\n\nA clear paragraph about compilers.\n", encoding="utf-8")
    eng = TranslationEngine(
        Settings(
            data_dir=tmp_path / "data",
            strong_model="bonsai25-27b",
            strong_api_base="http://127.0.0.1:1/unreachable",
            cascade_enabled=True,
        )
    )
    called = False

    def _boom(*_a: Any, **_k: Any) -> Any:
        nonlocal called
        called = True
        raise AssertionError("Strong model must not be resolved during dry-run")

    monkeypatch.setattr(eng, "resolve_strong_llm_client", _boom)
    try:
        summary = eng.create_job(src, target_lang="zh")
        asyncio.run(eng.run_llm_worker(summary.job.job_id, llm_client=MockLlmClient("zh")))
        assert called is False
    finally:
        eng.close()

    # Info advisory (passed=True, severity="info") should reduce heuristic QE score
    blk = BlockRecord(
        job_id="job_1234567890ab",
        block_id="b00001",
        seq=1,
        section_id="sec_0001",
        block_type="paragraph",
        translatable=True,
        source_text="Hello world",
        translated_text="你好世界",
        status="verified",
        updated_at="2026-12-25T00:00:00Z",
    )
    base_qe = score_block_heuristic(job_id=blk.job_id, block=blk, target_lang="zh", gate_issues=())
    info_qe = score_block_heuristic(
        job_id=blk.job_id,
        block=blk,
        target_lang="zh",
        gate_issues=(
            GateResultRecord(
                job_id=blk.job_id,
                block_id=blk.block_id,
                revision=1,
                gate="reference_conservation",
                severity="info",
                passed=True,
                message="Advisory note",
            ),
        ),
    )
    assert info_qe.score < base_qe.score
