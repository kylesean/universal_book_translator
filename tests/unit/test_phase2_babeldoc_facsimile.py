"""Phase 2 tests: BabelDOC dual-engine PDF facsimile adapter, AST matcher, and preflight routing."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pymupdf
import pytest
from fastapi.testclient import TestClient

from ubt.api.app import collect_doctor_report, create_app
from ubt.api.helpers import assess_document_file
from ubt.core.exceptions import DocumentParseError
from ubt.engine.config import Settings
from ubt.engine.session import TranslationEngine
from ubt.formats import ExportOptions, PdfCodec, export_document
from ubt.ir import BlobStore, Block, Document, ParagraphPayload, Section
from ubt.mcp.server import ubt_create_job, ubt_verify_and_export
from ubt.render.facsimile import (
    FACSIMILE_INSTALL_HINT,
    UbtTranslationIndex,
    compile_facsimile_pdf,
    normalize_babeldoc_lang,
    normalize_for_match,
    reconcile_babeldoc_placeholders,
)

pytestmark = pytest.mark.fast


def _make_pdf(
    path: Path,
    *,
    kind: str = "single",
    pages: int = 2,
    password: str | None = None,
) -> Path:
    """Create synthetic test PDFs (single-col, multi-col, visual-rich, scanned, or encrypted)."""
    doc = pymupdf.open()
    for pno in range(pages):
        page = doc.new_page(width=595, height=842)
        if kind == "single":
            page.insert_text(
                (72, 90),
                f"Chapter {pno + 1}: Foundations of Distributed Systems",
                fontsize=14,
            )
            page.insert_text(
                (72, 130),
                "This paragraph explains consensus protocols and durable state replication across nodes.",
                fontsize=11,
            )
            page.insert_text(
                (72, 165),
                "Another long-form narrative paragraph demonstrating clean single-column book prose.",
                fontsize=11,
            )
        elif kind == "multi-col":
            # Left column blocks (x1 <= 0.52 * 595 = 309)
            page.insert_textbox(
                pymupdf.Rect(40, 80, 275, 180),
                f"Section {pno + 1}.1 Left column introduction to quantum graph neural networks.",
                fontsize=10,
            )
            page.insert_textbox(
                pymupdf.Rect(40, 200, 275, 310),
                "Left column methodology detailing message passing and spectral convolutions.",
                fontsize=10,
            )
            # Right column blocks (x0 >= 0.48 * 595 = 285)
            page.insert_textbox(
                pymupdf.Rect(315, 80, 555, 180),
                "Right column experimental evaluation across five molecular benchmark datasets.",
                fontsize=10,
            )
            page.insert_textbox(
                pymupdf.Rect(315, 200, 555, 310),
                "Right column ablation analysis confirming significant accuracy improvements.",
                fontsize=10,
            )
        elif kind == "visual":
            page.insert_text(
                (72, 80),
                "Quarterly Architecture Diagram and Performance Benchmarks for Production Clusters.",
                fontsize=11,
            )
            shape = page.new_shape()
            for i in range(20):
                shape.draw_rect(pymupdf.Rect(72 + i * 18, 140, 84 + i * 18, 180 + (i % 5) * 15))
            shape.finish(color=(0.2, 0.4, 0.7), width=1.0)
            shape.commit()
        elif kind == "scanned":
            # Image-like blank text layer (< 40 chars)
            shape = page.new_shape()
            shape.draw_rect(pymupdf.Rect(50, 50, 540, 780))
            shape.finish(color=(0.1, 0.1, 0.1))
            shape.commit()
    if password:
        doc.save(
            str(path),
            encryption=pymupdf.PDF_ENCRYPT_AES_256,
            user_pw=password,
            owner_pw=f"{password}_owner",
        )
    else:
        doc.save(str(path))
    doc.close()
    return path


def _make_sample_doc() -> tuple[Document, dict[str, str]]:
    doc = Document(
        doc_id="pdf_sample",
        source_format="pdf",
        source_sha256="a" * 64,
        source_lang="en",
        title="Sample Paper",
        sections=(Section(section_id="sec_0000", title="Introduction", level=1, order=0),),
        blocks=(
            Block(
                block_id="blk_0001",
                section_id="sec_0000",
                order=0,
                payload=ParagraphPayload(
                    text="The energy relation $E = mc^2$ costs $100 in modern experiments."
                ),
            ),
            Block(
                block_id="blk_0002",
                section_id="sec_0000",
                order=1,
                payload=ParagraphPayload(
                    text="First paragraph explaining international distributed consensus."
                ),
            ),
            Block(
                block_id="blk_0003",
                section_id="sec_0000",
                order=2,
                payload=ParagraphPayload(
                    text="Second paragraph detailing fault tolerance under network partitions."
                ),
            ),
            Block(
                block_id="blk_0004",
                section_id="sec_0000",
                order=3,
                payload=ParagraphPayload(
                    text="Attention mechanisms achieve state-of-the-art fidelity on long documents."
                ),
            ),
        ),
    )
    tmap = {
        "blk_0001": "能量关系 $E = mc^2$ 在现代实验中耗资 $100。",
        "blk_0002": "第一段介绍国际分布式共识机制。",
        "blk_0003": "第二段详述网络分区下的容错能力。",
        "blk_0004": "注意力机制在长文档上达到了业界领先的保真度。",
    }
    return doc, tmap


def test_ubt_translation_index_matching_cascade_and_placeholders() -> None:
    doc, tmap = _make_sample_doc()
    fallback_calls: list[str] = []

    def _fallback(s: str) -> str:
        fallback_calls.append(s)
        return f"[FB]{s}"

    idx = UbtTranslationIndex(doc, tmap, fallback_fn=_fallback)

    # 1. Exact normalized match + ligature + hyphen break + BabelDOC formula placeholder preservation
    res_math = idx.lookup("The energy relation <b0> costs $100 in modern experiments.")
    assert "<b0>" in res_math
    assert "$100" in res_math
    assert "$E = mc^2$" not in res_math
    assert "能量关系" in res_math

    # 2. Hyphenation & ligature healing exact match
    res_hyph = idx.lookup("First paragraph explaining inter-\nnational distributed consensus.")
    assert res_hyph == "第一段介绍国际分布式共识机制。"

    # 3. Alphanumeric punctuation-tolerant match
    res_alnum = idx.lookup("Second paragraph detailing fault tolerance under network partitions!!")
    assert res_alnum == "第二段详述网络分区下的容错能力。"

    # 4. Composite multi-block merge (BabelDOC merged blk_0002 + blk_0003 into one visual paragraph)
    res_comp = idx.lookup(
        "First paragraph explaining international distributed consensus. "
        "Second paragraph detailing fault tolerance under network partitions."
    )
    assert "第一段介绍国际分布式共识机制。" in res_comp
    assert "第二段详述网络分区下的容错能力。" in res_comp

    # 5. High-similarity fuzzy match (slight OCR typo)
    res_fuzzy = idx.lookup(
        "Attention mechanism achieve state-of-the-art fidelity on long document."
    )
    assert res_fuzzy == "注意力机制在长文档上达到了业界领先的保真度。"

    # 6. Length-ratio guard: short unrelated fragment must NOT falsely match long block
    res_short = idx.lookup("Running Header 2026")
    assert res_short == "[FB]Running Header 2026"
    assert fallback_calls == ["Running Header 2026"]

    # 7. Sub-block proportional slice when BabelDOC splits a multi-sentence UBT paragraph
    long_doc = Document(
        doc_id="pdf_split",
        source_format="pdf",
        source_sha256="b" * 64,
        source_lang="en",
        title="Split Test",
        sections=(Section(section_id="sec_0000", title="Intro", level=1, order=0),),
        blocks=(
            Block(
                block_id="blk_long",
                section_id="sec_0000",
                order=0,
                payload=ParagraphPayload(
                    text=(
                        "As inference deployments move to the edge [43, 45], looped architectures "
                        "keep parameter count fixed. However, they still create KV-caches at each "
                        "recurrence, causing memory overhead to grow linearly."
                    )
                ),
            ),
        ),
    )
    long_idx = UbtTranslationIndex(
        long_doc,
        {
            "blk_long": (
                "随着推理部署向边缘迁移，循环架构能够保持参数量固定。"
                "然而，它们仍会在每次循环中创建 KV 缓存，导致内存开销线性增长。"
            )
        },
    )
    part_a = long_idx.lookup(
        "As inference deployments move to the edge <b1>, looped architectures keep parameter count fixed."
    )
    part_b = long_idx.lookup(
        "However, they still create KV-caches at each recurrence, causing memory overhead to grow linearly."
    )
    assert "参数量固定" in part_a and "线性增长" not in part_a
    assert "线性增长" in part_b and "参数量固定" not in part_b

    assert idx.stats.exact_hits >= 2
    assert idx.stats.alnum_hits >= 1
    assert idx.stats.composite_hits >= 1
    assert idx.stats.fuzzy_hits >= 1
    assert idx.stats.fallback_hits == 1
    assert idx.stats.hit_rate > 0.7

    # Placeholder reconciliation appends unplaced placeholders cleanly
    assert "{v0}" in reconcile_babeldoc_placeholders("Result {v0} holds.", "结论成立。")
    assert normalize_for_match("ﬁle inter-\nnational <b1>") == "file international"
    assert normalize_babeldoc_lang("zh-hans") == "zh-CN"
    assert normalize_babeldoc_lang("auto", default="en") == "en"


def test_compile_facsimile_pdf_missing_extra_and_mocked_runner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src_pdf = _make_pdf(tmp_path / "paper.pdf", kind="multi-col", pages=2)
    doc, tmap = _make_sample_doc()

    # Without babeldoc installed, raises actionable install hint
    monkeypatch.setattr("ubt.render.facsimile.babeldoc_engine.babeldoc_available", lambda: False)
    with pytest.raises(DocumentParseError, match="uv sync --extra facsimile"):
        compile_facsimile_pdf(
            src_pdf,
            doc,
            tmap,
            tmp_path / "out.pdf",
            target_lang="zh",
        )
    assert "facsimile" in FACSIMILE_INSTALL_HINT

    # With injected runner, verifies mono + bilingual routing, pages, and font_family
    seen_calls: list[dict[str, Any]] = []

    def _fake_runner(**kwargs: Any) -> Path:
        seen_calls.append(kwargs)
        # Exercise translator index lookup just like BabelDOC's RustTranslatorService does
        translated = kwargs["index"].lookup(
            "The energy relation <b0> costs $100 in modern experiments."
        )
        assert "<b0>" in translated
        assert "能量关系" in translated
        out_file = Path(kwargs["out_dir"]) / (
            "paper.dual.pdf" if kwargs["bilingual"] else "paper.mono.pdf"
        )
        _make_pdf(out_file, kind="single", pages=1)
        return out_file

    mono_out, stats = compile_facsimile_pdf(
        src_pdf,
        doc,
        tmap,
        tmp_path / "mono.pdf",
        target_lang="zh-hans",
        bilingual=False,
        pages="1",
        font_family="serif",
        _runner=_fake_runner,
    )
    assert mono_out.is_file() and mono_out.stat().st_size > 100
    assert stats.exact_hits == 1
    assert seen_calls[-1]["bilingual"] is False
    assert seen_calls[-1]["lang_out"] == "zh-CN"
    assert seen_calls[-1]["pages"] == "1"
    assert seen_calls[-1]["font_family"] == "serif"

    dual_out, _ = compile_facsimile_pdf(
        src_pdf,
        doc,
        tmap,
        tmp_path / "dual.pdf",
        target_lang="zh",
        bilingual=True,
        _runner=_fake_runner,
    )
    assert dual_out.is_file() and dual_out.stat().st_size > 100
    assert seen_calls[-1]["bilingual"] is True


def test_export_document_and_verify_export_dual_engine_routing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src_pdf = _make_pdf(tmp_path / "paper.pdf", kind="multi-col", pages=1)
    md_src = tmp_path / "notes.md"
    md_src.write_text("# Title\n\nSimple markdown paragraph.\n", encoding="utf-8")

    blobs = BlobStore(tmp_path / "blobs")
    doc, tmap = _make_sample_doc()

    # Non-PDF export format rejects facsimile layouts clearly
    with pytest.raises(ValueError, match="only supported for PDF"):
        export_document(
            doc,
            tmap,
            blobs,
            tmp_path / "book.epub",
            export_format="epub",
            options=ExportOptions(target_lang="zh", layout="facsimile"),
            source_path=src_pdf,
        )

    # Non-PDF source rejects facsimile PDF export clearly
    with pytest.raises(ValueError, match="requires an original PDF source"):
        PdfCodec().export(
            doc,
            tmap,
            blobs,
            tmp_path / "bad.pdf",
            ExportOptions(target_lang="zh", layout="facsimile"),
        )

    # Patch compile_facsimile_pdf to verify end-to-end TranslationEngine.verify_and_export
    captured: list[dict[str, Any]] = []

    def _stub_compile_facsimile(
        source_pdf: Path,
        document: Document,
        translations: dict[str, str],
        output_path: Path,
        *,
        target_lang: str,
        bilingual: bool = False,
        pages: str | None = None,
        font_family: str | None = None,
    ) -> tuple[Path, Any]:
        captured.append(
            {
                "source_pdf": source_pdf,
                "target_lang": target_lang,
                "bilingual": bilingual,
                "pages": pages,
                "font_family": font_family,
                "n_translations": len(translations),
            }
        )
        _make_pdf(output_path, kind="single", pages=1)
        return output_path, None

    monkeypatch.setattr("ubt.formats.pdf.codec.compile_facsimile_pdf", _stub_compile_facsimile)

    settings = Settings(data_dir=tmp_path / "data")
    engine = TranslationEngine(settings)
    try:
        summary = engine.create_job(
            src_pdf,
            target_lang="zh",
            pdf_parser="fast",
            pdf_render_mode="facsimile",
            pages={1},
        )
        assert summary.job.config["pdf_render_mode"] == "facsimile"
        assert summary.job.config["pages"] == "1"

        res = engine.verify_and_export(
            summary.job.job_id,
            export_format="pdf",
            layout="facsimile-bilingual",
            allow_issues=True,
        )
        assert res.artifact.layout_variant == "facsimile-bilingual"
        assert Path(res.artifact.path).is_file()
        assert len(captured) == 1
        assert captured[0]["bilingual"] is True
        assert captured[0]["pages"] == "1"
        assert captured[0]["source_pdf"] == src_pdf.resolve()
    finally:
        engine.close()


def test_preflight_auto_recommends_pdf_mode_and_api_doctor_contracts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    multi_pdf = _make_pdf(tmp_path / "academic_2col.pdf", kind="multi-col", pages=2)
    visual_pdf = _make_pdf(tmp_path / "charts.pdf", kind="visual", pages=2)
    scanned_pdf = _make_pdf(tmp_path / "scan.pdf", kind="scanned", pages=2)
    book_pdf = _make_pdf(tmp_path / "novel.pdf", kind="single", pages=2)
    enc_pdf = _make_pdf(tmp_path / "locked.pdf", kind="single", pages=1, password="secret")
    md_file = tmp_path / "chapter.md"
    md_file.write_text("# Chapter 1\n\nPlain prose paragraph for markdown.\n", encoding="utf-8")

    monkeypatch.setattr("ubt.api.helpers.babeldoc_available", lambda: True)
    monkeypatch.setattr("ubt.api.app.babeldoc_available", lambda: True)
    monkeypatch.setattr("ubt.engine.doctor.babeldoc_available", lambda: True)
    monkeypatch.setattr("ubt.engine.doctor.babeldoc_version", lambda: "0.8.2")

    res_multi = assess_document_file(multi_pdf, filename=multi_pdf.name)
    assert res_multi["recommended_pdf_mode"] == "facsimile"
    assert res_multi["recommended_layout"] == "facsimile"
    assert res_multi["recommended_pdf_mode_reason"] == "academic_multi_column"
    assert res_multi["facsimile_available"] is True

    res_visual = assess_document_file(visual_pdf, filename=visual_pdf.name)
    assert res_visual["recommended_pdf_mode"] == "facsimile"
    assert res_visual["recommended_pdf_mode_reason"] == "visual_rich_pdf"

    res_scan = assess_document_file(scanned_pdf, filename=scanned_pdf.name)
    assert res_scan["recommended_parser"] == "vision"
    assert res_scan["recommended_pdf_mode"] == "reflow"
    assert res_scan["recommended_pdf_mode_reason"] == "scanned_pdf"

    res_book = assess_document_file(book_pdf, filename=book_pdf.name)
    assert res_book["recommended_pdf_mode"] == "reflow"
    assert res_book["recommended_pdf_mode_reason"] == "long_form_book"

    res_enc = assess_document_file(enc_pdf, filename=enc_pdf.name)
    assert res_enc["encrypted"] is True
    assert res_enc["recommended_pdf_mode_reason"] == "encrypted_pdf"

    res_md = assess_document_file(md_file, filename=md_file.name)
    assert res_md["recommended_pdf_mode"] == "reflow"
    assert res_md["recommended_pdf_mode_reason"] == "non_pdf_source"

    # API + Doctor + MCP contract checks
    settings = Settings(data_dir=tmp_path / "api_data", allowed_dirs=str(tmp_path))
    report = collect_doctor_report(settings)
    bdoc_check = next((c for c in report.checks if c.name == "babeldoc_facsimile"), None)
    assert bdoc_check is not None
    assert bdoc_check.ok is True
    assert "0.8.2" in bdoc_check.detail

    app = create_app(settings)
    with TestClient(app) as client:
        info = client.get("/api/system/info")
        assert info.status_code == 200
        assert info.json()["facsimile_available"] is True

        with multi_pdf.open("rb") as fh:
            assess_resp = client.post(
                "/api/jobs/assess",
                files={"file": ("academic_2col.pdf", fh, "application/pdf")},
            )
        assert assess_resp.status_code == 200
        payload = assess_resp.json()
        assert payload["recommended_pdf_mode"] == "facsimile"
        assert payload["recommended_pdf_mode_reason"] == "academic_multi_column"

        with multi_pdf.open("rb") as fh:
            upload_resp = client.post(
                "/api/jobs/upload",
                files={"file": ("academic_2col.pdf", fh, "application/pdf")},
                data={
                    "target_lang": "zh",
                    "pdf_parser": "fast",
                    "pdf_render_mode": "facsimile",
                    "run_llm": "false",
                },
            )
        assert upload_resp.status_code == 201
        assert upload_resp.json()["job"]["config"]["pdf_render_mode"] == "facsimile"

    # MCP ubt_create_job + ubt_verify_and_export accept pdf_render_mode and facsimile layout
    monkeypatch.setenv("UBT_DATA_DIR", str(tmp_path / "mcp_data"))
    monkeypatch.setenv("UBT_ALLOWED_DIRS", str(tmp_path))
    monkeypatch.setattr(
        "ubt.formats.pdf.codec.compile_facsimile_pdf",
        lambda src, d, t, out, **_kw: (_make_pdf(out, kind="single", pages=1), None),
    )
    created = ubt_create_job(
        str(multi_pdf),
        target_lang="zh",
        pdf_parser="fast",
        pdf_render_mode="facsimile",
    )
    assert created["job"]["config"]["pdf_render_mode"] == "facsimile"
    exported = ubt_verify_and_export(
        created["job"]["job_id"],
        export_format="pdf",
        layout="facsimile",
        allow_issues=True,
    )
    assert exported["artifact"]["layout_variant"] == "facsimile"
