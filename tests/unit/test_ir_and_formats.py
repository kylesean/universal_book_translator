"""Phase 2 tests: UBT v2 immutable IR, Content-Addressed BlobStore, and 5 FormatCodecs."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pymupdf
import pytest
from docx import Document as DocxDocument
from PIL import Image

from ubt.formats import (
    ExportOptions,
    PdfCodec,
    export_document,
    parse_document,
)
from ubt.ir import (
    AssetRef,
    BlobStore,
    Document,
    FigurePayload,
    HeadingPayload,
    TablePayload,
)
from ubt.render.typst.compiler import build_typst_source
from ubt.render.typst.typst_compile import typst_available

pytestmark = pytest.mark.fast


def _png_bytes(color: tuple[int, int, int] = (20, 90, 180)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (32, 24), color=color).save(buf, format="PNG")
    return buf.getvalue()


def test_blob_store_deduplicates_and_rejects_escape(tmp_path: Path) -> None:
    store = BlobStore(tmp_path / "blobs")
    raw = _png_bytes()
    ref1 = store.put_bytes(raw, media_type="image/png", width_px=32, height_px=24, alt="fig1")
    ref2 = store.put_bytes(raw, ext=".png")
    assert ref1.sha256 == ref2.sha256
    assert store.exists(ref1)
    assert store.read_bytes(ref1) == raw
    resolved = store.resolve(ref1)
    assert resolved.is_relative_to(store.root)

    with pytest.raises(ValueError, match="Unsupported asset extension"):
        store.put_bytes(b"hello", ext=".exe")

    bad_ref = AssetRef(sha256=ref1.sha256, media_type="image/png", ext="../png")
    with pytest.raises(ValueError, match="Unsupported asset extension"):
        store.resolve(bad_ref)


def test_markdown_codec_parse_and_bilingual_export_with_blob_image(tmp_path: Path) -> None:
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    (src_dir / "diagram.png").write_bytes(_png_bytes())
    md_path = src_dir / "book.md"
    md_path.write_text(
        "# Chapter One\n\n"
        "Attention is all you need.\n\n"
        "![Architecture](diagram.png)\n\n"
        "| Model | Score |\n"
        "| --- | --- |\n"
        "| Base | 95.0 |\n\n"
        "```python\nprint('hi')\n```\n\n"
        "$$E = mc^2$$\n",
        encoding="utf-8",
    )
    store = BlobStore(tmp_path / "blobs")
    doc = parse_document(md_path, store)
    assert doc.source_format == "markdown"
    assert doc.title == "Chapter One"
    assert any(isinstance(b.payload, HeadingPayload) for b in doc.blocks)
    assert any(isinstance(b.payload, FigurePayload) for b in doc.blocks)
    assert any(isinstance(b.payload, TablePayload) for b in doc.blocks)
    # Immutable AST JSON roundtrip
    rt = Document.model_validate_json(doc.model_dump_json())
    assert rt == doc

    translations = {b.block_id: f"译文:{b.source_text}" for b in doc.translatable_blocks}
    out_md = export_document(
        doc,
        translations,
        store,
        tmp_path / "out" / "book_zh.md",
        export_format="markdown",
        options=ExportOptions(target_lang="zh", layout="bilingual"),
    )
    rendered = out_md.read_text(encoding="utf-8")
    assert "译文:Chapter One" in rendered
    assert "Attention is all you need." in rendered
    assert "E = mc^2" in rendered


def test_html_and_epub_roundtrip(tmp_path: Path) -> None:
    html_path = tmp_path / "article.html"
    html_path.write_text(
        "<html><head><title>Quantum Guide</title></head>"
        "<body><h1>Intro</h1><p>Wavefunctions evolve unitarily.</p>"
        "<script>alert('xss')</script></body></html>",
        encoding="utf-8",
    )
    store = BlobStore(tmp_path / "blobs")
    doc = parse_document(html_path, store)
    assert doc.title == "Quantum Guide"
    assert all("alert" not in b.source_text for b in doc.blocks)

    translations = {b.block_id: f"ZH:{b.source_text}" for b in doc.translatable_blocks}
    out_html = export_document(
        doc,
        translations,
        store,
        tmp_path / "out.html",
        export_format="html",
        options=ExportOptions(target_lang="zh", layout="bilingual"),
    )
    assert "ZH:Wavefunctions evolve unitarily." in out_html.read_text(encoding="utf-8")

    out_epub = export_document(
        doc,
        translations,
        store,
        tmp_path / "out.epub",
        export_format="epub",
        options=ExportOptions(target_lang="zh", layout="single"),
    )
    assert out_epub.exists()
    with zipfile.ZipFile(out_epub, "r") as zf:
        assert "META-INF/container.xml" in zf.namelist()
        assert "OEBPS/content.opf" in zf.namelist()

    # Parse back the generated EPUB cleanly
    reparsed = parse_document(out_epub, store)
    assert reparsed.source_format == "epub"
    assert any("ZH:Wavefunctions" in b.source_text for b in reparsed.blocks)


def test_docx_codec_roundtrip(tmp_path: Path) -> None:
    src = tmp_path / "sample.docx"
    d = DocxDocument()
    d.add_heading("Preface", level=1)
    d.add_paragraph("Long-form books deserve deterministic typesetting.")
    tbl = d.add_table(rows=2, cols=2)
    tbl.cell(0, 0).text = "Key"
    tbl.cell(0, 1).text = "Value"
    tbl.cell(1, 0).text = "Engine"
    tbl.cell(1, 1).text = "Typst"
    d.save(str(src))

    store = BlobStore(tmp_path / "blobs")
    doc = parse_document(src, store)
    assert doc.source_format == "docx"
    assert any(isinstance(b.payload, TablePayload) for b in doc.blocks)

    translations = {b.block_id: f"译:{b.source_text}" for b in doc.translatable_blocks}
    out = export_document(
        doc,
        translations,
        store,
        tmp_path / "out.docx",
        export_format="docx",
        options=ExportOptions(target_lang="zh", layout="bilingual"),
    )
    assert out.exists()
    reparsed = parse_document(out, store)
    assert any("译:Long-form books" in b.source_text for b in reparsed.blocks)


def test_pdf_codec_pymupdf_and_vlm_and_typst_source(tmp_path: Path) -> None:
    pdf_path = tmp_path / "paper.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=595, height=842)
        page.insert_text((72, 90), "1. Introduction", fontsize=16)
        page.insert_text(
            (72, 130),
            "Books and research papers benefit from clean semantic compilation into Typst.",
            fontsize=10.5,
        )
        pdf.save(str(pdf_path))

    store = BlobStore(tmp_path / "blobs")
    doc = parse_document(pdf_path, store, pdf_parser="pymupdf")
    assert doc.source_format == "pdf"
    assert doc.page_geometry is not None
    assert doc.page_geometry.width_mm == pytest.approx(209.9, abs=0.5)
    assert any(isinstance(b.payload, HeadingPayload) for b in doc.blocks)

    # Also test pluggable VLM driver path
    class _FakeVlmDriver:
        def recognize(
            self, image: object, page_size_pt: tuple[float, float], scale: float, rotation: int
        ) -> object:
            del image, page_size_pt, scale, rotation
            return SimpleNamespace(
                lines=(
                    SimpleNamespace(text="# VLM Heading", measured_box=(10.0, 20.0, 200.0, 50.0)),
                    SimpleNamespace(text="$$a^2 + b^2 = c^2$$", measured_box=None),
                    SimpleNamespace(text="VLM extracted paragraph.", measured_box=None),
                )
            )

    vlm_doc = PdfCodec(parser="vlm", vlm_driver=_FakeVlmDriver()).parse(pdf_path, store)
    assert len(vlm_doc.blocks) == 3

    # Build Typst source cleanly (and compile PDF if typst binary is installed)
    translations = {b.block_id: f"中文:{b.source_text}" for b in doc.translatable_blocks}
    typ_src = build_typst_source(
        doc,
        translations,
        store,
        tmp_path / "typst_build",
        ExportOptions(target_lang="zh", layout="bilingual"),
    )
    assert "#set page(" in typ_src
    assert "中文:1. Introduction" in typ_src

    if typst_available():
        out_pdf = export_document(
            doc,
            translations,
            store,
            tmp_path / "compiled.pdf",
            export_format="pdf",
            options=ExportOptions(target_lang="zh", layout="single"),
        )
        assert out_pdf.exists()
        assert out_pdf.stat().st_size > 1000
