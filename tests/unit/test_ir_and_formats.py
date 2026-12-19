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
    doc = parse_document(pdf_path, store, pdf_parser="fast")
    assert doc.source_format == "pdf"
    assert doc.page_geometry is not None
    assert doc.page_geometry.width_mm == pytest.approx(209.9, abs=0.5)
    assert any(isinstance(b.payload, HeadingPayload) for b in doc.blocks)

    # Also test pluggable Vision VLM driver path including native grounded figure bbox cropping
    class _FakeVlmDriver:
        def recognize(
            self, image: object, page_size_pt: tuple[float, float], scale: float, rotation: int
        ) -> object:
            del image, page_size_pt, scale, rotation
            return SimpleNamespace(
                lines=(
                    SimpleNamespace(
                        text="# VLM Heading",
                        measured_box=(10.0, 20.0, 200.0, 50.0),
                        role="heading",
                    ),
                    SimpleNamespace(
                        text="Figure 1: Grounded chart",
                        measured_box=(72.0, 100.0, 420.0, 280.0),
                        role="figure",
                    ),
                    SimpleNamespace(text="$$a^2 + b^2 = c^2$$", measured_box=None, role="formula"),
                    SimpleNamespace(
                        text="VLM extracted paragraph.", measured_box=None, role="text"
                    ),
                )
            )

    vlm_doc = PdfCodec(parser="vision", vlm_driver=_FakeVlmDriver()).parse(pdf_path, store)
    assert len(vlm_doc.blocks) == 4
    assert any(b.kind == "figure" for b in vlm_doc.blocks)

    # Build Typst publication theme source (and compile PDF if typst binary is installed)
    translations = {b.block_id: f"中文:{b.source_text}" for b in doc.translatable_blocks}
    typ_src = build_typst_source(
        doc,
        translations,
        store,
        tmp_path / "typst_build",
        ExportOptions(target_lang="zh", layout="bilingual"),
    )
    assert "#set page(" in typ_src
    assert "cjk-latin-spacing: auto" in typ_src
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


def test_json_escaped_latex_and_xml_control_chars_never_break_exports(tmp_path: Path) -> None:
    """Single-backslash JSON escapes (\\t->TAB, \\b->BS, \\f->FF) must sanitize cleanly across formats."""
    from ubt.core.text_decode import sanitize_xml_text
    from ubt.gates import check_artifact_integrity
    from ubt.render.typst.math_transpiler import typstify_math

    assert sanitize_xml_text("\text{_head} \x08eta \x0crac{1}{2}\x07") == (
        r"\text{_head} \beta \frac{1}{2}"
    )
    transpiled = typstify_math("z_1 \\leftarrow \\text{lm}\text{_head}")
    assert transpiled is not None
    assert "ext{" not in transpiled

    md_path = tmp_path / "mangled.md"
    md_path.write_text("# Math\n\nPlaceholder paragraph.\n", encoding="utf-8")
    blobs = BlobStore(tmp_path / "blobs")
    doc = parse_document(md_path, blobs)
    tr_map = {
        doc.blocks[0].block_id: "公式标题",
        doc.blocks[1].block_id: (
            "测试：$z_1 \\leftarrow \\text{lm}\text{_head}$ 与 $\x08eta$ 与 $\\alpha^{_bad}$ 结束。"
        ),
    }

    # EPUB & DOCX must remain well-formed XML despite raw control chars in translation
    for fmt, ext in [("epub", "epub"), ("docx", "docx"), ("html", "html")]:
        out = export_document(
            doc,
            tr_map,
            blobs,
            tmp_path / f"safe.{ext}",
            export_format=fmt,  # type: ignore[arg-type]
            options=ExportOptions(target_lang="zh"),
        )
        findings = check_artifact_integrity(out, export_format=fmt, target_lang="zh")
        assert not [f for f in findings if f.severity == "critical"]

    # Typst PDF must succeed via batched inline TypstMathProbe fallback even on invalid inline math
    if typst_available():
        out_pdf = export_document(
            doc,
            tr_map,
            blobs,
            tmp_path / "safe.pdf",
            export_format="pdf",
            options=ExportOptions(target_lang="zh"),
        )
        assert out_pdf.exists()
        assert out_pdf.stat().st_size > 1000


def test_vlm_markdown_otsl_and_vector_figure_cropper(tmp_path: Path) -> None:
    """Verify VLM Markdown/OTSL parsing, vector figure cropping, and Typst single-col + math polish."""
    from ubt.formats.pdf.figure_cropper import extract_page_visual_regions
    from ubt.formats.pdf.vlm_driver import otsl_to_gfm_table, parse_vlm_markdown_blocks
    from ubt.ir import PageGeometry
    from ubt.render.typst.markup import render_typst_prose
    from ubt.render.typst.math_transpiler import typstify_math

    # 1. VLM Markdown + OTSL + LaTeX delimiter normalization
    raw_vlm = (
        "# Paper Title\n\n"
        "Inline math \\( R = 32 \\) and **bold** text.\n\n"
        "![FIGURE 1: Architecture](image)\n\n"
        "$$\n"
        "h' = h_R + \\omega(h_R - h_1) \\tag{2}\n"
        "$$\n\n"
        "<otsl><fcel>Model<fcel>Score<nl><fcel>LoopCD<fcel>73.3<nl></otsl>\n"
    )
    parsed = parse_vlm_markdown_blocks(raw_vlm)
    assert parsed[0] == "# Paper Title"
    assert "$R = 32$" in parsed[1]
    assert parsed[2].startswith("![FIGURE 1")
    assert parsed[3].startswith("$$")
    assert "| Model | Score |" in parsed[4]
    assert "| LoopCD | 73.3 |" in otsl_to_gfm_table(
        "<fcel>Model<fcel>Score<nl><fcel>LoopCD<fcel>73.3<nl>"
    )

    # 2. Math transpiler polish: \tag, \xrightarrow, and multiline \\
    eq_arrow = typstify_math(r"h_0 \xrightarrow{f} h_1 \tag{1}")
    assert eq_arrow is not None
    assert "stretch(arrow.r)^(f)" in eq_arrow
    assert "quad (1)" in eq_arrow
    eq_multi = typstify_math(r"a = 1 \\ b = 2 \tag{3}")
    assert eq_multi is not None
    assert "\\" in eq_multi

    # 3. Markdown bold/italic rendering in Typst prose
    prose_typ = render_typst_prose("**LoopCD-Hidden** uses *prelude* and $h_R$.")
    assert "#strong[LoopCD-Hidden]" in prose_typ
    assert "#emph[prelude]" in prose_typ
    assert "$h_R$" in prose_typ

    # 4. Vector figure clustering + cropping on synthetic diagram PDF & single-col layout respected
    pdf_path = tmp_path / "vector_fig.pdf"
    with pymupdf.open() as pdf:
        pg = pdf.new_page(width=612, height=792)
        pg.insert_text(
            (72, 70), "Introduction paragraph explaining the diagram below.", fontsize=11
        )
        shape = pg.new_shape()
        for idx in range(10):
            x = 80 + idx * 42
            shape.draw_rect(pymupdf.Rect(x, 140, x + 32, 260))
        shape.finish(color=(0, 0, 0), fill=(0.85, 0.9, 0.95))
        shape.commit()
        pg.insert_text((100, 200), "NodeA", fontsize=9)
        pg.insert_text((72, 340), "Following paragraph after the diagram.", fontsize=11)
        pdf.save(str(pdf_path))

    blobs = BlobStore(tmp_path / "vec_blobs")
    with pymupdf.open(str(pdf_path)) as pdf:
        regions = extract_page_visual_regions(pdf[0], blobs)
    assert len(regions) == 1
    assert regions[0].kind == "figure"
    assert blobs.exists(regions[0].asset)

    parsed_pdf = PdfCodec(parser="fast").parse(pdf_path, blobs)
    assert any(b.kind == "figure" for b in parsed_pdf.blocks)
    # Interior diagram label "NodeA" must NOT leak into prose paragraphs
    assert not any(b.source_text.strip() == "NodeA" for b in parsed_pdf.blocks)

    # Compiler must respect options.layout="single" even if page_geometry reports columns=2
    two_col_doc = parsed_pdf.model_copy(
        update={"page_geometry": PageGeometry(width_mm=210.0, height_mm=297.0, columns=2)}
    )
    typ_single = build_typst_source(
        two_col_doc,
        {},
        blobs,
        tmp_path / "single_build",
        ExportOptions(target_lang="zh", layout="single"),
    )
    assert "columns: 1" in typ_single


def test_typst_publication_theme_booktabs_and_vlm_grounded_bbox(tmp_path: Path) -> None:
    """Publication Typst theme emits Booktabs tables, deduplicated H1 title, and VLM grounded bboxes."""
    from ubt.formats.pdf.vlm_driver import parse_vlm_structured_lines
    from ubt.ir import Block, Document, HeadingPayload, Section, TablePayload

    # 1. Native VLM grounded JSON (normalized_1000 -> PDF pt)
    raw_json = (
        '{"coord_system": "normalized_1000", "blocks": ['
        '{"role": "heading", "text": "# Intro", "bbox": [100, 100, 900, 150]},'
        '{"role": "figure", "text": "Fig 1: Pipeline", "bbox": [100, 200, 900, 500]}'
        "]}"
    )
    vlm_lines = parse_vlm_structured_lines(raw_json, page_size_pt=(600.0, 800.0))
    assert len(vlm_lines) == 2
    assert vlm_lines[1].role == "figure"
    assert vlm_lines[1].measured_box == pytest.approx((60.0, 160.0, 540.0, 400.0))

    # 2. Publication Typst theme: Booktabs three-line table + H1 title dedup + CJK spacing
    sec = Section(section_id="sec_0", title="Paper Title", level=1, order=0)
    doc = Document(
        doc_id="doc_pub",
        source_path=str(tmp_path / "paper.pdf"),
        source_sha256="c" * 64,
        source_format="pdf",
        title="Paper Title",
        sections=(sec,),
        blocks=(
            Block(
                block_id="b0",
                section_id="sec_0",
                order=0,
                payload=HeadingPayload(text="Paper Title", level=1),
            ),
            Block(
                block_id="b1",
                section_id="sec_0",
                order=1,
                payload=TablePayload(headers=("Model", "Score"), rows=(("LoopCD", "73.3"),)),
            ),
        ),
    )
    typ_src = build_typst_source(
        doc,
        {"b0": "论文标题", "b1": "| 模型 | 分数 |\n| --- | --- |\n| LoopCD | 73.3 |"},
        BlobStore(tmp_path / "blobs"),
        tmp_path / "pub_build",
        ExportOptions(target_lang="zh", layout="single"),
    )
    assert "cjk-latin-spacing: auto" in typ_src
    assert "stroke: none" in typ_src
    assert "table.hline(stroke: 1.05pt" in typ_src
    # Leading H1 block absorbed into title banner (not duplicated as `= 论文标题`)
    assert "论文标题" in typ_src
    assert "\n= 论文标题" not in typ_src

    # Verify FigurePayload renders as content-mode `#image("blobs/...` (never literal text)
    import io

    from PIL import Image

    from ubt.ir import FigurePayload

    fig_blobs = BlobStore(tmp_path / "fig_blobs")
    buf = io.BytesIO()
    Image.new("RGB", (16, 16), color=(60, 120, 200)).save(buf, format="PNG")
    ref = fig_blobs.put_bytes(buf.getvalue(), media_type="image/png", alt="Chart")
    fig_doc = doc.model_copy(
        update={
            "blocks": (
                *doc.blocks,
                Block(
                    block_id="b2",
                    section_id="sec_0",
                    order=2,
                    payload=FigurePayload(asset=ref, caption="Figure 1"),
                    translatable=False,
                ),
            )
        }
    )
    typ_fig = build_typst_source(
        fig_doc,
        {"b0": "论文标题", "b1": "| 模型 | 分数 |\n| --- | --- |\n| LoopCD | 73.3 |"},
        fig_blobs,
        tmp_path / "fig_build",
        ExportOptions(target_lang="zh", layout="single"),
    )
    assert '#image("blobs/' in typ_fig
