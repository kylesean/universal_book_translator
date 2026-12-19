"""UBT PDF FormatCodec: three-tier semantic PdfParser + Typst publication export.

Zero in-place PDF stream patching. Every PDF is parsed into the immutable
Document AST (+ lossless high-DPI cropped figures in :class:`BlobStore`) via
one of three pluggable parsers:

- ``pymupdf``: fast native digital text + vector/raster figure cluster cropper
  + header/footer/rotated-watermark filtering (zero extra deps)
- ``vlm``: PyMuPDF page rasterizer + OpenAI-compatible OCR/document VLM
  (e.g. ``xiaomi-ocr-0``, ``GLM-OCR``, ``PaddleOCR-VL``, ``olmOCR``) paired
  with PyMuPDF lossless 200 DPI vector figure cropping
- ``docling``: optional offline neural layout/OCR parser (``[scan]`` extra)
  with 200 DPI ``PictureItem`` cropping
- ``auto``: routes scanned PDFs to ``docling`` (if installed) or ``vlm``, and
  digital PDFs to ``pymupdf`` (or ``vlm`` when explicitly configured).

Export always compiles cleanly via :func:`ubt.render.typst.compiler.compile_document_to_pdf`.
"""

from __future__ import annotations

import importlib.util
import logging
import re
import tempfile
from pathlib import Path
from typing import Any

import pymupdf

from ubt.core.exceptions import DocumentParseError, OptionalDependencyError
from ubt.formats.pdf.figure_cropper import (
    CroppedRegion,
    bbox_inside_any_region,
    extract_page_visual_regions,
)
from ubt.formats.protocol import (
    ExportOptions,
    PdfParserMode,
    compute_sha256,
    parse_gfm_table,
)
from ubt.ir import (
    BlobStore,
    Block,
    CodePayload,
    Document,
    FigurePayload,
    FormulaPayload,
    HeadingPayload,
    ListPayload,
    PageGeometry,
    ParagraphPayload,
    Section,
    SourceAnchor,
    SourceFormat,
    TablePayload,
)
from ubt.render.page_trim import MM_PER_PT
from ubt.render.typst.compiler import compile_document_to_pdf

logger = logging.getLogger(__name__)

_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$")
_MD_IMAGE_RE = re.compile(r"^!\[(.*?)\]\((.*?)\)\s*$")
_MD_LIST_UL_RE = re.compile(r"^[-*+]\s+(.+)$")
_MD_LIST_OL_RE = re.compile(r"^\d+[.)]\s+(.+)$")
_DISPLAY_MATH_RE = re.compile(r"^\$\$[\s\S]+\$\$$|^\\\[[\s\S]+\\\]$")
_SECTION_HEADING_RE = re.compile(
    r"^(?:chapter\s+\d+|section\s+\d+|\d+(?:\.\d+)*\.?\s+\S)", re.IGNORECASE
)
_FIGURE_CAPTION_RE = re.compile(r"^(?:fig(?:ure)?\.?\s+[A-Za-z0-9]+)\b", re.IGNORECASE)
_PAGE_NUMBER_RE = re.compile(r"^(?:[-–—]\s*)?\d{1,4}(?:\s*[-–—])?$")
_HYPHEN_BREAK_RE = re.compile(r"([A-Za-z])[\-\u2010]\s+([a-z])")


class PdfCodec:
    """Single canonical PDF FormatCodec (parse via PyMuPDF/VLM/Docling, export via Typst)."""

    format_name: SourceFormat = "pdf"
    suffixes: frozenset[str] = frozenset({".pdf"})

    def __init__(
        self,
        *,
        parser: PdfParserMode = "auto",
        vlm_driver: Any | None = None,
        vlm_dpi: int = 150,
    ) -> None:
        self._parser = parser
        self._vlm_driver = vlm_driver
        self._vlm_dpi = max(72, int(vlm_dpi))

    def parse(
        self,
        source_path: Path,
        blob_store: BlobStore,
        *,
        pages: set[int] | None = None,
        pdf_password: str | None = None,
    ) -> Document:
        path = Path(source_path).resolve()
        sha = compute_sha256(path)
        doc_id = f"pdf_{sha[:12]}"

        with pymupdf.open(str(path)) as doc:
            _authenticate_or_raise(doc, path, pdf_password)
            total_pages = int(len(doc))
            selected = sorted(
                p for p in range(1, max(1, total_pages) + 1) if pages is None or p in pages
            )
            page_geometry = _measure_page_geometry(doc)
            title = str((doc.metadata or {}).get("title") or "").strip() or path.stem
            resolved_parser = self._resolve_parser(doc, selected)

        if resolved_parser == "docling":
            return self._parse_docling(
                path, doc_id, sha, title, page_geometry, blob_store, selected, pdf_password
            )
        if resolved_parser == "vlm":
            return self._parse_vlm(
                path, doc_id, sha, title, page_geometry, blob_store, selected, pdf_password
            )
        return self._parse_pymupdf(
            path, doc_id, sha, title, page_geometry, blob_store, selected, pdf_password
        )

    def export(
        self,
        document: Document,
        translations: dict[str, str],
        blob_store: BlobStore,
        output_path: Path,
        options: ExportOptions,
    ) -> Path:
        return compile_document_to_pdf(document, translations, blob_store, output_path, options)

    def _resolve_parser(self, doc: Any, selected: list[int]) -> PdfParserMode:
        if self._parser != "auto":
            return self._parser
        # Sample up to 5 pages to detect scanned PDFs (no usable text layer).
        step = max(1, len(selected) // 5)
        sample_pages = selected[::step][:5]
        low_text = 0
        for pno in sample_pages:
            text = str(doc[pno - 1].get_text("text") or "").strip()
            if len(text) < 40:
                low_text += 1
        is_scanned = bool(sample_pages) and low_text * 2 >= len(sample_pages)
        if not is_scanned:
            return "pymupdf"
        if importlib.util.find_spec("docling") is not None:
            return "docling"
        return "vlm"

    def _parse_pymupdf(
        self,
        path: Path,
        doc_id: str,
        sha: str,
        title: str,
        page_geometry: PageGeometry | None,
        blob_store: BlobStore,
        selected: list[int],
        pdf_password: str | None,
    ) -> Document:
        sections: list[Section] = []
        blocks: list[Block] = []
        order = 0
        current_sec = "sec_0000"

        with pymupdf.open(str(path)) as doc:
            _authenticate_or_raise(doc, path, pdf_password)
            body_font = _estimate_body_font_size(doc, selected)

            for pno in selected:
                page = doc[pno - 1]
                crop = page.cropbox
                page_h = abs(float(crop.height)) or float(page.rect.height)
                page_w = abs(float(crop.width)) or float(page.rect.width)
                crop_y0 = float(crop.y0)

                # 1. Detect & crop coherent vector/raster figures and visual tables at 200 DPI
                visual_regions = extract_page_visual_regions(page, blob_store, include_tables=True)

                # 2. Extract horizontal non-margin prose blocks outside visual regions
                text_dict = page.get_text("dict", clip=crop)
                page_items: list[dict[str, Any]] = []

                for reg in visual_regions:
                    page_items.append(
                        {
                            "type": -1,  # synthetic cropped visual figure/table
                            "bbox": reg.bbox_top_left,
                            "_region": reg,
                        }
                    )

                for raw in text_dict.get("blocks", ()):
                    if raw.get("type") != 0:
                        continue
                    bb = raw.get("bbox", (0.0, 0.0, 0.0, 0.0))
                    bb_tuple = (float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3]))
                    if _is_rotated_text_block(raw):
                        continue
                    if bbox_inside_any_region(bb_tuple, visual_regions):
                        continue
                    text = _extract_raw_block_text(raw)
                    if not text:
                        continue
                    if _is_running_header_or_footer(text, bb_tuple, crop_y0=crop_y0, page_h=page_h):
                        continue
                    page_items.append(raw)

                sorted_items = _sort_pdf_blocks_reading_order(page_items, page_width=page_w)

                for raw in sorted_items:
                    bb = raw.get("bbox", (0.0, 0.0, 0.0, 0.0))
                    anchor = SourceAnchor(
                        page=pno,
                        bbox=(
                            float(bb[0]),
                            page_h - float(bb[3]),
                            float(bb[2]),
                            page_h - float(bb[1]),
                        ),
                        source_file=path.name,
                    )
                    if raw.get("type") == -1:
                        cropped: CroppedRegion = raw["_region"]
                        blocks.append(
                            Block(
                                block_id=f"b{order:05d}",
                                section_id=current_sec,
                                order=order,
                                payload=FigurePayload(asset=cropped.asset, caption=cropped.caption),
                                translatable=False,
                                anchor=anchor,
                            )
                        )
                        order += 1
                        continue

                    lines_text: list[str] = []
                    sizes: list[float] = []
                    bold_chars = 0
                    total_chars = 0
                    for ln in raw.get("lines", ()):
                        spans = ln.get("spans", ())
                        ln_str = "".join(str(sp.get("text", "")) for sp in spans).strip()
                        if ln_str:
                            lines_text.append(ln_str)
                        for sp in spans:
                            st = str(sp.get("text", "")).strip()
                            if not st:
                                continue
                            sz = float(sp.get("size", 0.0))
                            if sz > 0:
                                sizes.append(sz)
                            total_chars += len(st)
                            if int(sp.get("flags", 0)) & 16:
                                bold_chars += len(st)
                    text = _dehyphenate(" ".join(lines_text).strip())
                    if not text:
                        continue
                    avg_size = sum(sizes) / len(sizes) if sizes else body_font
                    is_bold = total_chars > 0 and bold_chars >= 0.7 * total_chars

                    payload = _classify_pdf_block(
                        text=text,
                        lines=lines_text,
                        avg_size=avg_size,
                        body_font=body_font,
                        is_bold=is_bold,
                    )
                    if isinstance(payload, HeadingPayload) and payload.level <= 2:
                        current_sec = f"sec_{len(sections) + 1:04d}"
                        sections.append(
                            Section(
                                section_id=current_sec,
                                title=payload.text,
                                level=payload.level,
                                order=len(sections),
                            )
                        )
                    translatable = not isinstance(payload, (FormulaPayload, CodePayload))
                    blocks.append(
                        Block(
                            block_id=f"b{order:05d}",
                            section_id=current_sec,
                            order=order,
                            payload=payload,
                            translatable=translatable,
                            anchor=anchor,
                        )
                    )
                    order += 1

        if not sections:
            sections.append(Section(section_id="sec_0000", title=title, level=1, order=0))

        return Document(
            doc_id=doc_id,
            title=title,
            source_format="pdf",
            source_sha256=sha,
            sections=tuple(sections),
            blocks=tuple(blocks),
            page_geometry=page_geometry,
        )

    def _parse_vlm(
        self,
        path: Path,
        doc_id: str,
        sha: str,
        title: str,
        page_geometry: PageGeometry | None,
        blob_store: BlobStore,
        selected: list[int],
        pdf_password: str | None,
    ) -> Document:
        from PIL import Image

        driver = self._vlm_driver
        if driver is None:
            from ubt.formats.pdf.vlm_driver import StructuredVlmDriver

            driver = StructuredVlmDriver()

        sections: list[Section] = []
        blocks: list[Block] = []
        order = 0
        current_sec = "sec_0000"
        scale = self._vlm_dpi / 72.0

        with pymupdf.open(str(path)) as doc:
            _authenticate_or_raise(doc, path, pdf_password)
            for pno in selected:
                page = doc[pno - 1]
                page_h = float(page.rect.height)
                # Hybrid: crop lossless 200 DPI vector/raster figures via PyMuPDF
                page_figures = extract_page_visual_regions(page, blob_store, include_tables=False)
                fig_cursor = 0

                pix = page.get_pixmap(dpi=self._vlm_dpi, alpha=False)
                img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
                transcript = driver.recognize(
                    img,
                    (float(page.rect.width), page_h),
                    scale,
                    int(page.rotation) % 360,
                )
                if getattr(transcript, "truncated", False):
                    logger.warning("VLM transcript truncated on page %d of %s", pno, path.name)

                for line in transcript.lines:
                    txt = line.text.strip()
                    if not txt:
                        continue
                    anchor = SourceAnchor(
                        page=pno,
                        bbox=line.measured_box,
                        source_file=path.name,
                    )

                    # Match Markdown image placeholder emitted by VLM (`![FIGURE 2: ...](image)`)
                    img_m = _MD_IMAGE_RE.match(txt)
                    if img_m:
                        caption = img_m.group(1).strip()
                        if fig_cursor < len(page_figures):
                            reg = page_figures[fig_cursor]
                            fig_cursor += 1
                            blocks.append(
                                Block(
                                    block_id=f"b{order:05d}",
                                    section_id=current_sec,
                                    order=order,
                                    payload=FigurePayload(asset=reg.asset, caption=caption),
                                    translatable=bool(caption),
                                    anchor=SourceAnchor(
                                        page=pno,
                                        bbox=(
                                            reg.bbox_top_left[0],
                                            page_h - reg.bbox_top_left[3],
                                            reg.bbox_top_left[2],
                                            page_h - reg.bbox_top_left[1],
                                        ),
                                        source_file=path.name,
                                    ),
                                )
                            )
                            order += 1
                        elif caption:
                            blocks.append(
                                Block(
                                    block_id=f"b{order:05d}",
                                    section_id=current_sec,
                                    order=order,
                                    payload=ParagraphPayload(text=caption),
                                    translatable=True,
                                    anchor=anchor,
                                )
                            )
                            order += 1
                        continue

                    # If VLM emitted a bare `FIGURE N ...` caption without `![](image)`,
                    # place the corresponding cropped figure directly before its caption!
                    if _FIGURE_CAPTION_RE.match(txt) and fig_cursor < len(page_figures):
                        reg = page_figures[fig_cursor]
                        fig_cursor += 1
                        blocks.append(
                            Block(
                                block_id=f"b{order:05d}",
                                section_id=current_sec,
                                order=order,
                                payload=FigurePayload(asset=reg.asset, caption=txt),
                                translatable=True,
                                anchor=SourceAnchor(
                                    page=pno,
                                    bbox=(
                                        reg.bbox_top_left[0],
                                        page_h - reg.bbox_top_left[3],
                                        reg.bbox_top_left[2],
                                        page_h - reg.bbox_top_left[1],
                                    ),
                                    source_file=path.name,
                                ),
                            )
                        )
                        order += 1
                        continue

                    payload = _classify_vlm_markdown_line(txt)
                    if isinstance(payload, HeadingPayload) and payload.level <= 2:
                        current_sec = f"sec_{len(sections) + 1:04d}"
                        sections.append(
                            Section(
                                section_id=current_sec,
                                title=payload.text,
                                level=payload.level,
                                order=len(sections),
                            )
                        )
                    translatable = not isinstance(payload, (FormulaPayload, CodePayload))
                    blocks.append(
                        Block(
                            block_id=f"b{order:05d}",
                            section_id=current_sec,
                            order=order,
                            payload=payload,
                            translatable=translatable,
                            anchor=anchor,
                        )
                    )
                    order += 1

                # Attach any remaining unplaced figures on this page so no illustration is lost
                while fig_cursor < len(page_figures):
                    reg = page_figures[fig_cursor]
                    fig_cursor += 1
                    blocks.append(
                        Block(
                            block_id=f"b{order:05d}",
                            section_id=current_sec,
                            order=order,
                            payload=FigurePayload(asset=reg.asset, caption=reg.caption),
                            translatable=False,
                            anchor=SourceAnchor(
                                page=pno,
                                bbox=(
                                    reg.bbox_top_left[0],
                                    page_h - reg.bbox_top_left[3],
                                    reg.bbox_top_left[2],
                                    page_h - reg.bbox_top_left[1],
                                ),
                                source_file=path.name,
                            ),
                        )
                    )
                    order += 1

        if not sections:
            sections.append(Section(section_id="sec_0000", title=title, level=1, order=0))
        return Document(
            doc_id=doc_id,
            title=title,
            source_format="pdf",
            source_sha256=sha,
            sections=tuple(sections),
            blocks=tuple(blocks),
            page_geometry=page_geometry,
        )

    def _parse_docling(
        self,
        path: Path,
        doc_id: str,
        sha: str,
        title: str,
        page_geometry: PageGeometry | None,
        blob_store: BlobStore,
        selected: list[int],
        pdf_password: str | None = None,
    ) -> Document:
        if importlib.util.find_spec("docling") is None:
            raise OptionalDependencyError(
                "PDF parser 'docling' requires the optional [scan] extra: "
                "install with `uv sync --extra scan`."
            )
        from docling.document_converter import DocumentConverter

        with tempfile.TemporaryDirectory(prefix="ubt_docling_") as tmp_dir:
            work_dir = Path(tmp_dir)
            input_pdf = path
            if pdf_password or selected:
                with pymupdf.open(str(path)) as src_doc:
                    _authenticate_or_raise(src_doc, path, pdf_password)
                    if pdf_password or len(selected) < len(src_doc):
                        subset = pymupdf.open()
                        for pno in selected:
                            subset.insert_pdf(src_doc, from_page=pno - 1, to_page=pno - 1)
                        input_pdf = work_dir / "subset.pdf"
                        subset.save(str(input_pdf))
                        subset.close()

            converter = DocumentConverter()
            conv = converter.convert(str(input_pdf))

            # Prefer structured Docling item iteration (preserves PictureItem crops + Tables + Formulas)
            if hasattr(conv.document, "iterate_items"):
                return self._build_doc_from_docling_items(
                    conv.document,
                    input_pdf=input_pdf,
                    doc_id=doc_id,
                    sha=sha,
                    title=title,
                    page_geometry=page_geometry,
                    blob_store=blob_store,
                    source_name=path.name,
                )

            md_text = conv.document.export_to_markdown()
            tmp_md = work_dir / "docling.md"
            tmp_md.write_text(md_text, encoding="utf-8")
            from ubt.formats.markdown import MarkdownCodec

            parsed = MarkdownCodec().parse(tmp_md, blob_store)
        return Document(
            doc_id=doc_id,
            title=title or parsed.title,
            source_format="pdf",
            source_sha256=sha,
            sections=parsed.sections,
            blocks=parsed.blocks,
            page_geometry=page_geometry,
        )

    def _build_doc_from_docling_items(
        self,
        dl_doc: Any,
        *,
        input_pdf: Path,
        doc_id: str,
        sha: str,
        title: str,
        page_geometry: PageGeometry | None,
        blob_store: BlobStore,
        source_name: str,
    ) -> Document:
        sections: list[Section] = []
        blocks: list[Block] = []
        order = 0
        current_sec = "sec_0000"

        with pymupdf.open(str(input_pdf)) as pdf:
            for item, level in dl_doc.iterate_items():
                label = str(getattr(item, "label", "") or "").lower()
                if "header" in label or "footer" in label:
                    continue
                prov_list = getattr(item, "prov", None) or ()
                pno = int(getattr(prov_list[0], "page_no", 1)) if prov_list else 1
                bbox_obj = getattr(prov_list[0], "bbox", None) if prov_list else None
                anchor = SourceAnchor(page=pno, source_file=source_name)

                if "picture" in label or "figure" in label:
                    if bbox_obj is not None and 1 <= pno <= len(pdf):
                        page = pdf[pno - 1]
                        page_h = float(page.rect.height)
                        tl_box = (
                            bbox_obj.to_top_left_origin(page_h)
                            if hasattr(bbox_obj, "to_top_left_origin")
                            else bbox_obj
                        )
                        clip = pymupdf.Rect(
                            max(0.0, float(tl_box.l) - 1.0),
                            max(0.0, float(tl_box.t) - 1.0),
                            min(float(page.rect.width), float(tl_box.r) + 1.0),
                            min(page_h, float(tl_box.b) + 1.0),
                        )
                        if clip.width >= 20.0 and clip.height >= 20.0:
                            pix = page.get_pixmap(clip=clip, dpi=200, alpha=False)
                            try:
                                ref = blob_store.put_bytes(
                                    bytes(pix.tobytes("png")),
                                    ext="png",
                                    width_px=int(pix.width),
                                    height_px=int(pix.height),
                                )
                                cap = str(getattr(item, "caption_text", lambda _: "")(dl_doc) or "")
                                blocks.append(
                                    Block(
                                        block_id=f"b{order:05d}",
                                        section_id=current_sec,
                                        order=order,
                                        payload=FigurePayload(asset=ref, caption=cap.strip()),
                                        translatable=bool(cap.strip()),
                                        anchor=anchor,
                                    )
                                )
                                order += 1
                            except ValueError:
                                pass
                    continue

                if "table" in label and hasattr(item, "export_to_markdown"):
                    md_tbl = str(item.export_to_markdown(doc=dl_doc) or "").strip()
                    headers, rows = parse_gfm_table(md_tbl)
                    if headers or rows:
                        blocks.append(
                            Block(
                                block_id=f"b{order:05d}",
                                section_id=current_sec,
                                order=order,
                                payload=TablePayload(headers=headers, rows=rows),
                                translatable=True,
                                anchor=anchor,
                            )
                        )
                        order += 1
                    continue

                txt = str(getattr(item, "text", "") or "").strip()
                if not txt:
                    continue
                if "formula" in label:
                    blocks.append(
                        Block(
                            block_id=f"b{order:05d}",
                            section_id=current_sec,
                            order=order,
                            payload=FormulaPayload(latex=txt, display=True),
                            translatable=False,
                            anchor=anchor,
                        )
                    )
                    order += 1
                    continue

                if "section_header" in label or "title" in label:
                    lvl = 1 if "title" in label else max(1, min(6, int(level or 2)))
                    if lvl <= 2:
                        current_sec = f"sec_{len(sections) + 1:04d}"
                        sections.append(
                            Section(
                                section_id=current_sec,
                                title=txt,
                                level=lvl,
                                order=len(sections),
                            )
                        )
                    blocks.append(
                        Block(
                            block_id=f"b{order:05d}",
                            section_id=current_sec,
                            order=order,
                            payload=HeadingPayload(text=txt, level=lvl),
                            translatable=True,
                            anchor=anchor,
                        )
                    )
                    order += 1
                    continue

                blocks.append(
                    Block(
                        block_id=f"b{order:05d}",
                        section_id=current_sec,
                        order=order,
                        payload=ParagraphPayload(text=txt),
                        translatable=True,
                        anchor=anchor,
                    )
                )
                order += 1

        if not sections:
            sections.append(Section(section_id="sec_0000", title=title, level=1, order=0))
        return Document(
            doc_id=doc_id,
            title=title,
            source_format="pdf",
            source_sha256=sha,
            sections=tuple(sections),
            blocks=tuple(blocks),
            page_geometry=page_geometry,
        )


def _authenticate_or_raise(doc: Any, path: Path, password: str | None) -> None:
    if not doc.needs_pass:
        return
    if password and doc.authenticate(password):
        return
    if not password and doc.authenticate(""):
        return
    if password:
        raise DocumentParseError(f"Incorrect PDF password; could not decrypt: {path}")
    raise DocumentParseError(
        f"PDF is password-protected or encrypted; pass --pdf-password (or UBT_PDF_PASSWORD): {path}"
    )


def _extract_raw_block_text(raw: dict[str, Any]) -> str:
    parts: list[str] = []
    for ln in raw.get("lines", ()):
        s = "".join(str(sp.get("text", "")) for sp in ln.get("spans", ())).strip()
        if s:
            parts.append(s)
    return " ".join(parts).strip()


def _is_rotated_text_block(raw: dict[str, Any]) -> bool:
    """Return True for vertical/sideways margin text (e.g. arXiv sidebar stamps)."""
    lines = raw.get("lines", ())
    if not lines:
        return False
    rotated = 0
    for ln in lines:
        direction = ln.get("dir", (1.0, 0.0))
        if (
            isinstance(direction, (tuple, list))
            and len(direction) >= 2
            and abs(float(direction[0])) < 0.8
        ):
            rotated += 1
    return rotated * 2 >= len(lines)


def _is_running_header_or_footer(
    text: str,
    bbox_top_left: tuple[float, float, float, float],
    *,
    crop_y0: float,
    page_h: float,
) -> bool:
    """Drop standalone page numbers and narrow running headers/footers in outer margins."""
    if page_h <= 0:
        return False
    rel_y0 = (bbox_top_left[1] - crop_y0) / page_h
    rel_y1 = (bbox_top_left[3] - crop_y0) / page_h
    if _PAGE_NUMBER_RE.match(text) and (rel_y0 >= 0.90 or rel_y1 <= 0.08):
        return True
    return len(text) <= 90 and (rel_y1 <= 0.065 or rel_y0 >= 0.94)


def _dehyphenate(text: str) -> str:
    return _HYPHEN_BREAK_RE.sub(r"\1\2", text)


def _detect_two_column_page(raw_blocks: Any, page_width: float) -> bool:
    if page_width <= 0:
        return False
    mid = page_width / 2.0
    left_prose = 0
    right_prose = 0
    spanning_prose = 0
    for b in raw_blocks:
        if b.get("type") != 0:
            continue
        if _is_rotated_text_block(b):
            continue
        txt = _extract_raw_block_text(b)
        # Skip single-token labels / numbers so diagram labels never trigger 2-col
        if len(txt) < 14 or " " not in txt:
            continue
        x0, _y0, x1, _y1 = b.get("bbox", (0.0, 0.0, 0.0, 0.0))
        bw = float(x1) - float(x0)
        if bw <= 0:
            continue
        if float(x1) <= mid + page_width * 0.03 and bw < page_width * 0.48:
            left_prose += 1
        elif float(x0) >= mid - page_width * 0.03 and bw < page_width * 0.48:
            right_prose += 1
        elif bw >= page_width * 0.56:
            spanning_prose += 1
    return (
        left_prose >= 2
        and right_prose >= 2
        and (left_prose + right_prose) >= max(4, spanning_prose * 3)
    )


def _sort_pdf_blocks_reading_order(raw_blocks: Any, *, page_width: float) -> list[Any]:
    items = list(raw_blocks)
    if not _detect_two_column_page(items, page_width):
        return sorted(
            items,
            key=lambda b: (
                round(float(b.get("bbox", (0, 0, 0, 0))[1]) / 10.0),
                float(b.get("bbox", (0, 0, 0, 0))[0]),
            ),
        )
    mid = page_width / 2.0
    top_span: list[Any] = []
    left_col: list[Any] = []
    right_col: list[Any] = []
    bottom_span: list[Any] = []
    for b in items:
        x0, y0, x1, _y1 = b.get("bbox", (0.0, 0.0, 0.0, 0.0))
        bw = float(x1) - float(x0)
        if bw >= page_width * 0.56:
            if not left_col and not right_col and float(y0) < 220.0:
                top_span.append(b)
            else:
                bottom_span.append(b)
        elif (float(x0) + float(x1)) / 2.0 < mid:
            left_col.append(b)
        else:
            right_col.append(b)

    def _by_y(b: Any) -> tuple[float, float]:
        bb = b.get("bbox", (0.0, 0.0, 0.0, 0.0))
        return (float(bb[1]), float(bb[0]))

    return (
        sorted(top_span, key=_by_y)
        + sorted(left_col, key=_by_y)
        + sorted(right_col, key=_by_y)
        + sorted(bottom_span, key=_by_y)
    )


def _measure_page_geometry(doc: Any) -> PageGeometry | None:
    if len(doc) == 0:
        return None
    page = doc[0]
    cb = page.cropbox
    w_pt = abs(float(cb.x1) - float(cb.x0))
    h_pt = abs(float(cb.y1) - float(cb.y0))
    if int(page.rotation) % 180 == 90:
        w_pt, h_pt = h_pt, w_pt
    if w_pt <= 0 or h_pt <= 0:
        return None
    two_col_pages = 0
    sample_count = min(5, len(doc))
    for i in range(sample_count):
        pg = doc[i]
        pw = abs(float(pg.cropbox.width)) or float(pg.rect.width)
        if _detect_two_column_page(pg.get_text("dict", clip=pg.cropbox).get("blocks", ()), pw):
            two_col_pages += 1
    columns = 2 if two_col_pages * 2 >= sample_count and sample_count > 0 else 1
    return PageGeometry(
        width_mm=round(w_pt * MM_PER_PT, 1),
        height_mm=round(h_pt * MM_PER_PT, 1),
        columns=columns,
    )


def _estimate_body_font_size(doc: Any, selected: list[int]) -> float:
    counts: dict[float, int] = {}
    for pno in selected[:5]:
        for blk in doc[pno - 1].get_text("dict").get("blocks", ()):
            if blk.get("type") != 0:
                continue
            for ln in blk.get("lines", ()):
                for sp in ln.get("spans", ()):
                    t = str(sp.get("text", "")).strip()
                    sz = round(float(sp.get("size", 0.0)), 1)
                    if t and 5.0 <= sz <= 24.0:
                        counts[sz] = counts.get(sz, 0) + len(t)
    if not counts:
        return 10.5
    return max(counts.items(), key=lambda kv: kv[1])[0]


def _classify_pdf_block(
    *,
    text: str,
    lines: list[str],
    avg_size: float,
    body_font: float,
    is_bold: bool,
) -> ParagraphPayload | HeadingPayload | ListPayload | FormulaPayload:
    if _DISPLAY_MATH_RE.match(text):
        return FormulaPayload(latex=text, display=True)
    if len(lines) >= 2 and all(_MD_LIST_UL_RE.match(ln) for ln in lines):
        return ListPayload(
            items=tuple(_MD_LIST_UL_RE.sub(r"\1", ln) for ln in lines), ordered=False
        )
    if len(lines) >= 2 and all(_MD_LIST_OL_RE.match(ln) for ln in lines):
        return ListPayload(items=tuple(_MD_LIST_OL_RE.sub(r"\1", ln) for ln in lines), ordered=True)
    if len(text) <= 140 and (
        avg_size >= body_font * 1.25 or (is_bold and _SECTION_HEADING_RE.match(text))
    ):
        level = 1 if avg_size >= body_font * 1.5 else 2
        return HeadingPayload(text=text, level=level)
    return ParagraphPayload(text=text)


def _classify_vlm_markdown_line(
    text: str,
) -> ParagraphPayload | HeadingPayload | ListPayload | TablePayload | FormulaPayload | CodePayload:
    hm = _MD_HEADING_RE.match(text)
    if hm:
        return HeadingPayload(text=hm.group(2).strip(), level=min(6, len(hm.group(1))))
    if _DISPLAY_MATH_RE.match(text):
        return FormulaPayload(latex=text, display=True)
    if text.startswith("```") and text.endswith("```"):
        code_lines = text.splitlines()
        lang = code_lines[0].lstrip("`").strip()
        body = "\n".join(code_lines[1:-1])
        return CodePayload(code=body, language=lang)
    if text.startswith("|") and "\n|" in text:
        headers, rows = parse_gfm_table(text)
        if headers or rows:
            return TablePayload(headers=headers, rows=rows)
    if text.startswith("|") and text.endswith("|") and text.count("|") >= 3:
        headers, rows = parse_gfm_table(text)
        if headers or rows:
            return TablePayload(headers=headers, rows=rows)
    if _MD_LIST_UL_RE.match(text):
        return ListPayload(items=(_MD_LIST_UL_RE.sub(r"\1", text),), ordered=False)
    if _MD_LIST_OL_RE.match(text):
        return ListPayload(items=(_MD_LIST_OL_RE.sub(r"\1", text),), ordered=True)
    return ParagraphPayload(text=text)


__all__ = ["PdfCodec"]
