"""UBT PDF FormatCodec: unified Vision-first PDF parser + fast digital fallback + Typst export.

Two crisp, consistent parser engines (plus ``auto`` routing):

- ``vision`` (recommended primary): OpenAI-compatible Document VLM (``xiaomi-ocr-0``,
  ``PaddleOCR-VL-1.6``, ``GLM-OCR``, ``MinerU 2.5``, etc.) for clean reading order,
  LaTeX math, and GFM/OTSL tables, paired with lossless 200 DPI figure cropping
  (using native VLM ``bbox`` directly when provided, or geometric cluster cropping
  when using text-only Markdown VLMs).
- ``fast`` (zero-VLM fallback): PyMuPDF native digital text + vector figure cropper
  for pure-text books or environments without a local VLM.
- ``auto``: routes to ``vision`` whenever a VLM driver is configured or the PDF is
  scanned (low text layer), otherwise uses ``fast``.

Export always compiles cleanly via :func:`ubt.render.typst.compiler.compile_document_to_pdf`.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pymupdf

from ubt.core.exceptions import DocumentParseError
from ubt.formats.pdf.figure_cropper import (
    DELIVERED_BLEED_PT,
    CroppedRegion,
    bbox_inside_any_region,
    extract_page_visual_regions,
)
from ubt.formats.pdf.stitcher import stitch_cross_page_blocks
from ubt.formats.protocol import (
    FACSIMILE_LAYOUTS,
    ExportOptions,
    LayoutVariant,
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
from ubt.render.facsimile import (
    FacsimileNotInstalledError,
    FacsimileSandboxError,
    compile_facsimile_pdf,
    extract_babeldoc_paragraphs,
    strip_babeldoc_placeholders,
)
from ubt.render.typst.compiler import compile_document_to_pdf

logger = logging.getLogger(__name__)
MM_PER_PT: float = 25.4 / 72.0

_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$")
_MD_IMAGE_RE = re.compile(r"^!\[(.*?)\]\((.*?)\)\s*$")
_BBOX_URI_RE = re.compile(r"^bbox:([\d.]+),([\d.]+),([\d.]+),([\d.]+)$", re.IGNORECASE)
_MD_LIST_UL_RE = re.compile(r"^[-*+]\s+(.+)$")
_MD_LIST_OL_RE = re.compile(r"^\d+[.)]\s+(.+)$")
_DISPLAY_MATH_RE = re.compile(r"^\$\$[\s\S]+\$\$$|^\\\[[\s\S]+\\\]$")
_SECTION_HEADING_RE = re.compile(
    r"^(?:chapter\s+\d+|section\s+\d+|\d+(?:\.\d+)*\.?\s+\S)", re.IGNORECASE
)
_FIGURE_CAPTION_RE = re.compile(r"^(?:fig(?:ure)?\.?\s+[A-Za-z0-9]+)\b", re.IGNORECASE)
_PAGE_NUMBER_RE = re.compile(
    r"^(?:[-–—]\s*)?(?:\d{1,4}|[ivxlcdm]{1,6})(?:\s*[-–—])?$", re.IGNORECASE
)
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]+")
_HYPHEN_BREAK_RE = re.compile(r"([A-Za-z])[\-\u2010]\s+([a-z])")


class PdfCodec:
    """Single canonical PDF FormatCodec (``vision`` VLM-first + ``fast`` PyMuPDF + Typst export)."""

    format_name: SourceFormat = "pdf"
    suffixes: frozenset[str] = frozenset({".pdf"})

    def __init__(
        self,
        *,
        parser: PdfParserMode = "auto",
        vlm_driver: Any | None = None,
        vlm_dpi: int = 150,
        vlm_concurrency: int = 4,
    ) -> None:
        self._parser = parser
        self._vlm_driver = vlm_driver
        self._vlm_dpi = max(72, int(vlm_dpi))
        self._vlm_concurrency = max(1, min(16, int(vlm_concurrency)))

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
            if total_pages == 0:
                raise DocumentParseError(f"PDF has 0 pages: {path.name}")
            selected = sorted(p for p in range(1, total_pages + 1) if pages is None or p in pages)
            page_geometry = _measure_page_geometry(doc)
            title = str((doc.metadata or {}).get("title") or "").strip() or path.stem
            resolved_parser = self._resolve_parser(doc, selected)
            if resolved_parser == "vision":
                return self._parse_vision(
                    doc, path, doc_id, sha, title, page_geometry, blob_store, selected
                )
            if resolved_parser == "facsimile":
                return self._parse_facsimile(
                    doc, path, doc_id, sha, title, page_geometry, blob_store, selected, pages=pages
                )
            return self._parse_fast(
                doc, path, doc_id, sha, title, page_geometry, blob_store, selected
            )

    def export(
        self,
        document: Document,
        translations: dict[str, str],
        blob_store: BlobStore,
        output_path: Path,
        options: ExportOptions,
    ) -> Path:
        if options.layout in FACSIMILE_LAYOUTS:
            if not options.source_pdf_path:
                raise ValueError(
                    f"Layout {options.layout!r} requires an original PDF source document; "
                    "use Typst reflow layouts ('single', 'two-col', 'bilingual') for non-PDF sources."
                )
            try:
                written, _stats = compile_facsimile_pdf(
                    Path(options.source_pdf_path),
                    document,
                    translations,
                    output_path,
                    target_lang=options.target_lang,
                    bilingual=(options.layout == "facsimile-bilingual"),
                    pages=options.pages,
                    font_family=options.font_family,
                )
                return written
            except FacsimileNotInstalledError:
                raise
            except (FacsimileSandboxError, DocumentParseError) as exc:
                if not options.fallback_to_reflow:
                    raise
                fallback_layout: LayoutVariant = (
                    "bilingual" if options.layout == "facsimile-bilingual" else "single"
                )
                logger.warning(
                    "BabelDOC facsimile export failed (%s); falling back gracefully to Typst %s PDF",
                    exc,
                    fallback_layout,
                )
                return compile_document_to_pdf(
                    document,
                    translations,
                    blob_store,
                    output_path,
                    options.model_copy(update={"layout": fallback_layout}),
                )
        return compile_document_to_pdf(document, translations, blob_store, output_path, options)

    def _is_scanned_pdf(self, doc: Any, selected: list[int]) -> bool:
        step = max(1, len(selected) // 5)
        sample_pages = selected[::step][:5]
        low_text = 0
        for pno in sample_pages:
            text = str(doc[pno - 1].get_text("text") or "").strip()
            if len(text) < 40:
                low_text += 1
        return bool(sample_pages) and low_text * 2 >= len(sample_pages)

    def _resolve_parser(self, doc: Any, selected: list[int]) -> PdfParserMode:
        if self._parser == "facsimile":
            return "vision" if self._is_scanned_pdf(doc, selected) else "facsimile"
        if self._parser != "auto":
            return self._parser
        return "vision" if self._is_scanned_pdf(doc, selected) else "fast"

    def _parse_facsimile(
        self,
        doc: Any,
        path: Path,
        doc_id: str,
        sha: str,
        title: str,
        page_geometry: PageGeometry | None,
        blob_store: BlobStore,
        selected: list[int],
        *,
        pages: set[int] | None = None,
    ) -> Document:
        """Single-source BabelDOC canonical IL ingest (eliminates split-brain matching)."""
        pages_spec = ",".join(str(p) for p in sorted(pages)) if pages else None
        try:
            raw_paragraphs = extract_babeldoc_paragraphs(
                path,
                pages=pages_spec,
                use_sandbox=True,
            )
        except (FacsimileNotInstalledError, FacsimileSandboxError, DocumentParseError) as exc:
            logger.warning(
                "BabelDOC single-source IL extraction unavailable for %s (%s); falling back to fast parser",
                path.name,
                exc,
            )
            return self._parse_fast(
                doc, path, doc_id, sha, title, page_geometry, blob_store, selected
            )

        if not raw_paragraphs:
            logger.warning(
                "BabelDOC IL extraction returned 0 paragraphs for %s; falling back to fast parser",
                path.name,
            )
            return self._parse_fast(
                doc, path, doc_id, sha, title, page_geometry, blob_store, selected
            )

        # Build lightweight normalized page text table for monotonic page attribution
        # so Review Workbench auto-syncs the source PDF page for facsimile jobs too.
        page_norms: list[tuple[int, str]] = []
        for pno in selected:
            raw_pg = str(doc[pno - 1].get_text("text") or "")
            norm_pg = re.sub(r"\s+", "", raw_pg).lower()
            page_norms.append((pno, norm_pg))
        page_cursor = 0

        def _attribute_page(plain_text: str) -> int | None:
            nonlocal page_cursor
            if not page_norms:
                return None
            norm = re.sub(r"\s+", "", plain_text).lower()
            if len(norm) < 6:
                return page_norms[page_cursor][0]
            probes: list[str] = []
            if len(norm) <= 36:
                probes.append(norm)
            else:
                probes.append(norm[:36])
                mid = max(0, (len(norm) - 36) // 2)
                probes.append(norm[mid : mid + 36])
                probes.append(norm[-36:])
            # Monotonic local window first (current page + next 2 pages)
            window_end = min(len(page_norms), page_cursor + 3)
            for idx in range(page_cursor, window_end):
                pg_norm = page_norms[idx][1]
                if any(pr in pg_norm for pr in probes):
                    page_cursor = idx
                    return page_norms[idx][0]
            # Fallback full scan for out-of-order captions/footnotes
            for idx, (pno, pg_norm) in enumerate(page_norms):
                if any(pr in pg_norm for pr in probes):
                    if idx >= page_cursor:
                        page_cursor = idx
                    return pno
            return page_norms[page_cursor][0]

        sections: list[Section] = []
        blocks: list[Block] = []
        current_sec = "sec_0000"
        order = 0

        def _ensure_initial_section() -> None:
            if not sections:
                sections.append(Section(section_id=current_sec, title=title, level=1, order=0))

        for raw in raw_paragraphs:
            cleaned = raw.strip()
            if not cleaned:
                continue
            plain = strip_babeldoc_placeholders(cleaned)
            alpha_cnt = sum(1 for ch in plain if ch.isalpha())
            translatable = alpha_cnt >= 2
            matched_page = _attribute_page(plain)

            is_heading = (
                translatable
                and len(plain) <= 140
                and "\n" not in plain
                and not plain.endswith((".", "!", "?", ";"))
                and (
                    bool(_SECTION_HEADING_RE.match(plain))
                    or plain.lower() in {"abstract", "references", "acknowledgments", "appendix"}
                    or (order <= 2 and len(plain) >= 12)
                )
            )
            if is_heading:
                level = 1 if (order <= 2 or plain.lower() in {"abstract", "references"}) else 2
                current_sec = f"sec_{len(sections) + 1:04d}"
                sections.append(
                    Section(
                        section_id=current_sec,
                        title=plain,
                        level=level,
                        order=len(sections),
                    )
                )
                payload: HeadingPayload | ParagraphPayload = HeadingPayload(
                    level=level, text=cleaned
                )
            else:
                _ensure_initial_section()
                payload = ParagraphPayload(text=cleaned)

            blocks.append(
                Block(
                    block_id=f"b{order:05d}",
                    section_id=current_sec,
                    order=order,
                    payload=payload,
                    translatable=translatable,
                    anchor=SourceAnchor(page=matched_page, source_file=path.name),
                    facsimile_source=raw,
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

    def _parse_fast(
        self,
        doc: Any,
        path: Path,
        doc_id: str,
        sha: str,
        title: str,
        page_geometry: PageGeometry | None,
        blob_store: BlobStore,
        selected: list[int],
    ) -> Document:
        sections: list[Section] = []
        blocks: list[Block] = []
        order = 0
        current_sec = "sec_0000"

        def _ensure_initial_section() -> None:
            if current_sec == "sec_0000" and not sections:
                sections.append(Section(section_id="sec_0000", title=title, level=1, order=0))

        def _append_block(
            payload: Any,
            *,
            translatable: bool,
            anchor: SourceAnchor,
        ) -> None:
            nonlocal order
            _ensure_initial_section()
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

        body_font = _estimate_body_font_size(doc, selected)

        for pno in selected:
            page = doc[pno - 1]
            crop = page.cropbox
            page_h = abs(float(crop.height)) or float(page.rect.height)
            page_w = abs(float(crop.width)) or float(page.rect.width)
            crop_y0 = float(crop.y0)

            # Extract text dict once per page and share it with the visual figure cropper
            text_dict = page.get_text("dict", clip=crop)
            visual_regions = extract_page_visual_regions(
                page, blob_store, include_tables=True, text_dict=text_dict
            )
            page_items: list[dict[str, Any]] = [
                {"type": -1, "bbox": reg.bbox_top_left, "_region": reg} for reg in visual_regions
            ]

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
                    _ensure_initial_section()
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
                    ln_str = _CONTROL_CHARS_RE.sub(
                        "", "".join(str(sp.get("text", "")) for sp in spans)
                    ).strip()
                    if ln_str:
                        lines_text.append(ln_str)
                    for sp in spans:
                        st = _CONTROL_CHARS_RE.sub("", str(sp.get("text", ""))).strip()
                        if not st:
                            continue
                        sz = float(sp.get("size", 0.0))
                        if sz > 0:
                            sizes.append(sz)
                        total_chars += len(st)
                        if int(sp.get("flags", 0)) & 16:
                            bold_chars += len(st)
                text = _dehyphenate(" ".join(lines_text).strip())
                if not text or not any(ch.isalnum() for ch in text):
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
                _ensure_initial_section()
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

        stitched_blocks = stitch_cross_page_blocks(blocks)
        return Document(
            doc_id=doc_id,
            title=title,
            source_format="pdf",
            source_sha256=sha,
            sections=tuple(sections),
            blocks=stitched_blocks,
            page_geometry=page_geometry,
        )

    def _parse_vision(
        self,
        doc: Any,
        path: Path,
        doc_id: str,
        sha: str,
        title: str,
        page_geometry: PageGeometry | None,
        blob_store: BlobStore,
        selected: list[int],
    ) -> Document:
        from collections import deque

        from PIL import Image

        driver = self._vlm_driver
        owns_driver = driver is None
        if driver is None:
            from ubt.formats.pdf.vlm_driver import StructuredVlmDriver

            driver = StructuredVlmDriver()

        sections: list[Section] = []
        blocks: list[Block] = []
        order = 0
        current_sec = "sec_0000"

        def _ensure_initial_section() -> None:
            if current_sec == "sec_0000" and not sections:
                sections.append(Section(section_id="sec_0000", title=title, level=1, order=0))

        def _append_block(
            payload: Any,
            *,
            translatable: bool,
            anchor: SourceAnchor,
        ) -> None:
            nonlocal order
            _ensure_initial_section()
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

        scale = self._vlm_dpi / 72.0

        def _iter_recognized_pages() -> Iterator[tuple[int, Any, float, float, Any]]:
            max_workers = max(1, min(self._vlm_concurrency, max(1, len(selected))))
            if max_workers <= 1 or len(selected) <= 1:
                for pno in selected:
                    page = doc[pno - 1]
                    page_w = float(page.rect.width)
                    page_h = float(page.rect.height)
                    pix = page.get_pixmap(dpi=self._vlm_dpi, alpha=False)
                    img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
                    transcript = driver.recognize(
                        img, (page_w, page_h), scale, int(page.rotation) % 360
                    )
                    yield pno, page, page_w, page_h, transcript
                return

            # Bounded sliding-window pipeline: keeps all VLM workers saturated
            # while overlapping PyMuPDF rasterization with network I/O and
            # preserving deterministic page order without window-level stalls.
            in_flight_cap = max_workers * 2
            pending: deque[tuple[int, Any, float, float, Any]] = deque()
            page_iter = iter(selected)

            def _submit_next(pool: ThreadPoolExecutor) -> bool:
                pno = next(page_iter, None)
                if pno is None:
                    return False
                page = doc[pno - 1]
                page_w = float(page.rect.width)
                page_h = float(page.rect.height)
                pix = page.get_pixmap(dpi=self._vlm_dpi, alpha=False)
                img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
                fut = pool.submit(
                    driver.recognize, img, (page_w, page_h), scale, int(page.rotation) % 360
                )
                pending.append((pno, page, page_w, page_h, fut))
                return True

            with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="ubt-vlm") as pool:
                while len(pending) < in_flight_cap and _submit_next(pool):
                    pass
                while pending:
                    pno, page, page_w, page_h, fut = pending.popleft()
                    # Refill the pipeline before blocking on the oldest future
                    _submit_next(pool)
                    yield pno, page, page_w, page_h, fut.result()

        try:
            for pno, page, page_w, page_h, transcript in _iter_recognized_pages():
                if getattr(transcript, "truncated", False):
                    logger.warning("VLM transcript truncated on page %d of %s", pno, path.name)

                # If the VLM itself returned native grounded figure bboxes, crop them directly
                # with zero geometric heuristics; otherwise use PyMuPDF figure cluster cropping.
                has_grounded_figures = any(
                    (getattr(ln, "role", "text") == "figure" and ln.measured_box is not None)
                    or bool(_BBOX_URI_RE.match(_extract_md_image_uri(ln.text)))
                    for ln in transcript.lines
                )
                fallback_figures = (
                    []
                    if has_grounded_figures
                    else extract_page_visual_regions(page, blob_store, include_tables=False)
                )
                fig_cursor = 0

                for line in transcript.lines:
                    txt = line.text.strip()
                    role = getattr(line, "role", "text")
                    anchor = SourceAnchor(
                        page=pno,
                        bbox=line.measured_box,
                        source_file=path.name,
                    )

                    # Case 1: Native bbox-grounded figure emitted by modern VLM (e.g. PaddleOCR-VL)
                    if role == "figure" and line.measured_box is not None:
                        asset = _crop_bbox_to_blob(page, line.measured_box, blob_store)
                        if asset is not None:
                            _append_block(
                                FigurePayload(asset=asset, caption=txt),
                                translatable=bool(txt),
                                anchor=anchor,
                            )
                        continue

                    if not txt:
                        continue

                    # Case 2: Markdown image placeholder (`![caption](bbox:...)` or `![caption](image)`)
                    img_m = _MD_IMAGE_RE.match(txt)
                    if img_m:
                        caption = img_m.group(1).strip()
                        uri = img_m.group(2).strip()
                        bm = _BBOX_URI_RE.match(uri)
                        if bm:
                            bx0 = float(bm.group(1))
                            by0 = float(bm.group(2))
                            bx1 = float(bm.group(3))
                            by1 = float(bm.group(4))
                            # Support normalized [0..1000] bbox URIs seamlessly
                            if max(bx0, by0, bx1, by1) <= 1000.0:
                                box_pt = (
                                    bx0 / 1000.0 * page_w,
                                    by0 / 1000.0 * page_h,
                                    bx1 / 1000.0 * page_w,
                                    by1 / 1000.0 * page_h,
                                )
                            else:
                                box_pt = (bx0, by0, bx1, by1)
                            asset = _crop_bbox_to_blob(page, box_pt, blob_store)
                            if asset is not None:
                                _append_block(
                                    FigurePayload(asset=asset, caption=caption),
                                    translatable=bool(caption),
                                    anchor=anchor,
                                )
                            continue

                        if fig_cursor < len(fallback_figures):
                            reg = fallback_figures[fig_cursor]
                            fig_cursor += 1
                            _append_block(
                                FigurePayload(asset=reg.asset, caption=caption),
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
                        elif caption:
                            _append_block(
                                ParagraphPayload(text=caption),
                                translatable=True,
                                anchor=anchor,
                            )
                        continue

                    # Case 3: Bare `FIGURE N ...` caption when using text-only Markdown VLM
                    if _FIGURE_CAPTION_RE.match(txt) and fig_cursor < len(fallback_figures):
                        reg = fallback_figures[fig_cursor]
                        fig_cursor += 1
                        _append_block(
                            FigurePayload(asset=reg.asset, caption=txt),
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
                    _append_block(payload, translatable=translatable, anchor=anchor)

                # Attach any remaining unplaced fallback figures so no illustration is lost
                while fig_cursor < len(fallback_figures):
                    reg = fallback_figures[fig_cursor]
                    fig_cursor += 1
                    _append_block(
                        FigurePayload(asset=reg.asset, caption=reg.caption),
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
        finally:
            if owns_driver and hasattr(driver, "close"):
                driver.close()

        if not sections:
            sections.append(Section(section_id="sec_0000", title=title, level=1, order=0))
        stitched_blocks = stitch_cross_page_blocks(blocks)
        return Document(
            doc_id=doc_id,
            title=title,
            source_format="pdf",
            source_sha256=sha,
            sections=tuple(sections),
            blocks=stitched_blocks,
            page_geometry=page_geometry,
        )


def _extract_md_image_uri(text: str) -> str:
    m = _MD_IMAGE_RE.match(text.strip())
    return m.group(2).strip() if m else ""


def _crop_bbox_to_blob(
    page: Any,
    bbox_top_left: tuple[float, float, float, float],
    blob_store: BlobStore,
    *,
    dpi: int = 200,
) -> Any | None:
    page_w = float(page.rect.width)
    page_h = float(page.rect.height)
    clip = pymupdf.Rect(
        max(0.0, bbox_top_left[0] - DELIVERED_BLEED_PT),
        max(0.0, bbox_top_left[1] - DELIVERED_BLEED_PT),
        min(page_w, bbox_top_left[2] + DELIVERED_BLEED_PT),
        min(page_h, bbox_top_left[3] + DELIVERED_BLEED_PT),
    )
    if clip.width < 20.0 or clip.height < 20.0:
        return None
    pix = page.get_pixmap(clip=clip, dpi=dpi, alpha=False)
    try:
        return blob_store.put_bytes(
            bytes(pix.tobytes("png")),
            ext="png",
            width_px=int(pix.width),
            height_px=int(pix.height),
        )
    except ValueError:
        return None


def _authenticate_or_raise(doc: Any, path: Path, password: str | None) -> None:
    if not doc.needs_pass:
        return
    if password and doc.authenticate(password):
        return
    if not password and doc.authenticate(""):
        return
    if password:
        raise DocumentParseError(f"Incorrect PDF password; could not decrypt: {path}")
    raise DocumentParseError(f"PDF is password-protected or encrypted; pass --pdf-password: {path}")


def _extract_raw_block_text(raw: dict[str, Any]) -> str:
    parts: list[str] = []
    for ln in raw.get("lines", ()):
        s = _CONTROL_CHARS_RE.sub(
            "", "".join(str(sp.get("text", "")) for sp in ln.get("spans", ()))
        ).strip()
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
    if _PAGE_NUMBER_RE.match(text) and (rel_y0 >= 0.88 or rel_y1 <= 0.10):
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

    def _by_y(b: Any) -> tuple[float, float]:
        bb = b.get("bbox", (0.0, 0.0, 0.0, 0.0))
        return (float(bb[1]), float(bb[0]))

    mid = page_width / 2.0
    top_span: list[Any] = []
    left_col: list[Any] = []
    right_col: list[Any] = []
    bottom_span: list[Any] = []
    for b in sorted(items, key=_by_y):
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
