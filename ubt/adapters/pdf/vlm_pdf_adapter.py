"""Direct end-to-end 2026-12 compact VLM PDF engine adapter (``pdf_engine='vlm'``).

Replaces cascaded OCR + Docling PyTorch pipelines on GPU/vLLM/llama.cpp hosts:
1. Rasterizes each PDF page with ``PyMuPDF`` (``pdf_backend.render_page_pil``).
2. Sends each page to :class:`StructuredVlmOcrDriver` (``OvisOCR2``,
   ``PaddleOCR-VL-1.6``, ``GLM-OCR``, ``LightOnOCR-3``, ``HunyuanOCR-1.5``, or
   ``Granite-Docling``) via local vLLM / llama.cpp or an opted-in cloud endpoint.
3. Converts grounded ``VlmLine`` items directly into typed ``IRBlock``s
   (preserving bounding boxes, headings, formulas, tables, lists, and paragraphs)
   and optionally enriches heading depth from native PDF/UA ``/StructTreeRoot``.
4. Renders reflowable translated deliverables via :class:`DoclingRenderStrategy`
   (Typst 0.15).
"""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import AsyncIterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ubt.core.engine.adapter_runtime import AdapterRuntimeConfig

from ubt.adapters.base import BasePDFEngineAdapter
from ubt.adapters.pdf.docling_render import DoclingRenderStrategy
from ubt.adapters.pdf.encryption import reject_encrypted_pdf
from ubt.adapters.pdf.pdf_backend import page_count as pdf_page_count
from ubt.adapters.pdf.pdf_backend import render_page_pil
from ubt.adapters.pdf.pdf_struct import open_pdf, page_rotation, page_size
from ubt.adapters.pdf.tagged_pdf import enrich_blocks_from_tagged_pdf
from ubt.adapters.pdf.vlm.drivers.structured_vlm_driver import StructuredVlmOcrDriver
from ubt.adapters.pdf.vlm.registry import assert_page_egress_allowed
from ubt.adapters.pdf.vlm.types import VlmLine
from ubt.core.ir.models import (
    BookManifest,
    ChapterIR,
    ChapterMeta,
    IRBlock,
)
from ubt.core.ir.serializer import compute_file_sha256_cached
from ubt.core.job_options import clean_source_stem
from ubt.model.ast import Confidence, Formula, Heading, ListItem, Paragraph, Table
from ubt.model.span import Span

logger = logging.getLogger(__name__)

_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$")
_MD_LIST_RE = re.compile(r"^(?:[-*+]|(?:\d+[\.\)]))\s+(.+)$")
_DISPLAY_FORMULA_RE = re.compile(r"^\$\$[\s\S]+\$\$$|^\\\[[\s\S]+\\\]$")


def _vlm_line_to_block(
    line: VlmLine,
    *,
    page_no: int,
    line_idx: int,
    spine_index: int,
    engine_tag: str,
) -> IRBlock:
    """Convert one grounded ``VlmLine`` into a typed ``IRBlock``."""
    text = line.text.strip()
    block_id = f"vlm_p{page_no:04d}_{line_idx:04d}"
    span = Span(page=page_no, bbox=line.measured_box)
    conf = Confidence.VERIFIED if line.measured_box is not None else Confidence.INFERRED

    heading_match = _MD_HEADING_RE.match(text)
    if heading_match:
        level = min(6, len(heading_match.group(1)))
        elem: Heading | Formula | Table | ListItem | Paragraph = Heading(
            id=block_id,
            spine_index=spine_index,
            span=span,
            confidence=conf,
            text=heading_match.group(2).strip(),
            level=level,
        )
    elif _DISPLAY_FORMULA_RE.match(text):
        elem = Formula(
            id=block_id,
            spine_index=spine_index,
            span=span,
            confidence=conf,
            skip_translate=True,
            source=text,
        )
    elif text.startswith("|") and text.endswith("|") and text.count("|") >= 3:
        elem = Table(
            id=block_id,
            spine_index=spine_index,
            span=span,
            confidence=conf,
            markup=text,
        )
    elif _MD_LIST_RE.match(text):
        elem = ListItem(
            id=block_id,
            spine_index=spine_index,
            span=span,
            confidence=conf,
            text=text,
        )
    else:
        elem = Paragraph(
            id=block_id,
            spine_index=spine_index,
            span=span,
            confidence=conf,
            text=text,
        )

    block = IRBlock.from_element(elem)
    block.provenance.source_page = page_no
    block.provenance.parser = engine_tag
    return block


class VlmPdfAdapter(BasePDFEngineAdapter):
    """Registered PDF engine ``vlm`` powered by 2026-12 compact document-parsing VLMs."""

    output_suffixes = frozenset({".pdf"})
    supports_page_selection = True

    def __init__(
        self,
        *,
        driver: StructuredVlmOcrDriver | None = None,
        dpi: int = 150,
        allow_page_upload: bool = False,
        font_family: str | None = None,
        enable_layout_auto_heal: bool = True,
        layout_auto_heal_max_passes: int = 2,
    ) -> None:
        self._driver_override = driver
        self._dpi = max(72, int(dpi))
        self._allow_page_upload = allow_page_upload
        self._ocr_endpoint: str | None = None
        self._ocr_model: str | None = None
        self._ocr_api_key: str | None = None
        self._ocr_vlm_profile: str | None = None
        self._renderer = DoclingRenderStrategy(
            font_family=font_family,
            enable_layout_auto_heal=enable_layout_auto_heal,
            layout_auto_heal_max_passes=layout_auto_heal_max_passes,
        )

    @property
    def engine_name(self) -> str:
        return "vlm"

    @property
    def last_render_skips(self) -> list[tuple[str, str]]:
        return self._renderer.last_render_skips

    @last_render_skips.setter
    def last_render_skips(self, value: list[tuple[str, str]]) -> None:
        self._renderer.last_render_skips = value

    @property
    def last_render_flags(self) -> list[tuple[str, str]]:
        return self._renderer.last_render_flags

    @last_render_flags.setter
    def last_render_flags(self, value: list[tuple[str, str]]) -> None:
        self._renderer.last_render_flags = value

    @property
    def last_page_geometry(self) -> list[dict[str, Any]]:
        return self._renderer.last_page_geometry

    def apply_config(self, runtime_config: AdapterRuntimeConfig) -> None:
        """Apply pipeline-level OCR/VLM and Typst render configuration."""
        self.configure_runtime(
            ocr_endpoint=runtime_config.ocr_endpoint,
            ocr_model=runtime_config.ocr_model or None,
            ocr_api_key=runtime_config.ocr_api_key or None,
            ocr_vlm_profile=runtime_config.ocr_vlm_profile,
            allow_page_upload=runtime_config.allow_page_upload,
            font_family=runtime_config.font_family,
            enable_layout_auto_heal=runtime_config.enable_layout_auto_heal,
            layout_auto_heal_max_passes=runtime_config.layout_auto_heal_max_passes,
        )

    def configure_runtime(
        self,
        *,
        ocr_endpoint: str | None = None,
        ocr_model: str | None = None,
        ocr_api_key: str | None = None,
        ocr_vlm_profile: str | None = None,
        allow_page_upload: bool | None = None,
        font_family: str | None = None,
        enable_layout_auto_heal: bool | None = None,
        layout_auto_heal_max_passes: int | None = None,
        **_kwargs: Any,
    ) -> None:
        if ocr_endpoint is not None:
            self._ocr_endpoint = ocr_endpoint
        if ocr_model is not None:
            self._ocr_model = ocr_model
        if ocr_api_key is not None:
            self._ocr_api_key = ocr_api_key
        if ocr_vlm_profile is not None:
            self._ocr_vlm_profile = ocr_vlm_profile
        if allow_page_upload is not None:
            self._allow_page_upload = bool(allow_page_upload)
        if font_family is not None:
            self._renderer.font_family = font_family
        if enable_layout_auto_heal is not None:
            self._renderer.enable_layout_auto_heal = bool(enable_layout_auto_heal)
        if layout_auto_heal_max_passes is not None:
            self._renderer.layout_auto_heal_max_passes = int(layout_auto_heal_max_passes)

    def _resolve_driver(self) -> StructuredVlmOcrDriver:
        if self._driver_override is not None:
            return self._driver_override
        driver = StructuredVlmOcrDriver(
            endpoint=self._ocr_endpoint or None,
            api_key=self._ocr_api_key or None,
            model=self._ocr_model or None,
            profile=self._ocr_vlm_profile or None,
        )
        assert_page_egress_allowed(
            driver.endpoint,
            allow_page_upload=self._allow_page_upload,
            mode="vlm",
        )
        return driver

    async def extract_manifest(self, input_path: Path) -> BookManifest:
        path = Path(input_path)
        reject_encrypted_pdf(path)
        doc_id = await asyncio.to_thread(compute_file_sha256_cached, path)
        total_pages = await asyncio.to_thread(pdf_page_count, path)
        total_pages = max(1, int(total_pages))
        chapters = [
            ChapterMeta(
                chapter_id=f"page_{p:04d}",
                title=f"Page {p}",
                spine_index=p - 1,
                source_file=path.name,
            )
            for p in range(1, total_pages + 1)
        ]
        return BookManifest(
            doc_id=f"vlm_{doc_id[:12]}",
            title=clean_source_stem(path),
            source_path=str(path),
            chapters=chapters,
            metadata={
                "source_path": str(path),
                "page_count": total_pages,
                "pdf_engine": "vlm",
                "pdf_parser_engine": "vlm-structured",
            },
        )

    def _parse_page_sync(
        self,
        path: Path,
        page_no: int,
        driver: StructuredVlmOcrDriver,
        start_spine: int,
    ) -> list[IRBlock]:
        pil_img = render_page_pil(path, page=page_no, dpi=self._dpi)
        if pil_img is None:
            return []
        with open_pdf(path) as pdf:
            page_obj = pdf.pages[page_no - 1]
            w_pt, h_pt = page_size(page_obj)
            rot = page_rotation(page_obj)
        scale = self._dpi / 72.0
        transcript = driver.recognize(pil_img, page_size_pt=(w_pt, h_pt), scale=scale, rotation=rot)
        blocks: list[IRBlock] = []
        for idx, line in enumerate(transcript.lines):
            if not line.text.strip():
                continue
            blocks.append(
                _vlm_line_to_block(
                    line,
                    page_no=page_no,
                    line_idx=idx,
                    spine_index=start_spine + len(blocks),
                    engine_tag=transcript.engine or f"vlm-structured:{driver.profile.name}",
                )
            )
        enrich_blocks_from_tagged_pdf(path, blocks)
        return blocks

    async def parse_stream(
        self,
        input_path: Path,
        pages: set[int] | None = None,
    ) -> AsyncIterator[ChapterIR]:
        path = Path(input_path)
        reject_encrypted_pdf(path)
        driver = self._resolve_driver()
        doc_id = f"vlm_{await asyncio.to_thread(compute_file_sha256_cached, path):}"[:16]
        total_pages = await asyncio.to_thread(pdf_page_count, path)
        selected = sorted(
            p for p in range(1, max(1, int(total_pages)) + 1) if pages is None or p in pages
        )
        spine = 0
        for chap_idx, page_no in enumerate(selected):
            blocks = await asyncio.to_thread(self._parse_page_sync, path, page_no, driver, spine)
            spine += len(blocks)
            yield ChapterIR(
                doc_id=doc_id,
                chapter_id=f"page_{page_no:04d}",
                title=f"Page {page_no}",
                spine_index=chap_idx,
                blocks=blocks,
            )

    async def render_blocks(
        self,
        manifest: BookManifest,
        blocks: list[IRBlock],
        target_lang: str,
        output_path: Path,
        bilingual_mode: str | None = None,
        **kwargs: Any,
    ) -> Path:
        del kwargs
        bilingual = str(bilingual_mode or "").strip().lower() in (
            "dual",
            "bilingual",
            "interleaved",
        )
        return await self._renderer._render_publish(
            manifest,
            blocks,
            target_lang,
            output_path,
            bilingual=bilingual,
        )


__all__ = ["VlmPdfAdapter"]
