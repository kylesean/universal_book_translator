"""Unified PyMuPDF-backed PDF rasterizer and text extractor.

Replaces the unstable ``pdf-oxide`` (<0.4) binding and eliminates ``PDFIUM_LOCK``
serialization on page previews, plain-text extraction, and native layout
rasterization. Every public helper fails soft (returns ``None`` / ``[]`` / ``0``)
so callers degrade gracefully on corrupt PDFs.
"""

from __future__ import annotations

import importlib.util
import logging
from pathlib import Path
from typing import Any

from PIL import Image

logger = logging.getLogger(__name__)


def open_document(pdf_path: Path) -> Any:
    """Open ``pdf_path`` with PyMuPDF and return a context-managed document handle."""
    import pymupdf

    opener: Any = pymupdf.open
    return opener(str(pdf_path))


def is_available() -> bool:
    """True when PyMuPDF (``pymupdf`` / ``fitz``) is importable."""
    return (
        importlib.util.find_spec("pymupdf") is not None
        or importlib.util.find_spec("fitz") is not None
    )


def page_count(pdf_path: Path) -> int:
    """Return the 1-based page count of ``pdf_path``, or ``0`` on failure."""
    try:
        with open_document(pdf_path) as doc:
            return int(len(doc))
    except Exception as exc:  # noqa: BLE001
        logger.debug("pymupdf page_count failed for %s: %s", pdf_path, exc)
        return 0


def render_page_png(pdf_path: Path, page: int, dpi: int) -> bytes | None:
    """Render a 1-based ``page`` to PNG bytes at ``dpi``; ``None`` on failure."""
    try:
        with open_document(pdf_path) as doc:
            if page < 1 or page > len(doc):
                return None
            pix = doc[page - 1].get_pixmap(dpi=dpi, alpha=False)
            return bytes(pix.tobytes("png"))
    except Exception as exc:  # noqa: BLE001
        logger.debug("pymupdf render p%d failed for %s: %s", page, pdf_path, exc)
        return None


def render_page_pil(pdf_path: Path, page: int, dpi: int) -> Image.Image | None:
    """Render a 1-based ``page`` to an RGB PIL Image at ``dpi``; ``None`` on failure."""
    try:
        with open_document(pdf_path) as doc:
            if page < 1 or page > len(doc):
                return None
            pix = doc[page - 1].get_pixmap(dpi=dpi, alpha=False)
            return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    except Exception as exc:  # noqa: BLE001
        logger.debug("pymupdf render_pil p%d failed for %s: %s", page, pdf_path, exc)
        return None


def extract_page_texts(pdf_path: Path) -> list[str]:
    """Extract per-page plain text in 1-based order; ``[]`` on failure."""
    try:
        with open_document(pdf_path) as doc:
            return [str(doc[i].get_text("text")) for i in range(len(doc))]
    except Exception as exc:  # noqa: BLE001
        logger.debug("pymupdf text extraction failed for %s: %s", pdf_path, exc)
        return []


__all__ = [
    "extract_page_texts",
    "is_available",
    "open_document",
    "page_count",
    "render_page_pil",
    "render_page_png",
]
