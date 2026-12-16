"""PDF page raster and text extraction facade backed by :mod:`ubt.adapters.pdf.pdf_backend`.

Retained under the ``oxide_render`` module path for import compatibility while
delegating all rendering and text extraction to the unified PyMuPDF backend.
"""

from __future__ import annotations

from pathlib import Path

from ubt.adapters.pdf import pdf_backend


def is_available() -> bool:
    """True when the unified PyMuPDF PDF backend is importable."""
    return pdf_backend.is_available()


def render_page_png(pdf_path: Path, page: int, dpi: int) -> bytes | None:
    """Render a 1-based page to PNG bytes; ``None`` on any failure."""
    return pdf_backend.render_page_png(pdf_path, page, dpi)


def extract_page_texts(pdf_path: Path) -> list[str]:
    """Per-page text (1-based order) via one document open; empty list on failure."""
    return pdf_backend.extract_page_texts(pdf_path)
