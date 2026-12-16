from __future__ import annotations

import struct
from pathlib import Path

import pytest
from pdf_builders import write_text_pdf

from ubt.adapters.pdf.oxide_render import extract_page_texts, render_page_png
from ubt.adapters.pdf.pdf_backend import page_count, render_page_pil

pytestmark = pytest.mark.fast


def _png_dimensions(png: bytes) -> tuple[int, int]:
    assert png[:8] == b"\x89PNG\r\n\x1a\n", "not a PNG"
    width, height = struct.unpack(">II", png[16:24])
    return width, height


def test_unified_pymupdf_backend_contract(tmp_path: Path) -> None:
    pdf = tmp_path / "contract.pdf"
    write_text_pdf(pdf, ["The four symbols the engine relies on."])
    assert page_count(pdf) == 1

    rendered_72 = render_page_png(pdf, page=1, dpi=72)
    assert rendered_72 is not None and rendered_72[:4] == b"\x89PNG"
    rendered_144 = render_page_png(pdf, page=1, dpi=144)
    assert rendered_144 is not None
    w72, h72 = _png_dimensions(rendered_72)
    w144, h144 = _png_dimensions(rendered_144)
    assert (w144, h144) == (w72 * 2, h72 * 2)

    pil = render_page_pil(pdf, page=1, dpi=72)
    assert pil is not None and pil.size == (w72, h72)

    texts = extract_page_texts(pdf)
    assert len(texts) == 1
    assert "symbols" in "".join(texts[0].split())


def test_oxide_render_legs_map_the_conventions(tmp_path: Path) -> None:
    pdf = tmp_path / "legs.pdf"
    write_text_pdf(pdf, ["First page body.", "Second page body."])
    png = render_page_png(pdf, page=1, dpi=72)
    assert png is not None and png[:4] == b"\x89PNG"
    assert render_page_png(pdf, page=2, dpi=72) is not None
    assert render_page_png(pdf, page=3, dpi=72) is None
    pages = extract_page_texts(pdf)
    assert len(pages) == 2
    assert "Second" in "".join(pages[1].split())
