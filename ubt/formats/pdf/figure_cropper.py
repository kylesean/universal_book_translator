"""Geometric PDF figure/table cluster detection and lossless high-DPI cropping.

Academic and technical PDFs draw diagrams, plots, and architecture figures as
collections of vector paths + embedded axis/node labels + hatched pattern
tiles rather than single raster images. Naive ``page.get_text("dict")`` dumps
every diagram label into body prose and turns hatched pattern fills into dozens
of gray rectangles.

This module clusters non-backdrop vector drawings and embedded raster images
into coherent visual regions, clamps crop boxes strictly away from adjacent
body prose (``DELIVERED_BLEED_PT = 2.0``), and rasterizes each region at high
DPI into :class:`ubt.ir.BlobStore`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Literal

import pymupdf

from ubt.ir import AssetRef, BlobStore

#: Tight bleed around cropped delivered assets so adjacent prose lines are never clipped in.
DELIVERED_BLEED_PT: float = 2.0
#: Default rasterization resolution for cropped PDF figures.
DEFAULT_FIGURE_DPI: int = 200

_TABLE_HEADER_RE = re.compile(r"^\s*table\s+[A-Za-z0-9]+", re.IGNORECASE)
_FIGURE_HEADER_RE = re.compile(r"^\s*(?:fig(?:ure)?\.?)\s+[A-Za-z0-9]+", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class CroppedRegion:
    """One cropped visual figure or table region extracted from a PDF page."""

    kind: Literal["figure", "table"]
    bbox_top_left: tuple[float, float, float, float]  # PyMuPDF top-left coords (x0, y0, x1, y1)
    asset: AssetRef
    caption: str = ""


def _rect_intersects_padded(a: Any, b: Any, pad: float) -> bool:
    return not (
        float(a.x1) + pad < float(b.x0)
        or float(b.x1) + pad < float(a.x0)
        or float(a.y1) + pad < float(b.y0)
        or float(b.y1) + pad < float(a.y0)
    )


def _is_horizontal_rule(rect: Any, page_w: float) -> bool:
    w = abs(float(rect.x1) - float(rect.x0))
    h = abs(float(rect.y1) - float(rect.y0))
    return h <= 2.5 and w >= page_w * 0.25


def _is_page_backdrop(rect: Any, page_w: float, page_h: float) -> bool:
    w = abs(float(rect.x1) - float(rect.x0))
    h = abs(float(rect.y1) - float(rect.y0))
    return w >= page_w * 0.72 and h >= page_h * 0.24


def _block_text_and_rect(raw_blk: dict[str, Any]) -> tuple[str, Any]:
    lines: list[str] = []
    for ln in raw_blk.get("lines", ()):
        ln_str = "".join(str(sp.get("text", "")) for sp in ln.get("spans", ())).strip()
        if ln_str:
            lines.append(ln_str)
    bb = raw_blk.get("bbox", (0.0, 0.0, 0.0, 0.0))
    return " ".join(lines).strip(), pymupdf.Rect(bb)


def _is_body_prose_block(text: str, rect: Any, page_w: float) -> bool:
    """Return True if a text block is clearly normal multi-line body prose, not a chart label."""
    if len(text) >= 130:
        return True
    w = float(rect.width)
    # Full-width sentence ending with period and >= 85 chars is body prose or a caption
    return len(text) >= 85 and w >= page_w * 0.55 and text.endswith((".", ":", ";"))


def _classify_cluster_kind(
    cluster_rect: Any,
    text_blocks: list[tuple[str, Any]],
) -> Literal["figure", "table"]:
    inside: list[tuple[float, str]] = []
    for txt, rect in text_blocks:
        cx = (float(rect.x0) + float(rect.x1)) / 2.0
        cy = (float(rect.y0) + float(rect.y1)) / 2.0
        if (
            float(cluster_rect.x0) - 6.0 <= cx <= float(cluster_rect.x1) + 6.0
            and float(cluster_rect.y0) - 6.0 <= cy <= float(cluster_rect.y1) + 6.0
        ):
            inside.append((float(rect.y0), txt))
    inside.sort(key=lambda item: item[0])
    head_text = " ".join(t for _, t in inside[:3])
    if _TABLE_HEADER_RE.match(head_text):
        return "table"
    if _FIGURE_HEADER_RE.match(head_text):
        return "figure"
    return "figure"


def _cluster_primitives(
    primitives: list[tuple[Any, int]],
    *,
    pad: float = 16.0,
) -> list[tuple[Any, int]]:
    """Agglomeratively cluster ``(rect, weight)`` primitives within ``pad`` points."""
    clusters: list[list[Any]] = []
    for rect, weight in primitives:
        merged_idx = [
            idx for idx, (cr, _) in enumerate(clusters) if _rect_intersects_padded(cr, rect, pad)
        ]
        if not merged_idx:
            clusters.append([pymupdf.Rect(rect), weight])
        else:
            base = pymupdf.Rect(rect)
            total_w = weight
            for idx in reversed(merged_idx):
                cr, cw = clusters.pop(idx)
                base |= cr
                total_w += cw
            clusters.append([base, total_w])
    return [(c[0], int(c[1])) for c in clusters]


def extract_page_visual_regions(
    page: Any,
    blob_store: BlobStore,
    *,
    include_tables: bool = True,
    dpi: int = DEFAULT_FIGURE_DPI,
) -> list[CroppedRegion]:
    """Detect vector/raster figure (and optionally table) regions and crop them at high DPI."""
    crop = page.cropbox
    page_w = abs(float(crop.width)) or float(page.rect.width)
    page_h = abs(float(crop.height)) or float(page.rect.height)
    if page_w <= 0 or page_h <= 0:
        return []

    text_dict = page.get_text("dict", clip=crop)
    raw_blocks = list(text_dict.get("blocks", ()))

    text_blocks: list[tuple[str, Any]] = []
    prose_rects: list[Any] = []
    primitives: list[tuple[Any, int]] = []

    for rb in raw_blocks:
        btype = rb.get("type")
        if btype == 0:
            txt, rect = _block_text_and_rect(rb)
            if txt:
                text_blocks.append((txt, rect))
                if _is_body_prose_block(txt, rect, page_w):
                    prose_rects.append(rect)
        elif btype == 1:
            bb = rb.get("bbox", (0.0, 0.0, 0.0, 0.0))
            r = pymupdf.Rect(bb)
            # Ignore tiny icons/logos (<28pt) and full-page background scans (>92% page area)
            if r.width < 28.0 or r.height < 28.0:
                continue
            if r.width * r.height > page_w * page_h * 0.90:
                continue
            # Give substantial standalone raster images weight=8 so they form their own figure
            weight = 8 if (r.width >= 90.0 and r.height >= 65.0) else 2
            primitives.append((r, weight))

    for d in page.get_drawings():
        r = d.get("rect")
        if r is None:
            continue
        rect = pymupdf.Rect(r)
        if rect.width <= 0.5 and rect.height <= 0.5:
            continue
        if _is_horizontal_rule(rect, page_w) or _is_page_backdrop(rect, page_w, page_h):
            continue
        item_weight = max(1, min(10, len(d.get("items", ()))))
        primitives.append((rect, item_weight))

    if not primitives:
        return []

    clusters = _cluster_primitives(primitives, pad=16.0)
    regions: list[CroppedRegion] = []

    for cluster_rect, weight in sorted(clusters, key=lambda item: float(item[0].y0)):
        if cluster_rect.width < 95.0 or cluster_rect.height < 55.0 or weight < 7:
            continue

        # Reject clusters that are mostly body prose (e.g. a callout box wrapping paragraphs)
        prose_chars_inside = 0
        for txt, tr in text_blocks:
            if not _is_body_prose_block(txt, tr, page_w):
                continue
            inter = cluster_rect & tr
            if (
                not inter.is_empty
                and tr.get_area() > 0
                and inter.get_area() / tr.get_area() >= 0.6
                and not _FIGURE_HEADER_RE.match(txt)
                and not _TABLE_HEADER_RE.match(txt)
            ):
                prose_chars_inside += len(txt)
        if prose_chars_inside >= 450:
            continue

        kind = _classify_cluster_kind(cluster_rect, text_blocks)
        if kind == "table" and not include_tables:
            continue

        # Expand slightly to include nearby short axis/tick labels (e.g. "score (%)", "TFLOPs")
        # without ever crossing into external body prose lines.
        expanded = pymupdf.Rect(cluster_rect)
        for txt, tr in text_blocks:
            if _is_body_prose_block(txt, tr, page_w):
                continue
            if len(txt) > 90:
                continue
            # Only pull in short labels vertically within 18pt and horizontally aligned
            if (
                float(tr.x0) >= float(cluster_rect.x0) - 24.0
                and float(tr.x1) <= float(cluster_rect.x1) + 24.0
                and float(tr.y0) >= float(cluster_rect.y0) - 18.0
                and float(tr.y1) <= float(cluster_rect.y1) + 18.0
            ):
                # Do not swallow a standalone "FIGURE N ..." caption into the image if below
                if _FIGURE_HEADER_RE.match(txt) and float(tr.y0) > float(cluster_rect.y1) - 4.0:
                    continue
                expanded |= tr

        # Apply tight bleed and clamp strictly away from outside body prose lines
        clip = pymupdf.Rect(
            max(float(crop.x0), float(expanded.x0) - DELIVERED_BLEED_PT),
            max(float(crop.y0), float(expanded.y0) - DELIVERED_BLEED_PT),
            min(float(crop.x1), float(expanded.x1) + DELIVERED_BLEED_PT),
            min(float(crop.y1), float(expanded.y1) + DELIVERED_BLEED_PT),
        )
        for pr in prose_rects:
            # Only clamp against prose lines sitting *outside* the figure (above or below)
            if float(pr.y1) <= float(expanded.y0) + 4.0 and float(pr.y1) > float(clip.y0):
                clip.y0 = min(float(expanded.y0), float(pr.y1) + 1.0)
            elif float(pr.y0) >= float(expanded.y1) - 4.0 and float(pr.y0) < float(clip.y1):
                clip.y1 = max(float(expanded.y1), float(pr.y0) - 1.0)

        if clip.width < 80.0 or clip.height < 45.0:
            continue

        pix = page.get_pixmap(clip=clip, dpi=max(120, min(dpi, 300)), alpha=False)
        png_bytes = bytes(pix.tobytes("png"))
        try:
            asset = blob_store.put_bytes(
                png_bytes,
                ext="png",
                width_px=int(pix.width),
                height_px=int(pix.height),
            )
        except ValueError:
            continue

        regions.append(
            CroppedRegion(
                kind=kind,
                bbox_top_left=(float(clip.x0), float(clip.y0), float(clip.x1), float(clip.y1)),
                asset=asset,
            )
        )

    return regions


def bbox_inside_any_region(
    bbox_top_left: tuple[float, float, float, float],
    regions: list[CroppedRegion],
    *,
    margin: float = 4.0,
) -> bool:
    """Return True if a block's center falls inside any cropped visual region."""
    cx = (bbox_top_left[0] + bbox_top_left[2]) / 2.0
    cy = (bbox_top_left[1] + bbox_top_left[3]) / 2.0
    for reg in regions:
        rx0, ry0, rx1, ry1 = reg.bbox_top_left
        if (rx0 - margin) <= cx <= (rx1 + margin) and (ry0 - margin) <= cy <= (ry1 + margin):
            return True
    return False


__all__ = [
    "DEFAULT_FIGURE_DPI",
    "DELIVERED_BLEED_PT",
    "CroppedRegion",
    "bbox_inside_any_region",
    "extract_page_visual_regions",
]
