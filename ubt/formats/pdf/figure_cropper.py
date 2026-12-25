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
    """Agglomeratively cluster ``(rect, weight)`` primitives within ``pad`` points via Grid + Union-Find."""
    if not primitives:
        return []

    raw_coords: list[tuple[float, float, float, float, int]] = [
        (float(r.x0), float(r.y0), float(r.x1), float(r.y1), int(w)) for r, w in primitives
    ]

    # O(N) grid-cell pre-coalescing for high-density vector pages (e.g. 20k+ matplotlib/TikZ strokes):
    # any two small primitives whose centers share a ``pad x pad`` cell are within ``pad`` pt on both
    # axes and therefore strictly belong to the same connected component.
    if len(raw_coords) > 256 and pad > 0:
        inv_pad = 1.0 / pad
        cell_boxes: dict[tuple[int, int], list[Any]] = {}
        large_coords: list[tuple[float, float, float, float, int]] = []
        max_small = pad * 2.0
        for x0, y0, x1, y1, w in raw_coords:
            if (x1 - x0) <= max_small and (y1 - y0) <= max_small:
                key = (int(((x0 + x1) * 0.5) * inv_pad), int(((y0 + y1) * 0.5) * inv_pad))
                box = cell_boxes.get(key)
                if box is None:
                    cell_boxes[key] = [x0, y0, x1, y1, w]
                else:
                    if x0 < box[0]:
                        box[0] = x0
                    if y0 < box[1]:
                        box[1] = y0
                    if x1 > box[2]:
                        box[2] = x1
                    if y1 > box[3]:
                        box[3] = y1
                    box[4] += w
            else:
                large_coords.append((x0, y0, x1, y1, w))
        coords = large_coords + [(b[0], b[1], b[2], b[3], int(b[4])) for b in cell_boxes.values()]
    else:
        coords = raw_coords

    n = len(coords)
    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    # Pass 1: spatial hash grid over primitive rects + Union-Find (O(N), zero removals)
    cell_size = max(pad * 2.0, 32.0)
    inv_cell = 1.0 / cell_size
    grid: dict[tuple[int, int], list[int]] = {}

    for i, (x0, y0, x1, y1, _w) in enumerate(coords):
        cx0 = int((x0 - pad) * inv_cell)
        cx1 = int((x1 + pad) * inv_cell)
        cy0 = int((y0 - pad) * inv_cell)
        cy1 = int((y1 + pad) * inv_cell)
        if (cx1 - cx0 + 1) * (cy1 - cy0 + 1) <= 64:
            ri = _find(i)
            for cx in range(cx0, cx1 + 1):
                for cy in range(cy0, cy1 + 1):
                    bucket = grid.get((cx, cy))
                    if bucket is not None:
                        for j in bucket:
                            rj = _find(j)
                            if rj != ri:
                                ox0, oy0, ox1, oy1, _ = coords[j]
                                if not (
                                    ox1 + pad < x0
                                    or x1 + pad < ox0
                                    or oy1 + pad < y0
                                    or y1 + pad < oy0
                                ):
                                    parent[rj] = ri
                        bucket.append(i)
                    else:
                        grid[(cx, cy)] = [i]

    comp_boxes: dict[int, list[Any]] = {}
    for i, (x0, y0, x1, y1, w) in enumerate(coords):
        root = _find(i)
        box = comp_boxes.get(root)
        if box is None:
            comp_boxes[root] = [x0, y0, x1, y1, w]
        else:
            if x0 < box[0]:
                box[0] = x0
            if y0 < box[1]:
                box[1] = y0
            if x1 > box[2]:
                box[2] = x1
            if y1 > box[3]:
                box[3] = y1
            box[4] += w

    boxes = list(comp_boxes.values())
    if len(boxes) <= 1:
        return [(pymupdf.Rect(b[0], b[1], b[2], b[3]), int(b[4])) for b in boxes]

    # Pass 2: sweep-line transitive bbox merge over compact Pass-1 components
    merged = True
    while merged:
        merged = False
        boxes.sort(key=lambda b: b[0])
        out: list[list[Any]] = []
        used = [False] * len(boxes)
        for i, bi in enumerate(boxes):
            if used[i]:
                continue
            x0, y0, x1, y1, w = bi
            for j in range(i + 1, len(boxes)):
                if used[j]:
                    continue
                bj = boxes[j]
                if bj[0] > x1 + pad:
                    break
                if not (bj[3] + pad < y0 or y1 + pad < bj[1]):
                    if bj[0] < x0:
                        x0 = bj[0]
                    if bj[1] < y0:
                        y0 = bj[1]
                    if bj[2] > x1:
                        x1 = bj[2]
                    if bj[3] > y1:
                        y1 = bj[3]
                    w += bj[4]
                    used[j] = True
                    merged = True
            out.append([x0, y0, x1, y1, w])
        boxes = out

    return [(pymupdf.Rect(b[0], b[1], b[2], b[3]), int(b[4])) for b in boxes]


def extract_page_visual_regions(
    page: Any,
    blob_store: BlobStore,
    *,
    include_tables: bool = True,
    dpi: int = DEFAULT_FIGURE_DPI,
    text_dict: dict[str, Any] | None = None,
) -> list[CroppedRegion]:
    """Detect vector/raster figure (and optionally table) regions and crop them at high DPI."""
    crop = page.cropbox
    page_w = abs(float(crop.width)) or float(page.rect.width)
    page_h = abs(float(crop.height)) or float(page.rect.height)
    if page_w <= 0 or page_h <= 0:
        return []

    if text_dict is None:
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

    get_cdrawings = getattr(page, "get_cdrawings", None)
    raw_drawings = get_cdrawings() if callable(get_cdrawings) else page.get_drawings()
    for d in raw_drawings:
        r = d.get("rect")
        if r is None:
            continue
        if isinstance(r, tuple):
            x0, y0, x1, y1 = float(r[0]), float(r[1]), float(r[2]), float(r[3])
            w, h = abs(x1 - x0), abs(y1 - y0)
            if w <= 0.5 and h <= 0.5:
                continue
            if h <= 2.5 and w >= page_w * 0.25:
                continue
            if w >= page_w * 0.72 and h >= page_h * 0.24:
                continue
            rect = pymupdf.Rect(x0, y0, x1, y1)
        else:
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
    clamped_dpi = max(120, min(dpi, 300))
    scale = clamped_dpi / 72.0
    display_list: Any | None = None
    get_dl = getattr(page, "get_display_list", None)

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
            # Guard with horizontal overlap so right-column prose never clips a left-column figure
            if float(pr.x1) < float(clip.x0) or float(pr.x0) > float(clip.x1):
                continue
            # Only clamp against prose lines sitting *outside* the figure (above or below)
            if float(pr.y1) <= float(expanded.y0) + 4.0 and float(pr.y1) > float(clip.y0):
                clip.y0 = min(float(expanded.y0), float(pr.y1) + 1.0)
            elif float(pr.y0) >= float(expanded.y1) - 4.0 and float(pr.y0) < float(clip.y1):
                clip.y1 = max(float(expanded.y1), float(pr.y0) - 1.0)

        if clip.width < 80.0 or clip.height < 45.0:
            continue

        if display_list is None and callable(get_dl):
            display_list = get_dl()
        if display_list is not None:
            pix = display_list.get_pixmap(
                matrix=pymupdf.Matrix(scale, scale), clip=clip, alpha=False
            )
        else:
            pix = page.get_pixmap(clip=clip, dpi=clamped_dpi, alpha=False)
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
