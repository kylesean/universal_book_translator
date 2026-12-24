"""Cross-page paragraph stitching and cross-page table merging for PDF ASTs.

PDF parsers (both fast PyMuPDF extraction and page-by-page VLM OCR) naturally
split sentences and multi-page tables across page boundaries.  Running
:func:`stitch_cross_page_blocks` once after page parsing:

1. **Cross-page paragraph stitching**: merges a trailing incomplete paragraph
   on page ``N`` with its continuation paragraph at the top of page ``N+1``
   (healing hyphenated line-breaks and respecting CJK vs Latin spacing).
2. **Cross-page table merging**: merges a ``TablePayload`` at the bottom of
   page ``N`` with a same-width ``TablePayload`` at the top of page ``N+1``
   (even across a ``Table X (continued)`` / ``续表`` marker), automatically
   deduplicating repeated header rows.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from ubt.ir import (
    Block,
    ParagraphPayload,
    TablePayload,
)

_TERMINAL_END_RE = re.compile(r"""[.!?。！？:：;；…]["'”’)\]]*\s*$""")
_HYPHEN_END_RE = re.compile(r"[A-Za-z][\-\u2010\u00ad]\s*$")
_NEW_STRUCT_START_RE = re.compile(
    r"^(?:[-*•▪●]\s+|\d+[.)]\s+|(?:\(\d+\)|\[\d+\])\s+|"
    r"(?:chapter|section|appendix|fig(?:ure)?|table|theorem|lemma|proof|remark|example)\b|"
    r"第[一二三四五六七八九十百千0-9]+[章节条款]|图\s*\d|表\s*\d)",
    re.IGNORECASE,
)
_TABLE_CONTINUED_RE = re.compile(
    r"^(?:(?:table|tab\.)\s*[A-Za-z0-9.\-]+\s*(?:\(?\s*cont(?:inued|\.)?\s*\)?)|"
    r"\(?\s*cont(?:inued|\.)?\s*\)?|"
    r"续\s*表(?:\s*[A-Za-z0-9.\-]+)?|"
    r"表\s*[A-Za-z0-9.\-]+\s*[（(]?\s*续\s*[）)]?)\s*[:：.]?\s*$",
    re.IGNORECASE,
)
_WS_RE = re.compile(r"\s+")
_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")


def _block_page(blk: Block) -> int | None:
    return blk.anchor.page if blk.anchor is not None else None


def _is_cjk_char(ch: str) -> bool:
    return bool(ch and _CJK_CHAR_RE.match(ch))


def _can_stitch_paragraphs(prev: Block, curr: Block) -> bool:
    if not isinstance(prev.payload, ParagraphPayload) or not isinstance(
        curr.payload, ParagraphPayload
    ):
        return False
    if not prev.translatable or not curr.translatable:
        return False
    if prev.section_id != curr.section_id:
        return False
    p_page = _block_page(prev)
    c_page = _block_page(curr)
    if p_page is None or c_page is None or c_page != p_page + 1:
        return False

    a = prev.payload.text.strip()
    b = curr.payload.text.strip()
    if len(a) < 25 or not b:
        return False
    if _TERMINAL_END_RE.search(a):
        return False
    if _NEW_STRUCT_START_RE.match(b):
        return False

    # Strong continuation signals: hyphen break, lowercase/comma start, or CJK-to-CJK prose
    if _HYPHEN_END_RE.search(a):
        return True
    first = b[0]
    if first.islower() or first in {",", ";", ")", "]", "，", "、", "；", "）"}:
        return True
    return _is_cjk_char(a[-1]) and _is_cjk_char(first)


def _join_paragraph_texts(prev_text: str, curr_text: str) -> str:
    a = prev_text.rstrip()
    b = curr_text.lstrip()
    if _HYPHEN_END_RE.search(a) and b and b[0].islower():
        return a[:-1] + b
    if a and b and _is_cjk_char(a[-1]) and _is_cjk_char(b[0]):
        return a + b
    return f"{a} {b}"


def _norm_row(row: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(_WS_RE.sub(" ", c).strip().lower() for c in row)


def _try_merge_tables(prev: Block, curr: Block) -> Block | None:
    if not isinstance(prev.payload, TablePayload) or not isinstance(curr.payload, TablePayload):
        return None
    if prev.section_id != curr.section_id:
        return None
    p_page = _block_page(prev)
    c_page = _block_page(curr)
    if p_page is None or c_page is None or c_page != p_page + 1:
        return None

    h_a, r_a = prev.payload.headers, prev.payload.rows
    h_b, r_b = curr.payload.headers, curr.payload.rows
    all_a = ([h_a] if h_a else []) + list(r_a)
    all_b = ([h_b] if h_b else []) + list(r_b)
    if not all_a or not all_b:
        return None
    cols_a = max(len(r) for r in all_a)
    cols_b = max(len(r) for r in all_b)
    if cols_a < 2 or cols_a != cols_b:
        return None

    # Deduplicate repeated header row on continuation pages
    if h_b and h_a and _norm_row(h_b) == _norm_row(h_a):
        merged_rows = (*r_a, *r_b)
    elif h_b:
        merged_rows = (*r_a, h_b, *r_b)
    else:
        merged_rows = (*r_a, *r_b)

    return prev.model_copy(
        update={
            "payload": TablePayload(
                headers=h_a,
                rows=merged_rows,
                caption=prev.payload.caption or curr.payload.caption,
            )
        }
    )


def _is_table_continued_marker(blk: Block) -> bool:
    return isinstance(blk.payload, ParagraphPayload) and bool(
        _TABLE_CONTINUED_RE.match(blk.payload.text.strip())
    )


def stitch_cross_page_blocks(blocks: Sequence[Block]) -> tuple[Block, ...]:
    """Merge cross-page broken paragraphs and continuation tables while re-indexing block IDs."""
    if len(blocks) < 2:
        return tuple(blocks)

    out: list[Block] = []
    i = 0
    n = len(blocks)
    while i < n:
        curr = blocks[i]
        if out:
            prev = out[-1]

            # Case 1: Table at bottom of page N + "Table X (continued)" + Table at top of page N+1
            if (
                isinstance(prev.payload, TablePayload)
                and _is_table_continued_marker(curr)
                and i + 1 < n
            ):
                merged_tbl = _try_merge_tables(prev, blocks[i + 1])
                if merged_tbl is not None:
                    out[-1] = merged_tbl
                    i += 2
                    continue

            # Case 2: Direct adjacent cross-page tables with matching column width
            if isinstance(prev.payload, TablePayload) and isinstance(curr.payload, TablePayload):
                merged_tbl = _try_merge_tables(prev, curr)
                if merged_tbl is not None:
                    out[-1] = merged_tbl
                    i += 1
                    continue

            # Case 3: Cross-page sentence/paragraph continuation
            if _can_stitch_paragraphs(prev, curr):
                assert isinstance(prev.payload, ParagraphPayload)
                assert isinstance(curr.payload, ParagraphPayload)
                joined = _join_paragraph_texts(prev.payload.text, curr.payload.text)
                out[-1] = prev.model_copy(update={"payload": ParagraphPayload(text=joined)})
                i += 1
                continue

        out.append(curr)
        i += 1

    if len(out) == len(blocks):
        return tuple(out)

    # Re-sequence block IDs and order contiguously after merges
    return tuple(
        blk.model_copy(update={"block_id": f"b{idx:05d}", "order": idx})
        for idx, blk in enumerate(out)
    )


__all__ = ["stitch_cross_page_blocks"]
