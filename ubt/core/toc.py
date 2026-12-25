"""Table-of-Contents (TOC) detection and multi-entry line restoration utilities.

PDF layout engines (PyMuPDF and BabelDOC alike) frequently merge adjacent TOC lines
into one continuous paragraph without ``\\n`` breaks, relying on long ``. . . . .``
dot leaders to push entries across lines visually.  Collapsing dot leaders without
restoring explicit ``\\n`` boundaries causes all TOC entries to smash together into
one unreadable prose block.

This module lives in ``ubt.core`` (Layer 1) so ``render``, ``formats``, and ``engine``
can share the exact same TOC classification cleanly within the 9-layer DAG.
"""

from __future__ import annotations

import re

_DOT_LEADER_RE = re.compile(r"(?:\.\s*){5,}|(?:·\s*){5,}|(?:…\s*){3,}|_{8,}")
_TOC_TITLE_SET = frozenset(
    {"contents", "table of contents", "appendix contents", "目录", "目次", "目 录"}
)
# Matches numbered TOC entries like `2.1 Simplifying Sparse Routing ... 5`
_NUMBERED_TOC_ENTRY_RE = re.compile(r"(?:^|\s)\d+(?:\.\d+)+\s+[A-Za-z\u4e00-\u9fff]")
# Matches lettered appendix TOC entries like `A Switch for Attention 27 B Preventing ... 29`
_APPENDIX_TOC_ENTRY_RE = re.compile(
    r"(?:^|\s)[A-Z](?:\.\d+)?\s+[A-Z][a-z]{2,}\b[^\n]{2,80}?\s\d{1,4}(?=\s|$)"
)
# Split points right after a page number preceding the next TOC entry
_SPLIT_NUMBERED_RE = re.compile(r"(\s\d{1,4})\s+(?=\d+(?:\.\d+)+\s+[A-Za-z\u4e00-\u9fff])")
_SPLIT_APPENDIX_RE = re.compile(r"(\s\d{1,4})\s+(?=[A-Z](?:\.\d+)?\s+[A-Z][a-z]{2,}\b)")
_SPLIT_TOP_NUM_RE = re.compile(
    r"(\s\d{1,4})\s+(?=\d{1,2}\.?\s+[A-Z\u4e00-\u9fff][A-Za-z\u4e00-\u9fff]{2,})"
)


def is_toc_heading(text: str) -> bool:
    """Return True if ``text`` is a Table of Contents heading (e.g. ``Contents``)."""
    return text.strip().lower() in _TOC_TITLE_SET


def is_toc_block(text: str, *, section_title: str = "") -> bool:
    """Return True if ``text`` looks like a TOC entry or merged multi-entry TOC block."""
    s = text.strip()
    if not s:
        return False
    if is_toc_heading(s):
        return True
    if (
        section_title
        and is_toc_heading(section_title)
        and len(s) <= 1200
        and re.search(r"\b\d{1,4}\s*$", s)
    ):
        return True
    # Explicit dot leaders followed by a page number
    if _DOT_LEADER_RE.search(s) and re.search(r"\d{1,4}\s*$", s):
        return True
    # Multiple numbered subsection entries with trailing page numbers (e.g. `2.1 ... 5 2.2 ... 6`)
    if (
        len(_NUMBERED_TOC_ENTRY_RE.findall(s)) >= 2
        and len(re.findall(r"\s\d{1,4}(?=\s|$)", s)) >= 2
    ):
        return True
    # Multiple lettered appendix entries with page numbers (`A ... 27 B ... 29 C ... 29`)
    return len(_APPENDIX_TOC_ENTRY_RE.findall(s)) >= 2


def format_toc_multiline(text: str) -> str:
    """Collapse pathological dot leaders and restore explicit ``\\n`` between merged TOC entries."""
    cleaned = _DOT_LEADER_RE.sub(" ... ", text)
    if not is_toc_block(text):
        return cleaned
    out = _SPLIT_NUMBERED_RE.sub(r"\1\n", cleaned)
    out = _SPLIT_APPENDIX_RE.sub(r"\1\n", out)
    # Also split top-level `1 Intro ... 3 2 Method ... 5` when dot leaders were present
    if _DOT_LEADER_RE.search(text):
        out = _SPLIT_TOP_NUM_RE.sub(r"\1\n", out)
    # Normalize extra spaces on each line without collapsing `\n`
    lines = [re.sub(r"[ \t]{2,}", " ", ln).strip() for ln in out.splitlines()]
    return "\n".join(ln for ln in lines if ln)


__all__ = ["format_toc_multiline", "is_toc_block", "is_toc_heading"]
