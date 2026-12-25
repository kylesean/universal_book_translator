"""Shared compiled text/math/placeholder patterns across formats, render, and gates.

Single source of truth so currency detection, math-span extraction, and
BabelDOC placeholder stripping never drift across modules.
"""

from __future__ import annotations

import re

#: BabelDOC inline structural placeholders (e.g. ``<b0>...</b0>``, ``{v0}``).
BABELDOC_PH_RE = re.compile(r"</?b\d+>|\{v\d+\}")

#: Currency literals such as ``$5``, ``-$5``, ``($5)``, ``$100M``, ``$5T``, ``$10+``.
CURRENCY_DOLLAR_RE = re.compile(
    r"(?<!\\)\$\s*(?:-|\()?\d[\d,]*(?:\.\d+)?\)?"
    r"(?:\s*(?:million|billion|trillion|thousand|[KkMmBbTt]\b|%|\+))?"
    r"(?![A-Za-z_\\^=+\-*/])"
)

#: Display math ``$$...$$`` and inline math ``$...$`` spans.
DISPLAY_MATH_RE = re.compile(r"(?<!\\)\$\$(.+?)(?<!\\)\$\$", re.DOTALL)
INLINE_MATH_RE = re.compile(r"(?<!\\)\$([^$\n]+?)(?<!\\)\$")


def strip_babeldoc_placeholders(text: str) -> str:
    """Strip BabelDOC ``<bN>``/``</bN>``/``{vN}`` placeholders cleanly for non-facsimile codecs."""
    if not text or ("<b" not in text and "</b" not in text and "{v" not in text):
        return text
    return re.sub(r" {2,}", " ", BABELDOC_PH_RE.sub(" ", text)).strip()


__all__ = [
    "BABELDOC_PH_RE",
    "CURRENCY_DOLLAR_RE",
    "DISPLAY_MATH_RE",
    "INLINE_MATH_RE",
    "strip_babeldoc_placeholders",
]
