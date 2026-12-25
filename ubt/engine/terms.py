"""Shared deterministic technical term & entity mining from Document AST blocks.

Single source of truth used by both :mod:`ubt.engine.book_memory` (heuristic
entity seeding) and :mod:`ubt.engine.qe_service` (glossary candidate mining).
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from ubt.ir import Block

TERM_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "this",
        "that",
        "from",
        "into",
        "table",
        "figure",
        "section",
        "chapter",
        "appendix",
        "introduction",
        "conclusion",
        "abstract",
        "references",
        "however",
        "therefore",
        "although",
        "because",
        "where",
        "which",
        "while",
        "when",
        "what",
        "these",
        "those",
        "their",
        "there",
        "in",
        "on",
        "at",
        "to",
        "of",
        "by",
        "as",
        "an",
        "we",
        "it",
        "is",
        "are",
    }
)
_ACRONYM_RE = re.compile(r"\b[A-Z][A-Z0-9-]{1,10}\b")
_CAMEL_TERM_RE = re.compile(r"\b[A-Z][a-z]+[A-Z][A-Za-z0-9]*\b")
_TITLE_PHRASE_RE = re.compile(
    r"\b(?:[A-Z][a-z]+(?:-[A-Za-z]+)?)(?:\s+[A-Z][a-z]+(?:-[A-Za-z]+)?){1,3}\b"
)


def mine_recurring_terms(
    blocks: Sequence[Block],
    *,
    existing_lower: set[str] | frozenset[str] = frozenset(),
    min_occurrences: int = 2,
    limit: int = 40,
) -> list[tuple[str, int, str]]:
    """Return ranked ``(canonical_term, occurrences, first_block_id)`` tuples."""
    counts: dict[str, int] = {}
    canonical: dict[str, str] = {}
    first_block: dict[str, str] = {}

    for blk in blocks:
        text = blk.source_text
        if not text:
            continue
        found: list[str] = []
        found.extend(_TITLE_PHRASE_RE.findall(text))
        found.extend(_CAMEL_TERM_RE.findall(text))
        found.extend(_ACRONYM_RE.findall(text))
        for raw in found:
            term = raw.strip(" -")
            key = term.lower()
            if len(term) < 2 or key in existing_lower or key in TERM_STOPWORDS or term.isdigit():
                continue
            counts[key] = counts.get(key, 0) + 1
            canonical.setdefault(key, term)
            first_block.setdefault(key, blk.block_id)

    ranked = sorted(
        (
            (canonical[k], cnt, first_block[k])
            for k, cnt in counts.items()
            if cnt >= min_occurrences
        ),
        key=lambda item: (-item[1], -len(item[0]), item[0].lower()),
    )
    return ranked[:limit]


__all__ = ["TERM_STOPWORDS", "mine_recurring_terms"]
