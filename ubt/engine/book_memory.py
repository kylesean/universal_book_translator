"""Book Memory pre-translation scanner (whole-book/chapter summaries + shared entity ledger).

Two-tier architecture shared identically by built-in LLM workers and external MCP Agents:
1. **Tier 1 (Deterministic heuristic pre-scan)** runs in milliseconds at ``create_job``
   with 0 API cost: extracts section outlines, opening excerpts, and recurring
   entities/terms seeded with any existing glossary entries.
2. **Tier 2 (LLM pre-scan)** runs once before WorkUnit #0 (or on demand via API/MCP):
   compresses the whole book into a proportional multi-chapter digest, asks the LLM
   for target-language book/chapter summaries + style guide + canonical entity/term
   translations, merges with user-locked terms, and persists into SQLite ``book_memory``.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from ubt.core.text_decode import sanitize_xml_text
from ubt.ir import Block, Document, HeadingPayload, ParagraphPayload
from ubt.store.models import (
    BookMemoryRecord,
    BookMemorySource,
    ChapterMemory,
    EntityCategory,
    EntityEntry,
    GlossaryTerm,
)

logger = logging.getLogger(__name__)

_ENTITY_STOPWORDS = frozenset(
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
_VALID_CATEGORIES: frozenset[str] = frozenset(
    {"term", "person", "place", "org", "concept", "symbol"}
)
_WS_RE = re.compile(r"\s+")
# Keep LLM pre-scan digest compact so 100-200p books never truncate inside 4096 output tokens
_MAX_DIGEST_SECTIONS = 24


class _LlmChapterDraft(BaseModel):
    model_config = ConfigDict(extra="ignore")

    section_id: str
    summary: str = ""
    key_terms: list[str] = Field(default_factory=list)


class _LlmEntityDraft(BaseModel):
    model_config = ConfigDict(extra="ignore")

    source: str
    target: str = ""
    category: str = "term"
    notes: str = ""


class _LlmBookMemoryDraft(BaseModel):
    model_config = ConfigDict(extra="ignore")

    book_summary: str = ""
    style_guide: str = ""
    chapters: list[_LlmChapterDraft] = Field(default_factory=list)
    entities: list[_LlmEntityDraft] = Field(default_factory=list)


def _coerce_str(value: Any) -> str:
    return value if isinstance(value, str) else ""


def _parse_llm_draft(raw: dict[str, Any]) -> _LlmBookMemoryDraft:
    """Parse raw LLM JSON defensively, coalescing nulls and skipping malformed items."""
    chapters: list[_LlmChapterDraft] = []
    raw_chapters = raw.get("chapters")
    if isinstance(raw_chapters, list):
        for item in raw_chapters:
            if not isinstance(item, dict):
                continue
            sec_id = _coerce_str(item.get("section_id")).strip()
            if not sec_id:
                continue
            raw_terms = item.get("key_terms")
            key_terms = (
                [t.strip() for t in raw_terms if isinstance(t, str) and t.strip()]
                if isinstance(raw_terms, list)
                else []
            )
            chapters.append(
                _LlmChapterDraft(
                    section_id=sec_id,
                    summary=_coerce_str(item.get("summary")),
                    key_terms=key_terms,
                )
            )

    entities: list[_LlmEntityDraft] = []
    raw_entities = raw.get("entities")
    if isinstance(raw_entities, list):
        for item in raw_entities:
            if not isinstance(item, dict):
                continue
            src = _coerce_str(item.get("source")).strip()
            if not src:
                continue
            entities.append(
                _LlmEntityDraft(
                    source=src,
                    target=_coerce_str(item.get("target")),
                    category=_coerce_str(item.get("category")) or "term",
                    notes=_coerce_str(item.get("notes")),
                )
            )

    return _LlmBookMemoryDraft(
        book_summary=_coerce_str(raw.get("book_summary")),
        style_guide=_coerce_str(raw.get("style_guide")),
        chapters=chapters,
        entities=entities,
    )


def _collapse_ws(text: str) -> str:
    return _WS_RE.sub(" ", text).strip()


def _truncate_clean(text: str, limit: int) -> str:
    clean = _collapse_ws(text)
    if len(clean) <= limit:
        return clean
    cut = clean[: max(1, limit - 1)].rsplit(" ", 1)[0]
    if len(cut) < limit // 2:
        cut = clean[: max(1, limit - 1)]
    return f"{cut}…"


def _mine_terms_from_blocks(
    blocks: Sequence[Block],
    *,
    min_occurrences: int = 2,
    limit: int = 40,
) -> list[tuple[str, int]]:
    counts: dict[str, int] = {}
    canonical: dict[str, str] = {}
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
            if len(term) < 2 or key in _ENTITY_STOPWORDS or term.isdigit():
                continue
            counts[key] = counts.get(key, 0) + 1
            canonical.setdefault(key, term)
    ranked = sorted(
        ((canonical[k], cnt) for k, cnt in counts.items() if cnt >= min_occurrences),
        key=lambda pair: (-pair[1], -len(pair[0]), pair[0].lower()),
    )
    return ranked[:limit]


def _group_blocks_by_section(doc: Document) -> dict[str, list[Block]]:
    by_sec: dict[str, list[Block]] = {}
    for blk in doc.blocks:
        by_sec.setdefault(blk.section_id, []).append(blk)
    return by_sec


def _section_title_map(doc: Document) -> list[tuple[str, str]]:
    """Return ordered ``(section_id, title)`` pairs for the document."""
    if doc.sections:
        return [(s.section_id, s.title or s.section_id) for s in doc.sections]
    seen: list[tuple[str, str]] = []
    seen_ids: set[str] = set()
    for blk in doc.blocks:
        if blk.section_id not in seen_ids:
            seen_ids.add(blk.section_id)
            title = blk.payload.text if isinstance(blk.payload, HeadingPayload) else blk.section_id
            seen.append((blk.section_id, title))
    return seen


def _select_digest_sections(
    doc: Document, limit: int = _MAX_DIGEST_SECTIONS
) -> list[tuple[str, str]]:
    """Prefer top-level chapters before evenly sampling subsections up to ``limit``."""
    ordered = _section_title_map(doc)
    if len(ordered) <= limit:
        return ordered
    if doc.sections:
        top_level = [(s.section_id, s.title or s.section_id) for s in doc.sections if s.level <= 1]
        if 3 <= len(top_level) <= limit:
            return top_level
        if len(top_level) > limit:
            return _sample_sections(top_level, limit=limit)
    return _sample_sections(ordered, limit=limit)


def build_heuristic_book_memory(
    job_id: str,
    doc: Document,
    *,
    glossary: Sequence[GlossaryTerm] = (),
    max_entities: int = 40,
) -> BookMemoryRecord:
    """Build a deterministic zero-cost Tier 1 Book Memory right at job creation."""
    by_sec = _group_blocks_by_section(doc)
    ordered_sections = _section_title_map(doc)

    # Opening prose excerpt for whole-book brief
    lead_paras = [
        b.source_text.strip()
        for b in doc.translatable_blocks
        if isinstance(b.payload, ParagraphPayload) and len(b.source_text.strip()) >= 20
    ][:2]
    lead_excerpt = _truncate_clean(" ".join(lead_paras), 380) if lead_paras else ""
    sec_count = len(ordered_sections)
    blk_count = len(doc.translatable_blocks)
    header_brief = f"{doc.title} ({sec_count} section(s), {blk_count} translatable block(s))."
    book_summary = f"{header_brief} {lead_excerpt}".strip() if lead_excerpt else header_brief

    chapters: list[ChapterMemory] = []
    for sec_id, title in ordered_sections:
        sec_blocks = [b for b in by_sec.get(sec_id, []) if b.translatable]
        sec_paras = [
            b.source_text.strip()
            for b in sec_blocks
            if isinstance(b.payload, ParagraphPayload) and b.source_text.strip()
        ][:2]
        sec_summary = _truncate_clean(" ".join(sec_paras), 220) if sec_paras else title
        sec_terms = tuple(
            term for term, _cnt in _mine_terms_from_blocks(sec_blocks, min_occurrences=1, limit=6)
        )
        chapters.append(
            ChapterMemory(
                section_id=sec_id,
                title=title,
                summary=sec_summary,
                key_terms=sec_terms,
            )
        )

    # Seed entity ledger from existing glossary terms appearing in the document + mined candidates
    full_lower = "\n".join(b.source_text for b in doc.translatable_blocks).lower()
    entities_by_key: dict[str, EntityEntry] = {}
    for g in glossary:
        src = g.source_term.strip()
        trg = g.target_term.strip()
        if not src or not trg:
            continue
        cnt = full_lower.count(src.lower())
        if cnt > 0 or g.scope == job_id:
            entities_by_key[src.lower()] = EntityEntry(
                source=src,
                target=trg,
                category="term",
                notes=g.notes.strip(),
                locked=bool(g.strict),
                occurrences=max(1, cnt),
            )

    min_occ = 2 if len(doc.translatable_blocks) >= 6 else 1
    for term, cnt in _mine_terms_from_blocks(
        doc.translatable_blocks, min_occurrences=min_occ, limit=max_entities
    ):
        key = term.lower()
        if key in entities_by_key:
            prev = entities_by_key[key]
            entities_by_key[key] = prev.model_copy(
                update={"occurrences": max(prev.occurrences, cnt)}
            )
            continue
        cat: EntityCategory = "symbol" if term.isupper() and len(term) <= 8 else "term"
        entities_by_key[key] = EntityEntry(
            source=term,
            target="",
            category=cat,
            notes="",
            locked=False,
            occurrences=cnt,
        )

    ordered_entities = tuple(
        sorted(
            entities_by_key.values(),
            key=lambda e: (-int(e.locked), -e.occurrences, e.source.lower()),
        )[:max_entities]
    )
    return BookMemoryRecord(
        job_id=job_id,
        book_summary=book_summary,
        style_guide="",
        chapters=tuple(chapters),
        entities=ordered_entities,
        source="heuristic",
        revision=0,
    )


def _sample_sections(
    sections: list[tuple[str, str]],
    *,
    limit: int = _MAX_DIGEST_SECTIONS,
) -> list[tuple[str, str]]:
    """Select up to ``limit`` evenly spaced sections, always preserving first and last."""
    if len(sections) <= limit:
        return sections
    if limit <= 1:
        return sections[:1]
    last_idx = len(sections) - 1
    indices = [round(i * last_idx / (limit - 1)) for i in range(limit)]
    return [sections[idx] for idx in dict.fromkeys(indices)]


def build_prescan_digest(
    doc: Document,
    *,
    existing_memory: BookMemoryRecord | None = None,
    glossary: Sequence[GlossaryTerm] = (),
    max_chars: int = 12000,
) -> dict[str, Any]:
    """Compress the entire document into a proportional multi-chapter digest for LLM pre-scan."""
    by_sec = _group_blocks_by_section(doc)
    ordered_sections = _section_title_map(doc)
    sampled_sections = _select_digest_sections(doc, limit=_MAX_DIGEST_SECTIONS)
    n_secs = max(1, len(sampled_sections))

    existing_ch_map = {
        c.section_id: c for c in (existing_memory.chapters if existing_memory else ())
    }
    candidates: list[str] = []
    if existing_memory is not None:
        candidates.extend(e.source for e in existing_memory.entities if e.source.strip())
    else:
        candidates.extend(
            term for term, _ in _mine_terms_from_blocks(doc.translatable_blocks, min_occurrences=1)
        )
    deduped_candidates = list(dict.fromkeys(candidates))[:30]

    valid_glossary = [g for g in glossary if g.source_term.strip() and g.target_term.strip()][:40]
    locked_glossary: list[dict[str, Any]] = [
        {"source": g.source_term, "target": g.target_term, "strict": g.strict}
        for g in valid_glossary
    ]

    key_term_cap = 3 if n_secs > 30 else 6
    meta_overhead = (
        280
        + len(doc.title)
        + sum(len(t) + 4 for t in deduped_candidates)
        + sum(len(g.source_term) + len(g.target_term) + 42 for g in valid_glossary)
    )
    section_overhead = sum(
        len(sec_id)
        + len(title)
        + 68
        + sum(
            len(t) + 4
            for t in (
                existing_ch_map[sec_id].key_terms[:key_term_cap]
                if sec_id in existing_ch_map
                else ()
            )
        )
        for sec_id, title in sampled_sections
    )
    available_for_excerpts = max(0, max_chars - meta_overhead - section_overhead)
    per_sec_budget = min(1400, available_for_excerpts // n_secs)

    sections_payload: list[dict[str, Any]] = []
    for sec_id, title in sampled_sections:
        sec_blocks = [
            b
            for b in by_sec.get(sec_id, [])
            if b.translatable
            and not isinstance(b.payload, HeadingPayload)
            and b.source_text.strip()
        ]
        excerpt = ""
        if per_sec_budget >= 24 and sec_blocks:
            # Sample opening + closing text proportionally so late-chapter concepts appear too
            if per_sec_budget >= 160:
                opening_budget = int(per_sec_budget * 0.7)
                closing_budget = per_sec_budget - opening_budget
            else:
                opening_budget = per_sec_budget
                closing_budget = 0
            opening_chunks: list[str] = []
            used = 0
            for blk in sec_blocks:
                piece = _collapse_ws(blk.source_text)
                if used + len(piece) > opening_budget:
                    remaining = opening_budget - used
                    if remaining >= 20:
                        opening_chunks.append(_truncate_clean(piece, remaining))
                    break
                opening_chunks.append(piece)
                used += len(piece) + 1

            closing_excerpt = ""
            if len(sec_blocks) >= 3 and closing_budget >= 60:
                tail = _collapse_ws(sec_blocks[-1].source_text)
                if tail not in opening_chunks:
                    closing_excerpt = _truncate_clean(tail, closing_budget)

            excerpt = " ".join(opening_chunks)
            if closing_excerpt:
                excerpt = f"{excerpt} [...] {closing_excerpt}".strip()

        key_terms = (
            list(existing_ch_map[sec_id].key_terms[:key_term_cap])
            if sec_id in existing_ch_map
            else []
        )
        sections_payload.append(
            {
                "section_id": sec_id,
                "title": title,
                "excerpt": excerpt,
                "key_terms": key_terms,
            }
        )

    return {
        "title": doc.title,
        "source_format": doc.source_format,
        "section_count": len(ordered_sections),
        "translatable_blocks": len(doc.translatable_blocks),
        "sections": sections_payload,
        "candidate_terms": deduped_candidates,
        "existing_glossary": locked_glossary,
    }


def _coerce_category(raw: str) -> EntityCategory:
    low = raw.strip().lower()
    if low in _VALID_CATEGORIES:
        return low  # type: ignore[return-value]
    return "term"


def merge_book_memory(
    *,
    job_id: str,
    doc: Document,
    existing: BookMemoryRecord | None,
    raw_llm_output: dict[str, Any],
    glossary: Sequence[GlossaryTerm] = (),
    source: BookMemorySource = "llm",
) -> BookMemoryRecord:
    """Validate and merge LLM/Agent Book Memory with existing locked entities and sections."""
    draft = _parse_llm_draft(raw_llm_output)
    ordered_sections = _section_title_map(doc)
    existing_ch = {c.section_id: c for c in (existing.chapters if existing else ())}
    draft_ch = {c.section_id: c for c in draft.chapters if c.section_id.strip()}

    merged_chapters: list[ChapterMemory] = []
    for sec_id, title in ordered_sections:
        d_ch = draft_ch.get(sec_id)
        e_ch = existing_ch.get(sec_id)
        summary = sanitize_xml_text(
            (d_ch.summary if d_ch else "") or (e_ch.summary if e_ch else "")
        ).strip()
        raw_terms = (
            d_ch.key_terms if d_ch and d_ch.key_terms else list(e_ch.key_terms if e_ch else ())
        )
        clean_terms = tuple(
            dict.fromkeys(sanitize_xml_text(t).strip() for t in raw_terms if t and t.strip())
        )[:8]
        merged_chapters.append(
            ChapterMemory(
                section_id=sec_id,
                title=title,
                summary=summary or title,
                key_terms=clean_terms,
            )
        )

    # Merge entities: locked entries and strict glossary terms always retain their mandated target.
    merged_entities: dict[str, EntityEntry] = {}
    if existing is not None:
        for ent in existing.entities:
            if ent.source.strip():
                merged_entities[ent.source.strip().lower()] = ent

    strict_glossary: dict[str, GlossaryTerm] = {
        g.source_term.strip().lower(): g
        for g in glossary
        if g.source_term.strip() and g.target_term.strip()
    }

    for item in draft.entities:
        src_clean = sanitize_xml_text(item.source).strip()
        trg_clean = sanitize_xml_text(item.target).strip()
        notes_clean = sanitize_xml_text(item.notes).strip()
        if not src_clean:
            continue
        key = src_clean.lower()
        prev = merged_entities.get(key)
        g_match = strict_glossary.get(key)
        if g_match is not None and g_match.strict:
            merged_entities[key] = EntityEntry(
                source=g_match.source_term.strip(),
                target=g_match.target_term.strip(),
                category=_coerce_category(item.category),
                notes=g_match.notes.strip() or notes_clean,
                locked=True,
                occurrences=prev.occurrences if prev else 1,
            )
            continue
        if prev is not None and prev.locked:
            merged_entities[key] = prev.model_copy(update={"notes": prev.notes or notes_clean})
            continue
        merged_entities[key] = EntityEntry(
            source=prev.source if prev else src_clean,
            target=trg_clean or (prev.target if prev else ""),
            category=_coerce_category(item.category),
            notes=notes_clean or (prev.notes if prev else ""),
            locked=bool(prev.locked) if prev else False,
            occurrences=prev.occurrences if prev else 1,
        )

    ordered_entities = tuple(
        sorted(
            merged_entities.values(),
            key=lambda e: (-int(e.locked), -int(bool(e.target)), -e.occurrences, e.source.lower()),
        )[:60]
    )

    book_summary = sanitize_xml_text(draft.book_summary).strip() or (
        existing.book_summary if existing else ""
    )
    style_guide = sanitize_xml_text(draft.style_guide).strip() or (
        existing.style_guide if existing else ""
    )
    return BookMemoryRecord(
        job_id=job_id,
        book_summary=book_summary,
        style_guide=style_guide,
        chapters=tuple(merged_chapters),
        entities=ordered_entities,
        source=source,
        revision=existing.revision if existing else 0,
    )


async def prescan_book_memory_with_llm(
    *,
    job_id: str,
    doc: Document,
    target_lang: str,
    profile: str,
    llm_client: Any,
    existing: BookMemoryRecord | None = None,
    glossary: Sequence[GlossaryTerm] = (),
) -> BookMemoryRecord:
    """Upgrade ``existing`` Book Memory with a single structured LLM pre-scan (fails open)."""
    base = existing or build_heuristic_book_memory(job_id, doc, glossary=glossary)
    analyzer = getattr(llm_client, "analyze_book_memory", None)
    if analyzer is None or not callable(analyzer):
        return base
    digest = build_prescan_digest(doc, existing_memory=base, glossary=glossary)
    try:
        raw = await analyzer(target_lang=target_lang, profile=profile, digest=digest)
        if not isinstance(raw, dict):
            return base
        return merge_book_memory(
            job_id=job_id,
            doc=doc,
            existing=base,
            raw_llm_output=raw,
            glossary=glossary,
            source="llm",
        )
    except Exception as exc:  # noqa: BLE001 - pre-scan is an enhancer and must never block translation
        logger.warning("Book Memory LLM pre-scan failed for %s (using heuristic): %s", job_id, exc)
        return base


__all__ = [
    "build_heuristic_book_memory",
    "build_prescan_digest",
    "merge_book_memory",
    "prescan_book_memory_with_llm",
]
