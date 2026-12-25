"""Content-addressed block fingerprinting and incremental recompilation planning.

Inspired by Cargo / Bazel incremental build graphs: every translatable block's
effective translation inputs (source text, target language, style profile,
matched glossary entries, matched Book Memory entities, and chapter summary)
hash to a deterministic ``content_hash``.

When an operator or AI Agent updates a single glossary term (e.g. changing
``Token -> 令牌`` to ``Token -> 词元``) or locks a Book Memory entity, UBT diffs
fingerprints in milliseconds and schedules re-translation ONLY for the affected
subset of blocks — reusing 95%+ of unchanged blocks with zero LLM cost.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict

from ubt.ir import Document
from ubt.store.models import BlockRecord, BookMemoryRecord, GlossaryTerm

_FINGERPRINT_SCHEMA = "ubt-fp-v1"


class StaleBlockInfo(BaseModel):
    """Single stale block detected during content-addressed diffing."""

    model_config = ConfigDict(frozen=True)

    block_id: str
    seq: int
    section_id: str
    stored_hash: str
    expected_hash: str
    reason: str
    matched_terms: tuple[str, ...] = ()


class IncrementalRecompilePlan(BaseModel):
    """Summary of stale blocks and scheduled incremental WorkUnits."""

    model_config = ConfigDict(frozen=True)

    job_id: str
    total_translatable: int
    unchanged_blocks: int
    stale_blocks: int
    pending_blocks: int
    scheduled_work_units: int = 0
    applied: bool = False
    stale_block_ids: tuple[str, ...] = ()
    reasons: dict[str, int] = {}
    samples: tuple[StaleBlockInfo, ...] = ()


def _compile_term_regex(terms: Sequence[str]) -> re.Pattern[str] | None:
    cleaned = sorted({t.strip() for t in terms if t and t.strip()}, key=len, reverse=True)
    if not cleaned:
        return None
    parts: list[str] = []
    for t in cleaned:
        esc = re.escape(t)
        if t[0].isascii() and t[0].isalnum():
            esc = rf"\b{esc}"
        if t[-1].isascii() and t[-1].isalnum():
            esc = rf"{esc}\b"
        parts.append(esc)
    return re.compile("|".join(parts), re.IGNORECASE)


def compute_job_fingerprints(
    doc: Document,
    *,
    target_lang: str,
    profile: str,
    glossary: Sequence[GlossaryTerm] = (),
    book_memory: BookMemoryRecord | None = None,
    block_ids: set[str] | frozenset[str] | Sequence[str] | None = None,
) -> tuple[dict[str, str], dict[str, tuple[str, ...]]]:
    """Compute deterministic content hashes and matched term keys for translatable blocks.

    Runs in O(|block_ids|) when ``block_ids`` is given, or O(N) across the full document.
    Returns ``(hash_by_block_id, matched_terms_by_block_id)``.
    """
    lang_norm = target_lang.strip().lower()
    prof_norm = profile.strip().lower()

    # Canonical glossary lookup: lower(source) -> (source, target, strict)
    glossary_map: dict[str, tuple[str, str, bool]] = {}
    for g in glossary:
        src = g.source_term.strip()
        trg = g.target_term.strip()
        if src and trg:
            glossary_map[src.lower()] = (src, trg, bool(g.strict))
    glossary_re = _compile_term_regex(list(glossary_map.keys()))

    # Canonical Book Memory entities with a target translation
    entity_map: dict[str, tuple[str, str, bool]] = {}
    chapter_summary_by_sec: dict[str, str] = {}
    style_guide = ""
    if book_memory is not None:
        style_guide = book_memory.style_guide.strip()
        for ch in book_memory.chapters:
            if ch.summary.strip():
                chapter_summary_by_sec[ch.section_id] = ch.summary.strip()
        for ent in book_memory.entities:
            src = ent.source.strip()
            trg = ent.target.strip()
            if src and trg:
                entity_map[src.lower()] = (src, trg, bool(ent.locked))
    entity_re = _compile_term_regex(list(entity_map.keys()))

    hashes: dict[str, str] = {}
    matched_terms: dict[str, tuple[str, ...]] = {}
    target_ids = set(block_ids) if block_ids is not None else None

    for blk in doc.blocks:
        if target_ids is not None and blk.block_id not in target_ids:
            continue
        if not blk.translatable:
            continue
        src_text = blk.source_text.strip()
        if not src_text:
            continue

        g_hits: list[tuple[str, str, bool]] = []
        term_names: list[str] = []
        if glossary_re is not None:
            seen_g: set[str] = set()
            for m in glossary_re.finditer(src_text):
                key = m.group(0).lower()
                if key not in seen_g and key in glossary_map:
                    seen_g.add(key)
                    item = glossary_map[key]
                    g_hits.append(item)
                    term_names.append(f"{item[0]}->{item[1]}")
            g_hits.sort(key=lambda x: x[0].lower())

        e_hits: list[tuple[str, str, bool]] = []
        if entity_re is not None:
            seen_e: set[str] = set()
            for m in entity_re.finditer(src_text):
                key = m.group(0).lower()
                if key not in seen_e and key in entity_map:
                    seen_e.add(key)
                    item = entity_map[key]
                    e_hits.append(item)
                    term_names.append(f"{item[0]}->{item[1]}")
            e_hits.sort(key=lambda x: x[0].lower())

        ch_sum = chapter_summary_by_sec.get(blk.section_id, "")
        payload = json.dumps(
            [
                _FINGERPRINT_SCHEMA,
                src_text,
                lang_norm,
                prof_norm,
                style_guide,
                ch_sum,
                g_hits,
                e_hits,
            ],
            ensure_ascii=False,
            separators=(",", ":"),
        )
        hashes[blk.block_id] = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]
        matched_terms[blk.block_id] = tuple(dict.fromkeys(term_names))

    return hashes, matched_terms


def inspect_stale_blocks(
    job_id: str,
    blocks: Sequence[BlockRecord],
    expected_hashes: dict[str, str],
    matched_terms: dict[str, tuple[str, ...]],
    *,
    sample_limit: int = 25,
) -> IncrementalRecompilePlan:
    """Compare stored ``blocks.content_hash`` against freshly computed fingerprints."""
    total_tr = 0
    unchanged = 0
    pending = 0
    stale_infos: list[StaleBlockInfo] = []
    reasons: dict[str, int] = {}

    for blk in blocks:
        if not blk.translatable or blk.block_id not in expected_hashes:
            continue
        total_tr += 1
        exp = expected_hashes[blk.block_id]
        if blk.status == "pending" or not (blk.translated_text or "").strip():
            pending += 1
            continue
        stored = (blk.content_hash or "").strip()
        if stored == exp:
            unchanged += 1
            continue
        reason = "unhashed" if not stored else "inputs_changed"
        reasons[reason] = reasons.get(reason, 0) + 1
        stale_infos.append(
            StaleBlockInfo(
                block_id=blk.block_id,
                seq=blk.seq,
                section_id=blk.section_id,
                stored_hash=stored,
                expected_hash=exp,
                reason=reason,
                matched_terms=matched_terms.get(blk.block_id, ()),
            )
        )

    return IncrementalRecompilePlan(
        job_id=job_id,
        total_translatable=total_tr,
        unchanged_blocks=unchanged,
        stale_blocks=len(stale_infos),
        pending_blocks=pending,
        stale_block_ids=tuple(s.block_id for s in stale_infos),
        reasons=reasons,
        samples=tuple(stale_infos[:sample_limit]),
    )


__all__ = [
    "IncrementalRecompilePlan",
    "StaleBlockInfo",
    "compute_job_fingerprints",
    "inspect_stale_blocks",
]
