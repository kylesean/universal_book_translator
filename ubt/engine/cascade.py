"""Adaptive 3-Tier Fast/Strong Model Cascade Engine for UBT v3.

Pipeline flow (minimizes GPU swaps on local gateways like ``llama-swap``):
1. **Stage A (Fast Model)**: Translate 100% of blocks at high throughput (e.g.
   4B local model @ 600+ chars/s or cloud Flash model) + Layer 0 QE risk scan.
2. **Candidate Selection**: Prioritize (a) remaining gate-failed ``needs_review``
   blocks, (b) Title / Level 1-2 Headings / TOC blocks (highest reader-visibility
   surfaces), and (c) the riskiest QE blocks below ``qe_threshold`` up to
   ``max_fraction`` of the document.
3. **Stage B (Strong Model, 1 single batch / 1 GPU swap)**: Escalate ONLY those
   selected blocks to the stronger reasoning/editorial model (e.g. local 27B
   ternary or cloud Pro/Flagship) using MQM Critique & Revise with Book Memory,
   Glossary, and QE error hints. Accept only revisions that pass hard gates.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict

from ubt.core.toc import is_toc_block
from ubt.store.models import BlockRecord, BookMemoryRecord, GlossaryTerm, QeScoreRecord

logger = logging.getLogger(__name__)


class CascadeReport(BaseModel):
    """Telemetry summary produced by Stage B strong-model cascade escalation."""

    model_config = ConfigDict(frozen=True)

    enabled: bool = False
    strong_model: str = ""
    candidates_selected: int = 0
    revised_count: int = 0
    accepted_count: int = 0
    failed_count: int = 0
    avg_qe_before: float = 0.0
    avg_qe_after: float = 0.0
    escalated_block_ids: tuple[str, ...] = ()


def select_cascade_candidates(
    blocks: Sequence[BlockRecord],
    qe_by_block: dict[str, QeScoreRecord],
    *,
    qe_threshold: float = 0.80,
    max_fraction: float = 0.08,
    min_blocks: int = 5,
    max_blocks_hard_cap: int = 60,
    include_toc_and_headings: bool = True,
) -> list[tuple[BlockRecord, str]]:
    """Select the highest-leverage blocks for strong-model escalation.

    Returns ordered ``[(block, reason)]`` tuples without duplicates.
    """
    translatable = [b for b in blocks if b.translatable and b.source_text.strip()]
    if not translatable:
        return []

    budget = min(
        max_blocks_hard_cap,
        max(min_blocks, int(round(len(translatable) * max(0.0, max_fraction)))),
    )
    selected: list[tuple[BlockRecord, str]] = []
    seen: set[str] = set()

    def _add(blk: BlockRecord, reason: str) -> bool:
        if blk.block_id in seen or len(selected) >= budget:
            return False
        seen.add(blk.block_id)
        selected.append((blk, reason))
        return True

    # Priority 1: Remaining hard-gate failures (`needs_review`)
    for blk in translatable:
        if blk.status == "needs_review":
            _add(blk, "gate_needs_review")

    # Priority 2: Title, Table of Contents blocks, and major section headings
    if include_toc_and_headings:
        # Cap heading/TOC share to at most half the budget (min 4) so riskiest prose still gets slots
        heading_cap = min(budget, max(4, budget // 2))
        heading_added = 0
        for blk in translatable:
            if heading_added >= heading_cap:
                break
            if (
                is_toc_block(blk.source_text)
                and _add(blk, "toc_polish")
                or (
                    blk.block_type == "heading"
                    and len(blk.source_text.strip()) >= 4
                    and _add(blk, "heading_polish")
                )
            ):
                heading_added += 1

    # Priority 3: Riskiest Layer-0/Layer-1 QE blocks below threshold
    risk_ranked: list[tuple[float, BlockRecord]] = []
    for blk in translatable:
        if blk.block_id in seen or not (blk.translated_text or "").strip():
            continue
        q = qe_by_block.get(blk.block_id)
        if q is not None and q.score < qe_threshold:
            risk_ranked.append((q.score, blk))
    risk_ranked.sort(key=lambda item: (item[0], item[1].seq))
    for score, blk in risk_ranked:
        _add(blk, f"low_qe({score:.2f})")

    return selected


async def run_cascade_escalation(
    *,
    job_id: str,
    target_lang: str,
    profile: str,
    strong_client: Any,
    strong_model_name: str,
    candidates: Sequence[tuple[BlockRecord, str]],
    qe_by_block: dict[str, QeScoreRecord],
    book_memory: BookMemoryRecord | None,
    glossary: Sequence[GlossaryTerm],
    apply_edit_fn: Callable[[str, str, int], Awaitable[tuple[bool, int]]],
    concurrency: int = 1,
    avg_qe_before: float = 0.0,
) -> CascadeReport:
    """Escalate selected blocks to ``strong_client`` using MQM Critique & Revise."""
    if not candidates:
        return CascadeReport(
            enabled=True,
            strong_model=strong_model_name,
            avg_qe_before=avg_qe_before,
            avg_qe_after=avg_qe_before,
        )

    glossary_hints: list[str] = [
        f"{g.source_term} -> {g.target_term}"
        for g in glossary
        if g.source_term.strip() and g.target_term.strip()
    ]
    if book_memory is not None:
        for ent in book_memory.entities:
            if ent.source.strip() and ent.target.strip():
                glossary_hints.append(f"{ent.source} -> {ent.target}")
    glossary_hints = list(dict.fromkeys(glossary_hints))[:30]

    book_summary = book_memory.book_summary if book_memory else ""
    style_guide = book_memory.style_guide if book_memory else ""

    sem = asyncio.Semaphore(max(1, concurrency))
    revised_count = 0
    accepted_count = 0
    failed_count = 0
    escalated_ids: list[str] = []
    lock = asyncio.Lock()

    async def _refine_one(blk: BlockRecord, reason: str) -> None:
        nonlocal revised_count, accepted_count, failed_count
        current_trg = (blk.translated_text or "").strip()
        q = qe_by_block.get(blk.block_id)
        known_issues: list[str] = [f"escalation_reason: {reason}"]
        if q is not None:
            for sp in q.error_spans[:6]:
                known_issues.append(f"[{sp.severity}/{sp.category}] {sp.note}: {sp.text!r}")

        async with sem:
            try:
                if hasattr(strong_client, "critique_and_revise_block") and current_trg:
                    raw = await strong_client.critique_and_revise_block(
                        source_text=blk.source_text,
                        translated_text=current_trg,
                        target_lang=target_lang,
                        profile=profile,
                        book_summary=book_summary,
                        style_guide=style_guide,
                        glossary_hints=glossary_hints,
                        known_issues=known_issues,
                    )
                    candidate_text = str(raw.get("revised_translation") or "").strip()
                else:
                    # Fallback for clients implementing only translate_batch
                    res = await strong_client.translate_batch(
                        system_prefix=(
                            f"You are an expert publishing-house translator into {target_lang} "
                            f"(style: {profile}). Preserve all <bN>/{'{vN}'} placeholders, math, "
                            "citations, and explicit line breaks verbatim."
                        ),
                        blocks=[(blk.block_id, blk.source_text)],
                        repair_feedback={blk.block_id: known_issues},
                    )
                    candidate_text = str(res.get(blk.block_id) or "").strip()
            except Exception as exc:  # noqa: BLE001 - isolate single-block strong-model failure
                logger.warning(
                    "Cascade escalation failed for %s (%s): %s", blk.block_id, job_id, exc
                )
                async with lock:
                    failed_count += 1
                return

        if not candidate_text or candidate_text == current_trg:
            return

        passed, _new_rev = await apply_edit_fn(blk.block_id, candidate_text, blk.revision)
        async with lock:
            revised_count += 1
            if passed:
                accepted_count += 1
                escalated_ids.append(blk.block_id)

    await asyncio.gather(*(_refine_one(blk, reason) for blk, reason in candidates))

    return CascadeReport(
        enabled=True,
        strong_model=strong_model_name,
        candidates_selected=len(candidates),
        revised_count=revised_count,
        accepted_count=accepted_count,
        failed_count=failed_count,
        avg_qe_before=avg_qe_before,
        avg_qe_after=avg_qe_before,
        escalated_block_ids=tuple(escalated_ids),
    )


__all__ = ["CascadeReport", "run_cascade_escalation", "select_cascade_candidates"]
