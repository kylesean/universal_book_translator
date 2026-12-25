"""Modular QE scoring, single-block AI refine, gate re-verification, and glossary mining service."""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Callable, Sequence
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from ubt.engine.qe import (
    DEFAULT_COMETKIWI_MODEL,
    DEFAULT_METRICX_MODEL,
    DEFAULT_XCOMET_MODEL,
    build_qe_scoring_context,
    parse_llm_critique_result,
    score_block_heuristic,
    score_blocks_comet,
    score_blocks_metricx,
)
from ubt.gates import GateFinding, verify_block
from ubt.ir import Block
from ubt.store import (
    BlockRecord,
    BlockState,
    BookMemoryRecord,
    GateResultRecord,
    JobSummary,
    QeScoreRecord,
    QeSummary,
    SqliteJobStore,
)

logger = logging.getLogger(__name__)


class BlockRefineResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    job_id: str
    block_id: str
    qe_score: QeScoreRecord
    revised_translation: str
    applied: bool = False
    block: BlockRecord | None = None


class GlossaryCandidate(BaseModel):
    model_config = ConfigDict(frozen=True)

    term: str
    occurrences: int
    sample_block_id: str


_GLOSSARY_STOPWORDS = frozenset(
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


def run_score_job_qe_heuristic(
    store: SqliteJobStore, job_id: str, *, emit_event: bool = True
) -> QeSummary:
    """Run fast zero-dependency Layer 0 QE scoring over all translated blocks."""
    job = store.get_job(job_id)
    if job is None:
        raise KeyError(f"Job not found: {job_id}")
    blocks = store.list_blocks(job_id)
    glossary = store.list_glossary_terms(scope=job_id)
    mem = store.get_book_memory(job_id)
    entities = mem.entities if mem is not None else ()
    issues_by_block: dict[str, list[GateResultRecord]] = {}
    for iss in store.list_gate_results(job_id, only_failed=True):
        if iss.block_id:
            issues_by_block.setdefault(iss.block_id, []).append(iss)

    qe_ctx = build_qe_scoring_context(glossary, entities)
    records: list[QeScoreRecord] = []
    for blk in blocks:
        if not blk.translatable or not (blk.translated_text or "").strip():
            continue
        records.append(
            score_block_heuristic(
                job_id=job_id,
                block=blk,
                target_lang=job.target_lang,
                gate_issues=issues_by_block.get(blk.block_id, ()),
                context=qe_ctx,
            )
        )
    if records:
        store.upsert_qe_scores_batch(job_id, records, emit_event=emit_event)
    return store.get_qe_summary(job_id)


async def run_score_job_qe(
    store: SqliteJobStore,
    get_book_memory_fn: Callable[[str], BookMemoryRecord],
    job_id: str,
    *,
    backend: Literal[
        "auto", "heuristic", "metricx", "cometkiwi", "xcomet", "llm_critique", "hybrid"
    ] = "auto",
    model_name: str | None = None,
    llm_client: Any | None = None,
    critique_top_k: int = 5,
) -> QeSummary:
    """Run tiered QE scoring (Layer 0 signals, optional Layer 1 neural, optional Layer 2 LLM)."""
    job = await store.run(store.get_job, job_id)
    if job is None:
        raise KeyError(f"Job not found: {job_id}")

    if backend in {"auto", "heuristic"}:
        return await store.run(run_score_job_qe_heuristic, store, job_id, emit_event=True)

    blocks = await store.run(store.list_blocks, job_id)
    if backend == "metricx":
        chosen_model = model_name or DEFAULT_METRICX_MODEL
        scores = await asyncio.to_thread(
            score_blocks_metricx,
            job_id=job_id,
            blocks=blocks,
            model_name=chosen_model,
        )
        await store.run(store.upsert_qe_scores_batch, job_id, scores)
        return await store.run(store.get_qe_summary, job_id)

    if backend in {"cometkiwi", "xcomet"}:
        chosen_model = model_name or (
            DEFAULT_XCOMET_MODEL if backend == "xcomet" else DEFAULT_COMETKIWI_MODEL
        )
        scores = await asyncio.to_thread(
            score_blocks_comet,
            job_id=job_id,
            blocks=blocks,
            backend=backend,
            model_name=chosen_model,
        )
        await store.run(store.upsert_qe_scores_batch, job_id, scores)
        return await store.run(store.get_qe_summary, job_id)

    # Layer 2: hybrid / llm_critique — first rank with Layer 0, then critique Top-K riskiest
    await store.run(run_score_job_qe_heuristic, store, job_id, emit_event=False)
    critique_fn = getattr(llm_client, "critique_and_revise_block", None)
    if critique_fn is None or not callable(critique_fn):
        return await store.run(store.get_qe_summary, job_id)

    top_k = max(1, min(int(critique_top_k), 30))
    ranked = await store.run(store.list_qe_scores, job_id, sort_by_risk=True, limit=top_k)
    block_map = {b.block_id: b for b in blocks}
    glossary = await store.run(store.list_glossary_terms, scope=job_id)
    mem = await store.run(get_book_memory_fn, job_id)
    issues_by_block: dict[str, list[str]] = {}
    for iss in await store.run(store.list_gate_results, job_id, only_failed=True):
        if iss.block_id:
            issues_by_block.setdefault(iss.block_id, []).append(iss.message)

    glossary_hints = [
        f"{g.source_term} -> {g.target_term}"
        for g in glossary
        if g.source_term.strip() and g.target_term.strip()
    ]
    for ent in mem.entities:
        if ent.source.strip() and ent.target.strip():
            glossary_hints.append(f"{ent.source} -> {ent.target}")

    sem = asyncio.Semaphore(4)
    critiqued: list[QeScoreRecord] = []
    client_model = str(getattr(llm_client, "_model", None) or "llm-critique")
    target_backend: Literal["llm_critique", "hybrid"] = (
        "hybrid" if backend == "hybrid" else "llm_critique"
    )

    async def _critique_one(item: QeScoreRecord) -> None:
        blk = block_map.get(item.block_id)
        if blk is None or not (blk.translated_text or "").strip():
            return
        known = list(issues_by_block.get(blk.block_id, ()))
        if item.summary and item.risk_score > 0.0:
            known.append(item.summary)
        async with sem:
            try:
                raw = await critique_fn(
                    source_text=blk.source_text,
                    translated_text=blk.translated_text or "",
                    target_lang=job.target_lang,
                    profile=job.profile,
                    book_summary=mem.book_summary,
                    style_guide=mem.style_guide,
                    glossary_hints=glossary_hints,
                    known_issues=known,
                )
                if isinstance(raw, dict):
                    rec, _rev = parse_llm_critique_result(
                        job_id=job_id,
                        block=blk,
                        raw=raw,
                        model_name=client_model,
                        backend=target_backend,
                    )
                    critiqued.append(rec)
            except Exception as exc:  # noqa: BLE001 - isolate single-block critique failure
                logger.warning("LLM QE critique failed on %s: %s", blk.block_id, exc)

    await asyncio.gather(*(_critique_one(item) for item in ranked))
    if critiqued:
        await store.run(store.upsert_qe_scores_batch, job_id, critiqued, emit_event=True)
    return await store.run(store.get_qe_summary, job_id)


async def run_refine_block(
    store: SqliteJobStore,
    get_book_memory_fn: Callable[[str], BookMemoryRecord],
    edit_block_fn: Callable[[str, str, str], Any],
    job_id: str,
    block_id: str,
    *,
    llm_client: Any,
    apply: bool = False,
) -> BlockRefineResult:
    """Run targeted LLM MQM critique + revision on one block (preview or apply)."""
    job = await store.run(store.get_job, job_id)
    blk = await store.run(store.get_block, job_id, block_id)
    if job is None or blk is None:
        raise KeyError(f"Block {block_id!r} not found in job {job_id!r}")
    if not blk.translatable:
        raise ValueError(f"Block {block_id!r} is non-translatable")

    critique_fn = getattr(llm_client, "critique_and_revise_block", None)
    if critique_fn is None or not callable(critique_fn):
        raise RuntimeError("Configured LLM client does not support critique_and_revise_block")

    glossary = await store.run(store.list_glossary_terms, scope=job_id)
    mem = await store.run(get_book_memory_fn, job_id)
    open_issues = await store.run(
        store.list_gate_results, job_id, block_id=block_id, only_failed=True
    )
    known = [iss.message for iss in open_issues]
    if blk.qe_summary and (blk.qe_score is None or blk.qe_score < 0.9):
        known.append(blk.qe_summary)
    glossary_hints = [
        f"{g.source_term} -> {g.target_term}"
        for g in glossary
        if g.source_term.strip() and g.target_term.strip()
    ]
    for ent in mem.entities:
        if ent.source.strip() and ent.target.strip():
            glossary_hints.append(f"{ent.source} -> {ent.target}")

    raw = await critique_fn(
        source_text=blk.source_text,
        translated_text=blk.translated_text or "",
        target_lang=job.target_lang,
        profile=job.profile,
        book_summary=mem.book_summary,
        style_guide=mem.style_guide,
        glossary_hints=glossary_hints,
        known_issues=known,
    )
    client_model = str(getattr(llm_client, "_model", None) or "llm-critique")
    qe_rec, revised = parse_llm_critique_result(
        job_id=job_id,
        block=blk,
        raw=raw if isinstance(raw, dict) else {},
        model_name=client_model,
        backend="llm_critique",
    )

    if apply and revised.strip():
        edit_res = await store.run(edit_block_fn, job_id, block_id, revised)
        refreshed_qe = await store.run(store.get_qe_score, job_id, block_id) or qe_rec
        return BlockRefineResult(
            job_id=job_id,
            block_id=block_id,
            qe_score=refreshed_qe,
            revised_translation=revised,
            applied=True,
            block=edit_res.block,
        )

    await store.run(store.upsert_qe_scores_batch, job_id, [qe_rec], emit_event=False)
    refreshed_blk = await store.run(store.get_block, job_id, block_id)
    return BlockRefineResult(
        job_id=job_id,
        block_id=block_id,
        qe_score=qe_rec,
        revised_translation=revised,
        applied=False,
        block=refreshed_blk,
    )


def run_reverify_job(
    store: SqliteJobStore,
    sync_readiness_fn: Callable[[str], None],
    job_id: str,
) -> JobSummary:
    """Re-evaluate all translatable blocks against current hard-invariant gates."""
    job = store.get_job(job_id)
    doc = store.get_document(job_id)
    if job is None or doc is None:
        raise KeyError(f"Job not found: {job_id}")
    glossary = store.list_glossary_terms(scope=job_id)
    block_records = {b.block_id: b for b in store.list_blocks(job_id)}
    batch_updates: list[tuple[str, BlockState | None, int, list[GateResultRecord]]] = []
    for blk in doc.blocks:
        if not blk.translatable:
            continue
        brec = block_records.get(blk.block_id)
        cur_rev = brec.revision if brec is not None else 0
        trg = brec.translated_text if brec is not None else None
        if trg is None:
            missing_finding = GateFinding(
                gate="completeness_and_language",
                severity="critical",
                passed=False,
                message="Translation missing from submission",
                block_id=blk.block_id,
            )
            batch_updates.append(
                (
                    blk.block_id,
                    None,
                    cur_rev,
                    [
                        GateResultRecord(
                            job_id=job_id,
                            block_id=blk.block_id,
                            revision=cur_rev,
                            gate=missing_finding.gate,
                            severity=missing_finding.severity,
                            passed=False,
                            message=missing_finding.message,
                        )
                    ],
                )
            )
            continue
        rep = verify_block(blk, trg, target_lang=job.target_lang, glossary=glossary)
        new_status: BlockState = "verified" if rep.passed else "needs_review"
        batch_updates.append(
            (
                blk.block_id,
                new_status,
                cur_rev,
                [
                    GateResultRecord(
                        job_id=job_id,
                        block_id=blk.block_id,
                        revision=cur_rev,
                        gate=f.gate,
                        severity=f.severity,
                        passed=f.passed,
                        message=f.message,
                        evidence=f.evidence,
                    )
                    for f in rep.findings
                ],
            )
        )
    store.reverify_blocks_batch(job_id, batch_updates)
    sync_readiness_fn(job_id)
    summary = store.get_job_summary(job_id)
    assert summary is not None
    return summary


def mine_glossary_candidates(
    blocks: Sequence[Block],
    *,
    existing_lower: set[str],
    limit: int,
    min_occurrences: int,
) -> list[GlossaryCandidate]:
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
            if (
                len(term) < 2
                or key in existing_lower
                or key in _GLOSSARY_STOPWORDS
                or term.isdigit()
            ):
                continue
            counts[key] = counts.get(key, 0) + 1
            canonical.setdefault(key, term)
            first_block.setdefault(key, blk.block_id)

    ranked = sorted(
        (
            GlossaryCandidate(
                term=canonical[k],
                occurrences=cnt,
                sample_block_id=first_block[k],
            )
            for k, cnt in counts.items()
            if cnt >= min_occurrences
        ),
        key=lambda c: (-c.occurrences, -len(c.term), c.term.lower()),
    )
    return ranked[:limit]


def run_suggest_glossary_candidates(
    store: SqliteJobStore,
    job_id: str,
    *,
    limit: int = 30,
    min_occurrences: int = 2,
) -> list[GlossaryCandidate]:
    """Deterministically mine recurring technical terms/acronyms from the job AST."""
    doc = store.get_document(job_id)
    if doc is None:
        raise KeyError(f"Job not found: {job_id}")
    existing = {t.source_term.strip().lower() for t in store.list_glossary_terms(scope=job_id)}
    return mine_glossary_candidates(
        doc.translatable_blocks,
        existing_lower=existing,
        limit=max(1, min(limit, 100)),
        min_occurrences=max(1, min_occurrences),
    )


__all__ = [
    "BlockRefineResult",
    "GlossaryCandidate",
    "mine_glossary_candidates",
    "run_refine_block",
    "run_reverify_job",
    "run_score_job_qe",
    "run_score_job_qe_heuristic",
    "run_suggest_glossary_candidates",
]
