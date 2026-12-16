"""Stage 1: manifest registration and streaming chapter preprocessing.

The resume guards below protect one property: the ledger only holds what the run
that created it ingested. A resume with a different chapter window, page
selection or run identity would export a silently truncated book or re-grade
completed work under new knobs, so those mismatches fail fast. The rule they
share, stated once here: a *stored* value whose shape cannot be interpreted
(rows from an older build or an external ledger) counts as unknown and never
blocks a legitimate resume -- the guard only refuses a value it can compare and
has proved different.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import AsyncIterator, Sequence
from typing import Any

from ubt.core.cleaners.lnds_pruner import LNDSPageCleaner, dedup_duplicate_blocks
from ubt.core.cleaners.skip_rules import classify_skip
from ubt.core.cleaners.table_stitcher import stitch_multipage_tables
from ubt.core.engine.events import EventType, TranslationProgressEvent
from ubt.core.engine.ledger import SQLiteJobLedger
from ubt.core.engine.stage_context import StageContext
from ubt.core.exceptions import DocumentParseError
from ubt.core.ir.continuation import fuse_continuation_blocks
from ubt.core.ir.models import BlockStatus, BlockType, IRBlock
from ubt.core.ir.serializer import compute_file_sha256
from ubt.core.memory.rolling_summary import extract_chapter_id
from ubt.core.policy.verdict import apply_verdict, judge_block
from ubt.model.ast import RegionKind

logger = logging.getLogger(__name__)

# Recorded as the source fingerprint when hashing the input failed at ingest.
# A real fingerprint enables change-detection on resume; this sentinel means
# "we could not compare", so resume must neither clear blocks (a fully
# translated book would be destroyed and re-billed) nor raise a mismatch.
_FINGERPRINT_UNAVAILABLE = "fingerprint_unavailable"


async def _fuse_chapter_boundaries(
    ledger: SQLiteJobLedger,
    job_id: str,
    chapter_ids: Sequence[str],
) -> int:
    """Fuse a continuation that crosses the PDF page-chunk boundary.

    The adapter fuses continuation runs *inside* each 50-page chunk. A
    paragraph split at page 50/51 therefore never met its other half, because
    the two halves were separate ``ChapterIR`` streams. This book-level pass
    reconnects exactly the adjacent chapter pair, before any drafting, and lets
    the survivor carry the combined ``CompositeSpan``.
    """
    blocks = await asyncio.to_thread(ledger.get_all_blocks, job_id)
    grouped: dict[str, list[IRBlock]] = {}
    for block in blocks:
        chapter_id = extract_chapter_id(block.id)
        if chapter_id:
            grouped.setdefault(chapter_id, []).append(block)
    fused_count = 0
    for previous_id, next_id in zip(chapter_ids, chapter_ids[1:], strict=False):
        previous = grouped.get(previous_id) or []
        following = grouped.get(next_id) or []
        if not previous or not following:
            continue
        last, first = previous[-1], following[0]
        fused = fuse_continuation_blocks([last, first])
        if len(fused) != 1 or fused[0].id != last.id:
            continue
        survivor = fused[0]
        provenance_json = json.dumps(
            survivor.provenance.model_dump(exclude_none=True), ensure_ascii=False
        )
        await asyncio.to_thread(
            ledger.apply_continuation_merge,
            last.id,
            first.id,
            source_text=survivor.source_text,
            provenance_json=provenance_json,
            job_id=job_id,
        )
        fused_count += 1
        logger.info(
            "Fused cross-chapter continuation %s + %s -> %s (%d chars)",
            last.id,
            first.id,
            last.id,
            len(survivor.source_text),
        )
    return fused_count


_BIB_SECTION_HEADING_RE = re.compile(
    r"^(?:(?:\d+(?:\.\d+)*|[IVXLCDM]+)\s*[\.\-–—:]?\s*)?"
    r"(?:references|bibliography|works\s+cited|literature\s+cited|参考(?:文献|资料)|引用文献)\b",
    re.IGNORECASE,
)


def update_bibliography_section_state(
    blocks: Sequence[IRBlock],
    idx: int,
    in_bibliography: bool,
) -> bool:
    """Update the bibliography section state machine at block index ``idx``.

    - A bibliography heading (``References``, ``7. References``, ``Bibliography``, etc.)
      opens ``in_bibliography=True`` when at least one of the next 6 blocks is a
      standalone bibliography entry (preventing Table-of-Contents lines from
      firing; deliberately widened from 4 by 49d7726 so a TOC-like heading whose
      first entry sits further down is not misclassified as opening a section).
    - Once ``in_bibliography=True`` is active, an internal sub-heading (e.g.
      ``Primary papers and current implementation sources`` immediately under
      ``REFERENCES``) preserves ``in_bibliography=True`` as long as at least one of
      the next 6 blocks after that sub-heading is still a bibliography entry.
    - A real post-bibliography section heading (e.g. ``Appendix A``) whose upcoming
      blocks are normal prose cleanly resets ``in_bibliography=False``.
    - A narrative block the per-block rules find translatable also closes the
      section: body content can follow the entries before any heading appears
      (a table caption between the reference list and ``Appendix A``, arXiv
      2609.32391). Blocks that merely classify as odd (garbled OCR entries,
      debris, bylines) keep the section open, so only genuinely translatable
      prose closes it.
    """
    b = blocks[idx]
    if b.block_type is not BlockType.HEADING:
        if (
            in_bibliography
            and b.block_type is BlockType.NARRATIVE
            and classify_skip(b.source_text or "") is None
        ):
            next_slice = blocks[idx + 1 : idx + 7]
            has_upcoming_bib = any(
                classify_skip(nb.source_text or "") is not None for nb in next_slice
            )
            if not has_upcoming_bib:
                return False
        return in_bibliography
    h_txt = (b.source_text or "").strip()
    next_slice = blocks[idx + 1 : idx + 7]
    has_upcoming_bib = any(classify_skip(nb.source_text or "") is not None for nb in next_slice)
    if _BIB_SECTION_HEADING_RE.match(h_txt):
        return has_upcoming_bib
    return bool(in_bibliography and has_upcoming_bib)


def _guard_chapter_window(
    ledger: SQLiteJobLedger,
    job_id: str,
    start_chapter: int,
    max_chapters: int | None,
) -> None:
    """Record this job's chapter window, or refuse a resume that asks for another.

    Derived job ids already namespace the window, so this mainly protects an
    explicit ``--job-id``. It matters because a windowed ledger holds no blocks
    outside its range: resuming it as a full-book run drafts nothing new, then
    exports only the windowed subset while ``finalize_job`` still reports
    "completed" — a silent truncation with a success status.
    """
    requested: list[int | None] = [start_chapter, max_chapters]
    stored = ledger.get_job_metadata_value(job_id, "chapter_window")
    if stored is None:
        ledger.set_job_metadata_value(job_id, "chapter_window", requested)
        return
    if not isinstance(stored, list):
        return
    if list(stored) != requested:
        raise DocumentParseError(
            f"Job {job_id} was ingested for chapter window {stored} but is being "
            f"resumed with {requested}. Its ledger holds no blocks outside that "
            "range, so the exported document would be silently truncated. Re-run "
            "with the original window, use a different --job-id, or add --fresh "
            "to discard the stale blocks and re-ingest (--fresh restarts the job, "
            "so a different window is allowed with it)."
        )


def _guard_selected_pages(
    ledger: SQLiteJobLedger,
    job_id: str,
    selected_pages: set[int] | None,
) -> None:
    """Record this job's page selection, or refuse a resume that asks for another.

    Mirrors :func:`_guard_chapter_window` for the ``--pages`` dimension: a
    resumed run skips parsing whenever the ledger already holds
    blocks, so changing the selection would silently export the earlier
    selection while ``finalize_job`` still reports "completed". A whole-document run is
    recorded as the EMPTY LIST, never ``None``: ``None`` is what
    ``get_job_metadata_value`` returns while the key is absent, so using it as
    the recorded value would make a recorded whole-book run indistinguishable
    from a first call and the job would refuse to ingest itself. ``[]`` is
    unambiguous because ``parse_page_ranges`` never yields an empty selection.
    """
    requested: list[int] = sorted(selected_pages) if selected_pages else []
    stored = ledger.get_job_metadata_value(job_id, "selected_pages")
    if stored is None:
        ledger.set_job_metadata_value(job_id, "selected_pages", requested)
        return
    if not isinstance(stored, list):
        return
    if stored != requested:
        raise DocumentParseError(
            f"Job {job_id} was ingested with the page selection {stored} but is "
            f"being resumed with {requested}. Its ledger holds no blocks outside "
            "that selection, so the exported document would be silently "
            "truncated. Re-run with the original selection, use a different "
            "--job-id, or add --fresh to discard the stale blocks and re-ingest "
            "(--fresh restarts the job, so a different selection is allowed "
            "with it)."
        )


#: One metadata key holding the identity a *derived* job id already namespaces
#: (genre profile / engine knobs / rehearsal mode). An explicit ``--job-id``
#: skips that namespacing, so the guard below records and compares it instead.
_RUN_IDENTITY_KEY = "run_identity"


#: Gate knobs: they decide what the export stage is willing to SHIP rather
#: than what gets drafted, so they are not part of the engine signature (a
#: job-id change would strand a paid ledger mid-run for a threshold tweak).
#: Instead the resume path records them per run and WARNS on a mismatch: a
#: terminal block is never re-evaluated by a stricter resume threshold, and
#: without the warning the operator believed a ``--qe-threshold 0.9`` re-run
#: was re-grading the book when in fact 0 blocks were re-read.
_GATE_KNOB_FIELDS: tuple[str, ...] = (
    "qe_threshold",
    "qe_engine",
    "export_min_completion_ratio",
    "strict_contract",
    "consistency_enforce",
)

_GATE_KNOB_KEY = "gate_knobs"


def _run_identity(profile_name: str, engine_sig: str, mock_run: bool) -> dict[str, object]:
    return {"profile_name": profile_name, "engine_signature": engine_sig, "mock_run": mock_run}


def _gate_knob_snapshot(config: Any) -> dict[str, object]:
    """The gate knobs this run would apply, for the resume-mismatch warning."""
    return {name: getattr(config, name, None) for name in _GATE_KNOB_FIELDS}


def _warn_gate_knob_drift(ledger: SQLiteJobLedger, job_id: str, config: Any) -> None:
    """Record this run's gate knobs; WARN when a resume changed them.

    Gate knobs (``qe_threshold``, ``qe_engine``, ``export_min_completion_ratio``,
    ``strict_contract``, ``consistency_enforce``) decide what the export stage
    is willing to SHIP. They deliberately stay out of the engine signature —
    hard-refusing a threshold tweak would strand a paid ledger — but terminal
    blocks are never re-evaluated by a stricter resume: every stage reads only
    the statuses it owns (the quality gate claims ``drafted`` blocks, triage
    reads ``repair_pending``/``failed``), so a resume that raised its
    ``--qe-threshold`` re-graded 0 blocks while the report's config snapshot
    recorded the new value as if it had applied. The warning says so up front.
    """
    requested = _gate_knob_snapshot(config)
    stored = ledger.get_job_metadata_value(job_id, _GATE_KNOB_KEY)
    ledger.set_job_metadata_value(job_id, _GATE_KNOB_KEY, requested)
    if not isinstance(stored, dict):
        return  # first run, or a ledger from before this record existed
    if stored != requested:
        changed = {
            k: f"{stored.get(k)!r} -> {v!r}" for k, v in requested.items() if stored.get(k) != v
        }
        logger.warning(
            "Job %s: gate knobs changed on resume: %s. Existing terminal blocks "
            "are NOT re-evaluated (only pending/drafted/repair-pending blocks "
            "pass through the gates again). To re-grade completed work, use a "
            "new --job-id (or --fresh to discard the ledger).",
            job_id,
            "; ".join(f"{k}: {v}" for k, v in changed.items()),
        )


def _record_run_identity(
    ledger: SQLiteJobLedger,
    job_id: str,
    profile_name: str,
    engine_sig: str,
    mock_run: bool,
) -> None:
    """Overwrite the recorded identity (the fresh-run path, :func:`_reset_job_for_fresh_run`)."""
    ledger.set_job_metadata_value(
        job_id, _RUN_IDENTITY_KEY, _run_identity(profile_name, engine_sig, mock_run)
    )


def _guard_run_identity(
    ledger: SQLiteJobLedger,
    job_id: str,
    profile_name: str,
    engine_sig: str,
    mock_run: bool,
) -> None:
    """Record this job's profile/engine/rehearsal identity, or refuse a resume
    that asks for another.

    Derived job ids already namespace all three, so this mainly protects an
    explicit ``--job-id`` (mirrors :func:`_guard_chapter_window`). Without it a
    resume under a different ``--profile`` keeps the earlier run's translations
    in place, and a rehearsal (``--dry-run``) ledger resumed as a real run ships
    the echo text as the translation. A ledger written before this guard has no
    key: the current values are recorded rather than blocked, so older jobs stay
    resumable (the same forward-compatible rule as the window guard).
    """
    requested = _run_identity(profile_name, engine_sig, mock_run)
    stored = ledger.get_job_metadata_value(job_id, _RUN_IDENTITY_KEY)
    if stored is None:
        ledger.set_job_metadata_value(job_id, _RUN_IDENTITY_KEY, requested)
        return
    if not isinstance(stored, dict):
        return
    stored_profile = stored.get("profile_name")
    stored_mock = stored.get("mock_run")
    if stored_profile != requested["profile_name"] or stored_mock != requested["mock_run"]:
        raise DocumentParseError(
            f"Job {job_id} was created with {stored} but is being resumed with "
            f"{requested}. A different profile, engine preset, or rehearsal mode "
            "would mix its output into this ledger. Use a different --job-id, "
            "re-run with the original settings, or add --fresh to restart the job."
        )
    if stored.get("engine_signature") != engine_sig:
        # Model/preset changes are a normal operator response to a provider
        # failure: the first job may have failed because its configured model
        # did not exist. Profile and rehearsal mode stay hard guards (they change
        # what the ledger means), but an explicit resume of a terminal job may
        # continue its pending blocks under the new engine settings. Derived
        # job ids still namespace the engine, so a fresh submission cannot
        # silently inherit this ledger.
        if ledger.get_job_status(job_id) not in ("failed", "cancelled"):
            raise DocumentParseError(
                f"Job {job_id} was created with {stored} but is being resumed with "
                f"{requested}. Engine settings can only change when resuming a "
                "failed or cancelled job; use a different --job-id or add --fresh."
            )
        ledger.set_job_metadata_value(
            job_id,
            "resume_engine_change",
            {
                "from_engine_signature": stored.get("engine_signature"),
                "to_engine_signature": engine_sig,
            },
        )
        ledger.set_job_metadata_value(job_id, _RUN_IDENTITY_KEY, requested)
        logger.warning(
            "Job %s: engine settings changed on resume (%s -> %s); "
            "pending blocks continue under the new settings",
            job_id,
            stored.get("engine_signature"),
            engine_sig,
        )


def _reset_job_for_fresh_run(
    ledger: SQLiteJobLedger,
    job_id: str,
    start_chapter: int,
    max_chapters: int | None,
    selected_pages: set[int] | None,
) -> None:
    """Re-record the ingest bounds of a ``--fresh`` run, and start a new bill.

    ``--fresh`` exists to discard the ledger's blocks and re-ingest, so a changed
    window or page selection is the intent rather than the corruption the guards
    refuse — and the lifetime usage total, which prices exactly the blocks being
    thrown away, resets along with them. Uses the same empty-list encoding of
    "whole document" as :func:`_guard_selected_pages`. Blocking SQLite, so
    callers go through ``asyncio.to_thread``.
    """
    ledger.set_job_metadata_value(job_id, "chapter_window", [start_chapter, max_chapters])
    ledger.set_job_metadata_value(
        job_id, "selected_pages", sorted(selected_pages) if selected_pages else []
    )
    ledger.record_job_usage(job_id, {})


async def apply_decision_boundary_disambiguation(
    blocks: list[IRBlock],
    decision_provider: Any | None,
    *,
    high_threshold: float = 0.85,
    max_candidates: int = 32,
) -> int:
    """Disambiguate uncertain/inferred layout blocks in one batched Decision Model call.

    Targets blocks whose heuristic classification has low structural certainty
    (non-verbatim prose/headings with ``Confidence.INFERRED`` that look like
    running headers, bibliography lines, or code fragments). High-confidence
    ``header_footer`` / ``bibliography`` verdicts mark the block skip-translate
    cleanly so LLM drafting budget is not wasted on chrome or references.
    """
    if decision_provider is None or not blocks:
        return 0
    from ubt.core.decision.models import CalibratedGate, GateVerdict
    from ubt.core.decision.triage import BoundaryCandidate, resolve_boundary_blocks
    from ubt.model.ast import Confidence

    candidates: list[BoundaryCandidate] = []
    by_id: dict[str, IRBlock] = {}
    for idx, block in enumerate(blocks):
        if block.skip_translate or not block.source_text.strip():
            continue
        if block.element.confidence is not Confidence.INFERRED:
            continue
        # Focus on short or structural-looking boundary candidates to maximize ROI.
        text = block.source_text.strip()
        if len(text) > 260:
            continue
        prev_text = blocks[idx - 1].source_text.strip() if idx > 0 else ""
        candidates.append(
            BoundaryCandidate(
                block_id=block.id,
                text=text,
                prev_text=prev_text,
                check_merge_with_prev=bool(prev_text),
            )
        )
        by_id[block.id] = block
        if len(candidates) >= max_candidates:
            break

    if not candidates:
        return 0

    try:
        resolutions = await resolve_boundary_blocks(
            decision_provider,
            candidates,
            gate=CalibratedGate(high_threshold=high_threshold, low_threshold=0.45),
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Decision boundary disambiguation skipped (non-fatal): %s", exc)
        return 0

    applied = 0
    for res in resolutions:
        blk = by_id.get(res.block_id)
        if blk is None or res.role_verdict is not GateVerdict.PASS:
            continue
        blk.decision_confidence = res.role_confidence
        if res.semantic_role in ("header_footer", "bibliography"):
            blk.policy_translate = False
            blk.policy_reason = f"decision_boundary:{res.semantic_role}"
            blk.skip_translate = True
            blk.status = BlockStatus.MTQE_PASSED
            blk.target_text = blk.source_text
            blk.mtqe_score = 1.0
            applied += 1
    return applied


async def run_ingest_stage(
    ctx: StageContext,
    *,
    decision_provider: Any | None = None,
) -> AsyncIterator[TranslationProgressEvent]:
    """Register manifest and stream chapters into SQLite ledger with LNDS noise cleaning."""
    adapter = ctx.require_adapter()
    start_chapter = ctx.start_chapter
    max_chapters = ctx.max_chapters
    input_path = ctx.input_path
    ledger = ctx.ledger
    actual_job_id = ctx.job_id
    manifest = ctx.manifest
    source_lang = ctx.source_lang
    create_event_fn = ctx.create_event
    fresh = ctx.config.fresh
    selected_pages = ctx.config.get_selected_pages()
    if selected_pages:
        manifest.run.selected_pages = sorted(selected_pages)
    target_lang = ctx.target_lang
    translate_chrome = ctx.config.translate_chrome
    # Identity a derived job id already namespaces; recorded so an explicit
    # ``--job-id`` resume cannot silently change it. Imported lazily because the
    # pipeline module imports this stage (a module-level import would cycle).
    from ubt.core.engine.pipeline import degraded_pdf_engine, engine_signature

    # Coerce to JSON-safe scalars: the identity is persisted, and a test (or a
    # duck-typed caller) may hand in a non-serializable stand-in.
    profile_name = str(ctx.profile_name)
    # Bridge document_mode and genre profile onto the manifest so the renderer can route
    # accurately between academic paper layout and book layout.
    doc_mode = getattr(ctx.config, "document_mode", "auto")
    if doc_mode == "auto":
        from ubt.core.job_options import resolve_document_mode

        doc_mode = resolve_document_mode(doc_mode, ctx.input_path)
    manifest.metadata["document_mode"] = doc_mode
    if not manifest.metadata.get("genre_profile"):
        manifest.metadata["genre_profile"] = profile_name
    # The run identity must match what ``derive_job_id`` used, including the
    # degraded-engine suffix: the manifest records the parser that produced
    # these blocks, so a run that fell back from docling is identified by the
    # engine that actually ran. Reading only the config made the identity guard
    # disagree with the derived id and refuse a legitimate resume. The rule
    # itself lives in the pipeline module so the two cannot drift apart.
    engine_sig = engine_signature(
        ctx.config,
        pdf_engine_fallback=degraded_pdf_engine(ctx.config, manifest.metadata),
    )
    mock_run = bool(ctx.is_mock_run)
    if selected_pages and not getattr(adapter, "supports_page_selection", True):
        # A page-ranged request against an adapter that declares no page
        # geometry would be silently ignored (its blocks have no ``bbox.page``),
        # translating — and billing — the whole document. Refuse before spend.
        # Duck-typed adapters without the flag default to "supported".
        raise DocumentParseError(
            f"--pages is only supported for PDF input; {type(adapter).__name__} "
            f"has no page selection and would translate the entire document. "
            "Drop --pages, or use a PDF input."
        )
    try:
        await asyncio.to_thread(ledger.init_job_from_manifest, actual_job_id, manifest)
    except Exception as exc:
        # Manifest registration failure is fatal: continuing without job_meta
        # leaves every later finalize as a silent 0-row update.
        raise DocumentParseError(
            f"Failed to register job {actual_job_id} in the ledger: {exc}"
        ) from exc

    # After the row exists, so the writes land. The two resume guards refuse a
    # window/selection-changing resume, whose export would be silently
    # truncated; --fresh discards the stale blocks on purpose, so it re-records
    # both instead of refusing (its error text advertises exactly that escape).
    if not fresh:
        await asyncio.to_thread(
            _guard_chapter_window, ledger, actual_job_id, start_chapter, max_chapters
        )
        await asyncio.to_thread(_guard_selected_pages, ledger, actual_job_id, selected_pages)
        await asyncio.to_thread(_warn_gate_knob_drift, ledger, actual_job_id, ctx.config)
        await asyncio.to_thread(
            _guard_run_identity, ledger, actual_job_id, profile_name, engine_sig, mock_run
        )
    else:
        await asyncio.to_thread(
            _reset_job_for_fresh_run,
            ledger,
            actual_job_id,
            start_chapter,
            max_chapters,
            selected_pages,
        )
        await asyncio.to_thread(
            _record_run_identity, ledger, actual_job_id, profile_name, engine_sig, mock_run
        )

    yield await create_event_fn(
        EventType.JOB_STARTED,
        actual_job_id,
        ledger,
        message=f"Started job {actual_job_id}",
    )

    lnds_cleaner = LNDSPageCleaner(source_lang=source_lang)
    stats = await asyncio.to_thread(ledger.get_job_stats, actual_job_id)
    try:
        current_fingerprint = await asyncio.to_thread(compute_file_sha256, input_path)
    except DocumentParseError:
        current_fingerprint = ""
    if int(stats.get("total", 0)) != 0:
        if fresh:
            removed = await asyncio.to_thread(ledger.clear_job_blocks, actual_job_id)
            logger.info("Fresh re-ingest for %s: cleared %d stale blocks", actual_job_id, removed)
        else:
            stored = await asyncio.to_thread(ledger.get_job_fingerprint, actual_job_id)
            # Resume language guard: an explicit --job-id reuse
            # towards a different target language must not mix translations
            # into the existing ledger. Default-derived job ids already carry
            # the language; this catches the explicit-id path.
            stored_lang = await asyncio.to_thread(ledger.get_job_target_lang, actual_job_id)
            if stored_lang and target_lang and stored_lang != target_lang:
                raise DocumentParseError(
                    f"Job {actual_job_id} was ingested with target language "
                    f"'{stored_lang}' but is being resumed towards '{target_lang}'. "
                    "Use a different --job-id, re-run with the original target "
                    "language, or add --fresh to restart the job."
                )
            # Same guard for the source language, which used to be written to
            # ``job_meta`` and never compared. A mistyped ``-s`` therefore
            # resumed the old ledger and exported the previous translations
            # unchanged while reporting success. Derived job ids now carry a
            # non-default source language (``derive_job_id``); this covers the
            # explicit ``--job-id`` path and ledgers written before that rule.
            stored_source = await asyncio.to_thread(
                ledger.get_job_metadata_value, actual_job_id, "source_lang"
            )
            requested_source = (source_lang or "").strip().lower().replace("_", "-")
            if stored_source and requested_source and str(stored_source) != requested_source:
                raise DocumentParseError(
                    f"Job {actual_job_id} was ingested with source language "
                    f"'{stored_source}' but is being resumed with '{requested_source}'. "
                    "Use a different --job-id, re-run with the original source "
                    "language, or add --fresh to restart the job."
                )
            # Change-detection is only meaningful when both sides carry a real
            # hash. The "unavailable" sentinel (hash failed at ingest) means we
            # cannot compare, so resume proceeds without clearing or raising —
            # clearing here would destroy a fully translated book and re-bill it.
            if (
                stored
                and stored != _FINGERPRINT_UNAVAILABLE
                and current_fingerprint
                and stored != current_fingerprint
            ):
                raise DocumentParseError(
                    f"Source file changed since job {actual_job_id} was ingested "
                    f"(stored fingerprint {stored[:12]}…, current {current_fingerprint[:12]}…). "
                    "Re-run with --fresh to discard the stale blocks and re-ingest, "
                    "or restore the original file to resume."
                )
            if not stored:
                removed = await asyncio.to_thread(ledger.clear_job_blocks, actual_job_id)
                logger.warning(
                    "Incomplete ingest detected for %s (no fingerprint); cleared %d partial blocks to ensure clean re-ingest",
                    actual_job_id,
                    removed,
                )
    parsed_count = 0
    stats = await asyncio.to_thread(ledger.get_job_stats, actual_job_id)
    if int(stats.get("total", 0)) == 0:
        loaded_count = 0
        did_ingest = False
        async for chapter in adapter.parse_stream(input_path, selected_pages):
            parsed_count += 1
            if parsed_count < start_chapter:
                continue

            # Clean noise and monotonic page numbers across whole chapter
            cleaned_blocks = lnds_cleaner.clean_chapter_blocks(chapter.blocks)
            # Drop physically duplicated extraction fragments (same page,
            # same text) before they trip the artifact gate's overlap finding.
            cleaned_blocks = dedup_duplicate_blocks(cleaned_blocks)
            # Fuse cross-page fragmented tables into continuous-flow tables
            cleaned_blocks = stitch_multipage_tables(cleaned_blocks, drop_absorbed=True)
            in_bibliography = False
            for idx_b, b in enumerate(cleaned_blocks):
                in_bibliography = update_bibliography_section_state(
                    cleaned_blocks, idx_b, in_bibliography
                )
                # Chrome opt-in: the adapter marks running heads and footers
                # skip-at-parse; with the flag on they get a real translation
                # (page numbers never do) and the renderer typesets them.
                if translate_chrome and b.region in (
                    RegionKind.HEADER,
                    RegionKind.FOOTER,
                ):
                    b.skip_translate = False
                    b.policy_translate = None
                    b.policy_reason = None
                # Zero-LLM-cost verdict runs before any model spend. A keep
                # ships verbatim on the same path as rule-based skips below.
                verdict = judge_block(b, translate_chrome=translate_chrome)
                apply_verdict(b, verdict)
                if not verdict.translate:
                    logger.debug("Verdict keep %s: %s", b.id, verdict.reason)
                    b.skip_translate = True
                    b.status = BlockStatus.MTQE_PASSED
                    b.target_text = b.source_text
                    b.mtqe_score = 1.0
                    continue
                if b.skip_translate or b.block_type in (
                    BlockType.CODE,
                    BlockType.IMAGE,
                    BlockType.FORMULA,
                ):
                    b.skip_translate = True
                    b.status = BlockStatus.MTQE_PASSED
                    b.target_text = b.source_text
                    b.mtqe_score = 1.0
                    continue
                if b.block_type is BlockType.TABLE:
                    table_mode = getattr(ctx.config, "table_render_mode", "auto")
                    is_pdf_target = bool(
                        (ctx.output_path and ctx.output_path.suffix.lower() == ".pdf")
                        or (ctx.input_path and ctx.input_path.suffix.lower() == ".pdf")
                    )
                    should_skip_table = False
                    table_skip_reason = ""
                    if is_pdf_target and table_mode == "skip":
                        should_skip_table = True
                        table_skip_reason = "skip:table_mode_skip"
                    elif is_pdf_target and table_mode == "auto":
                        from ubt.render.table_compiler import is_dense_numerical_table

                        if is_dense_numerical_table(b.source_text):
                            should_skip_table = True
                            table_skip_reason = "skip:dense_numerical_table"

                    if should_skip_table:
                        b.policy_translate = False
                        b.policy_reason = table_skip_reason
                        b.skip_translate = True
                        b.status = BlockStatus.MTQE_PASSED
                        b.target_text = b.source_text
                        b.mtqe_score = 1.0
                        continue
                # Untranslatable residue (watermarks, bib entries, symbol
                # debris) ships verbatim without spending LLM / QE / repair.
                skip_reason = classify_skip(
                    b.source_text,
                    is_heading=b.block_type is BlockType.HEADING,
                    in_bibliography=in_bibliography,
                )
                if skip_reason is not None:
                    logger.debug("Skip-translate %s: %s", b.id, skip_reason)
                    # Keep the policy layer consistent with the skip flag:
                    # a verdict:translate stamp above must not survive a skip.
                    b.policy_translate = False
                    b.policy_reason = f"skip:{skip_reason}"
                    b.skip_translate = True
                    b.status = BlockStatus.MTQE_PASSED
                    b.target_text = b.source_text
                    b.mtqe_score = 1.0

            if selected_pages is not None:
                cleaned_blocks = [
                    b for b in cleaned_blocks if b.bbox is None or b.bbox.page in selected_pages
                ]

            if not cleaned_blocks:
                logger.warning(
                    "Chapter %d of %s produced 0 content blocks after cleaning; "
                    "if the whole book is scanned and OCR is off this job will "
                    "fail at ingest with a loud error instead of exporting an "
                    "empty book.",
                    parsed_count,
                    input_path.name,
                )

            if decision_provider is not None and ctx.config.decision_enabled and cleaned_blocks:
                await apply_decision_boundary_disambiguation(
                    cleaned_blocks,
                    decision_provider,
                    high_threshold=float(ctx.config.decision_high_threshold),
                )

            chapter.blocks = cleaned_blocks
            await asyncio.to_thread(ledger.append_chapter, actual_job_id, chapter)
            loaded_count += 1
            did_ingest = True
            if max_chapters is not None and loaded_count >= max_chapters:
                break

        if did_ingest:
            await _fuse_chapter_boundaries(
                ledger,
                actual_job_id,
                [chapter.chapter_id for chapter in ctx.manifest.chapters],
            )

    final_stats = await asyncio.to_thread(ledger.get_job_stats, actual_job_id)
    # A job that ends ingest with zero blocks is an empty book however it got
    # there, and must fail here instead of exporting an empty deliverable:
    #   * an adapter that streams chapters whose blocks all cleaned or filtered
    #     away (a fully scanned PDF with OCR off, a --pages window over nothing);
    #   * an adapter that streams *no chapter at all* — MarkdownInspectionAdapter only
    #     yields a chapter once it has blocks, so an empty or whitespace-only
    #     .md/.txt reaches here with parsed_count == 0.
    # The former ``parsed_count > 0`` guard let the second family through (its
    # adapter yielded nothing, the guard never fired, and the run finalized
    # "completed" with an empty deliverable). A legitimate resume is not caught
    # by dropping the condition: the fast path skips parsing only when the
    # ledger already holds blocks, so total is > 0 on every resume.
    if int(final_stats.get("total", 0)) == 0:
        raise DocumentParseError(
            f"Document {input_path.name} produced 0 content blocks after cleaning; "
            "cannot translate an empty document."
        )

    # Always stamp a fingerprint at the end of a completed ingest so that a
    # missing one reliably means "ingest never finished" (→ safe to clear).
    # When hashing failed, record the sentinel rather than leaving it blank,
    # so the next resume neither clears a fully translated book nor misreads
    # the absent value as a crash.
    await asyncio.to_thread(
        ledger.set_job_fingerprint,
        actual_job_id,
        current_fingerprint or _FINGERPRINT_UNAVAILABLE,
    )
    yield await create_event_fn(
        EventType.PREPROCESSING_DONE,
        actual_job_id,
        ledger,
        message="Document chapters partitioned and loaded into ledger",
    )
