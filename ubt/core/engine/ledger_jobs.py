"""Job-level metadata, lifecycle, and finalization mixin for SQLiteJobLedger."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import Any, cast

from ubt.core.engine.delivery_freshness import RENDERED_TEXT_DIGEST_KEY
from ubt.core.engine.ledger_base import (
    NON_TERMINAL_STATUSES,
    logger,
)
from ubt.core.engine.ledger_shared import (
    _as_usage_totals,
    _LedgerHost,
    merge_usage_totals,
)
from ubt.core.exceptions import LedgerError
from ubt.core.ir.models import (
    BookManifest,
)
from ubt.core.qe.score_policy import QE_SCORED_SQL


class LedgerJobsMixin(_LedgerHost):
    """Job lifecycle, metadata, usage accounting and reporting reads."""

    def init_job_placeholder(
        self,
        job_id: str,
        source_path: str,
        target_lang: str,
        title: str | None = None,
        submitted_request: dict[str, Any] | None = None,
    ) -> None:
        """Persist an accepted job before its manifest is available.

        The API accepts a job and only then starts the pipeline. A restart in
        that window used to erase the only record of the job (the in-memory
        manager), so ``/status`` returned 404 even though the client held a
        valid accepted id. This placeholder is replaced by
        :meth:`init_job_from_manifest` once ingest knows the real document.

        ``submitted_request`` is the resolved, non-sensitive request snapshot
        the API accepted. It is what lets ``/resume`` recreate the in-memory
        record after a process restart without guessing model, profile or
        output choices. It deliberately excludes provider credentials and
        endpoints; those remain operator configuration.
        """
        self._job_scope = job_id
        with self._get_conn() as conn:
            conn.execute("BEGIN IMMEDIATE;")
            # Inside the same transaction as the write: a lease reclaimed
            # between a pre-check and this commit cannot slip through.
            self.assert_writer_owner(conn)
            row = conn.execute(
                "SELECT metadata_json FROM job_meta WHERE job_id = ?", (job_id,)
            ).fetchone()
            if row is not None:
                try:
                    meta = json.loads(row["metadata_json"] or "{}")
                except (TypeError, ValueError):
                    meta = {}
                if isinstance(meta, dict) and meta.get("accepted_placeholder") is True:
                    if submitted_request is not None:
                        meta["submitted_request"] = submitted_request
                    conn.execute(
                        """
                        UPDATE job_meta
                           SET source_path = ?, target_lang = ?, metadata_json = ?,
                               updated_at = CURRENT_TIMESTAMP
                         WHERE job_id = ?
                        """,
                        (
                            source_path,
                            target_lang,
                            json.dumps(meta, ensure_ascii=False),
                            job_id,
                        ),
                    )
                conn.execute("COMMIT;")
                return

            metadata: dict[str, Any] = {
                "title": title or Path(source_path).name,
                "accepted_placeholder": True,
            }
            if submitted_request is not None:
                metadata["submitted_request"] = submitted_request
            conn.execute(
                """
                INSERT INTO job_meta (
                    job_id, doc_id, source_path, target_lang, total_blocks, status, metadata_json
                ) VALUES (?, ?, ?, ?, 0, 'initialized', ?)
                """,
                (
                    job_id,
                    job_id,
                    source_path,
                    target_lang,
                    json.dumps(metadata, ensure_ascii=False),
                ),
            )
            conn.execute("COMMIT;")

    def init_job_from_manifest(self, job_id: str, manifest: BookManifest) -> None:
        """Atomically initialize job metadata from a lightweight BookManifest."""
        self._job_scope = job_id
        with self._get_conn() as conn:
            conn.execute("BEGIN IMMEDIATE;")
            # Inside the same transaction as the write: a lease reclaimed
            # between a pre-check and this commit cannot slip through.
            self.assert_writer_owner(conn)
            cursor = conn.cursor()
            cursor.execute("SELECT metadata_json FROM job_meta WHERE job_id = ?", (job_id,))
            existing = cursor.fetchone()
            if existing is not None:
                try:
                    existing_meta = json.loads(existing["metadata_json"] or "{}")
                except (TypeError, ValueError):
                    existing_meta = {}
                if not (
                    isinstance(existing_meta, dict)
                    and existing_meta.get("accepted_placeholder") is True
                ):
                    conn.execute("COMMIT;")
                    return
                metadata = {
                    "title": manifest.title,
                    "source_lang": manifest.source_lang,
                    "chapters": [c.model_dump() for c in manifest.chapters],
                    **manifest.run.to_metadata_dict(),
                    **manifest.metadata,
                }
                # The accepted request is intentionally not part of the
                # manifest. Preserve it across the placeholder replacement so
                # a restart after ingest can still resume with the exact
                # operator choices instead of a reconstructed approximation.
                submitted_request = existing_meta.get("submitted_request")
                if isinstance(submitted_request, dict):
                    metadata["submitted_request"] = submitted_request
                # Keep block-derived counts and metadata written by a run that
                # already progressed. Replacing the accepted placeholder is an
                # idempotent ingest step, not a fresh run: zeroing these here
                # would make a crash-rebuilt ingest report "0 blocks" while the
                # translated rows (and their terminal states) are still present.
                current_total = int(
                    conn.execute(
                        "SELECT total_blocks FROM job_meta WHERE job_id = ?", (job_id,)
                    ).fetchone()["total_blocks"]
                    or 0
                )
                cursor.execute(
                    """
                    UPDATE job_meta
                       SET doc_id = ?, source_path = ?, target_lang = ?,
                           total_blocks = ?, status = 'initialized', metadata_json = ?,
                           updated_at = CURRENT_TIMESTAMP
                     WHERE job_id = ?
                    """,
                    (
                        manifest.doc_id,
                        manifest.source_path,
                        manifest.target_lang,
                        current_total,
                        json.dumps(metadata, ensure_ascii=False),
                        job_id,
                    ),
                )
                conn.execute("COMMIT;")
                return

            cursor.execute(
                """
                INSERT INTO job_meta (
                    job_id, doc_id, source_path, target_lang, total_blocks, status, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job_id,
                    manifest.doc_id,
                    manifest.source_path,
                    manifest.target_lang,
                    0,
                    "initialized",
                    json.dumps(
                        {
                            "title": manifest.title,
                            "source_lang": manifest.source_lang,
                            "chapters": [c.model_dump() for c in manifest.chapters],
                            **manifest.run.to_metadata_dict(),
                            **manifest.metadata,
                        },
                        ensure_ascii=False,
                    ),
                ),
            )
            conn.execute("COMMIT;")

    def get_job_fingerprint(self, job_id: str) -> str | None:
        """Source-file fingerprint stored at ingest; None only when definitely absent.

        Read failures raise on purpose: the ingest resume path reads a missing
        fingerprint as "crashed mid-ingest" and clears every block in the job,
        so a swallowed sqlite error or a corrupt metadata_json must never
        masquerade as absence (that combination destroys fully translated
        books on resume).
        """
        with self._get_conn() as conn:
            actual_id = self._resolve_actual_job_id(conn, job_id)
            row = conn.execute(
                "SELECT metadata_json FROM job_meta WHERE job_id = ?", (actual_id,)
            ).fetchone()
            if not row:
                return None
            meta = json.loads(row["metadata_json"] or "{}")
            if not isinstance(meta, dict):
                raise LedgerError(f"job_meta.metadata_json for '{actual_id}' is not a JSON object")
            fp = meta.get("source_fingerprint")
            return str(fp) if fp else None

    def set_job_fingerprint(self, job_id: str, fingerprint: str) -> None:
        """Record the source-file fingerprint after a successful ingest."""
        self.set_job_metadata_value(job_id, "source_fingerprint", fingerprint)

    def get_job_metadata_value(self, job_id: str, key: str) -> Any | None:
        """Read one top-level key from the job's metadata_json (None when absent)."""
        with self._get_conn() as conn:
            try:
                actual_id = self._resolve_actual_job_id(conn, job_id)
            except sqlite3.Error as exc:
                # A missing/locked job_meta table reads as "no metadata"; that is
                # the intended None contract, but log it so a real DB error is
                # not indistinguishable from an absent key.
                logger.warning(
                    "get_job_metadata_value(%r): job_id resolution failed: %s", job_id, exc
                )
                return None
            row = conn.execute(
                "SELECT metadata_json FROM job_meta WHERE job_id = ?", (actual_id,)
            ).fetchone()
            if not row:
                return None
            try:
                meta = json.loads(row["metadata_json"] or "{}")
            except (TypeError, ValueError):
                return None
            if not isinstance(meta, dict):
                return None
            return meta.get(key)

    def get_job_metadata(self, job_id: str) -> dict[str, Any]:
        """Return a defensive copy of the job's top-level metadata object."""
        with self._get_conn() as conn:
            try:
                actual_id = self._resolve_actual_job_id(conn, job_id)
            except sqlite3.Error as exc:
                logger.warning("get_job_metadata(%r): job_id resolution failed: %s", job_id, exc)
                return {}
            row = conn.execute(
                "SELECT metadata_json FROM job_meta WHERE job_id = ?", (actual_id,)
            ).fetchone()
            if not row:
                return {}
            try:
                meta = json.loads(row["metadata_json"] or "{}")
            except (TypeError, ValueError):
                return {}
            if not isinstance(meta, dict):
                return {}
            return {str(key): value for key, value in meta.items()}

    def set_job_metadata_value(self, job_id: str, key: str, value: Any) -> None:
        """Write one top-level key into the job's metadata_json.

        The read-modify-write runs inside ``BEGIN IMMEDIATE`` using SQLite's native
        ``json_set`` to eliminate Python-level full deserialization/serialization
        amplification across multi-megabyte job metadata.

        A failed write is surfaced, not swallowed: ``source_fingerprint`` in
        particular must never be left silently missing, because the next resume
        reads an absent fingerprint as "ingest never finished" and clears every
        already-billed block to re-ingest it.
        """
        val_json = json.dumps(value, ensure_ascii=False)
        with self._get_conn() as conn:
            actual_id = self._resolve_actual_job_id(conn, job_id)
            conn.execute("BEGIN IMMEDIATE;")
            # Inside the same transaction as the write: a lease reclaimed
            # between a pre-check and this commit cannot slip through.
            self.assert_writer_owner(conn)
            row = conn.execute(
                "SELECT metadata_json FROM job_meta WHERE job_id = ?", (actual_id,)
            ).fetchone()
            if not row:
                conn.execute("ROLLBACK;")
                raise LedgerError(
                    f"cannot set metadata key '{key}': job '{actual_id}' has no "
                    "job_meta row (was the job initialized?)"
                )
            raw = row["metadata_json"]
            if raw:
                try:
                    meta = json.loads(raw)
                    if not isinstance(meta, dict):
                        conn.execute("ROLLBACK;")
                        raise LedgerError(
                            f"job_meta.metadata_json for '{actual_id}' is not a JSON object"
                        )
                except (TypeError, ValueError) as exc:
                    conn.execute("ROLLBACK;")
                    raise LedgerError(
                        f"job_meta.metadata_json for '{actual_id}' is corrupt; "
                        "refusing to rewrite it (resume with a restored ledger "
                        "or start over with --fresh)"
                    ) from exc
            path = "$." + json.dumps(key)
            conn.execute(
                "UPDATE job_meta "
                "   SET metadata_json = json_set(COALESCE(NULLIF(metadata_json, ''), '{}'), ?, json(?)) "
                " WHERE job_id = ?",
                (path, val_json, actual_id),
            )
            conn.commit()

    def get_job_usage(self, job_id: str) -> dict[str, dict[str, int]]:
        """Per-model token totals billed over the whole life of the job.

        Empty when nothing has been recorded. This is the only place a resumed
        job's earlier sittings are still counted: provider counters live in
        process memory and start at zero on every launch, so without it the
        report of a book finished in N runs priced only the N-th one.
        """
        return _as_usage_totals(self.get_job_metadata_value(job_id, "usage_totals"))

    def record_job_usage(self, job_id: str, totals_by_model: dict[str, dict[str, int]]) -> None:
        """Store the job's lifetime usage totals (absolute, not incremental).

        Written once per priced progress event, so a run that dies mid-book
        still left what it spent on disk. Absolute on purpose: an incremental
        add would double-count as soon as the same event was emitted twice (a
        retry after a cancelled write), and the caller already holds the exact
        figure it wants recorded.
        """
        self.set_job_metadata_value(job_id, "usage_totals", _as_usage_totals(totals_by_model))

    def atomic_increment_job_usage(
        self, job_id: str, increment: dict[str, dict[str, int]]
    ) -> dict[str, dict[str, int]]:
        """Atomically merge increment into job_meta.usage_totals within a single transaction.

        Deliberately NOT lease-guarded, unlike every other mutating write: the
        merge is additive inside one ``BEGIN IMMEDIATE`` transaction, so a
        stale writer can only *add* its real spend to whatever the successor
        has already recorded — it can never overwrite or reset figures, which
        is what the ownership SELECT exists to prevent for state writes.
        Refusing this write after a lease loss would under-count exactly the
        runs that died mid-flight: the provider was paid for the in-flight
        tail, the resumed job's budget floor would not know, and the lost
        spend would repeat on every reclaim.
        """
        with self._get_conn() as conn:
            actual_id = self._resolve_actual_job_id(conn, job_id)
            conn.execute("BEGIN IMMEDIATE;")
            row = conn.execute(
                "SELECT metadata_json FROM job_meta WHERE job_id = ?", (actual_id,)
            ).fetchone()
            if not row:
                conn.execute("ROLLBACK;")
                raise LedgerError(
                    f"cannot increment usage: job '{actual_id}' has no "
                    "job_meta row (was the job initialized?)"
                )
            raw = row["metadata_json"]
            prior: dict[str, dict[str, int]] = {}
            if raw:
                try:
                    meta = json.loads(raw)
                    if not isinstance(meta, dict):
                        conn.execute("ROLLBACK;")
                        raise LedgerError(
                            f"job_meta.metadata_json for '{actual_id}' is not a JSON object"
                        )
                    if "usage_totals" in meta:
                        prior = _as_usage_totals(meta["usage_totals"])
                except (TypeError, ValueError) as exc:
                    conn.execute("ROLLBACK;")
                    raise LedgerError(
                        f"job_meta.metadata_json for '{actual_id}' is corrupt; "
                        "refusing to rewrite it"
                    ) from exc
            lifetime = merge_usage_totals(prior, increment)
            val_json = json.dumps(_as_usage_totals(lifetime), ensure_ascii=False)
            conn.execute(
                "UPDATE job_meta "
                "   SET metadata_json = json_set(COALESCE(NULLIF(metadata_json, ''), '{}'), '$.usage_totals', json(?)) "
                " WHERE job_id = ?",
                (val_json, actual_id),
            )
            conn.commit()
            return lifetime

    def get_job_status(self, job_id: str) -> str | None:
        """The raw ``job_meta.status`` column, or ``None`` when never written.

        The lifecycle is ``initialized`` (written at ingest) → a terminal
        ``completed``/``failed``/``cancelled`` (written by ``finalize_job``, the
        pipeline's abort handler, or the worker's terminal write). Note there is
        no ``running`` value: a row stays ``initialized`` for the whole run, so
        this column alone cannot tell a live job from one whose process died
        mid-run. Every outward surface therefore normalizes before answering —
        REST's disk fallback downgrades a non-terminal row to ``failed``
        (embedded mode has no reconciler), and MCP's ``ubt_status`` downgrades
        only after the ledger goes quiet (``_ledger_is_stale``), so a live run
        in another process still reads as running. Callers that need the
        normalized vocabulary should follow those precedents rather than
        inventing a fourth mapping.

        ``None`` for unknown or never-finalized jobs — lets disk-fallback status
        readers distinguish a genuinely failed job from one still running
        (otherwise a FAILED job could read as 'running' forever).
        """
        with self._get_conn() as conn:
            try:
                actual_id = self._resolve_actual_job_id(conn, job_id)
            except sqlite3.Error as exc:
                logger.warning("get_job_status(%r): job_id resolution failed: %s", job_id, exc)
                return None
            row = conn.execute(
                "SELECT status FROM job_meta WHERE job_id = ?", (actual_id,)
            ).fetchone()
            if not row:
                return None
            stored = row["status"]
            return str(stored) if stored else None

    def get_job_target_lang(self, job_id: str) -> str | None:
        """Target language stored at ingest (None if unspecified)."""
        with self._get_conn() as conn:
            try:
                actual_id = self._resolve_actual_job_id(conn, job_id)
            except sqlite3.Error as exc:
                logger.warning("get_job_target_lang(%r): job_id resolution failed: %s", job_id, exc)
                return None
            row = conn.execute(
                "SELECT target_lang FROM job_meta WHERE job_id = ?", (actual_id,)
            ).fetchone()
            if not row:
                return None
            stored = row["target_lang"]
            return str(stored) if stored else None

    def get_job_source_path(self, job_id: str) -> str | None:
        """Source document path stored at ingest (None if unspecified).

        The delivery render reads this PDF for figure/formula crops, so the L3
        single-page preview needs the same path back from the ledger.
        """
        with self._get_conn() as conn:
            try:
                actual_id = self._resolve_actual_job_id(conn, job_id)
            except sqlite3.Error as exc:
                logger.warning("get_job_source_path(%r): job_id resolution failed: %s", job_id, exc)
                return None
            row = conn.execute(
                "SELECT source_path FROM job_meta WHERE job_id = ?", (actual_id,)
            ).fetchone()
            if not row:
                return None
            stored = row["source_path"]
            return str(stored) if stored else None

    def resolve_job_id(self, job_id: str) -> str | None:
        """The stored job_id this handle resolves ``job_id`` to (exact id, or the
        latest job for a doc_id), or ``None`` when no such job exists here.

        Used by PE re-import to verify a queue file belongs to this ledger.
        """
        with self._get_conn() as conn:
            row = conn.execute("SELECT job_id FROM job_meta WHERE job_id = ?", (job_id,)).fetchone()
            if row:
                return str(row["job_id"])
            doc_row = conn.execute(
                "SELECT job_id FROM job_meta WHERE doc_id = ? "
                "ORDER BY created_at DESC, rowid DESC LIMIT 1",
                (job_id,),
            ).fetchone()
            return str(doc_row["job_id"]) if doc_row else None

    def clear_job_blocks(self, job_id: str) -> int:
        """Delete all blocks of a job for a --fresh re-ingest; returns the count."""
        with self._get_conn() as conn:
            try:
                actual_id = self._resolve_actual_job_id(conn, job_id)
            except sqlite3.Error as exc:
                logger.warning("clear_job_blocks(%r): job_id resolution failed: %s", job_id, exc)
                return 0
            conn.execute("BEGIN IMMEDIATE;")
            # Inside the same transaction as the write: a lease reclaimed
            # between a pre-check and this commit cannot slip through.
            self.assert_writer_owner(conn)
            cursor = conn.execute("DELETE FROM blocks WHERE job_id = ?", (actual_id,))
            removed = cursor.rowcount or 0
            conn.execute(
                "UPDATE job_meta SET status = 'initialized', total_blocks = 0 WHERE job_id = ?",
                (actual_id,),
            )
            # Fresh re-ingest invalidates derived per-job caches: block texts may
            # change, so a cached bible / memory state must not be assumed to
            # describe them. The artifact paths belong in the same list --
            # they are metadata written by the previous run, and the API's
            # ``_artifact_path`` fallback serves any ``output_file`` it finds on
            # disk, so leaving them would let ``--fresh`` hand out the PDF whose
            # provenance it just deleted.
            #
            # ``source_fingerprint`` is the load-bearing one. The resume guard in
            # ingest treats a *present* fingerprint as proof that a previous
            # ingest ran to completion, so a ``--fresh`` run that dies partway
            # through re-parsing would leave the completed run's hash beside a
            # half-loaded block set: no mismatch to raise, no incomplete-ingest
            # clear to trigger, and parsing skipped because total != 0 -- a
            # truncated book exported as finished. Dropping it here restores the
            # invariant that a missing fingerprint reliably means "ingest never
            # finished", which is exactly what the next resume then re-ingests.
            for cache_key in (
                "bible_cache",
                "memory_state",
                "output_file",
                "report_file",
                "artifact_report",
                "artifact_report_file",
                "source_fingerprint",
            ):
                conn.execute(
                    """
                    UPDATE job_meta
                       SET metadata_json = json_remove(metadata_json, ?)
                     WHERE job_id = ?
                    """,
                    (f"$.{cache_key}", actual_id),
                )
            conn.commit()
            self._mark_blocks_changed()
            return removed

    def get_job_stats(self, job_id: str) -> dict[str, Any]:
        """Calculate aggregated progress statistics strictly for a single job.

        Reads on its own connection (see ``_get_read_conn``): this is the query
        behind every progress event — 666 of them on a 20k-block run at the
        default ``batch_limit`` — and running it behind the writer's lock made
        each one wait out an in-flight full scan (3 ms uncontended, 384 ms p95
        under contention, measured).
        """
        with self._get_read_conn() as conn:
            actual_id = self._resolve_actual_job_id(conn, job_id)
            # One read snapshot across both queries: without it a concurrent
            # checkpoint write can make total/completed disagree with the scores.
            conn.execute("BEGIN;")
            try:
                cursor = conn.execute(
                    f"""
                    SELECT
                        COUNT(*) as total_all,
                        SUM(CASE WHEN COALESCE(skip_translate, 0) = 1 THEN 1 ELSE 0 END) as skipped,
                        SUM(CASE WHEN COALESCE(skip_translate, 0) = 0 THEN 1 ELSE 0 END) as total,
                        SUM(CASE WHEN status IN ('mtqe_passed', 'repaired')
                                  AND COALESCE(skip_translate, 0) = 0 THEN 1 ELSE 0 END) as completed,
                        SUM(CASE WHEN status = 'drafted' THEN 1 ELSE 0 END) as drafted,
                        SUM(CASE WHEN status = 'repair_pending' THEN 1 ELSE 0 END)
                            as repair_pending,
                        SUM(CASE WHEN status = 'repaired' THEN 1 ELSE 0 END) as repaired,
                        SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END) as failed,
                        SUM(CASE WHEN status = 'needs_human' THEN 1 ELSE 0 END) as needs_human,
                        SUM(CASE WHEN status = 'blocked_human' THEN 1 ELSE 0 END) as blocked_human,
                        AVG(CASE WHEN {QE_SCORED_SQL} AND COALESCE(skip_translate, 0) = 0
                                 THEN mtqe_score ELSE NULL END) as avg_score,
                        SUM(CASE WHEN {QE_SCORED_SQL} THEN 1 ELSE 0 END) as scored_count
                    FROM blocks
                    WHERE job_id = ?
                    """,  # noqa: S608 — policy constant, not user input
                    (actual_id,),
                )
                row = cursor.fetchone()
                b15_avg = 0.0
                if row and row["avg_score"] is not None:
                    # The bottom-15% mean needs only the cutoff's rows, and
                    # ``idx_blocks_job_mtqe`` already serves the score ordering:
                    # AVG over a LIMIT subquery reads ``cutoff`` index entries
                    # where the previous full fetchall materialized every scored
                    # row into Python. This query runs once per progress event
                    # (the docstring's 666 on a 20k-block run) and from the
                    # console's per-job catalog snapshot, so the full scan was
                    # the ledger's one O(n²) aggregate.
                    scored = int(row["scored_count"] or 0)
                    if scored:
                        cutoff = max(1, int(scored * 0.15))
                        b15_row = conn.execute(
                            f"""
                            SELECT AVG(bottom.mtqe_score) FROM (
                                SELECT mtqe_score FROM blocks
                                WHERE job_id = ? AND {QE_SCORED_SQL}
                                ORDER BY mtqe_score ASC
                                LIMIT ?
                            ) AS bottom
                            """,  # noqa: S608 — policy constant, not user input
                            (actual_id, cutoff),
                        ).fetchone()
                        if b15_row is not None and b15_row[0] is not None:
                            b15_avg = round(b15_row[0], 4)
            finally:
                # Always end the read snapshot, including on a query error: a
                # connection left "within a transaction" pins the WAL and poisons
                # the next ``BEGIN`` on this thread. A read-only transaction is
                # released by either statement; COMMIT is the success path, and
                # ROLLBACK covers the failure one. Suppressed so a rollback
                # failure cannot mask the error that caused it.
                with suppress(sqlite3.Error):
                    conn.execute("ROLLBACK;" if conn.in_transaction else "COMMIT;")
            return {
                # ``total``/``completed`` count only blocks that could be
                # translated. Policy-preserved blocks (images, bibliography
                # entries, bylines, short headings — 154 of 259 on the reference
                # job) are marked ``mtqe_passed`` by the skip rule without any
                # work, so counting them inflated both sides of the fraction
                # equally: the panel reported "154/259 = 59.5%" for a job with 90
                # real translated blocks out of 105, and different books got
                # different-looking progress for identical work depending on how
                # many images they contained.
                "total": row["total"] or 0,
                "total_all": row["total_all"] or 0,
                "skipped": row["skipped"] or 0,
                "completed": row["completed"] or 0,
                "drafted": row["drafted"] or 0,
                "repair_pending": row["repair_pending"] or 0,
                "repaired": row["repaired"] or 0,
                "failed": row["failed"] or 0,
                "needs_human": row["needs_human"] or 0,
                "blocked_human": row["blocked_human"] or 0,
                "avg_qe_score": round(row["avg_score"], 4) if row["avg_score"] is not None else 0.0,
                # The avg above is a 0.0 SENTINEL when nothing was scored
                # (heuristic QE engine: skips and FastPass passes never reach a
                # scorer). Consumers must read this flag before displaying the
                # number — the status table and CLI summary both do — or a
                # placeholder zero reads as a measured failing score.
                "qe_measured": row["avg_score"] is not None,
                "bottom_15_avg_qe": b15_avg,
            }

    def get_job_snapshot(self, job_id: str) -> dict[str, Any] | None:
        """Return job_meta plus block stats, or None if the job is not in this ledger."""
        with self._get_conn() as conn:
            actual_id = self._resolve_actual_job_id(conn, job_id)
            meta = conn.execute(
                """
                SELECT job_id, doc_id, source_path, target_lang, status, created_at, updated_at
                FROM job_meta WHERE job_id = ?
                """,
                (actual_id,),
            ).fetchone()
            if meta is None:
                return None
            snapshot: dict[str, Any] = {
                "job_id": str(meta["job_id"]),
                "doc_id": str(meta["doc_id"]),
                "source_path": str(meta["source_path"]),
                "target_lang": str(meta["target_lang"]),
                "status": str(meta["status"]),
                "created_at": meta["created_at"],
                "updated_at": meta["updated_at"],
            }
        snapshot.update(self.get_job_stats(job_id))
        return snapshot

    def finalize_job(
        self,
        job_id: str,
        status: str = "completed",
        *,
        rendered_digest: str | None = None,
        artifacts: Mapping[str, str] | None = None,
    ) -> None:
        """Mark job metadata as completed or terminated.

        Fail-closed on ``completed``: refuses when the job row is missing, when
        non-terminal blocks remain, or when the job is already terminal (a
        concurrent cancel/lease-loss must not be rewritten to a false success).
        ``failed``/``cancelled`` stay permissive by design — the abort path must
        land a terminal write even mid-flight.

        ``rendered_digest`` and ``artifacts`` are written **in the same
        transaction** as the status flip. The digest used to be a separate
        ``set_job_metadata_value`` call *after* this one, which left a window
        where the job read ``completed`` with no digest at all. Nothing
        self-heals that state: ``is_delivery_stale`` treats a missing digest as
        "not stale" (it has to, for jobs that predate the marker), so the
        download endpoint would hand out a file rendered from text the ledger
        no longer holds. ``artifacts`` (the deliverable/report paths the
        download surface reads through ``output_file``) had the same defect
        until it was folded in here: the export hook persisted them after the
        event, so a crash in that window left a ``completed`` job with nothing
        to download and every surface reporting success. Both now commit
        together or not at all.
        """
        with self._get_conn() as conn:
            actual_id = self._resolve_actual_job_id(conn, job_id)
            conn.execute("BEGIN IMMEDIATE;")
            # The terminal write is the one a stale owner most wants to land;
            # verify the lease on this transaction's own connection.
            self.assert_writer_owner(conn)
            row = conn.execute(
                "SELECT job_id, status FROM job_meta WHERE job_id = ?", (actual_id,)
            ).fetchone()
            if row is None:
                conn.execute("ROLLBACK;")
                raise LedgerError(f"finalize_job: unknown job '{job_id}'")
            existing = str(row["status"])
            if status == "failed" and existing in ("cancelled",):
                # A cancel is authoritative against a late abort: an export or
                # worker failure that arrives afterwards must not rewrite it.
                # Idempotent no-op (not an error) so stages do not crash after
                # losing the race.
                logger.warning(
                    "finalize_job('failed') ignored for '%s': already cancelled", actual_id
                )
                conn.execute("ROLLBACK;")
                return
            if status == "completed" and existing == "cancelled":
                # A rerun the user explicitly started after a cancel may finish:
                # keeping the job cancelled forever stranded delivered artifacts
                # under a dead status. Cancel stays authoritative only while
                # nothing new completed.
                logger.info(
                    "finalize_job('completed') supersedes a cancellation for '%s'", actual_id
                )
            elif status == "completed" and existing == "failed":
                # ``failed`` is not authoritative against a real completion: a
                # job marked failed by a stale owner (its lease was reclaimed)
                # or by a previous attempt that the user resumed can still reach
                # export. Refusing here left delivered jobs reading ``failed``
                # and made every resume re-run the paid export. To get this far
                # the pipeline must have passed the non-terminal-block check
                # below, i.e. the work really is done.
                logger.info("finalize_job('completed') supersedes a failure for '%s'", actual_id)
            elif status in ("failed", "cancelled") and existing == "completed":
                # The mirror race: a stale owner's abort must not re-mark a job
                # the reclaiming worker already completed. ``failed``/``cancelled``
                # stay permissive only against non-terminal rows.
                logger.warning(
                    "finalize_job(%r) ignored for '%s': already completed",
                    status,
                    actual_id,
                )
                conn.execute("ROLLBACK;")
                return
            if status == "completed":
                placeholders = ",".join("?" * len(NON_TERMINAL_STATUSES))
                stale = conn.execute(
                    f"""
                    SELECT block_id FROM blocks
                    WHERE job_id = ? AND status IN ({placeholders})
                    LIMIT 11
                    """,
                    (actual_id, *NON_TERMINAL_STATUSES),
                ).fetchall()
                if stale:
                    sample = ", ".join(str(r["block_id"]) for r in stale[:10])
                    raise LedgerError(
                        f"finalize_job refused 'completed' for '{actual_id}': "
                        f"{len(stale)} non-terminal block(s) remain (e.g. {sample}); "
                        "run export (fail_non_terminal_blocks) or resume first"
                    )
            cursor = conn.execute(
                "UPDATE job_meta SET status = ?, updated_at = CURRENT_TIMESTAMP WHERE job_id = ?",
                (status, actual_id),
            )
            if cursor.rowcount == 0:
                raise LedgerError(f"finalize_job: unknown job '{job_id}'")
            if status in ("completed", "cancelled"):
                # ``last_error`` explains why a terminal job needs recovery. A
                # successful completion or an explicit cancel supersedes the
                # previous attempt's failure, so it must not remain attached to
                # the current terminal state. Removing it in this transaction
                # prevents a stale IntegrityViolationError from reappearing on a
                # later resume that actually finished the book.
                conn.execute(
                    "UPDATE job_meta "
                    "   SET metadata_json = json_remove("
                    "       COALESCE(NULLIF(metadata_json, ''), '{}'), '$.last_error') "
                    " WHERE job_id = ?",
                    (actual_id,),
                )
            if rendered_digest is not None:
                # Same transaction as the status flip: json_set keeps the rest
                # of metadata_json untouched, and a failed digest write rolls
                # the completion back rather than leaving it undeliverable.
                conn.execute(
                    "UPDATE job_meta "
                    "   SET metadata_json = json_set("
                    "       COALESCE(NULLIF(metadata_json, ''), '{}'), ?, json(?)) "
                    " WHERE job_id = ?",
                    (
                        "$." + json.dumps(RENDERED_TEXT_DIGEST_KEY),
                        json.dumps(rendered_digest, ensure_ascii=False),
                        actual_id,
                    ),
                )
            if artifacts:
                # Same transaction, same reason as the digest above: a pointer
                # that lands after the status flip is a pointer a crash can
                # drop, and the job then reads completed with nothing to
                # download. json_set keeps every other metadata key intact.
                for key, value in artifacts.items():
                    if value is None:
                        continue
                    conn.execute(
                        "UPDATE job_meta "
                        "   SET metadata_json = json_set("
                        "       COALESCE(NULLIF(metadata_json, ''), '{}'), ?, json(?)) "
                        " WHERE job_id = ?",
                        (
                            "$." + json.dumps(str(key)),
                            json.dumps(str(value), ensure_ascii=False),
                            actual_id,
                        ),
                    )
            conn.execute("COMMIT;")

    def record_artifact_report(self, job_id: str, report: dict[str, Any]) -> None:
        """Persist artifact gate results into job_meta.metadata_json."""
        # One writer per metadata key: go through set_job_metadata_value, which
        # reads and writes inside BEGIN IMMEDIATE (reading the preimage outside
        # its own transaction is the lost-update shape that guard prevents).
        self.set_job_metadata_value(job_id, "artifact_report", report)

    def get_artifact_report(self, job_id: str) -> dict[str, Any] | None:
        """Retrieve artifact gate report from job_meta.metadata_json if present."""
        with self._get_conn() as conn:
            actual_id = self._resolve_actual_job_id(conn, job_id)
            cursor = conn.execute(
                "SELECT metadata_json FROM job_meta WHERE job_id = ?", (actual_id,)
            )
            row = cursor.fetchone()
            if row and row["metadata_json"]:
                try:
                    meta = json.loads(row["metadata_json"])
                    if isinstance(meta, dict) and "artifact_report" in meta:
                        res = meta["artifact_report"]
                        if isinstance(res, dict):
                            return cast(dict[str, Any], res)
                except Exception as exc:
                    # Corrupt metadata must not break the read, but a torn
                    # value and an absent visual report should not look
                    # identical to whoever is debugging the job.
                    logger.debug("Unreadable artifact_report metadata for %s: %s", job_id, exc)
                    return None
            return None

    def record_page_geometry(self, job_id: str, pages: Sequence[Mapping[str, Any]]) -> int:
        """Upsert one row per page into ``page_geometry``; return the row count.

        Written once per render, replacing any previous measurement for the same
        page: a re-render at a different size must not leave two contradictory
        answers to "how big was page 12".

        Only the columns this table declares are read from each mapping, so a
        caller may pass the renderer's own per-page dict without projecting it
        first. A malformed row (a non-integer page) is skipped rather than
        aborting the batch: geometry is an audit record, and losing all of it
        because one page's number was a string is a worse outcome than losing
        that page.
        """
        rows: list[tuple[Any, ...]] = []
        for page in pages:
            try:
                page_no = int(page["page_no"])
            except (KeyError, TypeError, ValueError):
                logger.debug("Skipping page geometry with no usable page_no: %r", page)
                continue
            rows.append(
                (
                    job_id,
                    page_no,
                    page.get("page_w_pt"),
                    page.get("page_h_pt"),
                    page.get("measured_size_pt"),
                    page.get("measured_leading_pt"),
                    page.get("delivered_size_pt"),
                    page.get("delivered_leading_em"),
                    page.get("tracking_em"),
                    page.get("tier"),
                    None if page.get("fits") is None else int(bool(page.get("fits"))),
                )
            )
        if not rows:
            return 0
        with self._get_conn() as conn:
            actual_id = self._resolve_actual_job_id(conn, job_id)
            conn.execute("BEGIN IMMEDIATE;")
            # Page geometry is recorded after the artifact gate, long after the
            # render; a stale owner must not overwrite the successor's audit.
            self.assert_writer_owner(conn)
            try:
                conn.executemany(
                    """
                    INSERT INTO page_geometry (
                        job_id, page_no, page_w_pt, page_h_pt,
                        measured_size_pt, measured_leading_pt,
                        delivered_size_pt, delivered_leading_em,
                        tracking_em, tier, fits
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(job_id, page_no) DO UPDATE SET
                        page_w_pt = excluded.page_w_pt,
                        page_h_pt = excluded.page_h_pt,
                        measured_size_pt = excluded.measured_size_pt,
                        measured_leading_pt = excluded.measured_leading_pt,
                        delivered_size_pt = excluded.delivered_size_pt,
                        delivered_leading_em = excluded.delivered_leading_em,
                        tracking_em = excluded.tracking_em,
                        tier = excluded.tier,
                        fits = excluded.fits
                    """,
                    [(actual_id, *row[1:]) for row in rows],
                )
                conn.execute("COMMIT;")
            except BaseException:
                with suppress(Exception):
                    conn.execute("ROLLBACK;")
                raise
        return len(rows)

    def retrieve_page_geometry(self, job_id: str) -> dict[int, dict[str, Any]]:
        """Every stored page's geometry for ``job_id``, keyed by page number.

        Empty when the job never rendered under a build that wrote this table —
        which is the ordinary case for a ledger from an earlier run, and must
        read as "not measured", not as an error.
        """
        with self._get_conn() as conn:
            actual_id = self._resolve_actual_job_id(conn, job_id)
            try:
                fetched = conn.execute(
                    "SELECT page_no, page_w_pt, page_h_pt, measured_size_pt, "
                    "measured_leading_pt, delivered_size_pt, delivered_leading_em, "
                    "tracking_em, tier, fits "
                    "FROM page_geometry WHERE job_id = ? ORDER BY page_no",
                    (actual_id,),
                ).fetchall()
            except sqlite3.Error as exc:
                logger.debug("page_geometry unreadable for %s: %s", job_id, exc)
                return {}
            return {
                int(row["page_no"]): {
                    "page_no": int(row["page_no"]),
                    "page_w_pt": row["page_w_pt"],
                    "page_h_pt": row["page_h_pt"],
                    "measured_size_pt": row["measured_size_pt"],
                    "measured_leading_pt": row["measured_leading_pt"],
                    "delivered_size_pt": row["delivered_size_pt"],
                    "delivered_leading_em": row["delivered_leading_em"],
                    "tracking_em": row["tracking_em"],
                    "tier": row["tier"],
                    "fits": None if row["fits"] is None else bool(row["fits"]),
                }
                for row in fetched
            }
