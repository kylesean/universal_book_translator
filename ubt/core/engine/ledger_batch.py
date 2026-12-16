"""Batch API reservation and status tracking mixin for SQLiteJobLedger."""

from __future__ import annotations

from ubt.core.engine.ledger_base import (
    logger,
)
from ubt.core.engine.ledger_shared import (
    _LedgerHost,
)


class LedgerBatchMixin(_LedgerHost):
    """Batch API job persistence and create-reservation."""

    # ------------------------------------------------------------------
    # Batch API job persistence
    # ------------------------------------------------------------------

    # Batch statuses that mean "still consuming the provider's job queue";
    # anything else is terminal and must not be resumed.
    LIVE_BATCH_STATUSES: frozenset[str] = frozenset(
        {"submitted", "validating", "in_progress", "finalizing"}
    )

    # Statuses a restart must *resume* rather than re-create. ``completed`` is
    # the provider's terminal status but the batch is not yet consumed: results
    # have not been fetched and persisted (the router writes ``completed``
    # during polling and ``consumed`` only after it reaps the output file). A
    # crash in that window that re-created the batch would re-submit the same
    # payload and double-bill it, so ``completed`` resumes and the poll loop
    # re-fetches.
    RESUMABLE_BATCH_STATUSES: frozenset[str] = LIVE_BATCH_STATUSES | {"completed"}

    def find_live_batch_for_job(self, job_id: str, *, exclude_key: str) -> str | None:
        """Return the batch_id of another unfinished batch for ``job_id``.

        A restart whose payload changed (a glossary edit, a new block set) gets a
        fresh idempotency key, so ``reserve_batch_job`` creates a *new* provider
        batch while the superseded one keeps billing until it is cancelled.
        The router uses this to abandon the superseded batch first.
        """
        placeholders = ",".join("?" * len(self.RESUMABLE_BATCH_STATUSES))
        with self._get_conn() as conn:
            row = conn.execute(
                f"""
                SELECT batch_id FROM batch_jobs
                WHERE job_id = ? AND idempotency_key != ? AND status IN ({placeholders})
                ORDER BY created_at ASC
                LIMIT 1
                """,
                (job_id, exclude_key, *sorted(self.RESUMABLE_BATCH_STATUSES)),
            ).fetchone()
            return str(row["batch_id"]) if row else None

    def update_batch_job_status(self, batch_id: str, status: str) -> None:
        """Record a Batch API status transition (terminal or intermediate)."""
        with self._get_conn() as conn:
            conn.execute("BEGIN IMMEDIATE;")
            # Inside the same transaction as the write: a lease reclaimed
            # between a pre-check and this commit cannot slip through.
            self.assert_writer_owner(conn)
            conn.execute(
                """
                UPDATE batch_jobs
                SET status = ?, updated_at = CURRENT_TIMESTAMP
                WHERE batch_id = ?
                """,
                (status, batch_id),
            )
            conn.execute("COMMIT;")

    def is_batch_live(self, batch_id: str) -> bool:
        """Whether the provider batch may still consume its queue.

        A missing row answers ``True``: with no recorded status the safe action
        is to cancel (it may be billing) rather than assume it finished.
        """
        with self._get_conn() as conn:
            row = conn.execute(
                "SELECT status FROM batch_jobs WHERE batch_id = ?", (batch_id,)
            ).fetchone()
        if row is None:
            return True
        return str(row["status"]) in self.LIVE_BATCH_STATUSES

    # A batch_id is only known *after* the provider call returns, so a crash
    # between ``create_batch_job`` and persisting that id would re-submit (and
    # re-bill) the whole batch on restart. To close the gap, a worker first
    # reserves the right to create by inserting a deterministic sentinel row
    # keyed on the idempotency key; the PK on ``batch_id`` makes concurrent
    # reservations mutually exclusive. ``finalize_batch_job`` then atomically
    # promotes the sentinel to the real id. ``creating`` is deliberately NOT a
    # live status, so a still-in-flight reservation is never mistaken for a
    # pollable batch.
    BATCH_CREATING_LEASE_SECONDS: float = 900.0

    def reserve_batch_job(
        self, idempotency_key: str, job_id: str, *, lease_seconds: float | None = None
    ) -> tuple[str, str | None]:
        """Claim the right to create the batch for ``idempotency_key``.

        Returns ``(outcome, batch_id)``:

        - ``("resume", batch_id)`` — a live or completed-but-unconsumed batch
          already exists; poll (and, when completed, fetch) it instead of
          re-creating and re-billing the same payload.
        - ``("create", None)`` — the caller owns the create (fresh reservation,
          or a stale one handed over from a worker that died mid-create).
        - ``("pending", None)`` — another worker holds a fresh reservation and
          is submitting right now; do not create a duplicate.

        The whole check-and-reserve runs in one ``BEGIN IMMEDIATE`` transaction
        so two workers can never both conclude "nobody created this batch yet".
        ``lease_seconds`` overrides the staleness horizon (test seam).
        """
        sentinel = f"creating:{idempotency_key}"
        horizon = self.BATCH_CREATING_LEASE_SECONDS if lease_seconds is None else lease_seconds
        live_placeholders = ",".join("?" * len(self.RESUMABLE_BATCH_STATUSES))
        with self._get_conn() as conn:
            conn.execute("BEGIN IMMEDIATE;")
            # Inside the same transaction as the write: a lease reclaimed
            # between a pre-check and this commit cannot slip through.
            self.assert_writer_owner(conn)
            try:
                live = conn.execute(
                    f"""
                    SELECT batch_id FROM batch_jobs
                    WHERE idempotency_key = ? AND status IN ({live_placeholders})
                    ORDER BY created_at ASC
                    LIMIT 1
                    """,
                    (idempotency_key, *sorted(self.RESUMABLE_BATCH_STATUSES)),
                ).fetchone()
                if live is not None:
                    conn.execute("COMMIT;")
                    return ("resume", str(live["batch_id"]))
                claimed = conn.execute(
                    """
                    INSERT INTO batch_jobs (batch_id, job_id, idempotency_key, status)
                    VALUES (?, ?, ?, 'creating')
                    ON CONFLICT(batch_id) DO NOTHING
                    """,
                    (sentinel, job_id, idempotency_key),
                )
                if claimed.rowcount == 1:
                    conn.execute("COMMIT;")
                    return ("create", None)
                # Sentinel exists: adopt it only if its owner is stale.
                stale = conn.execute(
                    """
                    UPDATE batch_jobs
                    SET job_id = ?, updated_at = CURRENT_TIMESTAMP
                    WHERE batch_id = ?
                      AND updated_at < datetime('now', ?)
                    """,
                    (job_id, sentinel, f"{-horizon} seconds"),
                )
                conn.execute("COMMIT;")
                if stale.rowcount == 1:
                    # The dead owner may have paid for a batch whose id never
                    # reached the ledger (crash between the provider call and
                    # ``finalize_batch_job``). The id is unknowable now, so the
                    # only honest record is a loud one: this submission may be
                    # a second charge for the same payload. Warning here, not
                    # at the call site: the sentinel is consumed by this
                    # handover, and a successful ``finalize_batch_job`` would
                    # overwrite the adopted row -- this is the one point where
                    # the takeover is observable.
                    logger.warning(
                        "Adopted stale batch reservation %s (job %s): the previous "
                        "owner died mid-create and a batch it submitted may remain "
                        "unrecorded (paid but uncancellable)",
                        sentinel,
                        job_id,
                    )
                    return ("create", None)
                return ("pending", None)
            except BaseException:
                self._safe_rollback()
                raise

    def finalize_batch_job(
        self, idempotency_key: str, batch_id: str, status: str = "submitted"
    ) -> None:
        """Promote the reservation sentinel to the real ``batch_id``.

        Run immediately after ``create_batch_job`` returns; a single atomic
        UPDATE means a crash either leaves the reclaimable sentinel or a fully
        registered live batch — never a paid-for batch with no recorded id.

        If the sentinel is gone (a slow worker's reservation was reclaimed by a
        second worker that already promoted its own batch), the UPDATE matches
        no row. Dropping the id here would leave a **paid** batch unrecorded and
        therefore uncancellable and invisible to ``find_live_batch_for_job``, so
        the batch is registered as its own row instead.
        """
        sentinel = f"creating:{idempotency_key}"
        with self._get_conn() as conn:
            conn.execute("BEGIN IMMEDIATE;")
            # Inside the same transaction as the write: a lease reclaimed
            # between a pre-check and this commit cannot slip through.
            self.assert_writer_owner(conn)
            try:
                promoted = conn.execute(
                    """
                    UPDATE batch_jobs
                    SET batch_id = ?, status = ?, updated_at = CURRENT_TIMESTAMP
                    WHERE batch_id = ?
                    """,
                    (batch_id, status, sentinel),
                )
                if promoted.rowcount == 0:
                    # Record the already-paid batch anyway (job_id from the
                    # sentinel's original claim if it survived, else empty).
                    owner = conn.execute(
                        "SELECT job_id FROM batch_jobs WHERE batch_id = ?", (sentinel,)
                    ).fetchone()
                    conn.execute(
                        """
                        INSERT INTO batch_jobs (batch_id, job_id, idempotency_key, status)
                        VALUES (?, ?, ?, ?)
                        ON CONFLICT(batch_id) DO NOTHING
                        """,
                        (batch_id, str(owner["job_id"]) if owner else "", idempotency_key, status),
                    )
                conn.execute("COMMIT;")
            except BaseException:
                self._safe_rollback()
                raise
