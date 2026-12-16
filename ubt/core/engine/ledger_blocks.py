"""Block-level pagination, checkpoints, and agent lease mixin for SQLiteJobLedger."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from contextlib import suppress
from typing import Any, cast

from ubt.core.engine.ledger_base import (
    NON_TERMINAL_STATUSES,
    _upsert_blocks_batch,
    logger,
)
from ubt.core.engine.ledger_shared import (
    AGENT_SESSION_KEY,
    MAX_CUMULATIVE_REDRAFTS,
    AgentSessionState,
    _chapter_match,
    _compact_submitted_packages,
    _is_recoverable_config_failure,
    _LedgerHost,
    _LedgerHostWithMetadata,
    _style_json,
)
from ubt.core.exceptions import LedgerError
from ubt.core.ir.models import (
    TERMINAL_STATUSES,
    BlockStatus,
    BlockType,
    ChapterIR,
    FlowID,
    IRBlock,
)
from ubt.core.qe.defect_taxonomy import (
    RETRYABLE_CONFIG_DRAFT_PREFIX,
    TRANSIENT_FAILURE_PREFIXES,
    ErrorFlagKind,
    classify_error_flag,
    has_triage_verdict,
    is_repair_only_transient_failure,
    is_transient_failure,
)


class LedgerBlocksMixin(_LedgerHost):
    """Block writes, checkpoints and status/type/chapter reads."""

    def claim_next_agent_work(
        self,
        job_id: str,
        *,
        package_id: str,
        lease_token_hash: str,
        expires_at: float,
        now: float,
        limit: int,
        package_state: dict[str, Any] | None = None,
        repair_rounds_cap: int | None = None,
    ) -> tuple[list[IRBlock], dict[str, Any]]:
        """Select and lease the next Agent package in one transaction.

        Selection and the lease must share one transaction: two concurrent
        claims could otherwise read the same pending rows before either write
        committed. This method performs the read and the ``BEGIN IMMEDIATE``
        write under one connection lock, so at most one claim can win a block.

        Repair candidates take precedence over fresh blocks, and a package is
        homogeneous: when any repair is pending the claim contains only repairs;
        otherwise it contains only fresh blocks. Mixing the two would make a
        single prompt kind and ``repair_rounds`` accounting wrong for part of
        the package. The returned blocks are the rows as they were before being
        marked ``drafted``; their status is persisted as ``expected_statuses``
        so lease expiry can restore the correct pre-claim state.
        """
        if limit < 1:
            raise LedgerError("Agent claim limit must be positive")
        with self._get_conn() as conn:
            conn.execute("BEGIN IMMEDIATE;")
            # Inside the same transaction as the write: a lease reclaimed
            # between a pre-check and this commit cannot slip through.
            self.assert_writer_owner(conn)
            actual_id = self._resolve_actual_job_id(conn, job_id)
            row = conn.execute(
                "SELECT metadata_json FROM job_meta WHERE job_id = ?", (actual_id,)
            ).fetchone()
            if row is None:
                conn.execute("ROLLBACK;")
                raise LedgerError(f"cannot claim work: unknown job '{job_id}'")
            try:
                meta = json.loads(row["metadata_json"] or "{}")
            except (TypeError, ValueError) as exc:
                conn.execute("ROLLBACK;")
                raise LedgerError(
                    f"job_meta.metadata_json for '{actual_id}' is corrupt; "
                    "refusing to claim Agent work"
                ) from exc
            if not isinstance(meta, dict):
                conn.execute("ROLLBACK;")
                raise LedgerError(f"job_meta.metadata_json for '{actual_id}' is not a JSON object")
            session = meta.get(AGENT_SESSION_KEY)
            if (
                isinstance(session, dict)
                and session.get("state") == AgentSessionState.FINISHING.value
            ):
                conn.execute("ROLLBACK;")
                raise LedgerError(
                    f"Agent job {job_id} is finishing; wait for ubt_agent_finish to return"
                )
            # ``repair_rounds_cap == 0`` is the provider path's spelling of "repair
            # disabled" (``fetch_repair_eligible_blocks`` then matches no block).
            # It must not fall through to "no filter at all", which is what an
            # unguarded ``cap > 0`` branch did: an operator who turned repair off
            # still had repair packages handed out to a paying Agent host.
            status = BlockStatus.PENDING if repair_rounds_cap == 0 else BlockStatus.REPAIR_PENDING
            # Exhausted repairs are not re-leasable. The provider path's
            # ``fetch_repair_eligible_blocks`` has always applied the rounds
            # cap; this query did not, so an Agent host could re-claim the same
            # hopeless block forever (paying for each attempt) instead of
            # letting ``finish`` route it to a human.
            #
            # ``<=``, not ``<``: the Agent path deliberately grants one attempt
            # past ``max_repair_rounds`` (the escalation round the provider path
            # buys via ``escalation_extra_rounds``). With a cap of 2, a block
            # starting at round 0 is claimable at 0, 1 and 2 — three attempts —
            # and the third submission leaves it at 3, past the gate.
            cap = int(repair_rounds_cap) if repair_rounds_cap else 0
            repair_clause = " AND repair_rounds <= ?" if cap > 0 else ""
            repair_params: tuple[Any, ...] = (cap,) if cap > 0 else ()
            candidates = conn.execute(
                f"""
                SELECT * FROM blocks
                 WHERE job_id = ? AND skip_translate = 0 AND status = ?{repair_clause}
                 ORDER BY spine_index ASC, block_id ASC
                 LIMIT ?
                """,
                (actual_id, status.value, *repair_params, int(limit)),
            ).fetchall()
            if not candidates:
                status = BlockStatus.PENDING
                candidates = conn.execute(
                    """
                    SELECT * FROM blocks
                     WHERE job_id = ? AND skip_translate = 0 AND status = ?
                     ORDER BY spine_index ASC, block_id ASC
                     LIMIT ?
                    """,
                    (actual_id, status.value, int(limit)),
                ).fetchall()
            blocks = [self._row_to_block(r) for r in candidates]
            if not blocks:
                conn.execute("ROLLBACK;")
                return [], {}
            expected_by_block = {block.id: block.status.value for block in blocks}
            if not isinstance(session, dict):
                session = {}
            packages = session.get("packages")
            if not isinstance(packages, dict):
                packages = {}
            package = {
                "package_id": package_id,
                "lease_token_hash": lease_token_hash,
                "expires_at": float(expires_at),
                "claimed_at": float(now),
                "block_ids": [block.id for block in blocks],
                "expected_statuses": expected_by_block,
                "kind": "repair" if status is BlockStatus.REPAIR_PENDING else "translate",
                "state": "claimed",
                **(package_state or {}),
            }
            packages[package_id] = package
            # Every claim rewrites the whole session: compact the spent
            # packages here too, or the map this commit serializes still
            # carries every prior package's per-block payload.
            _compact_submitted_packages(packages)
            session["packages"] = packages
            session["state"] = AgentSessionState.AWAITING_AGENT.value
            session["updated_at"] = float(now)
            meta[AGENT_SESSION_KEY] = session
            conn.execute(
                "UPDATE job_meta SET metadata_json = ?, updated_at = CURRENT_TIMESTAMP "
                "WHERE job_id = ?",
                (json.dumps(meta, ensure_ascii=False), actual_id),
            )
            placeholders = ",".join("?" for _ in blocks)
            conn.execute(
                f"UPDATE blocks SET status = ?, updated_at = CURRENT_TIMESTAMP "
                f"WHERE job_id = ? AND block_id IN ({placeholders})",
                (BlockStatus.DRAFTED.value, actual_id, *[block.id for block in blocks]),
            )
            conn.execute("COMMIT;")
            self._mark_blocks_changed()
            return blocks, package

    def submit_agent_work(
        self,
        job_id: str,
        *,
        package_id: str,
        lease_token_hash: str,
        now: float,
        updates: list[dict[str, Any]],
        package_state: dict[str, Any] | None = None,
        submission_hash: str | None = None,
    ) -> dict[str, Any]:
        """Atomically accept one Agent submission.

        The lease is checked against the stored digest; every block must belong
        to the package and still be ``drafted`` (the claim marker). The package
        becomes ``submitted`` in the same transaction as the block updates, so a
        crash can never leave translated blocks attached to a still-claimable
        package.

        Repeating an identical submission is idempotent: the package is already
        ``submitted`` and the method returns its stored state. A different
        submission for that package is a conflict.
        """
        with self._get_conn() as conn:
            conn.execute("BEGIN IMMEDIATE;")
            # Inside the same transaction as the write: a lease reclaimed
            # between a pre-check and this commit cannot slip through.
            self.assert_writer_owner(conn)
            actual_id = self._resolve_actual_job_id(conn, job_id)
            row = conn.execute(
                "SELECT metadata_json FROM job_meta WHERE job_id = ?", (actual_id,)
            ).fetchone()
            if row is None:
                conn.execute("ROLLBACK;")
                raise LedgerError(f"cannot submit work: unknown job '{job_id}'")
            try:
                meta = json.loads(row["metadata_json"] or "{}")
            except (TypeError, ValueError) as exc:
                conn.execute("ROLLBACK;")
                raise LedgerError(
                    f"job_meta.metadata_json for '{actual_id}' is corrupt; "
                    "refusing to accept Agent work"
                ) from exc
            if not isinstance(meta, dict):
                conn.execute("ROLLBACK;")
                raise LedgerError(f"job_meta.metadata_json for '{actual_id}' is not a JSON object")
            session = meta.get(AGENT_SESSION_KEY)
            packages = session.get("packages") if isinstance(session, dict) else None
            package = packages.get(package_id) if isinstance(packages, dict) else None
            if not isinstance(package, dict):
                conn.execute("ROLLBACK;")
                raise LedgerError(f"unknown Agent package: {package_id}")
            if not isinstance(session, dict):
                conn.execute("ROLLBACK;")
                raise LedgerError("Agent session metadata is not an object")
            if not isinstance(packages, dict):
                conn.execute("ROLLBACK;")
                raise LedgerError("Agent package map is not an object")
            state = str(package.get("state") or "")
            if session.get("state") == AgentSessionState.FINISHING.value and state != "submitted":
                conn.execute("ROLLBACK;")
                raise LedgerError(
                    f"Agent job {job_id} is finishing; this package can no longer be submitted"
                )
            if package.get("lease_token_hash") != lease_token_hash:
                conn.execute("ROLLBACK;")
                raise LedgerError("Agent lease token does not match this package")
            if state == "submitted":
                if submission_hash and package.get("submission_hash") != submission_hash:
                    conn.execute("ROLLBACK;")
                    raise LedgerError(
                        f"Agent package {package_id} was already submitted with different text"
                    )
                conn.execute("ROLLBACK;")
                return package
            if state != "claimed":
                conn.execute("ROLLBACK;")
                raise LedgerError(
                    f"Agent package {package_id} is {state or 'unknown'}, not claimable for submit"
                )
            expires_at = float(package.get("expires_at") or 0.0)
            if now > expires_at:
                conn.execute("ROLLBACK;")
                raise LedgerError(
                    f"Agent package {package_id} lease expired at {expires_at:.0f}; "
                    "claim a fresh package"
                )
            package_blocks = [str(b) for b in package.get("block_ids", [])]
            update_ids = [str(item.get("block_id")) for item in updates]
            if sorted(update_ids) != sorted(package_blocks):
                conn.execute("ROLLBACK;")
                raise LedgerError(
                    "Agent submission must update exactly the package's blocks "
                    f"(expected {len(package_blocks)}, got {len(update_ids)})"
                )
            placeholders = ",".join("?" for _ in package_blocks)
            rows = conn.execute(
                f"SELECT block_id, status FROM blocks "
                f"WHERE job_id = ? AND block_id IN ({placeholders})",
                (actual_id, *package_blocks),
            ).fetchall()
            statuses = {str(r["block_id"]): str(r["status"]) for r in rows}
            wrong = {
                block_id: status
                for block_id, status in statuses.items()
                if status != BlockStatus.DRAFTED.value
            }
            if wrong:
                conn.execute("ROLLBACK;")
                raise LedgerError(
                    "Agent package blocks changed while it was leased: "
                    + ", ".join(f"{b}={s}" for b, s in sorted(wrong.items())[:10])
                )
            for item in updates:
                fields = ["status = ?", "target_text = ?", "updated_at = CURRENT_TIMESTAMP"]
                params: list[Any] = [
                    (
                        item["status"].value
                        if isinstance(item["status"], BlockStatus)
                        else str(item["status"])
                    ),
                    item.get("target_text"),
                ]
                optional = {
                    "draft_text": "draft_text = ?",
                    "mtqe_score": "mtqe_score = ?",
                    "repair_rounds": "repair_rounds = ?",
                    "mqm_severity": "mqm_severity = ?",
                }
                for key, clause in optional.items():
                    if key in item:
                        fields.append(clause)
                        params.append(item[key])
                if "error_flags" in item:
                    fields.append("error_flags_json = ?")
                    params.append(json.dumps(item["error_flags"], ensure_ascii=False))
                if "mqm_spans" in item:
                    fields.append("mqm_spans_json = ?")
                    params.append(json.dumps(item["mqm_spans"], ensure_ascii=False))
                if "style" in item:
                    fields.append("style_json = ?")
                    params.append(_style_json(item["style"]))
                params.extend([item["block_id"], actual_id])
                conn.execute(
                    f"UPDATE blocks SET {', '.join(fields)} WHERE block_id = ? AND job_id = ?",
                    params,
                )
            package.update(package_state or {})
            if submission_hash:
                package["submission_hash"] = submission_hash
            package["state"] = "submitted"
            package["submitted_at"] = float(now)
            packages[package_id] = package
            # This package just became terminal, and every submit rewrites the
            # whole map: drop the spent per-block payloads from it and from
            # every previously submitted package in the same write.
            _compact_submitted_packages(packages)
            session["packages"] = packages
            session["state"] = AgentSessionState.AWAITING_AGENT.value
            session["updated_at"] = float(now)
            meta[AGENT_SESSION_KEY] = session
            conn.execute(
                "UPDATE job_meta SET metadata_json = ?, updated_at = CURRENT_TIMESTAMP "
                "WHERE job_id = ?",
                (json.dumps(meta, ensure_ascii=False), actual_id),
            )
            conn.execute("COMMIT;")
            self._mark_blocks_changed()
            return package

    def agent_session_packages(self, job_id: str) -> dict[str, dict[str, Any]]:
        """Return the Agent package map as a defensive copy."""
        raw = cast("_LedgerHostWithMetadata", self).get_job_metadata_value(
            job_id, AGENT_SESSION_KEY
        )
        if not isinstance(raw, dict):
            return {}
        packages = raw.get("packages")
        if not isinstance(packages, dict):
            return {}
        return {
            str(package_id): dict(package)
            for package_id, package in packages.items()
            if isinstance(package, dict)
        }

    def expire_agent_packages(self, job_id: str, *, now: float) -> list[str]:
        """Release expired, unsubmitted Agent leases and re-pend their blocks.

        Expiry is a maintenance operation, not a state transition the Agent can
        perform: a package that was leased but never submitted must become
        claimable again. The block reset and lease release commit together.
        """
        expired: list[str] = []
        with self._get_conn() as conn:
            conn.execute("BEGIN IMMEDIATE;")
            # Inside the same transaction as the write: a lease reclaimed
            # between a pre-check and this commit cannot slip through.
            self.assert_writer_owner(conn)
            actual_id = self._resolve_actual_job_id(conn, job_id)
            row = conn.execute(
                "SELECT metadata_json FROM job_meta WHERE job_id = ?", (actual_id,)
            ).fetchone()
            if row is None:
                conn.execute("ROLLBACK;")
                return []
            try:
                meta = json.loads(row["metadata_json"] or "{}")
            except (TypeError, ValueError):
                conn.execute("ROLLBACK;")
                return []
            if not isinstance(meta, dict):
                conn.execute("ROLLBACK;")
                return []
            session = meta.get(AGENT_SESSION_KEY)
            packages = session.get("packages") if isinstance(session, dict) else None
            if not isinstance(packages, dict):
                conn.execute("ROLLBACK;")
                return []
            if not isinstance(session, dict):
                conn.execute("ROLLBACK;")
                return []
            for package_id, package in list(packages.items()):
                if not isinstance(package, dict) or package.get("state") != "claimed":
                    continue
                if float(package.get("expires_at") or 0.0) >= now:
                    continue
                block_ids = [str(b) for b in package.get("block_ids", [])]
                if block_ids:
                    expected = package.get("expected_statuses")
                    for block_id in block_ids:
                        restore = (
                            str(expected.get(block_id))
                            if isinstance(expected, dict) and expected.get(block_id)
                            else BlockStatus.PENDING.value
                        )
                        conn.execute(
                            "UPDATE blocks SET status = ?, updated_at = CURRENT_TIMESTAMP "
                            "WHERE job_id = ? AND block_id = ? AND status = ?",
                            (restore, actual_id, block_id, BlockStatus.DRAFTED.value),
                        )
                package["state"] = "expired"
                package["expired_at"] = float(now)
                expired.append(package_id)
            if expired:
                session["packages"] = packages
                session["updated_at"] = float(now)
                meta[AGENT_SESSION_KEY] = session
                conn.execute(
                    "UPDATE job_meta SET metadata_json = ?, updated_at = CURRENT_TIMESTAMP "
                    "WHERE job_id = ?",
                    (json.dumps(meta, ensure_ascii=False), actual_id),
                )
                conn.execute("COMMIT;")
                self._mark_blocks_changed()
                return expired
            conn.execute("ROLLBACK;")
            return []

    def begin_agent_finish(self, job_id: str, *, now: float) -> list[str]:
        """Expire stale leases and atomically enter the finishing state.

        Returns the ids of packages that are still actively leased. When that
        list is non-empty the session stays ``awaiting_agent`` and no caller may
        screen or render its drafted blocks. When it is empty the session becomes
        ``finishing`` in the same transaction that released every expired
        package, so a concurrent claim cannot slip in between the check and the
        quality screen.
        """
        active: list[str] = []
        with self._get_conn() as conn:
            conn.execute("BEGIN IMMEDIATE;")
            # Inside the same transaction as the write: a lease reclaimed
            # between a pre-check and this commit cannot slip through.
            self.assert_writer_owner(conn)
            actual_id = self._resolve_actual_job_id(conn, job_id)
            row = conn.execute(
                "SELECT metadata_json FROM job_meta WHERE job_id = ?", (actual_id,)
            ).fetchone()
            if row is None:
                conn.execute("ROLLBACK;")
                raise LedgerError(f"cannot finish: unknown job '{job_id}'")
            try:
                meta = json.loads(row["metadata_json"] or "{}")
            except (TypeError, ValueError) as exc:
                conn.execute("ROLLBACK;")
                raise LedgerError(
                    f"job_meta.metadata_json for '{actual_id}' is corrupt; "
                    "refusing to finish Agent work"
                ) from exc
            if not isinstance(meta, dict):
                conn.execute("ROLLBACK;")
                raise LedgerError(f"job_meta.metadata_json for '{actual_id}' is not a JSON object")
            session = meta.get(AGENT_SESSION_KEY)
            if not isinstance(session, dict):
                conn.execute("ROLLBACK;")
                raise LedgerError(f"Agent job {job_id} has no Agent session")
            packages = session.get("packages")
            if not isinstance(packages, dict):
                conn.execute("ROLLBACK;")
                raise LedgerError(f"Agent job {job_id} has a malformed package map")
            for package_id, package in list(packages.items()):
                if not isinstance(package, dict) or package.get("state") != "claimed":
                    continue
                if float(package.get("expires_at") or 0.0) >= now:
                    active.append(str(package_id))
                    continue
                block_ids = [str(block_id) for block_id in package.get("block_ids", [])]
                expected = package.get("expected_statuses")
                for block_id in block_ids:
                    restore = (
                        str(expected.get(block_id))
                        if isinstance(expected, dict) and expected.get(block_id)
                        else BlockStatus.PENDING.value
                    )
                    conn.execute(
                        "UPDATE blocks SET status = ?, updated_at = CURRENT_TIMESTAMP "
                        "WHERE job_id = ? AND block_id = ? AND status = ?",
                        (restore, actual_id, block_id, BlockStatus.DRAFTED.value),
                    )
                package["state"] = "expired"
                package["expired_at"] = float(now)
            session["packages"] = packages
            session["state"] = (
                AgentSessionState.AWAITING_AGENT.value
                if active
                else AgentSessionState.FINISHING.value
            )
            session["updated_at"] = float(now)
            meta[AGENT_SESSION_KEY] = session
            conn.execute(
                "UPDATE job_meta SET metadata_json = ?, updated_at = CURRENT_TIMESTAMP "
                "WHERE job_id = ?",
                (json.dumps(meta, ensure_ascii=False), actual_id),
            )
            conn.execute("COMMIT;")
            self._mark_blocks_changed()
            return active

    def set_agent_session_state(
        self, job_id: str, state: AgentSessionState | str, *, now: float
    ) -> None:
        """Update only the durable Agent state, preserving packages and leases.

        The state is the enumerated session machine (see
        :class:`AgentSessionState`); accepting raw strings unchecked would let
        a typo mint a state no guard reads.
        """
        try:
            state_value = AgentSessionState(state).value
        except ValueError as exc:
            raise LedgerError(
                f"unknown Agent session state {state!r}; expected one of "
                f"{[s.value for s in AgentSessionState]}"
            ) from exc
        with self._get_conn() as conn:
            conn.execute("BEGIN IMMEDIATE;")
            # Inside the same transaction as the write: a lease reclaimed
            # between a pre-check and this commit cannot slip through.
            self.assert_writer_owner(conn)
            actual_id = self._resolve_actual_job_id(conn, job_id)
            row = conn.execute(
                "SELECT metadata_json FROM job_meta WHERE job_id = ?", (actual_id,)
            ).fetchone()
            if row is None:
                conn.execute("ROLLBACK;")
                raise LedgerError(f"cannot update Agent state: unknown job '{job_id}'")
            try:
                meta = json.loads(row["metadata_json"] or "{}")
            except (TypeError, ValueError) as exc:
                conn.execute("ROLLBACK;")
                raise LedgerError(f"job_meta.metadata_json for '{actual_id}' is corrupt") from exc
            if not isinstance(meta, dict):
                conn.execute("ROLLBACK;")
                raise LedgerError(f"job_meta.metadata_json for '{actual_id}' is not a JSON object")
            session = meta.get(AGENT_SESSION_KEY)
            if not isinstance(session, dict):
                session = {}
            session["state"] = state_value
            session["updated_at"] = float(now)
            meta[AGENT_SESSION_KEY] = session
            conn.execute(
                "UPDATE job_meta SET metadata_json = ?, updated_at = CURRENT_TIMESTAMP "
                "WHERE job_id = ?",
                (json.dumps(meta, ensure_ascii=False), actual_id),
            )
            conn.execute("COMMIT;")

    def append_chapter(self, job_id: str, chapter: ChapterIR) -> None:
        """Atomically append a ChapterIR partition using non-destructive ON CONFLICT update."""
        if not chapter.blocks:
            return

        with self._get_conn() as conn:
            conn.execute("BEGIN IMMEDIATE;")
            # Inside the same transaction as the write: a lease reclaimed
            # between a pre-check and this commit cannot slip through.
            self.assert_writer_owner(conn)
            cursor = conn.cursor()
            actual_id = self._resolve_actual_job_id(conn, job_id)

            _upsert_blocks_batch(cursor, actual_id, chapter.blocks)

            cursor.execute(
                """
                UPDATE job_meta
                SET total_blocks = (SELECT COUNT(*) FROM blocks WHERE job_id = ?),
                    updated_at = CURRENT_TIMESTAMP
                WHERE job_id = ?
                """,
                (actual_id, actual_id),
            )
            conn.execute("COMMIT;")
            self._mark_blocks_changed()

    def fetch_pending_blocks(
        self,
        job_id: str,
        limit: int = 50,
        after_spine_index: int | None = None,
        after_block_id: str | None = None,
        chapter_id: str | None = None,
    ) -> list[IRBlock]:
        """Fetch pending blocks using Keyset Pagination (spine_index, block_id).

        Ordering is total on ``(spine_index, block_id)``. When both
        ``after_spine_index`` and ``after_block_id`` are provided, SQLite row-value
        comparison ``(spine_index, block_id) > (?, ?)`` is used, avoiding batch
        limit blowout while never skipping blocks that share the same spine_index.
        When chapter_id is specified, only pending blocks belonging to that chapter are fetched.
        """
        base = "job_id = ? AND status = 'pending' AND skip_translate = 0"
        chapter_clause = ""
        chapter_params: tuple[Any, ...] = ()
        if chapter_id is not None:
            chapter_clause, chapter_params = _chapter_match(chapter_id)
        full_base = f"{base}{chapter_clause}"
        with self._get_conn() as conn:
            actual_id = self._resolve_actual_job_id(conn, job_id)
            if after_spine_index is not None and after_block_id is not None:
                rows = conn.execute(
                    f"""
                    SELECT * FROM blocks
                    WHERE {full_base} AND (spine_index, block_id) > (?, ?)
                    ORDER BY spine_index ASC, block_id ASC
                    LIMIT ?
                    """,
                    (actual_id, *chapter_params, after_spine_index, after_block_id, limit),
                ).fetchall()
            elif after_spine_index is not None:
                rows = conn.execute(
                    f"""
                    SELECT * FROM blocks
                    WHERE {full_base} AND spine_index > ?
                    ORDER BY spine_index ASC, block_id ASC
                    LIMIT ?
                    """,
                    (actual_id, *chapter_params, after_spine_index, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    f"""
                    SELECT * FROM blocks
                    WHERE {full_base}
                    ORDER BY spine_index ASC, block_id ASC
                    LIMIT ?
                    """,
                    (actual_id, *chapter_params, limit),
                ).fetchall()

            return [self._row_to_block(r) for r in rows]

    def fail_non_terminal_blocks(self, job_id: str, reason: str) -> list[str]:
        """Force every non-terminal block of a job into FAILED status.

        Export-time safety net: blocks left in pending/
        drafted/repair_pending after all stages ran mean a stage crashed
        mid-flight. Rendering them as untranslated source silently
        is the failure mode this guard eliminates.
        """
        placeholders = ",".join("?" * len(NON_TERMINAL_STATUSES))
        with self._get_conn() as conn:
            conn.execute("BEGIN IMMEDIATE;")
            # Inside the same transaction as the write: a lease reclaimed
            # between a pre-check and this commit cannot slip through.
            self.assert_writer_owner(conn)
            actual_id = self._resolve_actual_job_id(conn, job_id)
            cursor = conn.execute(
                f"""
                SELECT block_id, error_flags_json FROM blocks
                WHERE job_id = ? AND status IN ({placeholders})
                """,
                (actual_id, *NON_TERMINAL_STATUSES),
            )
            rows = cursor.fetchall()
            failed_ids: list[str] = []
            for row in rows:
                flags: list[str] = []
                raw = row["error_flags_json"]
                if raw:
                    with suppress(json.JSONDecodeError):
                        loaded = json.loads(raw)
                        if isinstance(loaded, list):
                            flags = [str(f) for f in loaded]
                flags.append(reason)
                conn.execute(
                    """
                    UPDATE blocks
                    SET status = 'failed',
                        error_flags_json = ?,
                        updated_at = CURRENT_TIMESTAMP
                    WHERE block_id = ? AND job_id = ?
                    """,
                    (json.dumps(flags, ensure_ascii=False), row["block_id"], actual_id),
                )
                failed_ids.append(str(row["block_id"]))
            conn.execute("COMMIT;")
            self._mark_blocks_changed()
            return failed_ids

    def get_preceding_text_tail(
        self,
        job_id: str,
        flow_id: FlowID,
        before_spine_index: int,
        max_chars: int = 300,
    ) -> str:
        """Fetch the preceding excerpt in the same flow_id (cross-chapter bridge).

        The prose before a block is the prose the model is continuing, so this
        side carries the *translation* once one exists (reading ``source_text``
        here would hand the model source-language context for text it had
        already rendered, so register, terminology and sentence rhythm get
        re-decided per block instead of carried forward). The *following*
        excerpt stays source-side on purpose -- that text has not been
        translated yet, and it is only there to disambiguate a sentence cut in
        half.
        """
        # ``job_id`` may be a doc_id alias (the ledger resolves aliases to the
        # latest job for that document). Every other read resolves first, and
        # this one feeds the model's cross-chapter continuation prompt — an
        # unresolved alias here would splice another job's prose into it.
        with self._get_conn() as conn:
            actual_id = self._resolve_actual_job_id(conn, job_id)
            query = """
                SELECT COALESCE(NULLIF(target_text, ''), source_text) AS context_text
                  FROM blocks
                 WHERE job_id = ? AND flow_id = ? AND spine_index < ?
                 ORDER BY spine_index DESC
                 LIMIT 5
            """
            cursor = conn.execute(query, (actual_id, flow_id.value, before_spine_index))
            rows = cursor.fetchall()
            if not rows:
                return ""

            collected: list[str] = []
            char_count = 0
            for r in rows:
                text = r["context_text"]
                collected.insert(0, text)
                char_count += len(text)
                if char_count >= max_chars:
                    break

            combined = " ".join(collected)
            return combined[-max_chars:].strip() if len(combined) > max_chars else combined.strip()

    def get_following_text_head(
        self,
        job_id: str,
        flow_id: FlowID,
        after_spine_index: int,
        chapter_id: str | None = None,
        max_chars: int = 300,
    ) -> str:
        """Fetch following excerpt in the same flow_id (seamless cross-batch bridge within chapter)."""
        with self._get_conn() as conn:
            actual_id = self._resolve_actual_job_id(conn, job_id)
            if chapter_id:
                chapter_clause, chapter_params = _chapter_match(chapter_id)
                query = f"""
                    SELECT source_text FROM blocks
                    WHERE job_id = ? AND flow_id = ? AND spine_index > ?{chapter_clause}
                    ORDER BY spine_index ASC
                    LIMIT 5
                """
                params: tuple[Any, ...] = (
                    actual_id,
                    flow_id.value,
                    after_spine_index,
                    *chapter_params,
                )
            else:
                query = """
                    SELECT source_text FROM blocks
                    WHERE job_id = ? AND flow_id = ? AND spine_index > ?
                    ORDER BY spine_index ASC
                    LIMIT 5
                """
                params = (actual_id, flow_id.value, after_spine_index)

            cursor = conn.execute(query, params)
            rows = cursor.fetchall()
            if not rows:
                return ""

            collected: list[str] = []
            char_count = 0
            for r in rows:
                text = r["source_text"]
                collected.append(text)
                char_count += len(text)
                if char_count >= max_chars:
                    break

            combined = " ".join(collected)
            return combined[:max_chars].strip() if len(combined) > max_chars else combined.strip()

    def save_checkpoints_batch(
        self,
        updates: list[dict[str, Any]],
        *,
        clear_verdict_for: list[str] | None = None,
        job_id: str | None = None,
        allow_terminal_override: bool = False,
        strict: bool = False,
    ) -> int:
        """Atomically update multiple blocks in a single transactional write.

        Returns the number of rows actually updated (callers counting
        promotions must not trust a buffered write's success).

        ``clear_verdict_for`` nulls the machine verdict columns of those block
        ids in the *same* transaction. Human PE import needs both, and doing them
        as two calls left a window where a crash kept the new human text next to
        a stale "critical" severity — the exact state the clear exists to
        prevent.

        ``allow_terminal_override`` lets a *deliberate* non-terminal write land
        on a row already in a terminal state. The triage stage's paid escalated
        repair returns ``REPAIR_PENDING`` for a block that entered as ``FAILED``
        (terminal); without this flag the terminal guard silently dropped the
        result (``rowcount == 0``) and resume re-escalated — and re-billed — the
        same block. Every other caller leaves it off so a late duplicate write
        still cannot resurrect a terminal row.

        Note on omitted keys: ``repair_rounds``
        and ``error_flags`` are read with ``item.get(...)`` — a *missing* key
        yields ``None`` and ``COALESCE`` then preserves the stored value.
        Callers that omit them (quality_gate, export, ctext) keep the stored
        repair history and defect markers intact.

        Passing an explicit empty list for ``error_flags`` still clears the
        stored flags — omit the key to preserve.
        """
        if not updates and not clear_verdict_for:
            return 0

        with self._get_conn() as conn:
            conn.execute("BEGIN IMMEDIATE;")
            # Checkpoint batches are written long after the last render; the
            # ownership check belongs to this transaction, not a pre-check.
            self.assert_writer_owner(conn)
            scope = self._block_scope(conn, job_id)
            cursor = conn.cursor()
            updated = 0
            for item in updates:
                block_id = item["block_id"]
                status = item["status"]
                target_text = item.get("target_text")
                draft_text = item.get("draft_text")
                mtqe_score = item.get("mtqe_score")
                mtqe_score_source = item.get("mtqe_score_source")
                decision_confidence = item.get("decision_confidence")
                route_tier = item.get("route_tier")
                repair_rounds = item.get("repair_rounds")
                # Default None so an omitted key preserves
                # the stored flags instead of overwriting them with "[]".
                error_flags = item.get("error_flags")
                tm_hit = item.get("tm_hit")
                mqm_severity = item.get("mqm_severity")
                mqm_spans = item.get("mqm_spans")
                glossary_hits = item.get("glossary_hits")
                # Omitted (repair/consistency/export checkpoints) -> COALESCE
                # preserves the stored style, so a target-side run the draft
                # parsed survives a later text rewrite.
                style = item.get("style")

                try:
                    enum_status = (
                        status if isinstance(status, BlockStatus) else BlockStatus(str(status))
                    )
                except ValueError as exc:
                    from ubt.core.exceptions import InvalidBlockStatusTransitionError

                    raise InvalidBlockStatusTransitionError(
                        "unknown",
                        str(status),
                        block_id=block_id,
                        reason=f"Unknown target block status: {status!r}",
                    ) from exc

                status_val = enum_status.value

                # A *non-terminal* write must not resurrect a row already in a terminal state.
                # Terminal -> terminal re-save (PE import, export) is legitimate and applies.
                # The triage stage's paid escalated repair and consistency bible repair are
                # callers that write over a terminal row, so they opt in via allow_terminal_override.
                terminal_values = sorted(s.value for s in TERMINAL_STATUSES)
                query = """
                    UPDATE blocks
                    SET status = ?,
                        target_text = COALESCE(?, target_text),
                        draft_text = COALESCE(?, draft_text),
                        mtqe_score = COALESCE(?, mtqe_score),
                        mtqe_score_source = COALESCE(?, mtqe_score_source),
                        decision_confidence = COALESCE(?, decision_confidence),
                        route_tier = COALESCE(?, route_tier),
                        repair_rounds = COALESCE(?, repair_rounds),
                        error_flags_json = COALESCE(?, error_flags_json),
                        tm_hit = COALESCE(?, tm_hit),
                        mqm_severity = COALESCE(?, mqm_severity),
                        mqm_spans_json = COALESCE(?, mqm_spans_json),
                        glossary_hits_json = COALESCE(?, glossary_hits_json),
                        style_json = COALESCE(?, style_json),
                        updated_at = CURRENT_TIMESTAMP
                    WHERE block_id = ?
                """
                params: list[Any] = [
                    status_val,
                    target_text,
                    draft_text,
                    mtqe_score,
                    mtqe_score_source,
                    decision_confidence,
                    route_tier,
                    repair_rounds,
                    json.dumps(error_flags, ensure_ascii=False)
                    if error_flags is not None
                    else None,
                    (1 if tm_hit else 0) if tm_hit is not None else None,
                    mqm_severity,
                    json.dumps(mqm_spans, ensure_ascii=False) if mqm_spans is not None else None,
                    json.dumps(glossary_hits, ensure_ascii=False)
                    if glossary_hits is not None
                    else None,
                    _style_json(style),
                    block_id,
                ]
                if not allow_terminal_override:
                    from ubt.core.ir.state_machine import get_allowed_predecessors

                    allowed_preds = get_allowed_predecessors().get(enum_status)
                    if allowed_preds is not None:
                        pred_values = sorted(s.value for s in allowed_preds)
                        if status_val not in terminal_values:
                            pred_values = [v for v in pred_values if v not in terminal_values]
                        if pred_values:
                            pred_placeholders = ",".join("?" * len(pred_values))
                            query += f" AND status IN ({pred_placeholders})"
                            params.extend(pred_values)
                        else:
                            query += " AND 1=0"
                if scope is not None:
                    query += " AND job_id = ?"
                    params.append(scope)
                cursor.execute(query, params)
                if cursor.rowcount == 0:
                    if scope is not None:
                        row = conn.execute(
                            "SELECT status FROM blocks WHERE block_id = ? AND job_id = ?",
                            (block_id, scope),
                        ).fetchone()
                    else:
                        row = conn.execute(
                            "SELECT status FROM blocks WHERE block_id = ?",
                            (block_id,),
                        ).fetchone()
                    current = str(row["status"]) if row else "missing"
                    if strict:
                        from ubt.core.exceptions import InvalidBlockStatusTransitionError

                        raise InvalidBlockStatusTransitionError(
                            current,
                            status_val,
                            block_id=block_id,
                            reason="Predecessor condition not met in ledger state machine",
                        )
                    if current != status_val:
                        logger.warning(
                            "Rejected block status transition in ledger for %s (job=%s): %s -> %s",
                            block_id,
                            scope,
                            current,
                            status_val,
                        )
                updated += cursor.rowcount
            if clear_verdict_for:
                placeholders = ",".join("?" * len(clear_verdict_for))
                scope_clause = " AND job_id = ?" if scope is not None else ""
                conn.execute(
                    f"""
                    UPDATE blocks
                       SET mtqe_score = NULL, mtqe_score_source = NULL,
                           mqm_severity = NULL,
                           mqm_spans_json = NULL, updated_at = CURRENT_TIMESTAMP
                     WHERE block_id IN ({placeholders}){scope_clause}
                    """,
                    [*clear_verdict_for, *([scope] if scope is not None else [])],
                )
            conn.execute("COMMIT;")
            self._mark_blocks_changed()
            return updated

    def apply_continuation_merge(
        self,
        survivor_id: str,
        absorbed_id: str,
        *,
        source_text: str,
        provenance_json: str,
        job_id: str | None = None,
    ) -> int:
        """Fold a cross-chapter continuation into one block before drafting.

        The page-chunked PDF path runs ``fuse_continuation_blocks`` inside each
        50-page chunk, so a paragraph split at the chunk boundary never met its
        other half. This is the ledger half of the book-level repair: extend the
        survivor's source and box chain, clear any stale target, and delete the
        absorbed row (it is not an empty block to render; it is the same prose).
        """
        with self._get_conn() as conn:
            conn.execute("BEGIN IMMEDIATE;")
            # Inside the same transaction as the write: a lease reclaimed
            # between a pre-check and this commit cannot slip through.
            self.assert_writer_owner(conn)
            scope = self._block_scope(conn, job_id)
            scope_clause = " AND job_id = ?" if scope is not None else ""
            cursor = conn.execute(
                f"""
                UPDATE blocks
                   SET source_text = ?,
                       provenance_json = ?,
                       target_text = NULL,
                       draft_text = NULL,
                       status = ?,
                       mtqe_score = NULL,
                       mtqe_score_source = NULL,
                       tm_hit = 0,
                       error_flags_json = NULL,
                       repair_rounds = 0,
                       updated_at = CURRENT_TIMESTAMP
                 WHERE block_id = ?{scope_clause}
                """,
                [
                    source_text,
                    provenance_json,
                    BlockStatus.PENDING.value,
                    survivor_id,
                    *([scope] if scope is not None else []),
                ],
            )
            conn.execute(
                f"DELETE FROM blocks WHERE block_id = ?{scope_clause}",
                [absorbed_id, *([scope] if scope is not None else [])],
            )
            if scope is not None:
                conn.execute(
                    """
                    UPDATE job_meta
                       SET total_blocks = (SELECT COUNT(*) FROM blocks WHERE job_id = ?),
                           updated_at = CURRENT_TIMESTAMP
                     WHERE job_id = ?
                    """,
                    (scope, scope),
                )
            conn.execute("COMMIT;")
            self._mark_blocks_changed()
            return int(cursor.rowcount)

    def reset_blocks_to_pending(self, block_ids: list[str], job_id: str | None = None) -> int:
        """Re-queue blocks by clearing their translation state. Returns rows changed.

        Resets translation state when a target needs re-derivation:
        when a target was produced under a gate that has since been tightened,
        re-rendering cannot fix it — the wrong text is already stored, and
        :meth:`save_checkpoints_batch` deliberately treats ``None`` as "leave
        alone so the value can never be cleared. Re-queueing is the only way to make such
        a block re-derivable; the next run re-drafts it (and, because the TM
        writeback guard rejects the same content, cannot restore the previous text).

        ``tm_hit`` is cleared as well: leaving it set would record the *next*
        draft as a memory hit even though the poisoned entry is gone. The MQM
        triage columns are cleared too, or a re-queued block would keep the
        stale severity/spans of the defective draft that is being discarded.

        A full reset NULLs paid text and zeroes ``repair_rounds``, which makes
        it the one path whose cost is unbounded across resumes: per-run limits
        reset on every resume, but ``redraft_count`` is lifetime. A block that
        has already been re-drafted ``MAX_CUMULATIVE_REDRAFTS`` times is held
        at ``NEEDS_HUMAN`` with its surviving text kept, instead of being
        re-billed again — the human queue is the correct terminal for a block
        that transient failures keep destroying.
        """
        if not block_ids:
            return 0
        with self._get_conn() as conn:
            conn.execute("BEGIN IMMEDIATE;")
            # Inside the same transaction as the write: a lease reclaimed
            # between a pre-check and this commit cannot slip through.
            self.assert_writer_owner(conn)
            scope = self._block_scope(conn, job_id)
            scope_clause = " AND job_id = ?" if scope is not None else ""
            scope_params = [scope] if scope is not None else []
            placeholders = ",".join("?" * len(block_ids))
            counts = conn.execute(
                f"""
                SELECT block_id, redraft_count FROM blocks
                 WHERE block_id IN ({placeholders}){scope_clause}
                """,
                [*block_ids, *scope_params],
            ).fetchall()
            count_by_id = {str(r["block_id"]): int(r["redraft_count"] or 0) for r in counts}
            eligible = [
                bid for bid in block_ids if count_by_id.get(bid, 0) < MAX_CUMULATIVE_REDRAFTS
            ]
            held = [bid for bid in block_ids if bid not in set(eligible)]
            if held:
                held_placeholders = ",".join("?" * len(held))
                held_flag = json.dumps(
                    [
                        f"redraft_cap_reached: {MAX_CUMULATIVE_REDRAFTS} cumulative re-drafts; "
                        "held for human post-editing instead of re-billing"
                    ],
                    ensure_ascii=False,
                )
                conn.execute(
                    f"""
                    UPDATE blocks
                       SET status = ?, error_flags_json = ?, updated_at = CURRENT_TIMESTAMP
                     WHERE block_id IN ({held_placeholders}){scope_clause}
                    """,
                    [
                        BlockStatus.NEEDS_HUMAN.value,
                        held_flag,
                        *held,
                        *scope_params,
                    ],
                )
                logger.warning(
                    "reset_blocks_to_pending: %d block(s) hit the cumulative redraft cap "
                    "(%d) and were held at NEEDS_HUMAN instead of re-billing: %s",
                    len(held),
                    MAX_CUMULATIVE_REDRAFTS,
                    ", ".join(held[:10]),
                )
            if not eligible:
                conn.execute("COMMIT;")
                self._mark_blocks_changed()
                return 0
            cursor = conn.execute(
                f"""
                UPDATE blocks
                   SET status = ?, target_text = NULL, draft_text = NULL,
                       tm_hit = 0, mtqe_score = NULL, mtqe_score_source = NULL,
                       error_flags_json = NULL,
                       mqm_severity = NULL, mqm_spans_json = NULL,
                       repair_rounds = 0, redraft_count = redraft_count + 1,
                       updated_at = CURRENT_TIMESTAMP
                 WHERE block_id IN ({",".join("?" * len(eligible))}){scope_clause}
                """,
                [
                    BlockStatus.PENDING.value,
                    *eligible,
                    *scope_params,
                ],
            )
            conn.execute("COMMIT;")
            self._mark_blocks_changed()
            return int(cursor.rowcount)

    def reset_blocks_to_repair(self, block_ids: list[str], job_id: str | None = None) -> list[str]:
        """Re-queue blocks for *repair*, preserving their already-paid draft.

        A transient failure in the repair stage leaves a perfectly good (and
        already billed) ``target_text`` in the row — ``stages/repair.py``
        persists it on purpose. Sending such a block through
        :meth:`reset_blocks_to_pending` would NULL that text, so the next run
        re-drafts the same paragraph and pays for it a second time. These go
        back to ``REPAIR_PENDING`` with their text intact instead, which is the
        state the repair stage already consumes.

        Only ids that actually carry text are requeued; the returned list is the
        subset that was, so the caller can PENDING-reset the rest.
        """
        if not block_ids:
            return []
        with self._get_conn() as conn:
            conn.execute("BEGIN IMMEDIATE;")
            # Inside the same transaction as the write: a lease reclaimed
            # between a pre-check and this commit cannot slip through.
            self.assert_writer_owner(conn)
            scope = self._block_scope(conn, job_id)
            placeholders = ",".join("?" * len(block_ids))
            scope_clause = " AND job_id = ?" if scope is not None else ""
            rows = conn.execute(
                f"""
                SELECT block_id, error_flags_json FROM blocks
                 WHERE block_id IN ({placeholders}){scope_clause}
                   AND (target_text IS NOT NULL OR draft_text IS NOT NULL)
                """,
                [*block_ids, *([scope] if scope is not None else [])],
            ).fetchall()
            requeued: list[str] = []
            updates: list[tuple[Any, ...]] = []
            for row in rows:
                b_id = str(row["block_id"])
                requeued.append(b_id)
                raw = row["error_flags_json"]
                new_flags_json = None
                if raw:
                    with suppress(json.JSONDecodeError):
                        loaded = json.loads(raw)
                        if isinstance(loaded, list):
                            new_flags = [
                                str(f)
                                for f in loaded
                                if not any(
                                    str(f).startswith(prefix)
                                    for prefix in TRANSIENT_FAILURE_PREFIXES
                                )
                            ]
                            if new_flags:
                                new_flags_json = json.dumps(new_flags, ensure_ascii=False)
                param_row = (
                    BlockStatus.REPAIR_PENDING.value,
                    new_flags_json,
                    b_id,
                    *([scope] if scope is not None else []),
                )
                updates.append(param_row)
            if updates:
                conn.executemany(
                    f"""
                    UPDATE blocks
                       SET status = ?, error_flags_json = ?,
                           updated_at = CURRENT_TIMESTAMP
                     WHERE block_id = ?{scope_clause}
                    """,
                    updates,
                )
            conn.execute("COMMIT;")
            self._mark_blocks_changed()
        return requeued

    def reset_transient_failures(self, job_id: str, chapter_id: str | None = None) -> list[str]:
        """Re-queue blocks stranded by transient drafting/repair errors; returns reset ids.

        Resume semantics: without this reset an API outage would permanently
        strand blocks in FAILED/NEEDS_HUMAN — terminal states every resume
        query skips, turning a temporary provider error into a manual work
        order.
        Only blocks whose error flags carry the transient markers written by
        the draft/repair retry paths (``Drafting error:`` / ``Repair error:``)
        are reset; quality escalations (``needs_human_review``, BLOCKED_HUMAN,
        MQM spans) stay terminal so gated defects cannot loop back into
        automatic shipping.

        Repair-only markers are split out: the draft survived that failure, so
        the block returns to ``REPAIR_PENDING`` with its paid ``target_text``
        rather than being nulled and re-drafted (see
        :meth:`reset_blocks_to_repair`).

        ``chapter_id`` scopes the reset to one chapter. Chapter-streaming
        calls the draft stage once per chapter, and a job-wide reset there
        would re-PENDING (and NULL the paid ``target_text`` of) transiently
        failed blocks from *earlier* chapters whose draft pass is already
        over — destroying their best translation mid-run. Whole-book runs
        keep the job-wide default.

        Triage verdict exemption: triage keeps the original
        transient marker when upgrading to NEEDS_HUMAN, so the prefix alone
        cannot tell "never reviewed" from "reviewed, awaiting a human". Rows
        carrying a triage verdict (``needs_human_review`` /
        ``mqm_critical_blocked`` flags or a non-null ``mqm_severity``) are
        never reset — the PE queue must not silently lose members on resume.
        """
        chapter_clause = ""
        chapter_params: tuple[Any, ...] = ()
        if chapter_id is not None:
            chapter_clause, chapter_params = _chapter_match(chapter_id)
        with self._get_conn() as conn:
            actual_id = self._resolve_actual_job_id(conn, job_id)
            # Route by what the row actually carries, not by prefix
            # archaeology: a transient row whose paid text survived and whose
            # failure does not impugn the draft (export's ``untranslated:``
            # sweep marks DRAFTED rows FAILED without touching their text)
            # goes back to repair with the text intact — PENDING would NULL it
            # and re-bill the same draft on the next run.
            # A ``Drafting error:`` row is the exception: its text is a partial
            # or untrusted attempt, so it keeps the full PENDING reset even
            # when text is present. Textless rows always fall through to the
            # flag split: a repair-only failure without text still re-drafts
            # rather than stranding in REPAIR_PENDING.
            cursor = conn.execute(
                f"""
                SELECT block_id, error_flags_json, mqm_severity,
                       (target_text IS NOT NULL OR draft_text IS NOT NULL) AS has_text
                FROM blocks
                WHERE job_id = ? AND status IN ('failed', 'needs_human'){chapter_clause}
                """,
                (actual_id, *chapter_params),
            )
            rows = cursor.fetchall()
        reset_ids: list[str] = []
        repair_only_ids: set[str] = set()
        # Old ledgers marked every fail-fast provider error "unrecoverable",
        # including the missing model/route family. Once the operator has fixed
        # that configuration, those rows are safe to retry; source/content
        # failures with the same prefix stay terminal. This migration is
        # intentionally narrow (401/403/404 and llama-swap's missing-route
        # sentence) so a resume cannot silently re-bill a genuinely bad block.
        config_failure_ids: list[str] = []
        config_failure_flags: dict[str, list[str]] = {}
        for row in rows:
            raw = row["error_flags_json"]
            if not raw:
                continue
            with suppress(json.JSONDecodeError):
                loaded = json.loads(raw)
                if not isinstance(loaded, list):
                    continue
                flags = [str(f) for f in loaded]
                if has_triage_verdict(flags):
                    continue
                if row["mqm_severity"] is not None:
                    continue
                config_failure = next(
                    (
                        flag
                        for flag in flags
                        if classify_error_flag(flag) is ErrorFlagKind.NON_RETRYABLE
                        and _is_recoverable_config_failure(flag)
                    ),
                    None,
                )
                if config_failure is not None:
                    block_id = str(row["block_id"])
                    config_failure_ids.append(block_id)
                    config_failure_flags[block_id] = [
                        f"{RETRYABLE_CONFIG_DRAFT_PREFIX} {config_failure.split(':', 1)[1].strip()}"
                        if flag == config_failure
                        else flag
                        for flag in flags
                    ]
                    continue
                if is_transient_failure(flags):
                    block_id = str(row["block_id"])
                    reset_ids.append(block_id)
                    # Keep paid text only when the failure does not impugn the
                    # draft itself; the full routing rules
                    # live on the SELECT comment above.
                    drafting_failed = any(
                        classify_error_flag(str(flag)) is ErrorFlagKind.DRAFTING_TRANSIENT
                        for flag in flags
                    )
                    if is_repair_only_transient_failure(flags) or (
                        row["has_text"] and not drafting_failed
                    ):
                        repair_only_ids.add(block_id)
        if config_failure_ids:
            with self._get_conn() as conn:
                conn.execute("BEGIN IMMEDIATE;")
                # Inside the same transaction as the write: a lease reclaimed
                # between a pre-check and this commit cannot slip through.
                self.assert_writer_owner(conn)
                for block_id in config_failure_ids:
                    conn.execute(
                        """
                        UPDATE blocks
                           SET error_flags_json = ?, updated_at = CURRENT_TIMESTAMP
                         WHERE block_id = ? AND job_id = ?
                        """,
                        (
                            json.dumps(config_failure_flags[block_id], ensure_ascii=False),
                            block_id,
                            actual_id,
                        ),
                    )
                conn.execute("COMMIT;")
                self._mark_blocks_changed()
            reset_ids.extend(config_failure_ids)
        if reset_ids:
            # Split by what actually failed. A repair-only failure kept its paid
            # draft, so it goes back to the repair queue with its text intact; a
            # drafting/untranslated failure never produced usable text, so
            # nulling and re-drafting is correct for it.
            requeued = self.reset_blocks_to_repair(
                [block_id for block_id in reset_ids if block_id in repair_only_ids],
                job_id,
            )
            requeued_set = set(requeued)
            pending_ids = [block_id for block_id in reset_ids if block_id not in requeued_set]
            redrafted = 0
            if pending_ids:
                redrafted = self.reset_blocks_to_pending(pending_ids, job_id)
            logger.info(
                "Resume recovery for %s: re-queued %d block(s) stranded by transient "
                "errors (%d for repair keeping their draft, %d for re-draft%s)",
                job_id,
                len(reset_ids),
                len(requeued),
                redrafted,
                f", {len(pending_ids) - redrafted} held at the cumulative redraft cap"
                if redrafted < len(pending_ids)
                else "",
            )
        return reset_ids

    def get_block(self, block_id: str, job_id: str | None = None) -> IRBlock | None:
        """Fetch a single block by ID (scoped to ``job_id`` when the file holds several)."""
        with self._get_conn() as conn:
            scope = self._block_scope(conn, job_id)
            if scope is not None:
                cursor = conn.execute(
                    "SELECT * FROM blocks WHERE block_id = ? AND job_id = ?", (block_id, scope)
                )
            else:
                cursor = conn.execute("SELECT * FROM blocks WHERE block_id = ?", (block_id,))
            row = cursor.fetchone()
            if not row:
                return None
            return self._row_to_block(row)

    def get_all_blocks(self, job_id: str) -> list[IRBlock]:
        """Fetch all blocks for a job in strict spine order with zero cross-job mixing.

        Reads on a connection of their own (see ``_get_read_conn``) and
        converts **after** releasing it: a full scan is 346 ms on a 20k-block
        book and 88 % of that is :class:`IRBlock` construction, so holding the
        writer's lock across the parse stalled every other ledger user (a
        progress event went from 3 ms to 384 ms p95).
        """
        with self._get_read_conn() as conn:
            actual_id = self._resolve_actual_job_id(conn, job_id)
            cursor = conn.execute(
                "SELECT * FROM blocks WHERE job_id = ? ORDER BY spine_index ASC",
                (actual_id,),
            )
            rows = cursor.fetchall()
        return [self._row_to_block(r) for r in rows]

    def fetch_blocks_by_status(
        self, job_id: str, status: BlockStatus | str, chapter_id: str | None = None
    ) -> list[IRBlock]:
        """Fetch blocks for a job matching a specific lifecycle status."""
        status_val = status.value if isinstance(status, BlockStatus) else str(status)
        chapter_clause = ""
        chapter_params: tuple[Any, ...] = ()
        if chapter_id is not None:
            chapter_clause, chapter_params = _chapter_match(chapter_id)
        with self._get_conn() as conn:
            actual_id = self._resolve_actual_job_id(conn, job_id)
            cursor = conn.execute(
                f"SELECT * FROM blocks WHERE job_id = ? AND status = ?{chapter_clause} ORDER BY spine_index ASC",
                (actual_id, status_val, *chapter_params),
            )
            rows = cursor.fetchall()
            return [self._row_to_block(r) for r in rows]

    def fetch_blocks_by_type(
        self, job_id: str, block_type: BlockType | str, chapter_id: str | None = None
    ) -> list[IRBlock]:
        """Fetch blocks for a job matching a specific block type (e.g. formula)."""
        type_val = block_type.value if isinstance(block_type, BlockType) else str(block_type)
        chapter_clause = ""
        chapter_params: tuple[Any, ...] = ()
        if chapter_id is not None:
            chapter_clause, chapter_params = _chapter_match(chapter_id)
        with self._get_conn() as conn:
            actual_id = self._resolve_actual_job_id(conn, job_id)
            cursor = conn.execute(
                f"SELECT * FROM blocks WHERE job_id = ? AND block_type = ?{chapter_clause} ORDER BY spine_index ASC",
                (actual_id, type_val, *chapter_params),
            )
            rows = cursor.fetchall()
            return [self._row_to_block(r) for r in rows]

    def fetch_blocks_by_statuses(
        self, job_id: str, statuses: Iterable[BlockStatus | str]
    ) -> list[IRBlock]:
        """Fetch blocks for a job matching any of the specified statuses."""
        status_vals = tuple(s.value if isinstance(s, BlockStatus) else str(s) for s in statuses)
        if not status_vals:
            return []
        placeholders = ", ".join("?" for _ in status_vals)
        with self._get_conn() as conn:
            actual_id = self._resolve_actual_job_id(conn, job_id)
            cursor = conn.execute(
                f"SELECT * FROM blocks WHERE job_id = ? AND status IN ({placeholders}) ORDER BY spine_index ASC",
                (actual_id, *status_vals),
            )
            rows = cursor.fetchall()
            return [self._row_to_block(r) for r in rows]

    def query_segments_paged(
        self,
        job_id: str,
        *,
        status_filter: str | None = None,
        block_type: str | None = None,
        limit: int = 100,
        offset: int = 0,
        sort: str = "spine",
        filter_fn: Callable[[IRBlock, str | None], bool] | None = None,
    ) -> tuple[int, list[IRBlock]]:
        """Fetch a page of blocks for workbench review with SQL-level pagination and filtering.

        Supports ``sort="spine"`` (reading order), ``sort="uncertainty"`` (lowest
        decision confidence first for uncertainty-prioritized HITL review), and
        ``sort="lowest_score"`` (lowest MTQE score first).
        """
        valid_statuses = {s.value for s in BlockStatus}
        effective_limit = min(max(limit, 1), 500)
        effective_offset = max(offset, 0)
        order_sql = {
            "spine": "spine_index ASC",
            "uncertainty": (
                "CASE WHEN decision_confidence IS NULL THEN 1 ELSE 0 END ASC, "
                "decision_confidence ASC, COALESCE(mtqe_score, 1.0) ASC, spine_index ASC"
            ),
            "lowest_score": (
                "CASE WHEN mtqe_score IS NULL THEN 1 ELSE 0 END ASC, "
                "mtqe_score ASC, spine_index ASC"
            ),
        }.get(sort, "spine_index ASC")

        with self._get_read_conn() as conn:
            actual_id = self._resolve_actual_job_id(conn, job_id)

            # Case 1: Filter is all/None, or a concrete BlockStatus value.
            # In both cases, filtering and pagination are 100% SQL-native.
            if status_filter in (None, "", "all") or status_filter in valid_statuses:
                clauses = ["job_id = ?"]
                params: list[Any] = [actual_id]
                if status_filter in valid_statuses:
                    clauses.append("status = ?")
                    params.append(status_filter)
                if block_type:
                    clauses.append("block_type = ?")
                    params.append(block_type)

                where_sql = " AND ".join(clauses)
                count_cur = conn.execute(
                    f"SELECT COUNT(*) FROM blocks WHERE {where_sql}", tuple(params)
                )
                total = int(count_cur.fetchone()[0])

                page_cur = conn.execute(
                    f"SELECT * FROM blocks WHERE {where_sql} ORDER BY {order_sql} LIMIT ? OFFSET ?",
                    (*params, effective_limit, effective_offset),
                )
                rows = page_cur.fetchall()
                blocks = [self._row_to_block(r) for r in rows]
                return total, blocks

            # Case 2: Filter is 'issues' or a specific issue kind from ISSUE_KINDS.
            # Pre-filter in SQL to select only candidate rows (error flags or human attention),
            # reducing row scans by 99% before Python classification.
            clauses = [
                "job_id = ?",
                "(status IN ('needs_human', 'blocked_human') OR (error_flags_json IS NOT NULL AND error_flags_json != '[]' AND error_flags_json != ''))",
            ]
            params = [actual_id]
            if block_type:
                clauses.append("block_type = ?")
                params.append(block_type)

            where_sql = " AND ".join(clauses)
            cursor = conn.execute(
                f"SELECT * FROM blocks WHERE {where_sql} ORDER BY {order_sql}",
                tuple(params),
            )
            candidate_rows = cursor.fetchall()

        candidate_blocks = [self._row_to_block(r) for r in candidate_rows]
        if filter_fn is not None:
            filtered = [b for b in candidate_blocks if filter_fn(b, status_filter)]
        else:
            filtered = candidate_blocks

        total = len(filtered)
        window = filtered[effective_offset : effective_offset + effective_limit]
        return total, window

    def fetch_source_texts(self, job_id: str) -> list[str]:
        """Fetch raw source texts for a job in spine order with zero Pydantic model overhead."""
        with self._get_read_conn() as conn:
            actual_id = self._resolve_actual_job_id(conn, job_id)
            cursor = conn.execute(
                "SELECT source_text FROM blocks WHERE job_id = ? ORDER BY spine_index ASC",
                (actual_id,),
            )
            return [str(row[0] or "") for row in cursor.fetchall()]

    def fetch_repair_eligible_blocks(
        self, job_id: str, max_rounds: int = 2, chapter_id: str | None = None
    ) -> list[IRBlock]:
        """Fetch blocks eligible for repair (non-finalized, not skipped, rounds < max_rounds)."""
        # Derive from the IR's TERMINAL_STATUSES (single source of truth).
        terminal_statuses = tuple(s.value for s in sorted(TERMINAL_STATUSES, key=lambda x: x.value))
        chapter_clause = ""
        chapter_params: tuple[Any, ...] = ()
        if chapter_id is not None:
            chapter_clause, chapter_params = _chapter_match(chapter_id)
        query = f"""
            SELECT * FROM blocks
            WHERE job_id = ?
              AND skip_translate = 0
              AND status NOT IN ({", ".join("?" * len(terminal_statuses))})
              AND repair_rounds < ?
              {chapter_clause}
            ORDER BY spine_index ASC
        """
        with self._get_conn() as conn:
            actual_id = self._resolve_actual_job_id(conn, job_id)
            cursor = conn.execute(
                query, (actual_id, *terminal_statuses, max_rounds, *chapter_params)
            )
            rows = cursor.fetchall()
            return [self._row_to_block(r) for r in rows]
