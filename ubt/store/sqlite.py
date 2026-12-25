"""UBT v3 modular SQLite JobStore facade (single-writer WAL + async actor).

Bounded-context repositories live in dedicated sibling modules:
- :mod:`ubt.store.schema` — DDL, schema evolution, row mappers & hash helpers
- :mod:`ubt.store.tm_repo` — Glossary, Translation Memory & sqlite-vec hybrid search
- :mod:`ubt.store.memory_qe_repo` — Providers, Book Memory, QE Scores, Events & Artifacts
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import secrets
import sqlite3
import threading
from collections import OrderedDict
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal, TypeVar

from ubt.ir import Block, Document
from ubt.store.memory_qe_repo import MemoryQeRepositoryMixin
from ubt.store.models import (
    BlockRecord,
    BlockState,
    GateResultRecord,
    JobRecord,
    JobStatus,
    WorkUnitRecord,
    WorkUnitState,
)
from ubt.store.schema import (
    _DDL,
    SCHEMA_VERSION,
    _hash_token,
    _row_to_block,
    _row_to_gate_result,
    _row_to_job,
    _row_to_work_unit,
    _text_hash,
    _utc_now,
    ensure_schema_columns,
)
from ubt.store.tm_repo import TmRepositoryMixin

logger = logging.getLogger(__name__)

T = TypeVar("T")
_DOC_CACHE_MAX = 32


class SqliteJobStore(TmRepositoryMixin, MemoryQeRepositoryMixin):
    """Single-writer serialized SQLite v2 JobStore with both sync and async APIs.

    Every mutating operation runs through a single dedicated writer thread (actor
    pattern), eliminating cross-thread SQLite lock contention while keeping
    zero-infrastructure local-first deployment.
    """

    def __init__(self, db_path: Path) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ubt-store")
        self._doc_cache: OrderedDict[str, tuple[Document, dict[str, Block]]] = OrderedDict()
        self._event_listeners: list[Callable[[str], None]] = []
        self._vec_enabled = False
        if str(self._db_path) != ":memory:":
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
            try:
                fd = os.open(str(self._db_path), os.O_CREAT | os.O_RDWR, 0o600)
                os.close(fd)
            except OSError:  # non-POSIX or read-only mount may reject open mode
                logger.debug("Could not pre-create %s with 0o600", self._db_path)
        self._conn = sqlite3.connect(
            str(self._db_path),
            check_same_thread=False,
            isolation_level=None,
        )
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.executescript(_DDL)
            ensure_schema_columns(self._conn)
            self._conn.execute(
                "INSERT OR REPLACE INTO schema_meta(key, value) VALUES('version', ?)",
                (str(SCHEMA_VERSION),),
            )
            self._init_vec_extension_unlocked()
        if str(self._db_path) != ":memory:":
            for candidate in (
                self._db_path,
                self._db_path.with_name(f"{self._db_path.name}-wal"),
                self._db_path.with_name(f"{self._db_path.name}-shm"),
            ):
                if candidate.exists():
                    try:
                        candidate.chmod(0o600)
                    except OSError:  # non-POSIX or read-only mount may reject chmod
                        logger.debug("Could not restrict permissions on %s", candidate)

    @contextlib.contextmanager
    def _tx(self, *, immediate: bool = True) -> Iterator[None]:
        """Run an explicit SQLite transaction (required under ``isolation_level=None``)."""
        self._conn.execute("BEGIN IMMEDIATE" if immediate else "BEGIN")
        try:
            yield
            self._conn.execute("COMMIT")
        except BaseException:
            if self._conn.in_transaction:
                self._conn.execute("ROLLBACK")
            raise

    def _cache_document_unlocked(
        self, job_id: str, doc: Document
    ) -> tuple[Document, dict[str, Block]]:
        entry = (doc, {b.block_id: b for b in doc.blocks})
        self._doc_cache[job_id] = entry
        self._doc_cache.move_to_end(job_id)
        while len(self._doc_cache) > _DOC_CACHE_MAX:
            self._doc_cache.popitem(last=False)
        return entry

    def add_event_listener(self, listener: Callable[[str], None]) -> None:
        with self._lock:
            if listener not in self._event_listeners:
                self._event_listeners.append(listener)

    def remove_event_listener(self, listener: Callable[[str], None]) -> None:
        with self._lock:
            if listener in self._event_listeners:
                self._event_listeners.remove(listener)

    def _notify_event_listeners(self, job_id: str) -> None:
        with self._lock:
            listeners = list(self._event_listeners)
        for fn in listeners:
            try:
                fn(job_id)
            except Exception:  # noqa: BLE001 - listener failures must never break store writes
                logger.debug("Event listener raised for job %s", job_id, exc_info=True)

    @property
    def vec_enabled(self) -> bool:
        return self._vec_enabled

    @property
    def db_path(self) -> Path:
        return self._db_path

    def close(self) -> None:
        self._writer.shutdown(wait=True)
        with self._lock:
            self._doc_cache.clear()
            self._event_listeners.clear()
            self._conn.close()

    async def run(self, fn: Callable[..., T], *args: Any, **kwargs: Any) -> T:
        """Execute a store operation on the single-writer actor thread."""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._writer, lambda: fn(*args, **kwargs))

    # --- Jobs & Documents --------------------------------------------------

    def create_job(
        self,
        *,
        job_id: str,
        document: Document,
        source_path: Path,
        target_lang: str,
        profile: str = "general",
        config: dict[str, Any] | None = None,
    ) -> JobRecord:
        now = _utc_now()
        cfg_json = json.dumps(config or {}, ensure_ascii=False)
        geom_json = (
            document.page_geometry.model_dump_json() if document.page_geometry is not None else None
        )
        with self._lock:
            self._conn.execute("BEGIN")
            try:
                self._conn.execute(
                    """
                    INSERT INTO jobs(
                        job_id, status, title, source_path, source_sha256, source_format,
                        source_lang, target_lang, profile, config_json, created_at, updated_at
                    ) VALUES (?, 'created', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        job_id,
                        document.title,
                        str(source_path),
                        document.source_sha256,
                        document.source_format,
                        document.source_lang,
                        target_lang,
                        profile,
                        cfg_json,
                        now,
                        now,
                    ),
                )
                self._conn.execute(
                    "INSERT INTO documents(job_id, ast_json, page_geometry_json, block_count) VALUES (?, ?, ?, ?)",
                    (job_id, document.model_dump_json(), geom_json, len(document.blocks)),
                )
                for blk in document.blocks:
                    status: BlockState = (
                        "pending" if (blk.translatable and blk.source_text.strip()) else "skipped"
                    )
                    self._conn.execute(
                        """
                        INSERT INTO blocks(
                            job_id, block_id, seq, section_id, block_type, translatable,
                            source_text, translated_text, status, revision, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, NULL, ?, 0, ?)
                        """,
                        (
                            job_id,
                            blk.block_id,
                            blk.order,
                            blk.section_id,
                            blk.kind,
                            1 if blk.translatable else 0,
                            blk.source_text,
                            status,
                            now,
                        ),
                    )
                self._append_event_unlocked(
                    job_id, "job_created", {"title": document.title, "blocks": len(document.blocks)}
                )
                self._conn.execute("COMMIT")
                self._cache_document_unlocked(job_id, document)
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
        self._notify_event_listeners(job_id)
        job = self.get_job(job_id)
        assert job is not None
        return job

    def get_job(self, job_id: str) -> JobRecord | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        return _row_to_job(row) if row is not None else None

    def list_jobs(self, *, limit: int = 100) -> list[JobRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [_row_to_job(r) for r in rows]

    def set_job_status(self, job_id: str, status: JobStatus, *, detail: str = "") -> None:
        now = _utc_now()
        with self._lock:
            self._conn.execute("BEGIN")
            try:
                self._conn.execute(
                    "UPDATE jobs SET status = ?, updated_at = ? WHERE job_id = ?",
                    (status, now, job_id),
                )
                self._append_event_unlocked(
                    job_id, "job_status", {"status": status, "detail": detail}
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
        self._notify_event_listeners(job_id)

    def delete_job(self, job_id: str) -> bool:
        with self._lock, self._tx():
            self._doc_cache.pop(job_id, None)
            self._conn.execute("DELETE FROM glossary_terms WHERE scope = ?", (job_id,))
            cur = self._conn.execute("DELETE FROM jobs WHERE job_id = ?", (job_id,))
            deleted = cur.rowcount > 0
        if deleted:
            self._notify_event_listeners(job_id)
        return deleted

    def get_document(self, job_id: str) -> Document | None:
        entry = self._get_document_entry(job_id)
        return entry[0] if entry is not None else None

    def get_document_block_map(self, job_id: str) -> dict[str, Block] | None:
        """Return cached ``{block_id: Block}`` index for the immutable Document AST."""
        entry = self._get_document_entry(job_id)
        return entry[1] if entry is not None else None

    def _get_document_entry(self, job_id: str) -> tuple[Document, dict[str, Block]] | None:
        with self._lock:
            cached = self._doc_cache.get(job_id)
            if cached is not None:
                self._doc_cache.move_to_end(job_id)
                return cached
            row = self._conn.execute(
                "SELECT ast_json FROM documents WHERE job_id = ?", (job_id,)
            ).fetchone()
        if row is None:
            return None
        doc = Document.model_validate_json(str(row["ast_json"]))
        with self._lock:
            return self._cache_document_unlocked(job_id, doc)

    # --- Blocks ------------------------------------------------------------

    def list_blocks(
        self,
        job_id: str,
        *,
        status: BlockState | None = None,
        section_id: str | None = None,
        sort_by: Literal["seq", "risk"] = "seq",
    ) -> list[BlockRecord]:
        clauses = ["b.job_id = ?"]
        params: list[Any] = [job_id]
        if status is not None:
            clauses.append("b.status = ?")
            params.append(status)
        if section_id is not None:
            clauses.append("b.section_id = ?")
            params.append(section_id)
        order_sql = (
            "COALESCE(q.risk_score, -1.0) DESC, b.seq ASC" if sort_by == "risk" else "b.seq ASC"
        )
        sql = (
            "SELECT b.*, "
            "q.score AS qe_score, q.risk_level AS qe_risk_level, "
            "q.backend AS qe_backend, q.summary AS qe_summary, "
            "q.error_spans_json AS qe_error_spans_json "
            "FROM blocks b "
            "LEFT JOIN qe_scores q ON q.job_id = b.job_id AND q.block_id = b.block_id "
            f"WHERE {' AND '.join(clauses)} ORDER BY {order_sql}"
        )
        with self._lock:
            rows = self._conn.execute(sql, tuple(params)).fetchall()
        return [_row_to_block(r, has_qe=True) for r in rows]

    def get_block(self, job_id: str, block_id: str) -> BlockRecord | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT b.*,
                       q.score AS qe_score, q.risk_level AS qe_risk_level,
                       q.backend AS qe_backend, q.summary AS qe_summary,
                       q.error_spans_json AS qe_error_spans_json
                FROM blocks b
                LEFT JOIN qe_scores q ON q.job_id = b.job_id AND q.block_id = b.block_id
                WHERE b.job_id = ? AND b.block_id = ?
                """,
                (job_id, block_id),
            ).fetchone()
        return _row_to_block(row, has_qe=True) if row is not None else None

    def get_translations_map(self, job_id: str) -> dict[str, str]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT block_id, translated_text FROM blocks WHERE job_id = ? AND translated_text IS NOT NULL",
                (job_id,),
            ).fetchall()
        return {str(r["block_id"]): str(r["translated_text"]) for r in rows}

    def update_block_translation(
        self,
        job_id: str,
        block_id: str,
        translated_text: str,
        *,
        status: BlockState = "translated",
    ) -> BlockRecord:
        now = _utc_now()
        with self._lock:
            self._conn.execute("BEGIN")
            try:
                cur = self._conn.execute(
                    """
                    UPDATE blocks
                    SET translated_text = ?, status = ?, revision = revision + 1, updated_at = ?
                    WHERE job_id = ? AND block_id = ?
                    """,
                    (translated_text, status, now, job_id, block_id),
                )
                if cur.rowcount == 0:
                    raise KeyError(f"Block {block_id!r} not found in job {job_id!r}")
                self._conn.execute("UPDATE jobs SET updated_at = ? WHERE job_id = ?", (now, job_id))
                self._append_event_unlocked(
                    job_id, "block_updated", {"block_id": block_id, "status": status}
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
        self._notify_event_listeners(job_id)
        blk = self.get_block(job_id, block_id)
        assert blk is not None
        return blk

    def edit_block_atomic(
        self,
        job_id: str,
        block_id: str,
        translated_text: str,
        *,
        status: BlockState,
        gate_results: Sequence[GateResultRecord],
        tm_pair: tuple[str, str, str] | None = None,
        expected_revision: int | None = None,
        content_hash: str | None = None,
    ) -> BlockRecord | None:
        """Atomically update a block, its gate results, and optional TM entry.

        When ``expected_revision`` is provided, performs an optimistic-concurrency
        check and returns ``None`` if the block was modified concurrently.
        """
        now = _utc_now()
        hash_sql = ", content_hash = ?" if content_hash is not None else ""
        with self._lock, self._tx():
            if expected_revision is not None:
                params: list[Any] = [translated_text, status, now]
                if content_hash is not None:
                    params.append(content_hash)
                params.extend([job_id, block_id, expected_revision])
                cur = self._conn.execute(
                    f"""
                    UPDATE blocks
                    SET translated_text = ?, status = ?, revision = revision + 1, updated_at = ?{hash_sql}
                    WHERE job_id = ? AND block_id = ? AND revision = ?
                    """,
                    tuple(params),
                )
                if cur.rowcount == 0:
                    exists = self._conn.execute(
                        "SELECT 1 FROM blocks WHERE job_id = ? AND block_id = ?",
                        (job_id, block_id),
                    ).fetchone()
                    if exists is None:
                        raise KeyError(f"Block {block_id!r} not found in job {job_id!r}")
                    return None
            else:
                params2: list[Any] = [translated_text, status, now]
                if content_hash is not None:
                    params2.append(content_hash)
                params2.extend([job_id, block_id])
                cur = self._conn.execute(
                    f"""
                    UPDATE blocks
                    SET translated_text = ?, status = ?, revision = revision + 1, updated_at = ?{hash_sql}
                    WHERE job_id = ? AND block_id = ?
                    """,
                    tuple(params2),
                )
                if cur.rowcount == 0:
                    raise KeyError(f"Block {block_id!r} not found in job {job_id!r}")

            row = self._conn.execute(
                "SELECT * FROM blocks WHERE job_id = ? AND block_id = ?",
                (job_id, block_id),
            ).fetchone()
            assert row is not None
            updated_blk = _row_to_block(row)

            self._conn.execute(
                "DELETE FROM gate_results WHERE job_id = ? AND block_id = ?",
                (job_id, block_id),
            )
            for rec in gate_results:
                self._conn.execute(
                    """
                    INSERT INTO gate_results(
                        job_id, block_id, revision, gate, severity, passed, message, evidence_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        job_id,
                        block_id,
                        updated_blk.revision,
                        rec.gate,
                        rec.severity,
                        1 if rec.passed else 0,
                        rec.message,
                        json.dumps(rec.evidence, ensure_ascii=False),
                    ),
                )

            if tm_pair is not None:
                src_lang, trg_lang, src_text = tm_pair
                sh = _text_hash(src_text)
                self._conn.execute(
                    """
                    INSERT INTO tm_entries(source_lang, target_lang, source_hash, source_text, target_text, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(source_lang, target_lang, source_hash) DO UPDATE SET
                        target_text = excluded.target_text,
                        updated_at = excluded.updated_at
                    """,
                    (src_lang, trg_lang, sh, src_text.strip(), translated_text.strip(), now),
                )
                tm_row = self._conn.execute(
                    "SELECT id FROM tm_entries WHERE source_lang = ? AND target_lang = ? AND source_hash = ?",
                    (src_lang, trg_lang, sh),
                ).fetchone()
                if tm_row is not None:
                    self._upsert_tm_vec_unlocked(int(tm_row["id"]), src_text)

            self._conn.execute("UPDATE jobs SET updated_at = ? WHERE job_id = ?", (now, job_id))
            self._append_event_unlocked(
                job_id, "block_updated", {"block_id": block_id, "status": status}
            )
        self._notify_event_listeners(job_id)
        return updated_blk

    def reverify_block_atomic(
        self,
        job_id: str,
        block_id: str,
        *,
        status: BlockState,
        revision: int,
        gate_results: Sequence[GateResultRecord],
    ) -> None:
        """Update a block's status and gate findings without bumping ``revision``."""
        self.reverify_blocks_batch(job_id, [(block_id, status, revision, gate_results)])

    def reverify_blocks_batch(
        self,
        job_id: str,
        updates: Sequence[tuple[str, BlockState | None, int, Sequence[GateResultRecord]]],
    ) -> None:
        """Atomically persist reverified statuses and gate findings for many blocks in one tx."""
        if not updates:
            return
        now = _utc_now()
        with self._lock, self._tx():
            for block_id, status, revision, gate_results in updates:
                if status is not None:
                    self._conn.execute(
                        "UPDATE blocks SET status = ?, updated_at = ? WHERE job_id = ? AND block_id = ? AND status != ?",
                        (status, now, job_id, block_id, status),
                    )
                self._conn.execute(
                    "DELETE FROM gate_results WHERE job_id = ? AND block_id = ?",
                    (job_id, block_id),
                )
                if gate_results:
                    self._conn.executemany(
                        """
                        INSERT INTO gate_results(
                            job_id, block_id, revision, gate, severity, passed, message, evidence_json
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        [
                            (
                                job_id,
                                block_id,
                                revision,
                                rec.gate,
                                rec.severity,
                                1 if rec.passed else 0,
                                rec.message,
                                json.dumps(rec.evidence, ensure_ascii=False),
                            )
                            for rec in gate_results
                        ],
                    )

    def prefill_block_translations_atomic(
        self,
        job_id: str,
        translations: dict[str, str],
        *,
        status: BlockState = "verified",
        content_hashes: Mapping[str, str] | None = None,
    ) -> int:
        """Atomically prefill multiple blocks from TM in a single SQLite transaction."""
        if not translations:
            return 0
        now = _utc_now()
        hashes = content_hashes or {}
        updated = 0
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                for block_id, translated_text in translations.items():
                    cur = self._conn.execute(
                        """
                        UPDATE blocks
                        SET translated_text = ?, status = ?, revision = revision + 1,
                            content_hash = ?, updated_at = ?
                        WHERE job_id = ? AND block_id = ?
                        """,
                        (
                            translated_text,
                            status,
                            hashes.get(block_id, ""),
                            now,
                            job_id,
                            block_id,
                        ),
                    )
                    updated += int(cur.rowcount)
                if updated > 0:
                    self._conn.execute(
                        "UPDATE jobs SET updated_at = ? WHERE job_id = ?", (now, job_id)
                    )
                    self._append_event_unlocked(job_id, "tm_prefilled", {"blocks": updated})
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
        if updated > 0:
            self._notify_event_listeners(job_id)
        return updated

    def invalidate_blocks_for_recompile(
        self,
        job_id: str,
        block_ids: Sequence[str],
        units: Sequence[WorkUnitRecord],
        *,
        reasons: Mapping[str, int] | None = None,
    ) -> int:
        """Atomically mark ONLY stale blocks ``pending`` and schedule incremental WorkUnits."""
        target_ids = list(dict.fromkeys(block_ids))
        if not target_ids:
            return 0
        now = _utc_now()
        with self._lock, self._tx():
            self._conn.executemany(
                """
                UPDATE blocks
                SET status = 'pending', content_hash = '', updated_at = ?
                WHERE job_id = ? AND block_id = ?
                """,
                [(now, job_id, bid) for bid in target_ids],
            )
            self._conn.executemany(
                "DELETE FROM gate_results WHERE job_id = ? AND block_id = ?",
                [(job_id, bid) for bid in target_ids],
            )
            self._conn.execute("DELETE FROM work_units WHERE job_id = ?", (job_id,))
            self._conn.executemany(
                """
                INSERT INTO work_units(
                    work_unit_id, job_id, seq, section_id, block_ids_json, status
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        wu.work_unit_id,
                        job_id,
                        wu.seq,
                        wu.section_id,
                        json.dumps(list(wu.block_ids)),
                        wu.status,
                    )
                    for wu in units
                ],
            )
            self._conn.execute(
                "UPDATE jobs SET status = 'planned', updated_at = ? WHERE job_id = ?",
                (now, job_id),
            )
            self._append_event_unlocked(
                job_id,
                "incremental_recompile_planned",
                {
                    "stale_blocks": len(target_ids),
                    "work_units": len(units),
                    "reasons": dict(reasons or {}),
                },
            )
        self._notify_event_listeners(job_id)
        return len(target_ids)

    # --- Work Units (Unified Lease Protocol) -------------------------------

    def save_work_units(self, job_id: str, units: Sequence[WorkUnitRecord]) -> None:
        with self._lock:
            self._conn.execute("BEGIN")
            try:
                self._conn.execute("DELETE FROM work_units WHERE job_id = ?", (job_id,))
                for wu in units:
                    self._conn.execute(
                        """
                        INSERT INTO work_units(
                            work_unit_id, job_id, seq, section_id, block_ids_json,
                            status, worker_id, claim_token_hash, lease_expires_at, attempt
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            wu.work_unit_id,
                            job_id,
                            wu.seq,
                            wu.section_id,
                            json.dumps(list(wu.block_ids)),
                            wu.status,
                            wu.worker_id,
                            wu.claim_token_hash,
                            wu.lease_expires_at,
                            wu.attempt,
                        ),
                    )
                self._conn.execute(
                    "UPDATE jobs SET status = 'planned', updated_at = ? WHERE job_id = ? AND status = 'created'",
                    (_utc_now(), job_id),
                )
                self._append_event_unlocked(job_id, "work_planned", {"work_units": len(units)})
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
        self._notify_event_listeners(job_id)

    def list_work_units(self, job_id: str) -> list[WorkUnitRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM work_units WHERE job_id = ? ORDER BY seq ASC", (job_id,)
            ).fetchall()
        return [_row_to_work_unit(r) for r in rows]

    def claim_work_units(
        self,
        job_id: str,
        *,
        worker_id: str,
        limit: int = 1,
        lease_seconds: int = 600,
    ) -> list[tuple[WorkUnitRecord, str]]:
        """Atomically claim up to ``limit`` pending (or lease-expired) work units.

        Returns ``[(WorkUnitRecord, plaintext_claim_token), ...]``.
        """
        now_dt = datetime.now(UTC)
        now = now_dt.isoformat()
        expires = (now_dt + timedelta(seconds=max(30, lease_seconds))).isoformat()
        claimed: list[tuple[WorkUnitRecord, str]] = []
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                job_row = self._conn.execute(
                    "SELECT status FROM jobs WHERE job_id = ?", (job_id,)
                ).fetchone()
                if job_row is None or str(job_row["status"]) in {
                    "cancelled",
                    "failed",
                    "completed",
                }:
                    self._conn.execute("COMMIT")
                    return []
                rows = self._conn.execute(
                    """
                    SELECT * FROM work_units
                    WHERE job_id = ?
                      AND (
                        status = 'pending'
                        OR (status = 'claimed' AND lease_expires_at IS NOT NULL AND lease_expires_at < ?)
                      )
                    ORDER BY seq ASC
                    LIMIT ?
                    """,
                    (job_id, now, max(1, limit)),
                ).fetchall()
                for row in rows:
                    wu_id = str(row["work_unit_id"])
                    token = secrets.token_urlsafe(24)
                    tok_hash = _hash_token(token)
                    self._conn.execute(
                        """
                        UPDATE work_units
                        SET status = 'claimed', worker_id = ?, claim_token_hash = ?,
                            lease_expires_at = ?, attempt = attempt + 1
                        WHERE work_unit_id = ?
                        """,
                        (worker_id, tok_hash, expires, wu_id),
                    )
                    updated = self._conn.execute(
                        "SELECT * FROM work_units WHERE work_unit_id = ?", (wu_id,)
                    ).fetchone()
                    assert updated is not None
                    claimed.append((_row_to_work_unit(updated), token))
                if claimed:
                    self._conn.execute(
                        "UPDATE jobs SET status = 'running', updated_at = ? WHERE job_id = ? AND status IN ('created', 'planned', 'paused')",
                        (now, job_id),
                    )
                    self._append_event_unlocked(
                        job_id,
                        "work_claimed",
                        {
                            "worker_id": worker_id,
                            "work_unit_ids": [w.work_unit_id for w, _ in claimed],
                        },
                    )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
        if claimed:
            self._notify_event_listeners(job_id)
        return claimed

    def verify_work_unit_lease(
        self,
        job_id: str,
        work_unit_id: str,
        claim_token: str,
    ) -> WorkUnitRecord:
        """Verify that ``work_unit_id`` is actively claimed by ``claim_token`` and unexpired."""
        tok_hash = _hash_token(claim_token)
        now = _utc_now()
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM work_units WHERE job_id = ? AND work_unit_id = ?",
                (job_id, work_unit_id),
            ).fetchone()
            if row is None:
                raise KeyError(f"WorkUnit {work_unit_id!r} not found in job {job_id!r}")
            expected_hash = row["claim_token_hash"]
            if row["status"] != "claimed" or not expected_hash:
                raise PermissionError(f"WorkUnit {work_unit_id!r} is not actively claimed")
            if not secrets.compare_digest(str(expected_hash), tok_hash):
                raise PermissionError(f"Invalid claim token for work unit {work_unit_id!r}")
            expires = row["lease_expires_at"]
            if expires is not None and str(expires) < now:
                raise PermissionError(f"Lease expired for work unit {work_unit_id!r}")
            return _row_to_work_unit(row)

    def complete_work_unit(
        self,
        job_id: str,
        work_unit_id: str,
        claim_token: str,
        *,
        status: WorkUnitState = "verified",
    ) -> WorkUnitRecord:
        tok_hash = _hash_token(claim_token)
        now = _utc_now()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._conn.execute(
                    "SELECT * FROM work_units WHERE job_id = ? AND work_unit_id = ?",
                    (job_id, work_unit_id),
                ).fetchone()
                if row is None:
                    raise KeyError(f"WorkUnit {work_unit_id!r} not found in job {job_id!r}")
                expected_hash = row["claim_token_hash"]
                if row["status"] != "claimed" or not expected_hash:
                    raise PermissionError(f"WorkUnit {work_unit_id!r} is not actively claimed")
                if not secrets.compare_digest(str(expected_hash), tok_hash):
                    raise PermissionError(f"Invalid claim token for work unit {work_unit_id!r}")
                expires = row["lease_expires_at"]
                if expires is not None and str(expires) < now:
                    raise PermissionError(f"Lease expired for work unit {work_unit_id!r}")
                self._conn.execute(
                    "UPDATE work_units SET status = ? WHERE work_unit_id = ?",
                    (status, work_unit_id),
                )
                self._append_event_unlocked(
                    job_id,
                    "work_completed",
                    {"work_unit_id": work_unit_id, "status": status},
                )
                self._conn.execute("COMMIT")
                final = self._conn.execute(
                    "SELECT * FROM work_units WHERE work_unit_id = ?", (work_unit_id,)
                ).fetchone()
                assert final is not None
                result = _row_to_work_unit(final)
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
        self._notify_event_listeners(job_id)
        return result

    def release_work_unit_lease(
        self,
        job_id: str,
        work_unit_id: str,
        claim_token: str,
        *,
        mark_failed: bool = False,
        error: str | None = None,
    ) -> bool:
        """Release an active lease back to ``pending`` (or ``failed``) on worker error."""
        tok_hash = _hash_token(claim_token)
        next_status: WorkUnitState = "failed" if mark_failed else "pending"
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._conn.execute(
                    "SELECT status, claim_token_hash FROM work_units WHERE job_id = ? AND work_unit_id = ?",
                    (job_id, work_unit_id),
                ).fetchone()
                if row is None or row["status"] != "claimed" or not row["claim_token_hash"]:
                    self._conn.execute("ROLLBACK")
                    return False
                if not secrets.compare_digest(str(row["claim_token_hash"]), tok_hash):
                    self._conn.execute("ROLLBACK")
                    return False
                self._conn.execute(
                    """
                    UPDATE work_units
                    SET status = ?, worker_id = NULL, claim_token_hash = NULL, lease_expires_at = NULL
                    WHERE work_unit_id = ?
                    """,
                    (next_status, work_unit_id),
                )
                self._append_event_unlocked(
                    job_id,
                    "work_released",
                    {
                        "work_unit_id": work_unit_id,
                        "status": next_status,
                        "error": (error or "")[:300],
                    },
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
        self._notify_event_listeners(job_id)
        return True

    def submit_work_unit_atomic(
        self,
        *,
        job_id: str,
        work_unit_id: str,
        claim_token: str,
        block_updates: Sequence[tuple[str, str, BlockState]],
        gate_updates: Mapping[str, Sequence[GateResultRecord]],
        tm_updates: Sequence[tuple[str, str, str, str]],
        work_unit_status: WorkUnitState,
        content_hashes: Mapping[str, str] | None = None,
    ) -> WorkUnitRecord:
        """Validate lease and commit blocks, gates, TM, and work-unit status in ONE transaction."""
        tok_hash = _hash_token(claim_token)
        now = _utc_now()
        hashes = content_hashes or {}
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._conn.execute(
                    "SELECT * FROM work_units WHERE job_id = ? AND work_unit_id = ?",
                    (job_id, work_unit_id),
                ).fetchone()
                if row is None:
                    raise KeyError(f"WorkUnit {work_unit_id!r} not found in job {job_id!r}")
                expected_hash = row["claim_token_hash"]
                if row["status"] != "claimed" or not expected_hash:
                    raise PermissionError(f"WorkUnit {work_unit_id!r} is not actively claimed")
                if not secrets.compare_digest(str(expected_hash), tok_hash):
                    raise PermissionError(f"Invalid claim token for work unit {work_unit_id!r}")
                expires = row["lease_expires_at"]
                if expires is not None and str(expires) < now:
                    raise PermissionError(f"Lease expired for work unit {work_unit_id!r}")

                revisions: dict[str, int] = {}
                for bid, translated_text, blk_status in block_updates:
                    cur = self._conn.execute(
                        """
                        UPDATE blocks
                        SET translated_text = ?, status = ?, revision = revision + 1,
                            content_hash = ?, updated_at = ?
                        WHERE job_id = ? AND block_id = ?
                        """,
                        (
                            translated_text,
                            blk_status,
                            hashes.get(bid, ""),
                            now,
                            job_id,
                            bid,
                        ),
                    )
                    if cur.rowcount == 0:
                        raise KeyError(f"Block {bid!r} not found in job {job_id!r}")
                    rev_row = self._conn.execute(
                        "SELECT revision FROM blocks WHERE job_id = ? AND block_id = ?",
                        (job_id, bid),
                    ).fetchone()
                    revisions[bid] = int(rev_row["revision"]) if rev_row is not None else 0

                for bid, findings in gate_updates.items():
                    self._conn.execute(
                        "DELETE FROM gate_results WHERE job_id = ? AND block_id = ?",
                        (job_id, bid),
                    )
                    rev = revisions.get(bid, 0)
                    for res in findings:
                        self._conn.execute(
                            """
                            INSERT INTO gate_results(
                                job_id, block_id, revision, gate, severity, passed, message, evidence_json
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                job_id,
                                res.block_id,
                                rev,
                                res.gate,
                                res.severity,
                                1 if res.passed else 0,
                                res.message,
                                json.dumps(res.evidence, ensure_ascii=False),
                            ),
                        )

                for src_lang, trg_lang, src_text, trg_text in tm_updates:
                    sh = _text_hash(src_text)
                    self._conn.execute(
                        """
                        INSERT INTO tm_entries(source_lang, target_lang, source_hash, source_text, target_text, updated_at)
                        VALUES (?, ?, ?, ?, ?, ?)
                        ON CONFLICT(source_lang, target_lang, source_hash) DO UPDATE SET
                            target_text = excluded.target_text,
                            updated_at = excluded.updated_at
                        """,
                        (src_lang, trg_lang, sh, src_text.strip(), trg_text.strip(), now),
                    )
                    tm_row = self._conn.execute(
                        "SELECT id FROM tm_entries WHERE source_lang = ? AND target_lang = ? AND source_hash = ?",
                        (src_lang, trg_lang, sh),
                    ).fetchone()
                    if tm_row is not None:
                        self._upsert_tm_vec_unlocked(int(tm_row["id"]), src_text)

                self._conn.execute(
                    "UPDATE work_units SET status = ? WHERE work_unit_id = ?",
                    (work_unit_status, work_unit_id),
                )
                self._conn.execute("UPDATE jobs SET updated_at = ? WHERE job_id = ?", (now, job_id))
                self._append_event_unlocked(
                    job_id,
                    "work_completed",
                    {
                        "work_unit_id": work_unit_id,
                        "status": work_unit_status,
                        "blocks": len(block_updates),
                    },
                )
                self._conn.execute("COMMIT")
                final = self._conn.execute(
                    "SELECT * FROM work_units WHERE work_unit_id = ?", (work_unit_id,)
                ).fetchone()
                assert final is not None
                result = _row_to_work_unit(final)
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
        self._notify_event_listeners(job_id)
        return result

    # --- Gate Results ------------------------------------------------------

    def replace_block_gate_results(
        self,
        job_id: str,
        block_id: str | None,
        results: Sequence[GateResultRecord],
    ) -> None:
        with self._lock:
            self._conn.execute("BEGIN")
            try:
                if block_id is None:
                    self._conn.execute(
                        "DELETE FROM gate_results WHERE job_id = ? AND block_id IS NULL",
                        (job_id,),
                    )
                else:
                    self._conn.execute(
                        "DELETE FROM gate_results WHERE job_id = ? AND block_id = ?",
                        (job_id, block_id),
                    )
                for res in results:
                    self._conn.execute(
                        """
                        INSERT INTO gate_results(
                            job_id, block_id, revision, gate, severity, passed, message, evidence_json
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            job_id,
                            res.block_id,
                            res.revision,
                            res.gate,
                            res.severity,
                            1 if res.passed else 0,
                            res.message,
                            json.dumps(res.evidence, ensure_ascii=False),
                        ),
                    )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def list_gate_results(
        self,
        job_id: str,
        *,
        only_failed: bool = False,
        block_id: str | None = None,
    ) -> list[GateResultRecord]:
        clauses = ["job_id = ?"]
        params: list[Any] = [job_id]
        if only_failed:
            clauses.append("passed = 0")
        if block_id is not None:
            clauses.append("block_id = ?")
            params.append(block_id)
        sql = f"SELECT * FROM gate_results WHERE {' AND '.join(clauses)} ORDER BY id ASC"
        with self._lock:
            rows = self._conn.execute(sql, tuple(params)).fetchall()
        return [_row_to_gate_result(r) for r in rows]


__all__ = ["SCHEMA_VERSION", "SqliteJobStore"]
