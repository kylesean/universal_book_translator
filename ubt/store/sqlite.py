"""UBT v2 normalized 9-table SQLite JobStore (single-writer WAL + async actor)."""

from __future__ import annotations

import asyncio
import hashlib
import json
import secrets
import sqlite3
import threading
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, TypeVar

from ubt.ir import Document
from ubt.store.models import (
    ArtifactRecord,
    BlockRecord,
    BlockState,
    EventRecord,
    GateResultRecord,
    GlossaryTerm,
    JobRecord,
    JobStatus,
    JobSummary,
    ProviderRecord,
    ProviderSecretRecord,
    TmEntry,
    WorkUnitRecord,
    WorkUnitState,
)

T = TypeVar("T")

SCHEMA_VERSION = 2

_DDL = """
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;
PRAGMA foreign_keys = ON;
PRAGMA busy_timeout = 10000;

CREATE TABLE IF NOT EXISTS schema_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY,
    status TEXT NOT NULL,
    title TEXT NOT NULL,
    source_path TEXT NOT NULL,
    source_sha256 TEXT NOT NULL,
    source_format TEXT NOT NULL,
    source_lang TEXT,
    target_lang TEXT NOT NULL,
    profile TEXT NOT NULL DEFAULT 'general',
    config_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS documents (
    job_id TEXT PRIMARY KEY REFERENCES jobs(job_id) ON DELETE CASCADE,
    ast_json TEXT NOT NULL,
    page_geometry_json TEXT,
    block_count INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS blocks (
    job_id TEXT NOT NULL REFERENCES jobs(job_id) ON DELETE CASCADE,
    block_id TEXT NOT NULL,
    seq INTEGER NOT NULL,
    section_id TEXT NOT NULL,
    block_type TEXT NOT NULL,
    translatable INTEGER NOT NULL,
    source_text TEXT NOT NULL,
    translated_text TEXT,
    status TEXT NOT NULL DEFAULT 'pending',
    revision INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (job_id, block_id)
);
CREATE INDEX IF NOT EXISTS idx_blocks_job_seq ON blocks(job_id, seq);
CREATE INDEX IF NOT EXISTS idx_blocks_job_status ON blocks(job_id, status);

CREATE TABLE IF NOT EXISTS work_units (
    work_unit_id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL REFERENCES jobs(job_id) ON DELETE CASCADE,
    seq INTEGER NOT NULL,
    section_id TEXT NOT NULL,
    block_ids_json TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    worker_id TEXT,
    claim_token_hash TEXT,
    lease_expires_at TEXT,
    attempt INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_work_units_job_seq ON work_units(job_id, seq);

CREATE TABLE IF NOT EXISTS gate_results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT NOT NULL REFERENCES jobs(job_id) ON DELETE CASCADE,
    block_id TEXT,
    revision INTEGER NOT NULL DEFAULT 0,
    gate TEXT NOT NULL,
    severity TEXT NOT NULL,
    passed INTEGER NOT NULL,
    message TEXT NOT NULL,
    evidence_json TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_gate_results_job_block ON gate_results(job_id, block_id);

CREATE TABLE IF NOT EXISTS glossary_terms (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    scope TEXT NOT NULL DEFAULT 'global',
    source_term TEXT NOT NULL,
    target_term TEXT NOT NULL,
    strict INTEGER NOT NULL DEFAULT 1,
    notes TEXT NOT NULL DEFAULT '',
    UNIQUE(scope, source_term)
);

CREATE TABLE IF NOT EXISTS tm_entries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_lang TEXT NOT NULL,
    target_lang TEXT NOT NULL,
    source_hash TEXT NOT NULL,
    source_text TEXT NOT NULL,
    target_text TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE(source_lang, target_lang, source_hash)
);

CREATE TABLE IF NOT EXISTS events (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT NOT NULL REFERENCES jobs(job_id) ON DELETE CASCADE,
    kind TEXT NOT NULL,
    payload_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_events_job_seq ON events(job_id, seq);

CREATE TABLE IF NOT EXISTS artifacts (
    artifact_id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL REFERENCES jobs(job_id) ON DELETE CASCADE,
    format TEXT NOT NULL,
    layout_variant TEXT NOT NULL,
    path TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_artifacts_job ON artifacts(job_id);

CREATE TABLE IF NOT EXISTS providers (
    name TEXT PRIMARY KEY,
    api_base TEXT NOT NULL,
    model TEXT NOT NULL,
    api_key TEXT NOT NULL DEFAULT '',
    timeout_s REAL NOT NULL DEFAULT 120.0,
    max_concurrency INTEGER NOT NULL DEFAULT 4,
    is_default INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL
);
"""


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _text_hash(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()


class SqliteJobStore:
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
        self._conn = sqlite3.connect(
            str(self._db_path),
            check_same_thread=False,
            isolation_level=None,
        )
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.executescript(_DDL)
            self._conn.execute(
                "INSERT OR REPLACE INTO schema_meta(key, value) VALUES('version', ?)",
                (str(SCHEMA_VERSION),),
            )

    @property
    def db_path(self) -> Path:
        return self._db_path

    def close(self) -> None:
        self._writer.shutdown(wait=True)
        with self._lock:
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
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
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

    def delete_job(self, job_id: str) -> bool:
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM glossary_terms WHERE scope = ?", (job_id,))
            cur = self._conn.execute("DELETE FROM jobs WHERE job_id = ?", (job_id,))
            return cur.rowcount > 0

    def get_document(self, job_id: str) -> Document | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT ast_json FROM documents WHERE job_id = ?", (job_id,)
            ).fetchone()
        if row is None:
            return None
        return Document.model_validate_json(str(row["ast_json"]))

    # --- Blocks ------------------------------------------------------------

    def list_blocks(
        self,
        job_id: str,
        *,
        status: BlockState | None = None,
        section_id: str | None = None,
    ) -> list[BlockRecord]:
        clauses = ["job_id = ?"]
        params: list[Any] = [job_id]
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        if section_id is not None:
            clauses.append("section_id = ?")
            params.append(section_id)
        sql = f"SELECT * FROM blocks WHERE {' AND '.join(clauses)} ORDER BY seq ASC"
        with self._lock:
            rows = self._conn.execute(sql, tuple(params)).fetchall()
        return [_row_to_block(r) for r in rows]

    def get_block(self, job_id: str, block_id: str) -> BlockRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM blocks WHERE job_id = ? AND block_id = ?",
                (job_id, block_id),
            ).fetchone()
        return _row_to_block(row) if row is not None else None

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
        blk = self.get_block(job_id, block_id)
        assert blk is not None
        return blk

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
                return _row_to_work_unit(final)
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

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

    # --- Glossary & TM -----------------------------------------------------

    def upsert_glossary_term(
        self,
        *,
        source_term: str,
        target_term: str,
        scope: str = "global",
        strict: bool = True,
        notes: str = "",
    ) -> GlossaryTerm:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO glossary_terms(scope, source_term, target_term, strict, notes)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(scope, source_term) DO UPDATE SET
                    target_term = excluded.target_term,
                    strict = excluded.strict,
                    notes = excluded.notes
                """,
                (scope, source_term.strip(), target_term.strip(), 1 if strict else 0, notes),
            )
            row = self._conn.execute(
                "SELECT * FROM glossary_terms WHERE scope = ? AND source_term = ?",
                (scope, source_term.strip()),
            ).fetchone()
            assert row is not None
            return _row_to_glossary(row)

    def list_glossary_terms(self, *, scope: str | None = None) -> list[GlossaryTerm]:
        with self._lock:
            if scope is None:
                rows = self._conn.execute(
                    "SELECT * FROM glossary_terms ORDER BY scope, source_term"
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM glossary_terms WHERE scope IN ('global', ?) ORDER BY scope, source_term",
                    (scope,),
                ).fetchall()
        return [_row_to_glossary(r) for r in rows]

    def delete_glossary_term(self, term_id: int) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM glossary_terms WHERE id = ?", (term_id,))
            return cur.rowcount > 0

    def put_tm_entry(
        self,
        *,
        source_lang: str,
        target_lang: str,
        source_text: str,
        target_text: str,
    ) -> TmEntry:
        sh = _text_hash(source_text)
        now = _utc_now()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO tm_entries(source_lang, target_lang, source_hash, source_text, target_text, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(source_lang, target_lang, source_hash) DO UPDATE SET
                    target_text = excluded.target_text,
                    updated_at = excluded.updated_at
                """,
                (source_lang, target_lang, sh, source_text.strip(), target_text.strip(), now),
            )
            row = self._conn.execute(
                "SELECT * FROM tm_entries WHERE source_lang = ? AND target_lang = ? AND source_hash = ?",
                (source_lang, target_lang, sh),
            ).fetchone()
            assert row is not None
            return _row_to_tm(row)

    def lookup_tm_exact(
        self,
        *,
        source_lang: str,
        target_lang: str,
        source_text: str,
    ) -> TmEntry | None:
        sh = _text_hash(source_text)
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM tm_entries WHERE source_lang = ? AND target_lang = ? AND source_hash = ?",
                (source_lang, target_lang, sh),
            ).fetchone()
        return _row_to_tm(row) if row is not None else None

    def list_tm_entries(self, *, query: str | None = None, limit: int = 200) -> list[TmEntry]:
        with self._lock:
            if query and query.strip():
                like = f"%{query.strip()}%"
                rows = self._conn.execute(
                    """
                    SELECT * FROM tm_entries
                    WHERE source_text LIKE ? OR target_text LIKE ?
                    ORDER BY updated_at DESC, id DESC
                    LIMIT ?
                    """,
                    (like, like, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM tm_entries ORDER BY updated_at DESC, id DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [_row_to_tm(r) for r in rows]

    def delete_tm_entry(self, tm_id: int) -> bool:
        with self._lock, self._conn:
            cur = self._conn.execute("DELETE FROM tm_entries WHERE id = ?", (tm_id,))
            return cur.rowcount > 0

    def bulk_evict_tm(self, *, query: str | None = None, target_lang: str | None = None) -> int:
        clauses: list[str] = []
        params: list[Any] = []
        if query and query.strip():
            like = f"%{query.strip()}%"
            clauses.append("(source_text LIKE ? OR target_text LIKE ?)")
            params.extend([like, like])
        if target_lang and target_lang.strip():
            clauses.append("target_lang = ?")
            params.append(target_lang.strip())
        sql = "DELETE FROM tm_entries"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        with self._lock, self._conn:
            cur = self._conn.execute(sql, params)
            return int(cur.rowcount)

    # --- Model Providers ---------------------------------------------------

    def list_providers(self) -> list[ProviderRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM providers ORDER BY is_default DESC, name ASC"
            ).fetchall()
        return [_row_to_provider(r) for r in rows]

    def get_provider(self, name: str) -> ProviderSecretRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM providers WHERE name = ?", (name.strip(),)
            ).fetchone()
        return _row_to_provider_secret(row) if row is not None else None

    def get_default_provider(self) -> ProviderSecretRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM providers WHERE is_default = 1 LIMIT 1"
            ).fetchone()
            if row is None:
                row = self._conn.execute(
                    "SELECT * FROM providers ORDER BY updated_at DESC LIMIT 1"
                ).fetchone()
        return _row_to_provider_secret(row) if row is not None else None

    def upsert_provider(
        self,
        *,
        name: str,
        api_base: str,
        model: str,
        api_key: str | None = None,
        timeout_s: float = 120.0,
        max_concurrency: int = 4,
        is_default: bool = False,
    ) -> ProviderRecord:
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("Provider name cannot be empty")
        now = _utc_now()
        with self._lock, self._conn:
            existing = self._conn.execute(
                "SELECT api_key, is_default FROM providers WHERE name = ?", (clean_name,)
            ).fetchone()
            final_key = (
                api_key.strip()
                if api_key is not None and api_key.strip() != ""
                else (str(existing["api_key"]) if existing is not None else "")
            )
            has_any = self._conn.execute("SELECT COUNT(*) FROM providers").fetchone()[0]
            make_default = is_default or (existing is None and has_any == 0)
            if make_default:
                self._conn.execute("UPDATE providers SET is_default = 0")
            final_default = (
                1 if make_default else (int(existing["is_default"]) if existing is not None else 0)
            )
            self._conn.execute(
                """
                INSERT INTO providers(
                    name, api_base, model, api_key, timeout_s, max_concurrency, is_default, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(name) DO UPDATE SET
                    api_base = excluded.api_base,
                    model = excluded.model,
                    api_key = excluded.api_key,
                    timeout_s = excluded.timeout_s,
                    max_concurrency = excluded.max_concurrency,
                    is_default = excluded.is_default,
                    updated_at = excluded.updated_at
                """,
                (
                    clean_name,
                    api_base.strip().rstrip("/"),
                    model.strip(),
                    final_key,
                    float(timeout_s),
                    int(max_concurrency),
                    final_default,
                    now,
                ),
            )
            row = self._conn.execute(
                "SELECT * FROM providers WHERE name = ?", (clean_name,)
            ).fetchone()
            assert row is not None
            return _row_to_provider(row)

    def set_default_provider(self, name: str) -> ProviderRecord | None:
        clean_name = name.strip()
        with self._lock, self._conn:
            row = self._conn.execute(
                "SELECT * FROM providers WHERE name = ?", (clean_name,)
            ).fetchone()
            if row is None:
                return None
            self._conn.execute("UPDATE providers SET is_default = 0")
            self._conn.execute(
                "UPDATE providers SET is_default = 1, updated_at = ? WHERE name = ?",
                (_utc_now(), clean_name),
            )
            updated = self._conn.execute(
                "SELECT * FROM providers WHERE name = ?", (clean_name,)
            ).fetchone()
            assert updated is not None
            return _row_to_provider(updated)

    def delete_provider(self, name: str) -> bool:
        clean_name = name.strip()
        with self._lock, self._conn:
            cur = self._conn.execute("DELETE FROM providers WHERE name = ?", (clean_name,))
            if cur.rowcount == 0:
                return False
            has_def = self._conn.execute(
                "SELECT 1 FROM providers WHERE is_default = 1 LIMIT 1"
            ).fetchone()
            if has_def is None:
                first = self._conn.execute(
                    "SELECT name FROM providers ORDER BY updated_at DESC LIMIT 1"
                ).fetchone()
                if first is not None:
                    self._conn.execute(
                        "UPDATE providers SET is_default = 1 WHERE name = ?",
                        (str(first["name"]),),
                    )
            return True

    # --- Events & Artifacts ------------------------------------------------

    def append_event(self, job_id: str, kind: str, payload: dict[str, Any] | None = None) -> int:
        with self._lock:
            return self._append_event_unlocked(job_id, kind, payload or {})

    def list_events(
        self, job_id: str, *, after_seq: int = 0, limit: int = 200
    ) -> list[EventRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM events WHERE job_id = ? AND seq > ? ORDER BY seq ASC LIMIT ?",
                (job_id, after_seq, limit),
            ).fetchall()
        return [_row_to_event(r) for r in rows]

    def record_artifact(
        self,
        *,
        job_id: str,
        fmt: str,
        layout_variant: str,
        path: Path,
    ) -> ArtifactRecord:
        p = Path(path)
        hasher = hashlib.sha256()
        size_bytes = 0
        with p.open("rb") as fh:
            while chunk := fh.read(65536):
                hasher.update(chunk)
                size_bytes += len(chunk)
        sha = hasher.hexdigest()
        scoped_digest = hashlib.sha256(
            f"{job_id}:{sha}:{fmt}:{layout_variant}".encode()
        ).hexdigest()[:12]
        art_id = f"art_{scoped_digest}_{fmt}_{layout_variant}"
        now = _utc_now()
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO artifacts(
                    artifact_id, job_id, format, layout_variant, path, sha256, size_bytes, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (art_id, job_id, fmt, layout_variant, str(p), sha, size_bytes, now),
            )
            self._append_event_unlocked(
                job_id,
                "artifact_exported",
                {"artifact_id": art_id, "format": fmt, "layout": layout_variant, "path": str(p)},
            )
        return ArtifactRecord(
            artifact_id=art_id,
            job_id=job_id,
            format=fmt,
            layout_variant=layout_variant,
            path=str(p),
            sha256=sha,
            size_bytes=size_bytes,
            created_at=now,
        )

    def list_artifacts(self, job_id: str) -> list[ArtifactRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM artifacts WHERE job_id = ? ORDER BY created_at DESC", (job_id,)
            ).fetchall()
        return [_row_to_artifact(r) for r in rows]

    def get_job_summary(self, job_id: str) -> JobSummary | None:
        job = self.get_job(job_id)
        if job is None:
            return None
        with self._lock:
            b_rows = self._conn.execute(
                "SELECT translatable, status, COUNT(*) AS n FROM blocks WHERE job_id = ? GROUP BY translatable, status",
                (job_id,),
            ).fetchall()
            w_rows = self._conn.execute(
                "SELECT status, COUNT(*) AS n FROM work_units WHERE job_id = ? GROUP BY status",
                (job_id,),
            ).fetchall()
            g_rows = self._conn.execute(
                "SELECT severity, COUNT(*) AS n FROM gate_results WHERE job_id = ? AND passed = 0 GROUP BY severity",
                (job_id,),
            ).fetchall()
        total_blocks = sum(int(r["n"]) for r in b_rows)
        translatable_blocks = sum(int(r["n"]) for r in b_rows if int(r["translatable"]) == 1)
        verified_blocks = sum(int(r["n"]) for r in b_rows if str(r["status"]) == "verified")
        needs_review_blocks = sum(int(r["n"]) for r in b_rows if str(r["status"]) == "needs_review")
        pending_blocks = sum(
            int(r["n"])
            for r in b_rows
            if int(r["translatable"]) == 1 and str(r["status"]) in {"pending", "translated"}
        )
        total_wus = sum(int(r["n"]) for r in w_rows)
        completed_wus = sum(
            int(r["n"]) for r in w_rows if str(r["status"]) in {"submitted", "verified"}
        )
        crit = sum(int(r["n"]) for r in g_rows if str(r["severity"]) == "critical")
        maj = sum(int(r["n"]) for r in g_rows if str(r["severity"]) == "major")
        return JobSummary(
            job=job,
            total_blocks=total_blocks,
            translatable_blocks=translatable_blocks,
            verified_blocks=verified_blocks,
            needs_review_blocks=needs_review_blocks,
            pending_blocks=pending_blocks,
            total_work_units=total_wus,
            completed_work_units=completed_wus,
            open_critical_issues=crit,
            open_major_issues=maj,
            artifacts=tuple(self.list_artifacts(job_id)),
        )

    def _append_event_unlocked(self, job_id: str, kind: str, payload: dict[str, Any]) -> int:
        cur = self._conn.execute(
            "INSERT INTO events(job_id, kind, payload_json, created_at) VALUES (?, ?, ?, ?)",
            (job_id, kind, json.dumps(payload, ensure_ascii=False), _utc_now()),
        )
        return int(cur.lastrowid or 0)


def _row_to_job(row: sqlite3.Row) -> JobRecord:
    return JobRecord(
        job_id=str(row["job_id"]),
        status=row["status"],
        title=str(row["title"]),
        source_path=str(row["source_path"]),
        source_sha256=str(row["source_sha256"]),
        source_format=str(row["source_format"]),
        source_lang=row["source_lang"],
        target_lang=str(row["target_lang"]),
        profile=str(row["profile"]),
        config=json.loads(str(row["config_json"] or "{}")),
        created_at=str(row["created_at"]),
        updated_at=str(row["updated_at"]),
    )


def _row_to_block(row: sqlite3.Row) -> BlockRecord:
    return BlockRecord(
        job_id=str(row["job_id"]),
        block_id=str(row["block_id"]),
        seq=int(row["seq"]),
        section_id=str(row["section_id"]),
        block_type=str(row["block_type"]),
        translatable=bool(row["translatable"]),
        source_text=str(row["source_text"]),
        translated_text=row["translated_text"],
        status=row["status"],
        revision=int(row["revision"]),
        updated_at=str(row["updated_at"]),
    )


def _row_to_work_unit(row: sqlite3.Row) -> WorkUnitRecord:
    return WorkUnitRecord(
        work_unit_id=str(row["work_unit_id"]),
        job_id=str(row["job_id"]),
        seq=int(row["seq"]),
        section_id=str(row["section_id"]),
        block_ids=tuple(json.loads(str(row["block_ids_json"]))),
        status=row["status"],
        worker_id=row["worker_id"],
        claim_token_hash=row["claim_token_hash"],
        lease_expires_at=row["lease_expires_at"],
        attempt=int(row["attempt"]),
    )


def _row_to_gate_result(row: sqlite3.Row) -> GateResultRecord:
    return GateResultRecord(
        id=int(row["id"]),
        job_id=str(row["job_id"]),
        block_id=row["block_id"],
        revision=int(row["revision"]),
        gate=str(row["gate"]),
        severity=row["severity"],
        passed=bool(row["passed"]),
        message=str(row["message"]),
        evidence=json.loads(str(row["evidence_json"] or "{}")),
    )


def _row_to_glossary(row: sqlite3.Row) -> GlossaryTerm:
    return GlossaryTerm(
        id=int(row["id"]),
        scope=str(row["scope"]),
        source_term=str(row["source_term"]),
        target_term=str(row["target_term"]),
        strict=bool(row["strict"]),
        notes=str(row["notes"] or ""),
    )


def _row_to_tm(row: sqlite3.Row) -> TmEntry:
    return TmEntry(
        id=int(row["id"]),
        source_lang=str(row["source_lang"]),
        target_lang=str(row["target_lang"]),
        source_hash=str(row["source_hash"]),
        source_text=str(row["source_text"]),
        target_text=str(row["target_text"]),
        updated_at=str(row["updated_at"]),
    )


def _row_to_event(row: sqlite3.Row) -> EventRecord:
    return EventRecord(
        seq=int(row["seq"]),
        job_id=str(row["job_id"]),
        kind=str(row["kind"]),
        payload=json.loads(str(row["payload_json"] or "{}")),
        created_at=str(row["created_at"]),
    )


def _row_to_artifact(row: sqlite3.Row) -> ArtifactRecord:
    return ArtifactRecord(
        artifact_id=str(row["artifact_id"]),
        job_id=str(row["job_id"]),
        format=str(row["format"]),
        layout_variant=str(row["layout_variant"]),
        path=str(row["path"]),
        sha256=str(row["sha256"]),
        size_bytes=int(row["size_bytes"]),
        created_at=str(row["created_at"]),
    )


def _mask_key(raw: str) -> str:
    clean = raw.strip()
    if not clean:
        return ""
    if len(clean) <= 8:
        return "***"
    return f"{clean[:4]}...{clean[-4:]}"


def _row_to_provider(row: sqlite3.Row) -> ProviderRecord:
    raw_key = str(row["api_key"] or "")
    return ProviderRecord(
        name=str(row["name"]),
        api_base=str(row["api_base"]),
        model=str(row["model"]),
        api_key_set=bool(raw_key.strip()),
        api_key_hint=_mask_key(raw_key),
        timeout_s=float(row["timeout_s"]),
        max_concurrency=int(row["max_concurrency"]),
        is_default=bool(row["is_default"]),
        updated_at=str(row["updated_at"]),
    )


def _row_to_provider_secret(row: sqlite3.Row) -> ProviderSecretRecord:
    base = _row_to_provider(row)
    return ProviderSecretRecord(
        **base.model_dump(),
        api_key=str(row["api_key"] or ""),
    )


__all__ = ["SCHEMA_VERSION", "SqliteJobStore"]
