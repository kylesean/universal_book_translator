"""UBT v2 normalized 9-table SQLite JobStore (single-writer WAL + async actor)."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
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
from ubt.store.models import (
    ArtifactRecord,
    BlockRecord,
    BlockState,
    BookMemoryRecord,
    BookMemorySource,
    ChapterMemory,
    EntityEntry,
    EventRecord,
    GateResultRecord,
    GlossaryTerm,
    JobRecord,
    JobStatus,
    JobSummary,
    ProviderRecord,
    ProviderSecretRecord,
    QeBackendKind,
    QeErrorSpan,
    QeRiskLevel,
    QeScoreRecord,
    QeSummary,
    TmEntry,
    WorkUnitRecord,
    WorkUnitState,
)
from ubt.store.tm_vectors import TM_VEC_DIM, embed_text_bytes, embed_text_vector

logger = logging.getLogger(__name__)

T = TypeVar("T")

SCHEMA_VERSION = 4
_DOC_CACHE_MAX = 32

_DDL = """
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;
PRAGMA foreign_keys = ON;
PRAGMA busy_timeout = 10000;
PRAGMA temp_store = MEMORY;
PRAGMA cache_size = -16384;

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
CREATE INDEX IF NOT EXISTS idx_gate_results_job_passed ON gate_results(job_id, passed);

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
CREATE INDEX IF NOT EXISTS idx_tm_target_updated ON tm_entries(target_lang, updated_at DESC);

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

CREATE TABLE IF NOT EXISTS book_memory (
    job_id TEXT PRIMARY KEY REFERENCES jobs(job_id) ON DELETE CASCADE,
    book_summary TEXT NOT NULL DEFAULT '',
    style_guide TEXT NOT NULL DEFAULT '',
    chapters_json TEXT NOT NULL DEFAULT '[]',
    entities_json TEXT NOT NULL DEFAULT '[]',
    source TEXT NOT NULL DEFAULT 'heuristic',
    revision INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS qe_scores (
    job_id TEXT NOT NULL REFERENCES jobs(job_id) ON DELETE CASCADE,
    block_id TEXT NOT NULL,
    revision INTEGER NOT NULL DEFAULT 0,
    score REAL NOT NULL,
    risk_score REAL NOT NULL,
    risk_level TEXT NOT NULL DEFAULT 'low',
    backend TEXT NOT NULL DEFAULT 'heuristic',
    model_name TEXT NOT NULL DEFAULT '',
    summary TEXT NOT NULL DEFAULT '',
    error_spans_json TEXT NOT NULL DEFAULT '[]',
    updated_at TEXT NOT NULL,
    PRIMARY KEY (job_id, block_id)
);

CREATE INDEX IF NOT EXISTS idx_qe_scores_job_risk
    ON qe_scores(job_id, risk_score DESC, block_id);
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

    def _init_vec_extension_unlocked(self) -> None:
        try:
            import sqlite_vec

            self._conn.enable_load_extension(True)
            try:
                sqlite_vec.load(self._conn)
            finally:
                self._conn.enable_load_extension(False)
            self._conn.execute(
                f"CREATE VIRTUAL TABLE IF NOT EXISTS tm_vec USING vec0("
                f"tm_id INTEGER PRIMARY KEY, embedding float[{TM_VEC_DIM}] distance_metric=cosine)"
            )
            self._vec_enabled = True
            # Prune orphaned tm_vec rows whose tm_entries rows were deleted while vec was disabled
            orphans = self._conn.execute(
                """
                SELECT v.tm_id FROM tm_vec v
                LEFT JOIN tm_entries e ON e.id = v.tm_id
                WHERE e.id IS NULL
                """
            ).fetchall()
            for r in orphans:
                self._conn.execute("DELETE FROM tm_vec WHERE tm_id = ?", (int(r["tm_id"]),))
            # Backfill any pre-existing TM entries that predate tm_vec creation
            missing = self._conn.execute(
                """
                SELECT e.id, e.source_text FROM tm_entries e
                LEFT JOIN tm_vec v ON v.tm_id = e.id
                WHERE v.tm_id IS NULL
                """
            ).fetchall()
            for r in missing:
                self._upsert_tm_vec_unlocked(int(r["id"]), str(r["source_text"]))
        except Exception as exc:  # noqa: BLE001 - graceful fallback when sqlite-vec is unavailable
            logger.debug("sqlite-vec extension unavailable; using Python TM similarity: %s", exc)
            self._vec_enabled = False

    def _upsert_tm_vec_unlocked(self, tm_id: int, source_text: str) -> None:
        if not self._vec_enabled:
            return
        self._conn.execute("DELETE FROM tm_vec WHERE tm_id = ?", (tm_id,))
        self._conn.execute(
            "INSERT INTO tm_vec(tm_id, embedding) VALUES (?, ?)",
            (tm_id, embed_text_bytes(source_text)),
        )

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
        return [_row_to_block(r) for r in rows]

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
    ) -> BlockRecord | None:
        """Atomically update a block, its gate results, and optional TM entry.

        When ``expected_revision`` is provided, performs an optimistic-concurrency
        check and returns ``None`` if the block was modified concurrently.
        """
        now = _utc_now()
        with self._lock, self._tx():
            if expected_revision is not None:
                cur = self._conn.execute(
                    """
                    UPDATE blocks
                    SET translated_text = ?, status = ?, revision = revision + 1, updated_at = ?
                    WHERE job_id = ? AND block_id = ? AND revision = ?
                    """,
                    (translated_text, status, now, job_id, block_id, expected_revision),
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
    ) -> int:
        """Atomically prefill multiple blocks from TM in a single SQLite transaction."""
        if not translations:
            return 0
        now = _utc_now()
        updated = 0
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                for block_id, translated_text in translations.items():
                    cur = self._conn.execute(
                        """
                        UPDATE blocks
                        SET translated_text = ?, status = ?, revision = revision + 1, updated_at = ?
                        WHERE job_id = ? AND block_id = ?
                        """,
                        (translated_text, status, now, job_id, block_id),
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
    ) -> WorkUnitRecord:
        """Validate lease and commit blocks, gates, TM, and work-unit status in ONE transaction."""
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

                revisions: dict[str, int] = {}
                for bid, translated_text, blk_status in block_updates:
                    cur = self._conn.execute(
                        """
                        UPDATE blocks
                        SET translated_text = ?, status = ?, revision = revision + 1, updated_at = ?
                        WHERE job_id = ? AND block_id = ?
                        """,
                        (translated_text, blk_status, now, job_id, bid),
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

    def upsert_glossary_terms_batch(
        self,
        scope: str,
        terms: Sequence[tuple[str, str, bool, str]],
    ) -> int:
        """Atomically upsert many ``(source, target, strict, notes)`` glossary terms in one tx."""
        if not terms:
            return 0
        rows = [
            (scope, src.strip(), trg.strip(), 1 if strict else 0, notes.strip())
            for src, trg, strict, notes in terms
            if src.strip() and trg.strip()
        ]
        if not rows:
            return 0
        with self._lock, self._tx():
            self._conn.executemany(
                """
                INSERT INTO glossary_terms(scope, source_term, target_term, strict, notes)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(scope, source_term) DO UPDATE SET
                    target_term = excluded.target_term,
                    strict = excluded.strict,
                    notes = excluded.notes
                """,
                rows,
            )
        return len(rows)

    def put_tm_entries_batch(
        self,
        entries: Sequence[tuple[str, str, str, str]],
    ) -> int:
        """Atomically upsert many ``(source_lang, target_lang, source_text, target_text)`` TM rows."""
        if not entries:
            return 0
        now = _utc_now()
        prepared: list[tuple[str, str, str, str, str, str]] = []
        for sl, tl, st, tt in entries:
            st_c = st.strip()
            tt_c = tt.strip()
            if st_c and tt_c:
                prepared.append((sl, tl, _text_hash(st_c), st_c, tt_c, now))
        if not prepared:
            return 0
        # Pre-compute embeddings outside the SQLite write lock so vector hashing
        # never stalls concurrent DB readers.
        vec_payloads: list[tuple[str, str, str, bytes]] | None = None
        if self._vec_enabled:
            vec_payloads = [
                (sl, tl, sh, embed_text_bytes(st_c)) for sl, tl, sh, st_c, _tt_c, _now in prepared
            ]
        with self._lock, self._tx():
            self._conn.executemany(
                """
                INSERT INTO tm_entries(source_lang, target_lang, source_hash, source_text, target_text, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(source_lang, target_lang, source_hash) DO UPDATE SET
                    target_text = excluded.target_text,
                    updated_at = excluded.updated_at
                """,
                prepared,
            )
            if vec_payloads is not None and self._vec_enabled:
                # Batch-fetch tm_ids per (source_lang, target_lang) and executemany vec updates
                emb_by_key: dict[tuple[str, str, str], bytes] = {
                    (sl, tl, sh): emb for sl, tl, sh, emb in vec_payloads
                }
                by_pair: dict[tuple[str, str], list[str]] = {}
                for sl, tl, sh in emb_by_key:
                    by_pair.setdefault((sl, tl), []).append(sh)
                del_ids: list[tuple[int]] = []
                ins_vecs: list[tuple[int, bytes]] = []
                for (sl, tl), hashes in by_pair.items():
                    for i in range(0, len(hashes), 400):
                        chunk = hashes[i : i + 400]
                        ph = ",".join("?" for _ in chunk)
                        rows = self._conn.execute(
                            f"""
                            SELECT id, source_hash FROM tm_entries
                            WHERE source_lang = ? AND target_lang = ? AND source_hash IN ({ph})
                            """,
                            (sl, tl, *chunk),
                        ).fetchall()
                        for r in rows:
                            tm_id = int(r["id"])
                            del_ids.append((tm_id,))
                            ins_vecs.append((tm_id, emb_by_key[(sl, tl, str(r["source_hash"]))]))
                if del_ids:
                    self._conn.executemany("DELETE FROM tm_vec WHERE tm_id = ?", del_ids)
                    self._conn.executemany(
                        "INSERT INTO tm_vec(tm_id, embedding) VALUES (?, ?)", ins_vecs
                    )
        return len(prepared)

    def has_tm_entries(self, target_lang: str) -> bool:
        """Fast O(1) indexed check for whether any TM rows exist for ``target_lang``."""
        with self._lock:
            row = self._conn.execute(
                "SELECT 1 FROM tm_entries WHERE target_lang = ? LIMIT 1",
                (target_lang,),
            ).fetchone()
        return row is not None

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
        with self._lock, self._tx():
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
            self._upsert_tm_vec_unlocked(int(row["id"]), source_text)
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

    def lookup_tm_exact_many(
        self,
        *,
        source_lang: str,
        target_lang: str,
        source_texts: Sequence[str],
    ) -> dict[str, TmEntry]:
        """Batch-lookup exact TM matches, returning ``{source_hash: TmEntry}``."""
        hashes = list(dict.fromkeys(_text_hash(t) for t in source_texts if t.strip()))
        if not hashes:
            return {}
        out: dict[str, TmEntry] = {}
        chunk_size = 400
        with self._lock:
            for i in range(0, len(hashes), chunk_size):
                batch = hashes[i : i + chunk_size]
                placeholders = ",".join("?" for _ in batch)
                rows = self._conn.execute(
                    f"""
                    SELECT * FROM tm_entries
                    WHERE source_lang = ? AND target_lang = ?
                      AND source_hash IN ({placeholders})
                    """,
                    (source_lang, target_lang, *batch),
                ).fetchall()
                for r in rows:
                    out[str(r["source_hash"])] = _row_to_tm(r)
        return out

    def lookup_tm_fuzzy(
        self,
        *,
        source_lang: str,
        target_lang: str,
        source_text: str,
        limit: int = 3,
        min_similarity: float = 0.72,
    ) -> list[tuple[TmEntry, float]]:
        """Retrieve top similar TM entries using sqlite-vec cosine KNN (with Python fallback)."""
        cleaned = source_text.strip()
        if not cleaned or limit <= 0:
            return []
        query_hash = _text_hash(cleaned)
        if self._vec_enabled:
            q_bytes = embed_text_bytes(cleaned)
            # Iteratively widen k when post-filtering across multiple language pairs
            # under-fills ``limit``, avoiding starvation when identical source strings
            # exist in many target languages.
            matches: list[tuple[TmEntry, float]] = []
            exhausted = False
            for fetch_k in (max(20, limit * 8), max(100, limit * 32), 512):
                with self._lock:
                    rows = self._conn.execute(
                        """
                        SELECT e.*, v.distance
                        FROM tm_vec v
                        JOIN tm_entries e ON e.id = v.tm_id
                        WHERE v.embedding MATCH ? AND k = ?
                        ORDER BY v.distance ASC
                        """,
                        (q_bytes, fetch_k),
                    ).fetchall()
                matches = []
                min_sim_seen = 1.0
                for r in rows:
                    sim = max(0.0, min(1.0, 1.0 - float(r["distance"])))
                    min_sim_seen = min(min_sim_seen, sim)
                    if str(r["target_lang"]) != target_lang:
                        continue
                    if source_lang != "auto" and str(r["source_lang"]) not in {source_lang, "auto"}:
                        continue
                    if str(r["source_hash"]) == query_hash:
                        continue
                    if sim >= min_similarity:
                        matches.append((_row_to_tm(r), round(sim, 4)))
                    if len(matches) >= limit:
                        break
                if len(matches) >= limit or len(rows) < fetch_k or min_sim_seen < min_similarity:
                    exhausted = True
                    break
            if matches or exhausted:
                return matches

        q_vec = embed_text_vector(cleaned)
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM tm_entries WHERE target_lang = ? ORDER BY updated_at DESC LIMIT 500",
                (target_lang,),
            ).fetchall()
        scored: list[tuple[TmEntry, float]] = []
        for r in rows:
            if source_lang != "auto" and str(r["source_lang"]) not in {source_lang, "auto"}:
                continue
            if str(r["source_hash"]) == query_hash:
                continue
            cand_vec = embed_text_vector(str(r["source_text"]))
            sim = sum(a * b for a, b in zip(q_vec, cand_vec, strict=False))
            if sim >= min_similarity:
                scored.append((_row_to_tm(r), round(sim, 4)))
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:limit]

    def list_tm_entries(self, *, query: str | None = None, limit: int = 200) -> list[TmEntry]:
        with self._lock:
            if query and query.strip():
                like = f"%{_escape_like(query.strip())}%"
                rows = self._conn.execute(
                    """
                    SELECT * FROM tm_entries
                    WHERE source_text LIKE ? ESCAPE '\\' OR target_text LIKE ? ESCAPE '\\'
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
        with self._lock, self._tx():
            if self._vec_enabled:
                self._conn.execute("DELETE FROM tm_vec WHERE tm_id = ?", (tm_id,))
            cur = self._conn.execute("DELETE FROM tm_entries WHERE id = ?", (tm_id,))
            return cur.rowcount > 0

    def bulk_evict_tm(self, *, query: str | None = None, target_lang: str | None = None) -> int:
        clauses: list[str] = []
        params: list[Any] = []
        if query and query.strip():
            like = f"%{_escape_like(query.strip())}%"
            clauses.append("(source_text LIKE ? ESCAPE '\\' OR target_text LIKE ? ESCAPE '\\')")
            params.extend([like, like])
        if target_lang and target_lang.strip():
            clauses.append("target_lang = ?")
            params.append(target_lang.strip())
        where_sql = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock, self._tx():
            if self._vec_enabled:
                id_rows = self._conn.execute(
                    f"SELECT id FROM tm_entries{where_sql}", params
                ).fetchall()
                for r in id_rows:
                    self._conn.execute("DELETE FROM tm_vec WHERE tm_id = ?", (int(r["id"]),))
            cur = self._conn.execute(f"DELETE FROM tm_entries{where_sql}", params)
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
        clean_base = api_base.strip().rstrip("/")
        now = _utc_now()
        with self._lock, self._tx():
            existing = self._conn.execute(
                "SELECT api_base, api_key, is_default FROM providers WHERE name = ?", (clean_name,)
            ).fetchone()
            # Never carry a stored API key over to a different api_base URL: doing so
            # would allow redirecting a saved provider to an attacker host to capture its key.
            base_changed = existing is not None and str(existing["api_base"]) != clean_base
            if api_key is not None and api_key.strip() != "":
                final_key = api_key.strip()
            elif existing is not None and not base_changed:
                final_key = str(existing["api_key"])
            else:
                final_key = ""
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
                    clean_base,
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
        with self._lock, self._tx():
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
        with self._lock, self._tx():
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

    # --- Book Memory (Whole-Book Brief, Chapter Summaries & Entity Ledger) -

    def get_book_memory(self, job_id: str) -> BookMemoryRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM book_memory WHERE job_id = ?", (job_id,)
            ).fetchone()
        return _row_to_book_memory(row) if row is not None else None

    def save_book_memory(self, job_id: str, memory: BookMemoryRecord) -> BookMemoryRecord:
        now = _utc_now()
        chapters_json = json.dumps(
            [c.model_dump(mode="json") for c in memory.chapters], ensure_ascii=False
        )
        entities_json = json.dumps(
            [e.model_dump(mode="json") for e in memory.entities], ensure_ascii=False
        )
        with self._lock, self._tx():
            prev = self._conn.execute(
                "SELECT revision FROM book_memory WHERE job_id = ?", (job_id,)
            ).fetchone()
            new_rev = (int(prev["revision"]) + 1) if prev is not None else max(1, memory.revision)
            self._conn.execute(
                """
                INSERT INTO book_memory(
                    job_id, book_summary, style_guide, chapters_json, entities_json,
                    source, revision, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(job_id) DO UPDATE SET
                    book_summary = excluded.book_summary,
                    style_guide = excluded.style_guide,
                    chapters_json = excluded.chapters_json,
                    entities_json = excluded.entities_json,
                    source = excluded.source,
                    revision = excluded.revision,
                    updated_at = excluded.updated_at
                """,
                (
                    job_id,
                    memory.book_summary,
                    memory.style_guide,
                    chapters_json,
                    entities_json,
                    memory.source,
                    new_rev,
                    now,
                ),
            )
            self._append_event_unlocked(
                job_id,
                "book_memory_updated",
                {
                    "source": memory.source,
                    "revision": new_rev,
                    "chapters": len(memory.chapters),
                    "entities": len(memory.entities),
                },
            )
            saved_row = self._conn.execute(
                "SELECT * FROM book_memory WHERE job_id = ?", (job_id,)
            ).fetchone()
        self._notify_event_listeners(job_id)
        assert saved_row is not None
        return _row_to_book_memory(saved_row)

    def upsert_book_memory_entities(
        self,
        job_id: str,
        entities: Sequence[EntityEntry],
        *,
        source: BookMemorySource | None = None,
        override_locked: bool = False,
    ) -> BookMemoryRecord:
        """Atomically merge new or updated entity entries into ``job_id``'s shared ledger."""
        now = _utc_now()
        with self._lock, self._tx():
            row = self._conn.execute(
                "SELECT * FROM book_memory WHERE job_id = ?", (job_id,)
            ).fetchone()
            existing = (
                _row_to_book_memory(row)
                if row is not None
                else BookMemoryRecord(job_id=job_id, updated_at=now)
            )
            merged: dict[str, EntityEntry] = {
                e.source.strip().lower(): e for e in existing.entities if e.source.strip()
            }
            valid_items = [item for item in entities if item.source.strip()]
            if not valid_items and row is not None:
                return existing
            for item in valid_items:
                src_clean = item.source.strip()
                key = src_clean.lower()
                prev = merged.get(key)
                if prev is None:
                    merged[key] = item.model_copy(
                        update={
                            "source": src_clean,
                            "target": item.target.strip(),
                            "notes": item.notes.strip(),
                            "occurrences": max(1, item.occurrences),
                        }
                    )
                    continue
                if prev.locked and not override_locked:
                    merged[key] = prev.model_copy(
                        update={
                            "occurrences": max(prev.occurrences, item.occurrences),
                            "notes": prev.notes or item.notes.strip(),
                        }
                    )
                    continue
                category_explicit = "category" in item.model_fields_set
                locked_explicit = "locked" in item.model_fields_set
                merged[key] = EntityEntry(
                    source=prev.source,
                    target=item.target.strip() or prev.target,
                    category=item.category
                    if (category_explicit or item.category != "term")
                    else prev.category,
                    notes=item.notes.strip() or prev.notes,
                    locked=item.locked if locked_explicit else prev.locked,
                    occurrences=max(prev.occurrences, item.occurrences),
                )
            ordered = tuple(
                sorted(
                    merged.values(),
                    key=lambda e: (-int(e.locked), -e.occurrences, e.source.lower()),
                )
            )
            next_source: BookMemorySource = source or (
                "hybrid" if existing.source in {"llm", "agent"} else existing.source
            )
            new_rev = existing.revision + 1
            chapters_json = json.dumps(
                [c.model_dump(mode="json") for c in existing.chapters], ensure_ascii=False
            )
            entities_json = json.dumps(
                [e.model_dump(mode="json") for e in ordered], ensure_ascii=False
            )
            self._conn.execute(
                """
                INSERT INTO book_memory(
                    job_id, book_summary, style_guide, chapters_json, entities_json,
                    source, revision, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(job_id) DO UPDATE SET
                    book_summary = excluded.book_summary,
                    style_guide = excluded.style_guide,
                    chapters_json = excluded.chapters_json,
                    entities_json = excluded.entities_json,
                    source = excluded.source,
                    revision = excluded.revision,
                    updated_at = excluded.updated_at
                """,
                (
                    job_id,
                    existing.book_summary,
                    existing.style_guide,
                    chapters_json,
                    entities_json,
                    next_source,
                    new_rev,
                    now,
                ),
            )
            self._append_event_unlocked(
                job_id,
                "book_memory_updated",
                {
                    "source": next_source,
                    "revision": new_rev,
                    "chapters": len(existing.chapters),
                    "entities": len(ordered),
                },
            )
            saved_row = self._conn.execute(
                "SELECT * FROM book_memory WHERE job_id = ?", (job_id,)
            ).fetchone()
        self._notify_event_listeners(job_id)
        assert saved_row is not None
        return _row_to_book_memory(saved_row)

    # --- Semantic Quality Estimation (QE) Scores ---------------------------

    def upsert_qe_scores_batch(
        self,
        job_id: str,
        scores: Sequence[QeScoreRecord],
        *,
        emit_event: bool = True,
    ) -> int:
        """Atomically persist a batch of per-block QE scores and error spans."""
        if not scores:
            return 0
        now = _utc_now()
        with self._lock, self._tx():
            for rec in scores:
                spans_json = json.dumps(
                    [s.model_dump(mode="json") for s in rec.error_spans],
                    ensure_ascii=False,
                )
                self._conn.execute(
                    """
                    INSERT INTO qe_scores(
                        job_id, block_id, revision, score, risk_score, risk_level,
                        backend, model_name, summary, error_spans_json, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(job_id, block_id) DO UPDATE SET
                        revision = excluded.revision,
                        score = excluded.score,
                        risk_score = excluded.risk_score,
                        risk_level = excluded.risk_level,
                        backend = excluded.backend,
                        model_name = excluded.model_name,
                        summary = excluded.summary,
                        error_spans_json = excluded.error_spans_json,
                        updated_at = excluded.updated_at
                    """,
                    (
                        job_id,
                        rec.block_id,
                        rec.revision,
                        float(rec.score),
                        float(rec.risk_score),
                        rec.risk_level,
                        rec.backend,
                        rec.model_name,
                        rec.summary,
                        spans_json,
                        now,
                    ),
                )
            if emit_event:
                high_risk = sum(1 for r in scores if r.risk_level in {"high", "critical"})
                avg_score = round(sum(r.score for r in scores) / len(scores), 4)
                backends = {r.backend for r in scores}
                ev_backend = next(iter(backends)) if len(backends) == 1 else "hybrid"
                self._append_event_unlocked(
                    job_id,
                    "qe_scored",
                    {
                        "scored_blocks": len(scores),
                        "high_risk_blocks": high_risk,
                        "avg_score": avg_score,
                        "backend": ev_backend,
                    },
                )
        if emit_event:
            self._notify_event_listeners(job_id)
        return len(scores)

    def get_qe_score(self, job_id: str, block_id: str) -> QeScoreRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM qe_scores WHERE job_id = ? AND block_id = ?",
                (job_id, block_id),
            ).fetchone()
        return _row_to_qe_score(row) if row is not None else None

    def list_qe_scores(
        self,
        job_id: str,
        *,
        sort_by_risk: bool = True,
        min_risk: float | None = None,
        limit: int | None = None,
    ) -> list[QeScoreRecord]:
        clauses = ["job_id = ?"]
        params: list[Any] = [job_id]
        if min_risk is not None:
            clauses.append("risk_score >= ?")
            params.append(float(min_risk))
        order_sql = "risk_score DESC, block_id ASC" if sort_by_risk else "block_id ASC"
        sql = f"SELECT * FROM qe_scores WHERE {' AND '.join(clauses)} ORDER BY {order_sql}"
        if limit is not None:
            sql += " LIMIT ?"
            params.append(max(1, int(limit)))
        with self._lock:
            rows = self._conn.execute(sql, tuple(params)).fetchall()
        return [_row_to_qe_score(r) for r in rows]

    def get_qe_summary(self, job_id: str) -> QeSummary:
        with self._lock:
            tot_row = self._conn.execute(
                "SELECT COUNT(*) AS n FROM blocks WHERE job_id = ? AND translatable = 1",
                (job_id,),
            ).fetchone()
            total_translatable = int(tot_row["n"]) if tot_row is not None else 0
            agg = self._conn.execute(
                """
                SELECT
                    COUNT(*) AS scored,
                    AVG(score) AS avg_score,
                    SUM(CASE WHEN risk_level = 'critical' THEN 1 ELSE 0 END) AS crit_n,
                    SUM(CASE WHEN risk_level = 'high' THEN 1 ELSE 0 END) AS high_n,
                    SUM(CASE WHEN risk_level = 'medium' THEN 1 ELSE 0 END) AS med_n,
                    SUM(CASE WHEN risk_level = 'low' THEN 1 ELSE 0 END) AS low_n
                FROM qe_scores
                WHERE job_id = ?
                """,
                (job_id,),
            ).fetchone()
            meta_rows = self._conn.execute(
                "SELECT DISTINCT backend, model_name FROM qe_scores WHERE job_id = ?",
                (job_id,),
            ).fetchall()
        scored = int(agg["scored"] or 0) if agg is not None else 0
        avg_score = round(float(agg["avg_score"]), 4) if (agg is not None and scored > 0) else 1.0
        backends = {str(r["backend"]) for r in meta_rows if r["backend"]}
        models = [str(r["model_name"]) for r in meta_rows if r["model_name"]]
        backend_label = (
            next(iter(backends)) if len(backends) == 1 else ("hybrid" if backends else "heuristic")
        )
        return QeSummary(
            job_id=job_id,
            scored_blocks=scored,
            total_translatable=total_translatable,
            avg_score=avg_score,
            critical_risk_blocks=int(agg["crit_n"] or 0) if agg is not None else 0,
            high_risk_blocks=int(agg["high_n"] or 0) if agg is not None else 0,
            medium_risk_blocks=int(agg["med_n"] or 0) if agg is not None else 0,
            low_risk_blocks=int(agg["low_n"] or 0) if agg is not None else 0,
            backend=backend_label,
            model_name=", ".join(dict.fromkeys(models))[:120],
        )

    # --- Events & Artifacts ------------------------------------------------

    def append_event(self, job_id: str, kind: str, payload: dict[str, Any] | None = None) -> int:
        with self._lock:
            seq = self._append_event_unlocked(job_id, kind, payload or {})
        self._notify_event_listeners(job_id)
        return seq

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
        with self._lock, self._tx():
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
        self._notify_event_listeners(job_id)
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
        with self._lock:
            job_row = self._conn.execute(
                "SELECT * FROM jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
            if job_row is None:
                return None
            job = _row_to_job(job_row)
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
            a_rows = self._conn.execute(
                "SELECT * FROM artifacts WHERE job_id = ? ORDER BY created_at DESC", (job_id,)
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
            artifacts=tuple(_row_to_artifact(r) for r in a_rows),
        )

    def _append_event_unlocked(self, job_id: str, kind: str, payload: dict[str, Any]) -> int:
        cur = self._conn.execute(
            "INSERT INTO events(job_id, kind, payload_json, created_at) VALUES (?, ?, ?, ?)",
            (job_id, kind, json.dumps(payload, ensure_ascii=False), _utc_now()),
        )
        return int(cur.lastrowid or 0)


def _escape_like(term: str) -> str:
    """Escape SQLite LIKE wildcards (``\\``, ``%``, ``_``) for ``ESCAPE '\\'``."""
    return term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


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


def _parse_qe_error_spans(raw_json: Any) -> tuple[QeErrorSpan, ...]:
    if not raw_json:
        return ()
    try:
        items = json.loads(str(raw_json))
    except (ValueError, TypeError):
        return ()
    if not isinstance(items, list):
        return ()
    out: list[QeErrorSpan] = []
    for item in items:
        if isinstance(item, dict):
            try:
                out.append(QeErrorSpan.model_validate(item))
            except Exception:  # noqa: BLE001 - tolerate legacy malformed span rows
                continue
    return tuple(out)


def _row_to_block(row: sqlite3.Row) -> BlockRecord:
    keys = set(row.keys())
    raw_qe_score = row["qe_score"] if "qe_score" in keys else None
    raw_qe_level = row["qe_risk_level"] if "qe_risk_level" in keys else None
    raw_qe_backend = row["qe_backend"] if "qe_backend" in keys else None
    qe_level: QeRiskLevel | None = (
        raw_qe_level if raw_qe_level in {"low", "medium", "high", "critical"} else None
    )
    qe_backend: QeBackendKind | None = (
        raw_qe_backend
        if raw_qe_backend
        in {"heuristic", "metricx", "cometkiwi", "xcomet", "llm_critique", "hybrid"}
        else None
    )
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
        qe_score=float(raw_qe_score) if raw_qe_score is not None else None,
        qe_risk_level=qe_level,
        qe_backend=qe_backend,
        qe_summary=str(row["qe_summary"] or "") if "qe_summary" in keys else "",
        qe_error_spans=_parse_qe_error_spans(
            row["qe_error_spans_json"] if "qe_error_spans_json" in keys else None
        ),
    )


def _row_to_qe_score(row: sqlite3.Row) -> QeScoreRecord:
    raw_level = str(row["risk_level"] or "low")
    risk_level: QeRiskLevel = (
        raw_level  # type: ignore[assignment]
        if raw_level in {"low", "medium", "high", "critical"}
        else "low"
    )
    raw_backend = str(row["backend"] or "heuristic")
    backend: QeBackendKind = (
        raw_backend  # type: ignore[assignment]
        if raw_backend in {"heuristic", "metricx", "cometkiwi", "xcomet", "llm_critique", "hybrid"}
        else "heuristic"
    )
    score = max(0.0, min(1.0, float(row["score"])))
    risk_score = max(0.0, min(1.0, float(row["risk_score"])))
    return QeScoreRecord(
        job_id=str(row["job_id"]),
        block_id=str(row["block_id"]),
        revision=int(row["revision"] or 0),
        score=score,
        risk_score=risk_score,
        risk_level=risk_level,
        backend=backend,
        model_name=str(row["model_name"] or ""),
        summary=str(row["summary"] or ""),
        error_spans=_parse_qe_error_spans(row["error_spans_json"]),
        updated_at=str(row["updated_at"] or ""),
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


def _row_to_book_memory(row: sqlite3.Row) -> BookMemoryRecord:
    raw_chapters = json.loads(str(row["chapters_json"] or "[]"))
    raw_entities = json.loads(str(row["entities_json"] or "[]"))
    chapters = tuple(ChapterMemory.model_validate(c) for c in raw_chapters if isinstance(c, dict))
    entities = tuple(EntityEntry.model_validate(e) for e in raw_entities if isinstance(e, dict))
    src_val = str(row["source"] or "heuristic")
    source: BookMemorySource = (
        src_val  # type: ignore[assignment]
        if src_val in {"heuristic", "llm", "agent", "hybrid"}
        else "heuristic"
    )
    return BookMemoryRecord(
        job_id=str(row["job_id"]),
        book_summary=str(row["book_summary"] or ""),
        style_guide=str(row["style_guide"] or ""),
        chapters=chapters,
        entities=entities,
        source=source,
        revision=int(row["revision"] or 0),
        updated_at=str(row["updated_at"] or ""),
    )


def _row_to_provider_secret(row: sqlite3.Row) -> ProviderSecretRecord:
    base = _row_to_provider(row)
    return ProviderSecretRecord(
        **base.model_dump(),
        api_key=str(row["api_key"] or ""),
    )


__all__ = ["SCHEMA_VERSION", "SqliteJobStore"]
