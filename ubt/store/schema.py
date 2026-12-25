"""SQLite DDL schema, row mappers, and shared hashing helpers for UBT store."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import UTC, datetime
from typing import Any

from ubt.store.models import (
    ArtifactRecord,
    BlockRecord,
    BookMemoryRecord,
    BookMemorySource,
    ChapterMemory,
    EntityEntry,
    EventRecord,
    GateResultRecord,
    GlossaryTerm,
    JobRecord,
    JobUsageRecord,
    ProviderRecord,
    ProviderRole,
    ProviderSecretRecord,
    QeBackendKind,
    QeErrorSpan,
    QeRiskLevel,
    QeScoreRecord,
    TmEntry,
    WorkUnitRecord,
)

SCHEMA_VERSION = 6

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
    content_hash TEXT NOT NULL DEFAULT '',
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
    role TEXT NOT NULL DEFAULT 'fast',
    vlm_preset TEXT NOT NULL DEFAULT 'auto',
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

CREATE TABLE IF NOT EXISTS job_usage (
    job_id TEXT PRIMARY KEY REFERENCES jobs(job_id) ON DELETE CASCADE,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    cached_tokens INTEGER NOT NULL DEFAULT 0,
    llm_requests INTEGER NOT NULL DEFAULT 0,
    translated_src_chars INTEGER NOT NULL DEFAULT 0,
    elapsed_ms INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL
);
"""


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _text_hash(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()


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
    if not raw_json or raw_json == "[]":
        return ()
    try:
        items = json.loads(str(raw_json))
    except (ValueError, TypeError):
        return ()
    if not isinstance(items, list) or not items:
        return ()
    out: list[QeErrorSpan] = []
    for item in items:
        if isinstance(item, dict):
            try:
                out.append(QeErrorSpan.model_validate(item))
            except Exception:  # noqa: BLE001 - tolerate malformed persisted span rows
                continue
    return tuple(out)


def _row_to_block(row: sqlite3.Row, *, has_qe: bool = False) -> BlockRecord:
    if has_qe:
        raw_qe_score = row["qe_score"]
        raw_qe_level = row["qe_risk_level"]
        raw_qe_backend = row["qe_backend"]
        qe_summary = str(row["qe_summary"] or "")
        qe_spans = _parse_qe_error_spans(row["qe_error_spans_json"])
    else:
        raw_qe_score = None
        raw_qe_level = None
        raw_qe_backend = None
        qe_summary = ""
        qe_spans = ()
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
        content_hash=str(row["content_hash"] or ""),
        updated_at=str(row["updated_at"]),
        qe_score=float(raw_qe_score) if raw_qe_score is not None else None,
        qe_risk_level=qe_level,
        qe_backend=qe_backend,
        qe_summary=qe_summary,
        qe_error_spans=qe_spans,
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
    keys = row.keys()
    raw_role = str(row["role"] or "fast") if "role" in keys else "fast"
    role: ProviderRole = (
        raw_role  # type: ignore[assignment]
        if raw_role in {"fast", "strong", "vision"}
        else "fast"
    )
    vlm_preset = str(row["vlm_preset"] or "auto") if "vlm_preset" in keys else "auto"
    return ProviderRecord(
        name=str(row["name"]),
        api_base=str(row["api_base"]),
        model=str(row["model"]),
        role=role,
        vlm_preset=vlm_preset,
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


def _row_to_job_usage(row: sqlite3.Row | None) -> JobUsageRecord:
    if row is None:
        return JobUsageRecord()
    return JobUsageRecord(
        prompt_tokens=max(0, int(row["prompt_tokens"] or 0)),
        completion_tokens=max(0, int(row["completion_tokens"] or 0)),
        cached_tokens=max(0, int(row["cached_tokens"] or 0)),
        llm_requests=max(0, int(row["llm_requests"] or 0)),
        translated_src_chars=max(0, int(row["translated_src_chars"] or 0)),
        elapsed_ms=max(0, int(row["elapsed_ms"] or 0)),
    )


__all__ = ["SCHEMA_VERSION"]
