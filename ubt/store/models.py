"""Immutable record models for the UBT JobStore."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

JobStatus = Literal[
    "created",
    "planned",
    "running",
    "paused",
    "verifying",
    "completed",
    "failed",
    "cancelled",
]
BlockState = Literal["pending", "translated", "verified", "needs_review", "skipped"]
WorkUnitState = Literal["pending", "claimed", "submitted", "verified", "failed"]
GateSeverity = Literal["info", "major", "critical"]
BookMemorySource = Literal["heuristic", "llm", "agent", "hybrid"]
EntityCategory = Literal["term", "person", "place", "org", "concept", "symbol"]
QeBackendKind = Literal["heuristic", "metricx", "cometkiwi", "xcomet", "llm_critique", "hybrid"]
QeRiskLevel = Literal["low", "medium", "high", "critical"]
QeSpanSeverity = Literal["minor", "major", "critical"]
ProviderRole = Literal["fast", "strong", "vision"]


class QeErrorSpan(BaseModel):
    """Character-level defect span detected in a block's translated text."""

    model_config = ConfigDict(frozen=True)

    start: int = Field(ge=0)
    end: int = Field(ge=0)
    text: str = ""
    category: str = "accuracy"
    severity: QeSpanSeverity = "major"
    note: str = ""


class QeScoreRecord(BaseModel):
    """Per-block semantic Quality Estimation (QE) score & error spans."""

    model_config = ConfigDict(frozen=True)

    job_id: str
    block_id: str
    revision: int = 0
    score: float = Field(ge=0.0, le=1.0)
    risk_score: float = Field(ge=0.0, le=1.0)
    risk_level: QeRiskLevel = "low"
    backend: QeBackendKind = "heuristic"
    model_name: str = "layer0-signals"
    summary: str = ""
    error_spans: tuple[QeErrorSpan, ...] = ()
    updated_at: str = ""


class QeSummary(BaseModel):
    """Job-wide QE risk distribution & average quality score."""

    model_config = ConfigDict(frozen=True)

    job_id: str
    scored_blocks: int = 0
    total_translatable: int = 0
    avg_score: float = 1.0
    critical_risk_blocks: int = 0
    high_risk_blocks: int = 0
    medium_risk_blocks: int = 0
    low_risk_blocks: int = 0
    backend: str = "heuristic"
    model_name: str = ""


class JobRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    job_id: str
    status: JobStatus
    title: str
    source_path: str
    source_sha256: str
    source_format: str
    source_lang: str | None = None
    target_lang: str
    profile: str = "general"
    config: dict[str, Any] = Field(default_factory=dict)
    created_at: str
    updated_at: str


class BlockRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    job_id: str
    block_id: str
    seq: int
    section_id: str
    block_type: str
    translatable: bool
    source_text: str
    translated_text: str | None = None
    status: BlockState = "pending"
    revision: int = 0
    content_hash: str = ""
    updated_at: str
    page: int | None = None
    qe_score: float | None = None
    qe_risk_level: QeRiskLevel | None = None
    qe_backend: QeBackendKind | None = None
    qe_summary: str = ""
    qe_error_spans: tuple[QeErrorSpan, ...] = ()


class WorkUnitRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    work_unit_id: str
    job_id: str
    seq: int
    section_id: str
    block_ids: tuple[str, ...]
    status: WorkUnitState = "pending"
    worker_id: str | None = None
    claim_token_hash: str | None = None
    lease_expires_at: str | None = None
    attempt: int = 0


class GateResultRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: int = 0
    job_id: str
    block_id: str | None = None
    revision: int = 0
    gate: str
    severity: GateSeverity
    passed: bool
    message: str
    evidence: dict[str, Any] = Field(default_factory=dict)


class GlossaryTerm(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: int = 0
    scope: str = "global"
    source_term: str
    target_term: str
    strict: bool = True
    notes: str = ""


class TmEntry(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: int = 0
    source_lang: str
    target_lang: str
    source_hash: str
    source_text: str
    target_text: str
    updated_at: str


class EventRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    seq: int
    job_id: str
    kind: str
    payload: dict[str, Any] = Field(default_factory=dict)
    created_at: str


class ArtifactRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    artifact_id: str
    job_id: str
    format: str
    layout_variant: str
    path: str
    sha256: str
    size_bytes: int
    created_at: str


class ProviderRecord(BaseModel):
    """Public provider configuration (never exposes raw API key)."""

    model_config = ConfigDict(frozen=True)

    name: str
    api_base: str
    model: str
    role: ProviderRole = "fast"
    vlm_preset: str = "auto"
    api_key_set: bool = False
    api_key_hint: str = ""
    timeout_s: float = 120.0
    max_concurrency: int = 4
    is_default: bool = False
    updated_at: str


class ProviderSecretRecord(ProviderRecord):
    """Internal provider record carrying the stored API key for worker/probe execution."""

    api_key: str = ""


class ChapterMemory(BaseModel):
    """Per-section summary and key recurring terms for Book Memory."""

    model_config = ConfigDict(frozen=True)

    section_id: str
    title: str
    summary: str = ""
    key_terms: tuple[str, ...] = ()


class EntityEntry(BaseModel):
    """Shared dynamic entity / terminology ledger entry across LLM and MCP."""

    model_config = ConfigDict(frozen=True)

    source: str
    target: str = ""
    category: EntityCategory = "term"
    notes: str = ""
    locked: bool = False
    occurrences: int = 1


class BookMemoryRecord(BaseModel):
    """Whole-book pre-translation memory: brief, style guide, chapters, and entity ledger."""

    model_config = ConfigDict(frozen=True)

    job_id: str
    book_summary: str = ""
    style_guide: str = ""
    chapters: tuple[ChapterMemory, ...] = ()
    entities: tuple[EntityEntry, ...] = ()
    source: BookMemorySource = "heuristic"
    revision: int = 0
    updated_at: str = ""


class JobUsageRecord(BaseModel):
    """Cumulative LLM token, prompt-cache, and throughput telemetry for a job."""

    model_config = ConfigDict(frozen=True)

    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    llm_requests: int = 0
    translated_src_chars: int = 0
    elapsed_ms: int = 0


class JobSummary(BaseModel):
    model_config = ConfigDict(frozen=True)

    job: JobRecord
    total_blocks: int
    translatable_blocks: int
    verified_blocks: int
    needs_review_blocks: int
    pending_blocks: int
    total_work_units: int
    completed_work_units: int
    open_critical_issues: int
    open_major_issues: int
    remaining_src_chars: int = 0
    usage: JobUsageRecord = Field(default_factory=JobUsageRecord)
    artifacts: tuple[ArtifactRecord, ...] = ()


__all__ = [
    "ArtifactRecord",
    "BlockRecord",
    "BlockState",
    "BookMemoryRecord",
    "BookMemorySource",
    "ChapterMemory",
    "EntityCategory",
    "EntityEntry",
    "EventRecord",
    "GateResultRecord",
    "GateSeverity",
    "GlossaryTerm",
    "JobRecord",
    "JobStatus",
    "JobSummary",
    "JobUsageRecord",
    "ProviderRecord",
    "ProviderRole",
    "ProviderSecretRecord",
    "QeBackendKind",
    "QeErrorSpan",
    "QeRiskLevel",
    "QeScoreRecord",
    "QeSpanSeverity",
    "QeSummary",
    "TmEntry",
    "WorkUnitRecord",
    "WorkUnitState",
]
