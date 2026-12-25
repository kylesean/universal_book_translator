"""Pydantic request and response DTOs for the UBT REST API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from ubt.engine import ClaimedWorkPackage
from ubt.formats import ExportFormat, LayoutVariant, PdfParserMode, PdfRenderMode
from ubt.store import ChapterMemory, EntityEntry, ProviderRole


class CreateJobRequest(BaseModel):
    source_path: str
    target_lang: str = "zh"
    profile: str = "general"
    pdf_parser: PdfParserMode = "auto"
    pdf_render_mode: PdfRenderMode | None = None
    pages: str | None = None
    pdf_password: str | None = None
    trial_sections: int | None = Field(default=None, ge=1, le=200)
    section_ids: list[str] | None = None
    provider: str | None = None
    strong_model: str | None = None
    strong_provider: str | None = None
    enable_cascade: bool | None = None
    run_llm: bool = False
    dry_run: bool = False


class ExpandScopeRequest(BaseModel):
    section_ids: list[str] | None = None
    execute: bool = True
    provider: str | None = None
    strong_model: str | None = None
    strong_provider: str | None = None
    enable_cascade: bool | None = None
    dry_run: bool = False


class ExpandScopeResponse(BaseModel):
    job_id: str
    added_sections: list[str] = Field(default_factory=list)
    scheduled_blocks: int = 0
    scheduled_work_units: int = 0
    remaining_section_count: int = 0
    started: bool = False


class UpsertProviderRequest(BaseModel):
    api_base: str
    model: str
    role: ProviderRole = "fast"
    vlm_preset: str = "auto"
    api_key: str | None = None
    timeout_s: float = Field(default=120.0, ge=5.0, le=600.0)
    max_concurrency: int = Field(default=4, ge=1, le=32)
    is_default: bool = False


class ProviderProbeResult(BaseModel):
    ok: bool
    status_code: int | None = None
    latency_ms: int
    detail: str


class AssessSectionItem(BaseModel):
    section_id: str
    title: str
    estimated_blocks: int
    estimated_chars: int


class AssessResponse(BaseModel):
    filename: str
    format: str
    page_count: int | None = None
    estimated_blocks: int
    estimated_chars: int
    estimated_tokens: int
    encrypted: bool = False
    recommended_parser: PdfParserMode = "auto"
    recommended_pdf_mode: PdfRenderMode = "reflow"
    recommended_layout: LayoutVariant = "single"
    recommended_pdf_mode_reason: str = "long_form_book"
    facsimile_available: bool = False
    sections: list[AssessSectionItem] = Field(default_factory=list)


class BulkEvictTmRequest(BaseModel):
    query: str | None = None
    target_lang: str | None = None


class ClaimWorkRequest(BaseModel):
    worker_id: str = "api-worker"
    limit: int = Field(default=1, ge=1, le=8)
    lease_seconds: int = Field(default=600, ge=30, le=3600)


class SubmitWorkRequest(BaseModel):
    work_unit_id: str
    claim_token: str
    translations: dict[str, str]
    discovered_entities: list[EntityEntry] | None = None


class UpdateBookMemoryRequest(BaseModel):
    book_summary: str | None = None
    style_guide: str | None = None
    chapters: list[ChapterMemory] | None = None
    entities: list[EntityEntry] | None = None


class UpsertEntitiesRequest(BaseModel):
    entities: list[EntityEntry]
    override_locked: bool = False


class PrescanBookMemoryRequest(BaseModel):
    provider: str | None = None
    dry_run: bool = False
    force: bool = False


class EditBlockRequest(BaseModel):
    translated_text: str


class ScoreQeRequest(BaseModel):
    backend: Literal[
        "auto", "heuristic", "metricx", "cometkiwi", "xcomet", "llm_critique", "hybrid"
    ] = "auto"
    model_name: str | None = None
    critique_top_k: int = Field(default=5, ge=1, le=30)
    provider: str | None = None
    dry_run: bool = False


class RefineBlockRequest(BaseModel):
    provider: str | None = None
    dry_run: bool = False
    apply: bool = False


class CascadePolishRequest(BaseModel):
    strong_model: str | None = None
    strong_provider: str | None = None
    dry_run: bool = False
    qe_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    max_fraction: float | None = Field(default=None, ge=0.01, le=1.0)


class RecompileRequest(BaseModel):
    block_ids: list[str] | None = None
    execute: bool = False
    provider: str | None = None
    strong_model: str | None = None
    strong_provider: str | None = None
    enable_cascade: bool | None = None
    dry_run: bool = False


class ExportJobRequest(BaseModel):
    export_format: ExportFormat = "pdf"
    layout: LayoutVariant = "single"
    allow_issues: bool = False
    font_family: str | None = None
    fallback_to_reflow: bool = True


class UpsertGlossaryRequest(BaseModel):
    scope: str = "global"
    source_term: str
    target_term: str
    strict: bool = True
    notes: str = ""


class SystemInfoResponse(BaseModel):
    version: str
    auth_enabled: bool
    data_dir: str | None = None
    model: str | None = None
    api_base: str | None = None
    api_key_configured: bool | None = None
    pdf_parser_default: PdfParserMode | None = None
    facsimile_available: bool | None = None
    qe_local_available: bool | None = None
    comet_available: bool | None = None
    strong_model: str | None = None
    strong_provider: str | None = None
    vision_model: str | None = None
    vision_provider: str | None = None
    vision_api_base: str | None = None
    cascade_enabled: bool | None = None
    cascade_qe_threshold: float | None = None
    cascade_max_fraction: float | None = None


class AuthSessionRequest(BaseModel):
    token: str = Field(min_length=1)


class ClaimWorkResponse(BaseModel):
    job_id: str
    packages: list[ClaimedWorkPackage]


__all__ = [
    "AssessResponse",
    "AssessSectionItem",
    "AuthSessionRequest",
    "BulkEvictTmRequest",
    "CascadePolishRequest",
    "ClaimWorkRequest",
    "ClaimWorkResponse",
    "CreateJobRequest",
    "EditBlockRequest",
    "ExpandScopeRequest",
    "ExpandScopeResponse",
    "ExportJobRequest",
    "PrescanBookMemoryRequest",
    "ProviderProbeResult",
    "RecompileRequest",
    "RefineBlockRequest",
    "ScoreQeRequest",
    "SubmitWorkRequest",
    "SystemInfoResponse",
    "UpdateBookMemoryRequest",
    "UpsertEntitiesRequest",
    "UpsertGlossaryRequest",
    "UpsertProviderRequest",
]
