"""Canonical UBT configuration (single-key design).

Design contract:
- ONE canonical env var per field: ``UBT_<FIELD_NAME>`` (upper-snake of the
  field name), resolved declaratively by ``pydantic-settings``. A few fields
  also accept a documented legacy alias via ``AliasChoices`` (``UBT_TIMEOUT``,
  ``UBT_PAGE_RANGE``); there is no second *role* name. The role-based names
  (``draft_*`` / ``repair_*``, matching :class:`ModelRouter` parameters and CLI
  flags) are the only names.
- Distinct credentials never share an env name: ``UBT_LLM_API_KEY`` is the
  outbound LLM key, ``UBT_API_KEY`` the inbound HTTP gate, and
  ``UBT_OCR_API_KEY`` the OCR/vision key. Sharing a name across these three
  silently couples the inbound gate to the outbound provider secret (a security
  defect — see ``_check_invariants``).
- Third-party vendor names (``OPENAI_API_KEY``, ``ANTHROPIC_BASE_URL``, ...) are
  NOT field aliases. Credentials come directly from the provider block's ``api_key``
  (with optional ``${VAR}`` expansion) or the generic ``UBT_LLM_API_KEY`` override.
  The settings source accepts only ``UBT_*`` names and pins ``api_key`` /
  ``service_api_key`` to their one declared variable, so a bare or third-party
  name in the process environment can never hijack the outbound credential, the
  endpoint, or the inbound gate.
- No credential is ever scraped from another program: an outbound key resolves
  only from ``UBT_LLM_API_KEY``, a configured provider's ``api_key``, or the
  ``"mock-key"`` placeholder for dry-run / tests. Explicit env always wins — the
  settings layer resolves env before the factory ever runs, so factories never
  peek at other fields' env vars.
- Closed value sets are :data:`Literal` types (fail fast with a clear error
  instead of silently accepting typos); cross-field invariants live in one
  ``model_validator``.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, ClassVar, Literal
from urllib.parse import urlsplit

from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    field_validator,
    model_validator,
)
from pydantic.fields import FieldInfo
from pydantic_settings import (
    BaseSettings,
    EnvSettingsSource,
    NoDecode,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)

if TYPE_CHECKING:
    # Import-time cost and import direction: ``config`` is imported by everything,
    # and the router package must not be pulled in just to type a return value.
    from ubt.core.router.capabilities import ModelProfile

#: The four LLM wire protocols UBT speaks. A provider is just an endpoint that
#: speaks one of them — vendor identity never selects the protocol.
ApiMode = Literal["openai-chat", "openai-responses", "anthropic-messages", "gemini-native"]
# Deliberately open, unlike its Literal neighbours: the valid set is
# _PDF_ENGINE_REGISTRY (plus "auto"), which in-process registrations
# extend at runtime. Enumerating it here would be a second source of truth to drift.
# Membership is enforced where the truth lives, by
# ubt.adapters.factory._resolve_pdf_adapter.
PdfEngine = str
# "heuristic" emits a discrete defect-class proxy (12 fixed bands),
# NOT a calibrated quality score — the bands are the ``QE_SCORE_*`` constants
# in ubt/core/qe/heuristic.py. A calibrated neural score (CometKiwi) was retired
# for commercial-license compliance; the tiered mix adds an opt-in LLM judge.
QeEngine = Literal["heuristic", "tiered"]
#: What the reader receives: target only, or source beside target.
#: ``dual`` is a single layout — each block's source line above its translation —
#: because the renderer rebuilds the page and a page-zip against the
#: source is impossible (it changes the page count). ``auto`` lets the advisor
#: pick from the document's structure.
DualMode = Literal["mono", "dual", "auto"]
#: Document delivery request. ``auto`` routes by measured feasibility;
#: ``readable`` reflows; ``faithful`` keeps the source page geometry.
DeliveryMode = Literal["auto", "readable", "faithful"]

#: What the export stage does when a block's text cannot be placed (a layout
#: spill). ``error`` fails the delivery contract; the other three downgrade it
#: to a warning and write the overflow companion. ``source_kept_warn`` is the
#: same behaviour as ``warn`` under a name that says what the warning is
#: about (a block shipped its source); it exists because the export stage's
#: contract check distinguishes the two reasons in its own vocabulary.
SpillPolicy = Literal["error", "warn", "appendix", "source_kept_warn"]

#: Accelerator device Docling uses for its layout/table/formula models.
#: ``auto`` (default) keeps Docling's own probe: CUDA when a GPU is present.
#: ``cpu`` keeps Docling off the GPU entirely — the escape hatch for a local
#: LLM sharing one card, where Docling's CUDA footprint (measured on arXiv
#: 2610.02185: ~388 MiB allocated, ~1.4 GiB reserved by the caching allocator,
#: ~1.6 GiB as nvidia-smi reports the process) otherwise makes the LLM fail to
#: load with cudaMalloc OOM. ``cuda`` forces the GPU. Note the footprint is
#: only paid on a cache MISS: Docling loads its models lazily in
#: ``convert()``, so a cached conversion uses zero GPU.
DoclingDevice = Literal["auto", "cpu", "cuda"]


def resolve_repair_model(
    draft_model: str, repair_model: str, *, repair_is_independent: bool
) -> str:
    """Return the repair model, following the draft unless repair was chosen alone.

    "Alone" means configured independently of the draft: an explicit repair
    value, a provider block whose repair differs from its draft, or a base
    config whose repair already differs from its draft. When repair only ever
    inherited the draft, moving the draft must move repair with it. This is the
    single owner of the draft->repair default; the env constructor, the request
    override path and the model validator all call it.
    """
    return repair_model if repair_is_independent else draft_model


PromptStrategyName = Literal["auto", "minimal", "hybrid", "rich"]
#: How to recover the translation from a raw completion. ``auto`` (the default)
#: tries the XML tag first, then strips code fences and conversational lead-ins.
ExtractionStrategyName = Literal["auto", "xml_tag", "raw", "cp"]
OcrMode = Literal["off", "auto", "local", "cloud"]
#: How eagerly the VLM fallback transcribes/proofreads pages on top of the
#: text layer (``missing`` = only textless pages, ``weak`` = also formula
#: debris / sparse pages, ``all`` = every non-``editable_text`` page).
OcrFallback = Literal["off", "missing", "weak", "all"]
ExecMode = Literal["auto", "short", "long"]
DocumentMode = Literal["auto", "paper", "book"]
FormulaEnrichment = Literal["auto", "on", "off"]
TocMode = Literal["auto", "on", "off"]
#: Table handling for PDF. ``auto`` translates every table (complex ones also
#: get a translated appendix companion); ``appendix`` always writes the
#: companion; ``skip`` never translates tables. ``overlay`` is not a value:
#: every table is rebuilt from the IR, so a kept table is simply absent from the
#: document. A stale ``UBT_TABLE_RENDER_MODE=overlay`` is rejected rather than
#: silently reinterpreted.
TableRenderMode = Literal["auto", "appendix", "skip"]


#: Valid provider protocol/strategy vocabularies
VALID_API_MODES = frozenset(
    {"openai-chat", "openai-responses", "anthropic-messages", "gemini-native"}
)
VALID_EXTRACTION_STRATEGIES = frozenset({"auto", "xml_tag", "raw", "cp"})
VALID_REASONING_DIALECTS = frozenset({"nested", "flat"})


def _normalize_model_chain(value: object) -> object:
    """Normalize a model fallback chain written as a string.

    Shared by :attr:`ProviderConfig.fallback_models` and
    :attr:`UBTConfig.fallback_models` so both surfaces accept exactly the same
    spellings: ``a,b``, ``["a", "b"]`` JSON, or a real list. Non-string values
    pass through unchanged for the field to validate; blank items are dropped.
    """
    if not isinstance(value, str):
        return value
    raw = value.strip()
    if not raw:
        return []
    if raw.startswith("["):
        return json.loads(raw)
    return [item.strip() for item in raw.split(",") if item.strip()]


class ProviderConfig(BaseModel):
    """Strongly typed model for a provider configuration block or [defaults] block."""

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
        populate_by_name=True,
    )

    api_key: str | SecretStr | None = None
    base_url: str | None = None
    api_mode: str | None = None
    draft_model: str | None = None
    repair_model: str | None = None
    draft_reasoning_effort: str | None = None
    repair_reasoning_effort: str | None = None
    fallback_models: list[str] | None = None
    chat_template_kwargs: dict[str, Any] = Field(default_factory=dict)
    extra_headers: dict[str, str] = Field(default_factory=dict)
    api_timeout: float | None = Field(default=None, gt=0)
    prompt_caching_enabled: bool | None = None
    is_free: bool | None = None
    cost_per_mtok: tuple[float, float] | None = None
    supports_temperature: bool | None = None
    supports_reasoning_effort: bool | None = None
    supports_system_prompt: bool | None = None
    supports_vision: bool | None = None
    extraction_strategy: str | None = None
    deployment_backend: str | None = None
    reasoning_dialect: str | None = None
    repair_provider: str | None = None
    qe_judge_provider: str | None = None
    ocr_api_key: str | SecretStr | None = None
    db_dir: str | Path | None = None
    provider: str | None = None
    qe_engine: str | None = None
    qe_judge_enabled: bool | None = None
    qe_judge_pass_sample: float | None = Field(default=None, ge=0.0, le=1.0)
    qe_judge_sentences: bool | None = None
    qe_judge_model: str | None = None
    qe_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    max_repair_rounds: int | None = Field(default=None, ge=0)
    consistency_enforce: Literal["off", "report", "repair"] | None = None
    consistency_max_repairs: int | None = Field(default=None, ge=0)
    #: Shared glossary file. This is global deployment state, not a provider
    #: capability: ``[defaults]`` may set it, while provider blocks may not.
    glossary_path: Path | None = None

    @field_validator(
        "supports_temperature",
        "supports_reasoning_effort",
        "supports_system_prompt",
        "supports_vision",
        "is_free",
        "prompt_caching_enabled",
        "qe_judge_enabled",
        "qe_judge_sentences",
        mode="before",
    )
    @classmethod
    def _validate_bool_fields(cls, v: Any, info: Any) -> bool | None:
        if v is None:
            return None
        if not isinstance(v, bool):
            raise ValueError(f"{info.field_name} must be a boolean")
        return v

    @field_validator("api_timeout", mode="before")
    @classmethod
    def _validate_api_timeout(cls, v: Any) -> float | None:
        if v is None:
            return None
        if isinstance(v, bool) or not isinstance(v, (int, float)) or v <= 0:
            raise ValueError("api_timeout must be a positive number of seconds")
        return float(v)

    @field_validator("fallback_models", mode="before")
    @classmethod
    def _validate_fallback_models(cls, v: Any) -> list[str] | None:
        if v is None:
            return None
        normalized = _normalize_model_chain(v)
        if not isinstance(normalized, list) or not all(isinstance(x, str) for x in normalized):
            raise ValueError("fallback_models must be a list of model ids")
        return [x for x in normalized if x.strip()]

    @field_validator(
        "api_key",
        "ocr_api_key",
        "base_url",
        "api_mode",
        "draft_model",
        "repair_model",
        "draft_reasoning_effort",
        "repair_reasoning_effort",
        "reasoning_dialect",
        "extraction_strategy",
        "deployment_backend",
        "repair_provider",
        "qe_judge_provider",
        "provider",
        "qe_judge_model",
        mode="before",
    )
    @classmethod
    def _validate_string_fields(cls, v: Any, info: Any) -> Any:
        if v is None or isinstance(v, SecretStr):
            return v
        if not isinstance(v, str):
            raise ValueError(f"{info.field_name} must be a string")
        cleaned = v.strip()
        field = info.field_name
        if field == "api_mode":
            lowered = cleaned.lower()
            if lowered not in VALID_API_MODES:
                raise ValueError(f"api_mode must be one of {', '.join(sorted(VALID_API_MODES))}")
            return lowered
        if field == "extraction_strategy":
            lowered = cleaned.lower()
            if lowered not in VALID_EXTRACTION_STRATEGIES:
                raise ValueError(
                    f"extraction_strategy must be one of {', '.join(sorted(VALID_EXTRACTION_STRATEGIES))}"
                )
            return lowered
        if field == "reasoning_dialect":
            lowered = cleaned.lower()
            if lowered not in VALID_REASONING_DIALECTS:
                raise ValueError(
                    f"reasoning_dialect must be one of {', '.join(sorted(VALID_REASONING_DIALECTS))}"
                )
            return lowered
        if field == "base_url" and cleaned and not cleaned.startswith(("http://", "https://")):
            raise ValueError("base_url must start with http:// or https://")
        return cleaned

    @field_validator("qe_engine", mode="before")
    @classmethod
    def _validate_qe_engine(cls, v: Any) -> str | None:
        if v is None:
            return None
        if not isinstance(v, str):
            raise ValueError("qe_engine must be a string")
        cleaned = v.strip().lower()
        legacy = {
            "comet": "heuristic",
            "cometkiwi": "heuristic",
            "neural": "heuristic",
            "subprocess": "heuristic",
        }
        if cleaned in legacy:
            return legacy[cleaned]
        if cleaned not in {"heuristic", "tiered"}:
            raise ValueError("qe_engine must be one of heuristic, tiered")
        return cleaned


DefaultsConfig = ProviderConfig


class UBTConfigFile(BaseModel):
    """Strongly typed model representing the entire ubt.toml configuration document."""

    # Forbid unknown top-level sections: a typo (``[defualts]``) or a section
    # written the way the *sub-config* views are named (``[typst]``, ``[engine]``)
    # used to be dropped in silence, so the operator's settings simply did not
    # apply while the run fell back to defaults. ``[defaults]`` already fails
    # loudly on an unknown key; the document level now matches it.
    model_config = ConfigDict(extra="forbid")

    defaults: DefaultsConfig = Field(default_factory=DefaultsConfig)
    providers: dict[str, ProviderConfig] = Field(default_factory=dict)


#: Default endpoint when no provider is selected and no UBT_BASE_URL is set.
#: The provider registry (``ubt/core/providers.py``) carries the vendor-specific
#: endpoints; this one keeps a bare ``UBTConfig()`` usable against the OpenAI API.
_OPENAI_BASE_URL = "https://api.openai.com/v1"

# Placeholder used when no real credential is configured (dry-run / tests).
MOCK_API_KEY = "mock-key"

logger = logging.getLogger(__name__)


def _default_api_key() -> SecretStr:
    """``mock-key`` stands in when no credential is configured.

    This factory never reaches into other programs' credential stores — an
    opencode ``auth.json``, ``~/.config/deepseek_key``, or the like — because
    doing so would translate a whole book through a third-party account the
    user never selected and never saw named (``doctor`` prints only "API key
    OK", correctly refusing to echo a key fragment). A credential comes only
    from ``UBT_LLM_API_KEY`` or a configured provider's ``api_key``; see the
    ``api_key`` field.
    """
    return SecretStr(MOCK_API_KEY)


_MAX_PAGE_RANGE = 100_000
#: Cap on the raw ``pages`` specification string itself, before it is split.
_MAX_PAGES_SPEC_LEN = 10_000


def parse_page_ranges(pages_str: str | None) -> set[int] | None:
    """Parse page specification strings like '1-3,5,7-9' into a set of 1-based page numbers.

    Returns None if pages_str is None or empty.
    Raises ValueError on invalid syntax or non-positive integers.
    """
    if not pages_str or not pages_str.strip():
        return None
    # Bound the raw string before splitting it: a multi-megabyte ``pages`` field
    # (or UBT_PAGES) otherwise materializes a millions-long list first.
    if len(pages_str) > _MAX_PAGES_SPEC_LEN:
        raise ValueError(
            f"Page specification too long ({len(pages_str)} chars); limit is {_MAX_PAGES_SPEC_LEN}"
        )
    pages: set[int] = set()
    parts = [p.strip() for p in pages_str.split(",") if p.strip()]
    for part in parts:
        if "-" in part:
            bounds = [b.strip() for b in part.split("-", 1)]
            if not bounds[0].isdigit() or not bounds[1].isdigit():
                raise ValueError(f"Invalid page range specification: '{part}'")
            start, end = int(bounds[0]), int(bounds[1])
            if start < 1 or end < 1:
                raise ValueError(f"Page numbers must be >= 1, got '{part}'")
            if start > end:
                raise ValueError(f"Invalid page range: start ({start}) > end ({end}) in '{part}'")
            # Bound the materialized set: a config like UBT_PAGES=1-999999999
            # would otherwise allocate ~1e9 ints.
            if end - start + 1 > _MAX_PAGE_RANGE:
                raise ValueError(
                    f"Page range too large ({end - start + 1} pages); limit is {_MAX_PAGE_RANGE}"
                )
            pages.update(range(start, end + 1))
        else:
            if not part.isdigit():
                raise ValueError(f"Invalid page number specification: '{part}'")
            val = int(part)
            if val < 1:
                raise ValueError(f"Page numbers must be >= 1, got '{val}'")
            pages.add(val)
    # Cap the whole materialized set, not just one contiguous span: a comma list
    # of millions of distinct integers would otherwise allocate them all.
    if len(pages) > _MAX_PAGE_RANGE:
        raise ValueError(f"Too many pages requested ({len(pages)}); limit is {_MAX_PAGE_RANGE}")
    return pages


class UBTEnvSettingsSource(EnvSettingsSource):
    """Environment source that honours only UBT-owned names.

    ``populate_by_name=True`` makes pydantic-settings also accept
    ``UBT_<FIELD_NAME>`` for every field, which collides for the credentials:
    ``api_key`` would read ``UBT_API_KEY`` (the inbound gate's name) and
    ``service_api_key`` would read the retired ``UBT_SERVICE_API_KEY``. Those two
    resolve only from their declared alias. Every other field is limited to
    ``UBT_*``, so a bare or third-party name in the process environment can never
    hijack the outbound credential, the endpoint, the inbound gate, or the page
    filter.
    """

    #: Credential fields whose prefix-generated name collides with another name,
    #: pinned to their one legitimate variable.
    _ALIAS_ONLY: ClassVar[dict[str, str]] = {
        "api_key": "UBT_LLM_API_KEY",
        "service_api_key": "UBT_API_KEY",
    }

    def _extract_field_info(self, field: FieldInfo, field_name: str) -> list[tuple[str, str, bool]]:
        info = super()._extract_field_info(field, field_name)
        pinned = self._ALIAS_ONLY.get(field_name)
        if pinned is not None:
            return [(k, env, is_c) for k, env, is_c in info if env.upper() == pinned]
        return [(k, env, is_c) for k, env, is_c in info if env.upper().startswith("UBT_")]


class RouterConfig(BaseModel):
    """Sub-domain configuration for LLM routing, endpoints, rate limits, and model capabilities."""

    model_config = ConfigDict(extra="ignore", populate_by_name=True, validate_assignment=True)

    api_key: SecretStr = Field(
        default_factory=_default_api_key,
        validation_alias="UBT_LLM_API_KEY",
    )
    base_url: str = Field(
        default=_OPENAI_BASE_URL,
        validation_alias="UBT_BASE_URL",
    )
    api_mode: ApiMode = "openai-chat"
    provider: str | None = Field(default=None, validation_alias="UBT_PROVIDER")
    repair_provider: str | None = Field(default=None, validation_alias="UBT_REPAIR_PROVIDER")
    qe_judge_provider: str | None = Field(default=None, validation_alias="UBT_QE_JUDGE_PROVIDER")
    is_free: bool = False
    cost_per_mtok: tuple[float, float] | None = None
    supports_temperature: bool | None = None
    supports_reasoning_effort: bool | None = None
    supports_system_prompt: bool | None = None
    supports_vision: bool | None = None
    extraction_strategy: ExtractionStrategyName = "auto"
    deployment_backend: str = ""
    reasoning_dialect: str = "nested"
    chat_template_kwargs: dict[str, Any] = Field(default_factory=dict)
    extra_headers: dict[str, str] = Field(default_factory=dict)
    api_timeout: float = Field(
        default=180.0,
        gt=0,
        validation_alias=AliasChoices("UBT_API_TIMEOUT", "UBT_TIMEOUT"),
    )
    draft_model: str = ""
    repair_model: str = ""
    fallback_models: Annotated[list[str], NoDecode] = Field(default_factory=list)
    draft_reasoning_effort: str = "low"
    repair_reasoning_effort: str = "high"
    prompt_strategy: PromptStrategyName = "auto"
    rate_limit_rpm: int = Field(default=60, gt=0)
    rate_limit_tpm: int = Field(default=100_000, gt=0)
    rate_limit_max_rpm: int = Field(default=240, gt=0)
    rate_limit_max_tpm: int = Field(default=600_000, gt=0)
    rate_limit_backoff_cooldown_sec: float = Field(default=3.0, ge=0.0)
    draft_max_retries: int = Field(default=0, ge=0)
    draft_retry_base_delay: float = Field(default=1.0, ge=0.0)
    prompt_caching_enabled: bool = True


class TypstConfig(BaseModel):
    """Sub-domain configuration for document rendering, Typst typesetting, and page layouts."""

    model_config = ConfigDict(extra="ignore", populate_by_name=True, validate_assignment=True)

    dual_mode: DualMode = "mono"
    layout_columns: int | None = None
    emit_both: bool = False
    emit_xliff_companion: bool = True
    emit_attestation_shadow: bool = True
    emit_html_companion: bool = True
    emit_epub_companion: bool = True
    strict_contract: bool = False
    spill_policy: SpillPolicy = "error"
    table_render_mode: TableRenderMode = "auto"
    allow_landscape_tables: bool | None = None
    font_family: str | None = None
    translate_chrome: bool = False
    toc_mode: TocMode = "auto"
    enable_layout_auto_heal: bool = True
    layout_auto_heal_max_passes: int = 2
    #: How a PDF target is delivered. ``auto`` (the default) routes by document
    #: class and measured facts: paper/book -> readable, layout-sensitive
    #: documents -> faithful only when eligible. ``readable`` forces reflow;
    #: ``faithful`` keeps the source page geometry.
    #:
    #: Inputs without a source PDF (EPUB/DOCX/MD/HTML) can never be faithful;
    #: they route to readable and reflow.
    delivery_mode: DeliveryMode = "auto"
    #: Only meaningful for a ``faithful`` request (or ``auto`` resolving to
    #: faithful): when eligibility fails, re-route the whole book to readable
    #: instead of refusing the run.
    allow_degrade: bool = False
    #: When False (the default), ``major`` findings in the
    #: artifact delivery contract block delivery just like ``critical``
    #: findings. Set True (``--allow-major``) to accept ``major`` findings.
    allow_major: bool = False
    enable_pdf_optimization: bool = True
    pdf_optimize_profile: Literal["lossless", "ebook", "screen"] = "lossless"
    enable_dynamic_routing: bool = False
    dynamic_routing_policy: Literal["pareto", "quality_first", "cost_first"] = "pareto"
    budget_model: str | None = None
    flagship_model: str | None = None


class QualityConfig(BaseModel):
    """Sub-domain configuration for quality gates, MTQE, defect screening, and consistency."""

    model_config = ConfigDict(extra="ignore", populate_by_name=True, validate_assignment=True)

    qe_threshold: float = Field(default=0.75, ge=0.0, le=1.0)
    max_repair_rounds: int = Field(default=2, ge=0)
    bottom_percentile: float = Field(default=0.15, ge=0.0, le=1.0)
    #: ``report`` is the zero-token default: the stage detects and logs
    #: terminology drift without spending a repair call. ``repair`` opts into
    #: targeted rewrites; ``off`` disables even detection.
    consistency_enforce: Literal["off", "report", "repair"] = "report"
    consistency_max_repairs: int = Field(default=50, ge=0)
    qe_engine: QeEngine = "heuristic"
    qe_judge_enabled: bool = False
    qe_judge_backend: Literal["llm", "gemini_decision", "systemone", "brier_logprob"] = "llm"
    qe_judge_model: str | None = None
    qe_judge_pass_sample: float = Field(default=0.0, ge=0.0, le=1.0)
    qe_judge_base_url: str | None = Field(default=None, validation_alias="UBT_QE_JUDGE_BASE_URL")
    qe_judge_api_key: SecretStr | None = Field(
        default=None, validation_alias="UBT_QE_JUDGE_API_KEY"
    )
    qe_judge_api_mode: ApiMode | None = Field(
        default=None, validation_alias="UBT_QE_JUDGE_API_MODE"
    )
    qe_judge_sentences: bool = Field(default=True, validation_alias="UBT_QE_JUDGE_SENTENCES")
    #: First-class Decision Model plane (Gemini Decision 2 / SystemOne / Brier Logprob).
    decision_enabled: bool = False
    decision_backend: Literal["gemini_decision", "systemone", "brier_logprob"] = "gemini_decision"
    decision_model: str | None = None
    decision_base_url: str | None = None
    decision_api_key: SecretStr | None = None
    decision_high_threshold: float = Field(default=0.88, ge=0.0, le=1.0)
    decision_low_threshold: float = Field(default=0.45, ge=0.0, le=1.0)
    decision_visual_qa_enabled: bool = False
    decision_routing_enabled: bool = False
    artifact_gate_enabled: bool = True
    render_preflight_enabled: bool = True
    artifact_blocking_gate_enabled: bool = False
    deterministic_glossary_long_route: bool = False
    export_min_completion_ratio: float = Field(default=0.5, ge=0.0, le=1.0)
    export_allow_needs_human: bool = True


class EngineConfig(BaseModel):
    """Sub-domain configuration for pipeline execution, storage, databases, and worker queues."""

    model_config = ConfigDict(extra="ignore", populate_by_name=True, validate_assignment=True)

    service_api_key: SecretStr = Field(
        default_factory=lambda: SecretStr(""),
        validation_alias="UBT_API_KEY",
    )
    trusted_hosts: str = Field(default="", validation_alias="UBT_TRUSTED_HOSTS")
    trust_tenant_header: bool = Field(default=False, validation_alias="UBT_TRUST_TENANT_HEADER")
    strict_auth: bool = False
    env: str = "development"
    allowed_dirs: str = ""
    pdf_engine: PdfEngine = "auto"
    pdf_password: SecretStr | None = None
    docling_device: DoclingDevice = "auto"
    docling_isolate_process: bool = True
    ocr_mode: OcrMode = "auto"
    ocr_endpoint: str = ""
    ocr_model: str = ""
    ocr_vlm_profile: Literal[
        "auto",
        "ovisocr2",
        "paddleocr-vl-1.6",
        "glm-ocr",
        "lightonocr-3",
        "hunyuanocr-1.5",
        "granite-docling",
    ] = "auto"
    ocr_api_key: SecretStr = Field(default_factory=lambda: SecretStr(""))
    ocr_fallback: OcrFallback = "off"
    db_dir: Path = Field(default_factory=lambda: Path(".ubt/ledgers"))
    cache_enabled: bool = True
    cache_dir: Path = Field(default_factory=lambda: Path(".ubt/cache"))
    job_mode: Literal["embedded", "queue"] = "embedded"
    job_queue_path: Path | None = None
    job_max_running: int = Field(default=8, gt=0)
    job_tenant_max_running: int = Field(default=4, gt=0)
    job_max_queued: int = Field(default=1000, gt=0)
    upload_retention_days: float = Field(default=7.0, ge=0.0)
    budget_usd: float | None = Field(default=None, gt=0)
    allow_unpriced_budget: bool = False
    local_endpoints: str = ""
    prices_file: Path | None = None
    allow_page_upload: bool = False
    vlm_trust_remote_code: bool = False
    max_concurrency: int = Field(default=10, gt=0)
    batch_limit: int = Field(default=30, gt=0)
    macro_chunk_size: int = Field(default=8, ge=1, le=30)
    ledger_flush_interval: float = Field(default=0.25, gt=0.0)
    ledger_flush_batch_size: int = Field(default=50, gt=0)
    chapter_streaming_enabled: bool = False
    chapter_streaming_queue_size: int = Field(default=2, gt=0)
    step_chars: int = Field(default=3500, gt=0)
    enable_rolling_summary: bool = True
    #: Opt-in heuristic pronoun coreference prompt hints (off by default: modern
    #: LLMs resolve pronouns cleanly from the L1/L2 context window without regex hints).
    enable_coreference_hints: bool = False
    #: L3 is the *long-range* anchor; the recent side is already carried by L2.
    #: Keeping the earliest whole epochs matches the documented "chapter 30
    #: remembers chapters 1-10" contract. Set true to make L3 a recent-window
    #: duplicate instead.
    memory_sliding_window: bool = False
    memory_max_epochs: int = Field(default=50, gt=0)
    glossary_path: Path | None = None
    glossary_max_global_entries: int = Field(default=100, ge=0)
    domain: str | None = None
    document_mode: DocumentMode = "auto"
    exec_mode: ExecMode = "auto"
    short_max_pages: int = Field(default=30, gt=0)
    formula_enrichment: FormulaEnrichment = "auto"
    formula_crop_margin: float = Field(default=0.08, ge=0.0, le=0.5)
    pages: str | None = Field(
        default=None,
        validation_alias=AliasChoices("UBT_PAGES", "UBT_PAGE_RANGE"),
    )
    fresh: bool = False
    #: Translate natural-language ``\text{...}`` spans inside formulas. On by
    #: default: leaving them verbatim made an otherwise translated academic
    #: page carry English words in the middle of a Chinese equation.
    c_text_enabled: bool = True
    tm_enabled: bool = True
    tm_fuzzy_threshold: float = Field(default=0.85, ge=0.0, le=1.0)
    #: Exact TM hits are document-scoped by default. Set this to reuse a hit
    #: across books that share the same model/profile/glossary fingerprint;
    #: human PE imports remain global either way.
    tm_cross_book: bool = False
    #: Hybrid semantic vector TM powered by ``sqlite-vec`` (``vec0`` cosine KNN).
    tm_semantic_enabled: bool = True
    tm_embedding_model: str | None = None
    tm_embedding_base_url: str | None = None


class UBTConfig(RouterConfig, TypstConfig, QualityConfig, EngineConfig, BaseSettings):
    """Configuration settings governing translation pipeline, models, and thresholds.

    Inherits its 4 sub-domain models (``RouterConfig``, ``TypstConfig``,
    ``QualityConfig``, ``EngineConfig``) so every field is declared exactly once.
    """

    model_config = SettingsConfigDict(
        env_prefix="UBT_",
        # The process environment is the only external source: there is no
        # dotenv file. Provider selection and its settings live in the TOML
        # provider registry, and credentials come from the environment
        # (``UBT_LLM_API_KEY``), provider direct ``api_key``, or CLI flags.
        # Precedence is explicit init > real environment > field default.
        env_ignore_empty=True,
        extra="ignore",
        populate_by_name=True,
        validate_assignment=True,
    )

    def __init__(
        self,
        *args: Any,
        router: RouterConfig | None = None,
        typst: TypstConfig | None = None,
        quality: QualityConfig | None = None,
        engine: EngineConfig | None = None,
        **kwargs: Any,
    ) -> None:
        for sub_cfg in (router, typst, quality, engine):
            if sub_cfg is not None:
                for k in type(sub_cfg).model_fields:
                    kwargs.setdefault(k, getattr(sub_cfg, k))
        super().__init__(*args, **kwargs)

    @property
    def router(self) -> RouterConfig:
        """Strongly typed sub-domain configuration for LLM routing and providers."""
        return RouterConfig(
            **{k: getattr(self, k) for k in RouterConfig.model_fields if hasattr(self, k)}
        )

    @property
    def typst(self) -> TypstConfig:
        """Strongly typed sub-domain configuration for PDF rendering and typesetter layout."""
        return TypstConfig(
            **{k: getattr(self, k) for k in TypstConfig.model_fields if hasattr(self, k)}
        )

    @property
    def quality(self) -> QualityConfig:
        """Strongly typed sub-domain configuration for quality evaluation and repair gates."""
        return QualityConfig(
            **{k: getattr(self, k) for k in QualityConfig.model_fields if hasattr(self, k)}
        )

    @property
    def engine(self) -> EngineConfig:
        """Strongly typed sub-domain configuration for core engine execution and storage."""
        return EngineConfig(
            **{k: getattr(self, k) for k in EngineConfig.model_fields if hasattr(self, k)}
        )

    def model_copy(
        self, *, update: Mapping[str, Any] | None = None, deep: bool = False
    ) -> UBTConfig:
        """Create a copy of UBTConfig, supporting both top-level and sub-domain updates."""
        if update:
            upd = dict(update)
            for sub_name, sub_cls in (
                ("router", RouterConfig),
                ("typst", TypstConfig),
                ("quality", QualityConfig),
                ("engine", EngineConfig),
            ):
                if sub_name in upd:
                    sub_val = upd.pop(sub_name)
                    if isinstance(sub_val, sub_cls):
                        for k in type(sub_val).model_fields:
                            upd.setdefault(k, getattr(sub_val, k))
                    elif isinstance(sub_val, dict):
                        for k, v in sub_val.items():
                            upd.setdefault(k, v)
            return super().model_copy(update=upd, deep=deep)
        return super().model_copy(update=update, deep=deep)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (
            init_settings,
            UBTEnvSettingsSource(settings_cls, env_prefix="UBT_"),
            file_secret_settings,
        )

    def remote_billing_models(self) -> dict[str, str]:
        """Models that bill through an endpoint other than ``base_url``.

        Today only the OCR channel: ``UBT_OCR_MODEL`` is billed through
        ``UBT_OCR_ENDPOINT`` (OpenAI by default) when OCR may reach a remote
        route. Judged from *endpoint locality*, not the mode string: a
        ``cloud`` mode pinned at localhost (llama-swap/SGLang) is free, and a
        ``local`` mode pointed off-machine (only possible with page egress
        on) still spends real money. ``auto`` counts the cloud fallback
        whenever egress is on, because the probe may take it. An empty map
        means everything bills through ``base_url``.

        Cost accounting needs this so a local ``base_url`` is not read as "the
        whole run is free": a local LLM with cloud OCR still spends real money.
        """
        from ubt.core.endpoint_locality import endpoint_on_this_machine

        endpoint = self.ocr_endpoint or os.environ.get("UBT_OCR_ENDPOINT", "")
        if self.ocr_mode == "off":
            return {}
        if self.ocr_mode == "local" and (not endpoint or endpoint_on_this_machine(endpoint)):
            return {}
        if endpoint and endpoint_on_this_machine(endpoint):
            return {}
        if not self.allow_page_upload:
            # The egress gate refuses the remote route before it can bill.
            return {}
        return {self.ocr_model: endpoint}

    # -- QE engine normalization --------------------------------------------------
    # Canonical QE engines are heuristic | tiered. The retired neural names
    # (comet / cometkiwi / neural / subprocess) are accepted for backward
    # compatibility and normalize to the heuristic runner with a warning: the
    # CC-BY-NC-SA CometKiwi weights were removed for commercial-license
    # compliance, and a config that asked for them must not crash.
    _QE_LEGACY_ALIASES: ClassVar[dict[str, str]] = {
        "comet": "heuristic",
        "cometkiwi": "heuristic",
        "neural": "heuristic",
        "subprocess": "heuristic",
    }

    @field_validator(
        "api_mode",
        "pdf_engine",
        "pdf_password",
        "docling_device",
        "ocr_mode",
        "qe_engine",
        "dual_mode",
        "prompt_strategy",
        "exec_mode",
        "document_mode",
        "formula_enrichment",
        "toc_mode",
        "spill_policy",
        "table_render_mode",
        "delivery_mode",
        "env",
        mode="before",
    )
    @classmethod
    def _lower_choice(cls, value: object) -> object:
        if isinstance(value, str):
            lowered = value.strip().lower()
            return lowered
        return value

    @field_validator("fallback_models", mode="before")
    @classmethod
    def _normalize_fallback_models(cls, value: object) -> object:
        """Accept the natural comma-separated spelling for the env variable.

        ``UBT_FALLBACK_MODELS=a,b`` is what anyone would write. This is the
        single normalizer for the field: ``NoDecode`` on the annotation keeps
        pydantic-settings from JSON-decoding the raw env string first, so the
        comma spelling reaches this validator instead of raising a
        SettingsError that names neither the variable nor the expected format.
        JSON and a real list still work; a single bare model id is a
        one-element chain. The parsing itself is shared with the provider block
        via :func:`_normalize_model_chain`.
        """
        return _normalize_model_chain(value)

    @field_validator("db_dir", "cache_dir", mode="before")
    @classmethod
    def _expand_state_dirs(cls, value: object) -> object:
        """Expand ``~`` in the state directories.

        ``export UBT_DB_DIR="~/.ubt"`` (quoted, therefore not shell-expanded)
        used to create a literal directory named ``~`` under the CWD, and
        ``doctor`` still reported the directory writable because the mkdir
        succeeded.
        """
        if isinstance(value, str) and value.startswith("~"):
            return Path(value).expanduser()
        if isinstance(value, Path):
            return value.expanduser()
        return value

    @field_validator("qe_engine", mode="before")
    @classmethod
    def _normalize_qe_engine(cls, value: object) -> object:
        if isinstance(value, str):
            lowered = value.strip().lower()
            if lowered in cls._QE_LEGACY_ALIASES:
                logger.warning(
                    "qe_engine=%r is retired (the neural CometKiwi scorer was "
                    "removed for commercial-license compliance); normalized to "
                    "'heuristic'. Use 'tiered' with UBT_QE_JUDGE_ENABLED=true for "
                    "an LLM-judge gray-zone rescore.",
                    value,
                )
                return cls._QE_LEGACY_ALIASES[lowered]
            return lowered
        return value

    # -- Cross-field invariants ------------------------------------------------------
    @model_validator(mode="after")
    def _check_invariants(self) -> UBTConfig:
        # NOTE: qe_engine="tiered" does not silently flip qe_judge_enabled.
        # Callers must opt in explicitly (UBT_QE_JUDGE_ENABLED=true); the
        # pipeline logs a warning when tiered is selected without a judge.
        # AIMD ceiling must not sit below the configured initial rate, or the
        # limiter clamps on the first update and the initial RPM is a lie.
        if self.rate_limit_rpm > self.rate_limit_max_rpm:
            self.rate_limit_max_rpm = self.rate_limit_rpm
        # Same ceiling-floor invariant for TPM: an operator who raises the
        # initial budget above the growth ceiling would otherwise get a bucket
        # that clamps on its first refill.
        if self.rate_limit_tpm > self.rate_limit_max_tpm:
            self.rate_limit_max_tpm = self.rate_limit_tpm
        # Repair mode with a zero budget plans drift repairs and then discards
        # every one (plan_consistency_tasks caps to max_repairs): the stage
        # returns before re-translating a block, so the setting reads "on"
        # while being a guaranteed no-op. "report" is the detect-only mode.
        if self.consistency_enforce == "repair" and self.consistency_max_repairs == 0:
            raise ValueError(
                "consistency_enforce='repair' requires consistency_max_repairs > 0; "
                "use 'report' to detect drift without re-translating."
            )
        # If draft_model was explicitly configured (via env or constructor or copy)
        # and repair_model was NOT explicitly configured, sync repair_model to draft_model.
        # Assign only on an actual change: ``validate_assignment`` re-enters this
        # validator, and re-writing the same value would recurse forever. The
        # derived value must not be sticky — drop the marker after assigning, or
        # a later draft override would read the inherited repair as an explicit
        # choice and refuse to follow (the same latch api_mode had).
        if "draft_model" in self.model_fields_set:
            synced_repair = resolve_repair_model(
                self.draft_model,
                self.repair_model,
                repair_is_independent="repair_model" in self.model_fields_set,
            )
            if synced_repair != self.repair_model:
                self.repair_model = synced_repair
                self.model_fields_set.discard("repair_model")
        # Credential-reuse guard: the inbound gate secret must never be the
        # outbound LLM key. When both read UBT_API_KEY, setting the gate
        # silently handed every API consumer the provider credential.
        raw_service_key = self.service_api_key.get_secret_value()
        if raw_service_key and raw_service_key == self.api_key.get_secret_value():
            raise ValueError(
                "UBT_API_KEY (inbound X-API-Key gate) must differ from the outbound "
                "LLM key (UBT_LLM_API_KEY or provider api_key); "
                "refusing to reuse one secret for both."
            )

        # The base URL selects where the bearer token goes, so a malformed one
        # must fail when the config is parsed — not as an httpx error on the
        # first request, and not as a silent no-op for a non-http scheme.
        # ``hostname`` is None for every shape worth refusing here: a missing
        # scheme, a ``file://`` path, and a bracketless IPv6 literal alike.
        base_split = urlsplit(self.base_url.strip())
        if base_split.scheme not in ("http", "https") or not base_split.hostname:
            raise ValueError(
                f"base_url must be an absolute http(s) URL with a host, got {self.base_url!r} "
                "(it decides which server receives the API key; for a local "
                "llama.cpp/Ollama server use http://127.0.0.1:11434/v1, and write an IPv6 "
                "host in brackets: http://[::1]:11434/v1)."
            )

        # The vision OCR route calls a model the operator must name: UBT ships
        # no vendor default, so an explicitly requested 'cloud' with no model
        # is unbuildable. 'auto' and 'local' pass (the driver resolves at
        # runtime, not at config parse; the probe fails closed with the same
        # message when a local vision endpoint lacks its model name).
        if self.ocr_mode == "cloud" and not self.ocr_model.strip():
            raise ValueError(
                "ocr_mode='cloud' requires a model (UBT_OCR_MODEL): the vision "
                "OCR channel bills the model you name, and UBT ships no vendor "
                "default. Set UBT_OCR_MODEL, choose a local engine "
                "(UBT_OCR_MODE=local), or set UBT_OCR_MODE=off."
            )

        return self

    def bootstrap_runtime_environment(self) -> None:
        """Register dynamic custom pricing, free endpoints, and model capability profiles configured on this instance.

        Explicit runtime bootstrap so that pure config parsing and validation remain free of process-wide global side effects.
        """
        if self.is_free and self.base_url:
            from ubt.core.router.pricing import declare_custom_free_endpoint

            declare_custom_free_endpoint(self.base_url)
        if self.cost_per_mtok is not None:
            from ubt.core.router.pricing import register_custom_model_pricing

            if self.draft_model:
                register_custom_model_pricing(self.draft_model, self.cost_per_mtok)
            if self.repair_model and self.repair_model != self.draft_model:
                register_custom_model_pricing(self.repair_model, self.cost_per_mtok)

        if self.local_endpoints:
            from ubt.core.router.pricing import declare_custom_free_endpoint

            for ep in self.local_endpoints.replace(os.pathsep, ",").split(","):
                if ep.strip():
                    declare_custom_free_endpoint(ep.strip())

        # The config's own prices file. Without this a path set in a config file
        # was silently ignored while ``UBT_PRICES_FILE`` worked (measured: the
        # model stayed unpriced), so the field read as a working knob.
        from ubt.core.router.pricing import declare_custom_prices_file

        declare_custom_prices_file(self.prices_file)

    def capability_profiles(self) -> list[ModelProfile]:
        """The capability profiles *this* configuration declares.

        Pure: builds and returns a list, registering nothing globally. The router
        consumes it through ``registry_from_config``.

        This replaced a block in :meth:`bootstrap_runtime_environment` that
        registered a profile into the process-wide singleton for every
        ``draft_model``/``repair_model``. Three measured defects came from that:

        * **Cross-job leakage.** ``apply_config_overrides`` returns a fresh
          ``UBTConfig`` per job, and the pipeline bootstrapped it. A job that
          declared a capability for ``shared-model`` made the next job on the same
          model id inherit it — including ``supports_system_prompt=False``, which
          merges the system prompt into the user turn for an endpoint that accepts
          a system role.
        * **Unbounded growth.** Five jobs registering distinct model ids took the
          registry from 14 to 20 entries, never reclaimed.
        * **Field loss.** The old copy listed five fields, so a profile's
          ``supports_vision`` and ``deployment_backend`` were dropped by any
          override — the exact flags the visual-scalpel repair and the local
          self-hosted retry read.

        Every undeclared field comes from :func:`fallback_profile`, never from a
        name table: only what this configuration actually states is asserted.

        **An empty list when nothing is declared.** Returning a profile for the
        model id unconditionally made the router resolve to a profile whose
        pattern was the model name, so a diagnostics screen reported
        ``Capability profile: gemma4-e4b`` — technically true and completely
        uninformative, because it only echoed the model id back. Worse, it made
        "no capability declared" indistinguishable from "capabilities declared",
        which is the one distinction the screen exists to draw. With an empty
        list the generic fallback applies and the resolution reports itself as
        the fallback.
        """
        from ubt.core.router.capabilities import ExtractionStrategy, ModelProfile, PromptStrategy
        from ubt.core.router.registry import fallback_profile

        # Nothing declared: let the fallback speak, rather than minting a
        # profile that says nothing.
        declares_something = (
            self.supports_temperature is not None
            or self.supports_reasoning_effort is not None
            or self.supports_system_prompt is not None
            or self.supports_vision is not None
            or self.prompt_strategy != "auto"
            or self.extraction_strategy != "auto"
            or bool(self.deployment_backend)
        )
        if not declares_something:
            return []

        profiles: list[ModelProfile] = []
        # Both tiers get a profile because a job may route either one, and a
        # dedupe keeps a config whose draft and repair are the same model id from
        # registering it twice.
        seen: set[str] = set()
        for model_name in (self.draft_model, self.repair_model):
            if not model_name or model_name in seen:
                continue
            seen.add(model_name)
            base = fallback_profile(model_name)
            # ``'auto'`` means "no opinion": the profile default stands. Any other
            # value is an explicit operator choice, which is the whole point of
            # the field. The enums are constructed here rather than passed as the
            # config's literal strings, so an out-of-vocabulary value fails at the
            # one place that builds a profile instead of halfway through a run.
            strategy = (
                base.prompt_strategy
                if self.prompt_strategy == "auto"
                else PromptStrategy(self.prompt_strategy)
            )
            extraction = (
                base.extraction_strategy
                if self.extraction_strategy == "auto"
                else ExtractionStrategy(self.extraction_strategy)
            )
            profiles.append(
                ModelProfile(
                    model_pattern=model_name,
                    prompt_strategy=strategy,
                    extraction_strategy=extraction,
                    supports_reasoning_effort=(
                        base.supports_reasoning_effort
                        if self.supports_reasoning_effort is None
                        else self.supports_reasoning_effort
                    ),
                    supports_system_prompt=(
                        base.supports_system_prompt
                        if self.supports_system_prompt is None
                        else self.supports_system_prompt
                    ),
                    supports_temperature=(
                        base.supports_temperature
                        if self.supports_temperature is None
                        else self.supports_temperature
                    ),
                    supports_vision=(
                        base.supports_vision
                        if self.supports_vision is None
                        else self.supports_vision
                    ),
                    deployment_backend=self.deployment_backend,
                    display_name=f"Declared ({model_name})",
                )
            )
        return profiles

    def is_strict_auth(self) -> bool:
        """Whether the API must enforce authentication (strict/production)."""
        return bool(self.strict_auth) or self.env == "production"

    def allowed_base_dirs(self) -> list[Path]:
        """Parse allowed_dirs into resolved base directories.

        Splits on comma and semicolon always, plus the platform path separator
        (``os.pathsep``: ':' on POSIX, ';' on Windows) when it is not already
        one of them. On Windows the pathsep is ';' and is already covered, so a
        drive letter's ':' is never treated as a separator (``C:\\path`` stays
        whole); on POSIX ':' is the pathsep and is added, so a pathsep-joined
        list works.
        """
        import os
        import re

        bases: list[Path] = []
        raw = self.allowed_dirs.strip()
        if raw:
            separators = {",", ";"}
            if os.pathsep:
                separators.add(os.pathsep)
            char_class = "[" + re.escape("".join(sorted(separators))) + "]"
            for part in re.split(char_class, raw):
                if part.strip():
                    p = Path(part.strip()).resolve()
                    if p not in bases:
                        bases.append(p)
        return bases

    def get_selected_pages(self) -> set[int] | None:
        """Parse the configured page range into a set of 1-based integers (or None)."""
        return parse_page_ranges(self.pages)

    @classmethod
    @classmethod
    def from_env(
        cls,
        bootstrap: bool = False,
        custom_path: Path | str | None = None,
        overrides: Mapping[str, Any] | None = None,
        **extra_overrides: Any,
    ) -> UBTConfig:
        """Canonical constructor: ``[defaults]``, provider block, env, then overrides.

        None values are skipped, so optional CLI flags can be passed straight
        through without erasing an environment-provided value. One precedence
        ladder, shared with ``apply_config_overrides``:

        ``overrides > process env > [providers.<name>] > [defaults] > field default``

        **Provider selection** follows the same ladder. An explicit ``provider=``
        or ``UBT_PROVIDER`` wins; otherwise ``[defaults] provider = "<name>"``
        decides. The file form is what lets the console write a complete
        configuration: without it the file could declare ten providers and still
        not say which one runs, so selecting one was a CLI-only operation.
        """
        from ubt.core.providers import (
            load_defaults_config,
            load_layer_config,
            merge_provider_under,
        )

        all_overrides = dict(overrides or {})
        all_overrides.update(extra_overrides)
        clean = {k: v for k, v in all_overrides.items() if v is not None}
        provider_name = clean.get("provider") or os.getenv("UBT_PROVIDER")
        if not provider_name:
            # The file layer names the provider only when nothing more explicit
            # did. Read it from ``[defaults]`` alone: resolving it through
            # ``load_layer`` would need the answer it is trying to produce.
            declared = load_defaults_config(custom_path).provider
            provider_name = str(declared) if declared else None
        layer_cfg = load_layer_config(str(provider_name) if provider_name else None, custom_path)
        # ``load_layer`` already carries ``provider`` when it came from
        # ``[defaults]``, so the selection survives the merge without a separate
        # assignment here — one owner for the key, not two that can disagree.
        clean = merge_provider_under(clean, layer_cfg, env_supplied=_env_supplied_field_names())
        cfg = cls(**clean)
        cfg._anchor_state_dir_to_config_file(custom_path)
        if bootstrap:
            cfg.bootstrap_runtime_environment()
        return cfg

    def _anchor_state_dir_to_config_file(self, custom_path: Path | str | None) -> None:
        """Anchor untouched state-dir defaults to the discovered config file.

        ``find_config_file`` walks parent directories, so a run from a
        subdirectory reads the project's ``ubt.toml`` while the CWD-relative
        ``db_dir``/``cache_dir`` defaults put the ledgers under
        ``<subdir>/.ubt`` — resume from any other directory then cannot find a
        healthy ledger. When no layer set them, the project the config came
        from owns its own state. Explicit values (env, file, overrides) are
        respected verbatim; no config file found keeps the CWD default.
        """
        from ubt.core.providers import find_config_file

        try:
            discovered = find_config_file(custom_path)
        except FileNotFoundError:
            return
        if discovered is None:
            return
        anchor = discovered.parent.resolve()
        try:
            cwd = Path.cwd()
        except OSError:
            return
        if anchor == cwd:
            return
        if self.db_dir == Path(".ubt/ledgers"):
            self.db_dir = anchor / ".ubt" / "ledgers"
        if self.cache_dir == Path(".ubt/cache"):
            self.cache_dir = anchor / ".ubt" / "cache"


def _env_supplied_field_names() -> set[str]:
    """Field names the operator set to a *usable* value in the environment.

    Feeds ``merge_provider_under`` so a provider block's default cannot override
    an explicit ``UBT_*`` setting — the precedence ``from_env`` documents.

    "Supplied" must mean the same thing pydantic-settings means. This model is
    built with ``env_ignore_empty=True``, so an empty ``UBT_BASE_URL=""`` is
    treated as *unset* by the field resolution — but a bare ``var in os.environ``
    test counted it as set. The mismatch let a provider block's ``base_url`` be
    stripped (so it fell back to ``api.openai.com``) while the block's ``api_key``
    was kept: a private-gateway credential then went to the public endpoint.
    Mirror the parser: a variable counts only when present and non-empty, and
    spelled case-insensitively. pydantic-settings resolves env names without
    case sensitivity, so ``ubt_draft_model=x`` reaches the field — but this
    probe only looked for the exact uppercase spelling, so a provider block then
    overrode it. The same ladder produced two different answers depending on how
    the operator capitalised the variable.
    """
    present = {key.upper() for key, value in os.environ.items() if value != ""}
    supplied: set[str] = set()
    for name in UBTConfig.model_fields:
        if any(var.upper() in present for var in env_var_names(name)):
            supplied.add(name)
    return supplied


def env_var_names(field_name: str) -> list[str]:
    """Environment variables that set ``field_name``, in resolution order.

    A declared ``validation_alias`` is an absolute env name (pydantic-settings
    uses it as-is, e.g. ``api_key`` -> ``UBT_LLM_API_KEY``); a field without one
    resolves through the ``UBT_`` prefix. Deriving this from the schema keeps the
    introspection command and the option-surface parity test off a
    hand-maintained list that would drift the moment a field is renamed.
    """
    field = UBTConfig.model_fields[field_name]
    alias = field.validation_alias
    choices = getattr(alias, "choices", None)
    if choices:
        names: list[str] = []
        for choice in choices:
            name = str(choice)
            if name not in names:
                names.append(name)
        return names
    if isinstance(alias, str):
        return [alias]
    return [f"UBT_{field_name.upper()}"]


def credential_required(config: UBTConfig) -> bool:
    """Whether this configuration needs a real credential to run for real.

    A **loopback endpoint does not.** llama.cpp, Ollama, vLLM and llama-swap
    accept any bearer — often none at all — and this project's own reference
    configuration points at ``127.0.0.1:9090`` with no ``api_key``. The old rule
    ("no credential means rehearsal") therefore downgraded a correctly configured
    local model to a zero-token mock, and the operator saw a rehearsal they never
    asked for while the model sat there answering ``/v1/models``.

    The distinction that matters is not "is there a key" but "**would sending
    this request to this endpoint bill somebody, or reach a third party**". A
    hosted endpoint without a credential cannot run at all, so it must rehearse
    rather than post ``mock-key`` to ``api.openai.com`` (the failure the sentinel
    exists to prevent). A local one runs fine, so it must not be blocked.

    ``UBT_BILL_LOCAL_ENDPOINT`` is deliberately *not* consulted: that flag says
    "this loopback gateway charges money", which affects pricing, not whether a
    credential is needed to reach it. A paid local gateway still accepts requests
    without a key from the machine that hosts it.

    One predicate, because six call sites each compared against ``MOCK_API_KEY``
    and every one of them got the local case wrong.
    """
    from ubt.core.router.pricing import endpoint_is_local

    return not endpoint_is_local(config.base_url)


def has_real_credential(config: UBTConfig) -> bool:
    """Whether a usable credential is configured — the sentinel is not one.

    ``UBTConfig`` fills an unconfigured ``api_key`` with ``MOCK_API_KEY``
    (``"mock-key"``), so "no credential" is not an empty string. Every caller
    that tested truthiness treated a keyless, air-gapped worker as authenticated
    and built a live provider against the literal sentinel.

    Note this answers "is a key present", not "can this run": a local endpoint
    with no key is runnable (:func:`credential_required` is False) even though
    this returns False. Both questions are real and they are not the same one.
    """
    key = config.api_key.get_secret_value().strip()
    return bool(key) and key != MOCK_API_KEY


def require_api_key(config: UBTConfig | None = None) -> str:
    """Return the configured API key, or fail fast with an actionable message.

    Single source of truth for scripts and one-off tools: resolves through the
    canonical ladder (``UBT_LLM_API_KEY``, provider configured ``api_key``,
    or CLI flag) and refuses to silently run live workloads against the
    ``mock-key`` placeholder. Raises :class:`SystemExit` when unconfigured.

    A loopback endpoint is not exempt: a script that asks for a key wants one,
    and the local case is served by not calling this at all rather than by
    returning the sentinel.
    """
    key = (config or UBTConfig.from_env()).api_key.get_secret_value()
    if not key or key == MOCK_API_KEY:
        raise SystemExit(
            "error: no API key configured — set UBT_LLM_API_KEY, configure "
            "api_key in ubt.toml, or pass --api-key"
        )
    return key
