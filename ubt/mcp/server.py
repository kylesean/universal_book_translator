"""UBT MCP server: agent-facing tools over the translation engine (stdio).

The tools (no agent loop inside — the engine stays deterministic; the
calling agent is the orchestrator):

- ``ubt_translate_book`` — submit a translation, returns ``job_id`` immediately
  (long books run minutes~hours; the background asyncio task owns the run).
- ``ubt_job_status`` — poll ledger-backed progress (memory record + SQLite
  fallback, mirroring the REST ``GET /jobs/{id}/status`` disk fallback).
- ``ubt_cancel_job`` — cancel an in-flight translation job (memory record + SQLite
  fallback, idempotent: terminal jobs return as-is).
- ``ubt_inspect_book`` — manifest JSON (title/doc_id/chapters), no Rich text.
- ``ubt_assess_book`` — profile a cold document into a quote (route, expected cost, risks).
- ``ubt_agent_prepare`` — parse a document for host-Agent translation (no model calls).
- ``ubt_agent_claim`` — lease a package of blocks and prompts to the host Agent.
- ``ubt_agent_submit`` — accept the host Agent's translations for that package.
- ``ubt_agent_finish`` — run deterministic quality gates and render the deliverable.
- ``ubt_list_issues`` — list translation issues/defects for HITL review.
- ``ubt_edit_segment`` — apply human/agent post-edit revision to a segment.
- ``ubt_re_export`` — re-render a finished job's deliverable.
- ``ubt_list_jobs`` — list recent jobs from the ledger.
- ``ubt_doctor`` — the shared preflight checklist the CLI and console also run.

Transport: stdio (local-trust: same user, no X-API-Key gate — path inputs
still pass the shared allowlist sandbox in ``_sandbox_path``, the REST
``resolve_secure_path`` default re-implemented locally, and remote use should
front the REST API which enforces it plus auth).
Entry point: ``ubt-mcp`` (or ``python -m ubt.mcp``; ``python -m ubt.mcp.server``
runs the module directly). The console-script wrappers live in
``ubt.mcp._entrypoint`` so a missing ``mcp`` extra exits cleanly instead of
surfacing this module's import guard as a traceback.
"""

from __future__ import annotations

import asyncio
import functools
import logging
import time
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import Field

try:
    from mcp.server.mcpserver import MCPServer
    from mcp.server.mcpserver.exceptions import ToolError
    from mcp.types import ToolAnnotations
except ModuleNotFoundError as exc:  # pragma: no cover - install-shape guard
    # Only a missing ``mcp`` itself means the extra is absent. A transitive
    # import that fails *inside* an installed mcp (e.g. jsonschema) must keep
    # its own error, or the operator gets a wrong "install [mcp]" hint that
    # permanently hides the real cause.
    if exc.name != "mcp" and not (exc.name or "").startswith("mcp."):
        raise
    # ``[project.scripts]`` entry points are installed unconditionally, so a
    # base ``pip install universal-book-translator`` creates a ``ubt-mcp``
    # command whose module imports ``mcp`` at module scope.
    #
    # A normal, catchable exception — not ``SystemExit``: importing this module
    # is not the same act as running the ``ubt-mcp`` command, and library
    # callers (agent frameworks probing which tools exist) must be able to
    # handle the missing extra without their own process exiting.
    # ``ubt.mcp._entrypoint`` restores the clean CLI exit for the console script.
    from ubt.core.exceptions import OptionalDependencyError

    raise OptionalDependencyError(
        "The MCP server needs the optional 'mcp' extra:\n"
        "    pip install 'universal-book-translator[mcp]'"
    ) from exc

from ubt import __version__
from ubt.adapters import get_adapter_for_path
from ubt.api.manager import JobManager
from ubt.api.routes.shared import ledger_output_path_claimant, output_path_claimant
from ubt.app.bootstrap import install_services as _install_services
from ubt.app.spec import JobSpec
from ubt.core.config import UBTConfig, credential_required, has_real_credential
from ubt.core.config import parse_page_ranges as parse_page_ranges
from ubt.core.engine.agent_translation import (
    AgentBlockSubmission,
    AgentClaimRequest,
    AgentClaimResult,
    AgentFinishRequest,
    AgentFinishResult,
    AgentPrepareRequest,
    AgentPrepareResult,
    AgentSubmitRequest,
    AgentSubmitResult,
    AgentTranslationService,
)

# Re-exported so the ceiling the server enforces is the number the registry
# carries (``import as`` is the explicit-reexport spelling mypy wants).
from ubt.core.engine.job_queue import TERMINAL_JOB_STATUSES, JobStatus
from ubt.core.engine.ledger import SQLiteJobLedger
from ubt.core.engine.progress import ProgressSnapshot
from ubt.core.engine.status_projection import project_ledger_status
from ubt.core.engine.writer_lock import LedgerWriterLock
from ubt.core.exceptions import LedgerWriterLockConflictError, UBTError
from ubt.core.fs_perms import (
    SYSTEM_DISALLOWED_PREFIXES,
    is_sensitive_path_part,
    sanitize_display_path,
)
from ubt.core.job_options import (
    JOB_ID_MAX_LEN,
    LANG_CODE_RE,
    apply_config_overrides,
    default_output_path,
    delivery_verdict_from_blocks,
    job_id_is_valid,
    own_prior_deliverable,
    prior_output_of,
    profile_name_is_valid,
    resolve_target_output,
    submission_mismatch,
    validate_request_enums,
)
from ubt.core.job_options import (
    JOB_ID_RE as JOB_ID_RE,
)
from ubt.core.language_profile import is_supported_lang, supported_lang_codes
from ubt.core.policy.layout_policy import (
    CANCEL_LOCK_WAIT_SECONDS,
)
from ubt.core.policy.layout_policy import (
    MCP_MAX_RUNNING_JOBS as MCP_MAX_RUNNING_JOBS,
)
from ubt.core.router.rate_limiter import AdaptiveTokenBucket, build_rate_limiter

mcp = MCPServer(
    name="ubt",
    title="Universal Book Translator",
    description=(
        "Translate structured books and documents while preserving layout, "
        "terminology and protected spans."
    ),
    instructions=(
        "For Agent-hosted translation, call ubt_agent_prepare, then repeatedly "
        "ubt_agent_claim / ubt_agent_submit with your own model, and finally "
        "ubt_agent_finish. Agent mode makes no model calls inside UBT. Use "
        "ubt_translate_book only when UBT should call a configured provider."
    ),
    version=__version__,
)

# Register adapter-backed core services even when the server is imported as an
# ASGI/FastMCP target (`mcp run ubt/mcp/server.py:mcp`) instead of via `main()`.
_install_services()


def _mcp_error_boundary(func: Any) -> Any:
    """Decorator converting anticipated domain errors into ToolError for clean MCP error responses."""

    @functools.wraps(func)
    async def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return await func(*args, **kwargs)
        except ToolError:
            raise
        except (UBTError, ValueError, FileNotFoundError) as err:
            raise ToolError(str(err)) from err

    return wrapper


logger = logging.getLogger(__name__)

#: Strong references to the background writes the cancel tool starts: the
#: event loop holds only weak refs, so an unreferenced task can be collected
#: mid-flight and the terminal ledger row silently never lands.
_cancel_finalize_tasks: set[asyncio.Task[None]] = set()


_MAX_RETAINED = 100

#: The shared in-process job lifecycle: concurrency cap, retention pruning, the
#: orchestrator build + one-owner progress fold, and the cancel/abort handling.
#: One implementation serves the REST and agent surfaces, so the two cannot
#: drift. ``ubt.api`` is a lazy package and ``JobManager`` imports no FastAPI,
#: so the MCP extra stays light.
#:
#: The rate limiter is process-wide, like the REST server's: ``rate_limit_rpm``
#: is a per-credential budget, so a per-job bucket multiplied it by the number
#: of concurrent MCP translations against the same key. The bucket is built
#: lazily from the environment on first use — the server is imported by every
#: ``ubt`` CLI invocation, and constructing a limiter at import time would read
#: the config before a caller has had a chance to override it.
_rate_limiter: AdaptiveTokenBucket | None = None


def _shared_rate_limiter() -> AdaptiveTokenBucket:
    """The process-wide limiter, built once from the current environment.

    Built on first use rather than at import: every ``ubt`` CLI invocation
    imports this module, and a limiter constructed at import time would read the
    config before a caller (or a test) could override it.
    """
    global _rate_limiter
    if _rate_limiter is None:
        _rate_limiter = build_rate_limiter(UBTConfig.from_env())
    return _rate_limiter


_MANAGER = JobManager(
    max_running_jobs=MCP_MAX_RUNNING_JOBS,
    max_retained_jobs=_MAX_RETAINED,
)


def _sync_manager_cap() -> None:
    """Honour ``UBT_JOB_MAX_RUNNING`` on the MCP door too.

    The manager is built at import (every tool holds a reference to it), but the
    ceiling is an operator setting, not a compile-time constant: the REST app
    has always read ``job_max_running`` per app, and MCP read only the policy
    default, so an operator who set the ceiling to 1 to serialise work on a
    single GPU still got eight concurrent pipelines through this surface. Read
    on submission rather than at import so an env override (or a test's
    ``monkeypatch``) is effective, and fall back to the policy default instead
    of making the server unimportable when the config file is malformed.
    """
    try:
        _MANAGER.max_running_jobs = UBTConfig.from_env().job_max_running
    except Exception as exc:  # noqa: BLE001 - a bad config must not kill the tool
        logger.warning(
            "Could not read UBT_JOB_MAX_RUNNING (%s); keeping the policy default of %d",
            exc,
            MCP_MAX_RUNNING_JOBS,
        )


#: Slots for ``ubt_assess_book(deep=True)``.
#:
#: Deep assess runs the full adapter ingest (Docling model load — minutes of
#: GPU/CPU per document), and the REST ``POST /jobs/assess`` gates exactly the
#: same work behind ``assess_semaphore`` (``ubt/api/app.py``) while MCP had no
#: ceiling at all: a burst of deep assesses from an agent piled unbounded heavy
#: ingest onto this process. Two slots, waiters queue —
#: MCP tool calls are already long-running by design. ``MCP_MAX_RUNNING_JOBS``
#: keeps governing translations only. Shallow assesses stay ungated but are
#: *not* free: they skip the Docling ingest yet still run the full pdfium page
#: census + font-encoding witness (``assess._pdf_facts``). That work is
#: serialized process-wide by ``PDFIUM_LOCK`` (ubt/adapters/pdf/pdfium_gate.py),
#: which is what keeps a shallow burst from exhausting threads.
_DEEP_ASSESS_SLOTS = 2
_deep_assess_semaphore = asyncio.Semaphore(_DEEP_ASSESS_SLOTS)

#: Heavy Agent prepare/finish operations parse or render a whole document. Cap
#: concurrent calls independently of the provider token bucket, which exists to
#: protect outbound LLM quota and must not be used as an inbound MCP limiter.
_AGENT_HEAVY_SLOTS = 2
_agent_heavy_semaphore = asyncio.Semaphore(_AGENT_HEAVY_SLOTS)


def _check_job_id(job_id: str) -> str:
    if not job_id_is_valid(job_id):
        raise UBTError(
            f"Invalid job_id {job_id!r}: letters/digits/-/_ only, up to {JOB_ID_MAX_LEN} characters"
        )
    return job_id


def _check_lang(code: str, field: str) -> str:
    """Entry-layer language-code guard, same pattern the REST API enforces.

    Defense in depth: the render-side ``typst_lang_arguments`` already seals
    every Typst interpolation, so this is not closing a live injection — it makes
    the four entry points validate consistently instead of only the API, so a
    future consumer that skips the render gate cannot reintroduce the class.
    """
    if not LANG_CODE_RE.fullmatch(code):
        raise UBTError(
            f"Invalid {field} {code!r}: expected an ISO-ish language code (e.g. zh, en, zh-CN)"
        )
    if field == "target_lang" and not is_supported_lang(code):
        raise UBTError(
            f"Unsupported {field} {code!r}. Supported base languages: "
            f"{', '.join(supported_lang_codes())} (region tags such as 'zh-CN' are accepted)."
        )
    return code


def _check_pages(pages: str | None) -> str | None:
    """Entry-layer page-range guard, matching the REST ``JobSpec`` 422.

    Without it a malformed range passed the tool and failed the job
    asynchronously (or 500'd the assess path); a multi-MB value was also
    materialized before the cap.
    """
    if pages is None:
        return None
    try:
        parse_page_ranges(pages)
    except ValueError as exc:
        raise UBTError(f"Invalid pages {pages!r}: {exc}") from exc
    return pages


def _check_profile(profile: str) -> str:
    """Entry-layer guard: a profile names a packaged resource dir, never a path.

    Same shape the REST ``JobSpec.profile`` enforces. Without it, a
    prompt-injected agent could pass ``/tmp/x`` and read ``/tmp/x/en-zh.json``
    through ``seed_entries_for_profile``, escaping the MCP path sandbox.
    """
    if not profile_name_is_valid(profile):
        raise UBTError(
            f"Invalid profile {profile!r}: letters/digits/-/_ only (e.g. general, textbook, paper)."
        )
    return profile


def _sandbox_path(raw: str, *, must_exist: bool) -> Path:
    """Resolve a caller-supplied path inside the shared UBT path sandbox.

    Rejecting only a literal ``..`` would accept any writable path an agent
    names — and ``ubt_job_status(db_dir=...)`` would then create and open
    ``<job_id>.sqlite`` there read-write, schema init included, with no sandbox
    restriction.

    The allowlist is the REST ``resolve_secure_path`` default, re-implemented
    here instead of imported on purpose: ``ubt.api.security`` imports
    ``fastapi`` at module scope, and the stdio MCP server must not require a
    web-framework dependency to run. The allowlist *primitives* are shared —
    ``SYSTEM_DISALLOWED_PREFIXES`` and ``is_sensitive_path_part`` come from
    ``ubt.core.fs_perms`` — and the base precedence (``UBT_ALLOWED_DIRS`` when
    the operator sets it, else the working directory plus ``config.db_dir``)
    matches ``ubt/api/security.py``.
    """
    candidate = str(raw).strip()
    if not candidate:
        raise UBTError("Empty path provided")
    if ".." in Path(candidate).parts:
        raise UBTError(f"Refusing path with '..': {raw!r}")
    config = UBTConfig.from_env()
    configured_bases = config.allowed_base_dirs()
    bases = configured_bases or [Path.cwd().resolve(), config.db_dir.resolve()]
    try:
        path = Path(candidate).expanduser()
        resolved = (bases[0] / path).resolve() if not path.is_absolute() else path.resolve()
    except (OSError, RuntimeError) as err:
        raise UBTError(f"Invalid path format: {err}") from err
    # System directories are off-limits unless the operator explicitly widened
    # the sandbox (same precedence as REST resolve_secure_path): an implicit
    # base such as cwd=/, or a db_dir under /var, must not expose /etc, /proc….
    if not configured_bases:
        for disallowed in SYSTEM_DISALLOWED_PREFIXES:
            if resolved == disallowed or disallowed in resolved.parents:
                raise UBTError(
                    f"Access denied: path accesses a restricted system directory: {raw!r}"
                )
    if not any(resolved == base or base in resolved.parents for base in bases):
        # Generic wording (mirrors the REST 403): the bases are server-side
        # paths and must not be echoed to a caller — echo the caller's own
        # path back instead, which is what the agent needs to correct course.
        raise UBTError(
            f"Access denied: path is outside the allowed directories "
            f"(set UBT_ALLOWED_DIRS to widen the sandbox): {raw!r}"
        )
    # Same sensitive-name rule as the REST sandbox, and it beats the allowlist
    # there too (``resolve_secure_path`` docstring point 4): an MCP server
    # started in $HOME has its whole home directory inside the default
    # allowlist, and a prompt-injected agent must not be able to read
    # ``.ssh``/``.env``/``credentials.json`` through these tools. Shared from
    # ``ubt.core.fs_perms`` — importing ``ubt.api.security`` would drag in
    # fastapi, which the stdio MCP server does not require (see this
    # function's docstring).
    for part in resolved.parts:
        if is_sensitive_path_part(part):
            raise UBTError(
                f"Access denied: accessing sensitive configuration directory or file {part!r} is prohibited"
            )
    if must_exist and not resolved.exists():
        raise UBTError(f"Source file not found: {raw}")
    return resolved


def _resolve_input(raw: str) -> Path:
    """Sandboxed input path: must be inside the allowlist *and* exist."""
    return _sandbox_path(raw, must_exist=True)


def _safe_output_path(raw: str) -> Path:
    """Sandboxed output/db path: inside the allowlist, existence not required.

    Outputs must not escape the sandbox (the caller's shell user is the trust
    boundary, so this blocks accidental or injected traversal); they are exempt
    from the existence check because the pipeline creates them.
    """
    return _sandbox_path(raw, must_exist=False)


def _default_output_in_sandbox(
    resolved_input: Path,
    *,
    monolingual: bool = False,
    pages: set[int] | None = None,
) -> str:
    """The default deliverable path, relocated inside the MCP sandbox.

    The engine's own default lands in ~/Documents/UBT, which the allowlist
    would refuse if a caller named it explicitly — derive the same name inside
    the allowed bases instead: the input's directory when allowed, else the
    first base, else the ledger directory.
    """
    candidate = default_output_path(resolved_input, monolingual=monolingual, pages=pages)
    try:
        _sandbox_path(str(candidate), must_exist=False)
        return str(candidate)
    except UBTError:
        config_env = UBTConfig.from_env()
        bases = config_env.allowed_base_dirs()
        if any(resolved_input.parent == b or b in resolved_input.parent.parents for b in bases):
            relocated = resolved_input.parent / candidate.name
        elif bases:
            relocated = bases[0] / candidate.name
        else:
            relocated = Path(config_env.db_dir) / candidate.name
        return str(_sandbox_path(str(relocated), must_exist=False))


def _agent_db_dir(db_dir: str | None) -> Path:
    return _safe_output_path(str(db_dir)) if db_dir else UBTConfig.from_env().db_dir


@mcp.tool(
    title="Prepare Agent translation",
    annotations=ToolAnnotations(
        read_only_hint=False,
        destructive_hint=False,
        idempotent_hint=True,
        open_world_hint=False,
    ),
)
@_mcp_error_boundary
async def ubt_agent_prepare(
    input_path: Annotated[
        str, Field(min_length=1, max_length=4096, description="Source document path.")
    ],
    target_lang: Annotated[str, Field(min_length=2, max_length=16)] = "zh",
    source_lang: Annotated[str, Field(min_length=2, max_length=16)] = "en",
    profile: Annotated[str, Field(min_length=1, max_length=64)] = "auto",
    output_path: Annotated[str | None, Field(max_length=4096)] = None,
    job_id: Annotated[str | None, Field(min_length=1, max_length=80)] = None,
    glossary: Annotated[str | None, Field(max_length=4096)] = None,
    pages: Annotated[str | None, Field(max_length=256)] = None,
    domain: Annotated[str | None, Field(max_length=200)] = None,
    dual_mode: Annotated[
        Literal["auto", "dual", "mono"], Field(pattern="^(auto|dual|mono)$")
    ] = "auto",
    layout_columns: Annotated[Literal[1, 2] | None, Field(ge=1, le=2)] = None,
    package_size: Annotated[int, Field(ge=1, le=64)] = 8,
    lease_seconds: Annotated[float, Field(ge=30, le=86400)] = 900.0,
    fresh: bool = False,
    db_dir: Annotated[str | None, Field(max_length=4096)] = None,
) -> AgentPrepareResult:
    """Parse a document into resumable Agent work. Makes zero model calls."""
    resolved = _resolve_input(input_path)
    if output_path is not None:
        resolved_output: str | None = str(_safe_output_path(output_path))
    else:
        resolved_output = _default_output_in_sandbox(
            resolved,
            monolingual=(dual_mode == "mono"),
            pages=parse_page_ranges(pages),
        )
    resolved_glossary = str(_resolve_input(glossary)) if glossary else None
    base = _agent_db_dir(db_dir)
    service = AgentTranslationService(
        config=UBTConfig.from_env().model_copy(update={"db_dir": base})
    )
    request = AgentPrepareRequest(
        input_path=str(resolved),
        output_path=resolved_output,
        target_lang=_check_lang(target_lang, "target_lang"),
        source_lang=_check_lang(source_lang, "source_lang"),
        profile=_check_profile(profile),
        job_id=_check_job_id(job_id) if job_id else None,
        glossary=resolved_glossary,
        pages=_check_pages(pages),
        domain=domain,
        dual_mode=dual_mode,
        layout_columns=layout_columns,
        package_size=package_size,
        lease_seconds=lease_seconds,
        fresh=fresh,
    )
    async with _agent_heavy_semaphore:
        return await service.prepare(request)


@mcp.tool(
    title="Claim Agent translation work",
    annotations=ToolAnnotations(
        read_only_hint=False,
        destructive_hint=False,
        idempotent_hint=False,
        open_world_hint=False,
    ),
)
@_mcp_error_boundary
async def ubt_agent_claim(
    job_id: Annotated[str, Field(min_length=1, max_length=80)],
    max_blocks: Annotated[int | None, Field(ge=1, le=64)] = None,
    db_dir: Annotated[str | None, Field(max_length=4096)] = None,
) -> AgentClaimResult:
    """Lease the next package of blocks, prompts and protected placeholders."""
    service = AgentTranslationService(
        config=UBTConfig.from_env().model_copy(update={"db_dir": _agent_db_dir(db_dir)})
    )
    return await service.claim(
        AgentClaimRequest(
            job_id=_check_job_id(job_id),
            max_blocks=max_blocks,
        )
    )


@mcp.tool(
    title="Submit Agent translations",
    annotations=ToolAnnotations(
        read_only_hint=False,
        destructive_hint=False,
        idempotent_hint=True,
        open_world_hint=False,
    ),
)
@_mcp_error_boundary
async def ubt_agent_submit(
    job_id: Annotated[str, Field(min_length=1, max_length=80)],
    package_id: Annotated[str, Field(min_length=1, max_length=128)],
    lease_token: Annotated[str, Field(min_length=16, max_length=512)],
    blocks: Annotated[list[AgentBlockSubmission], Field(min_length=1, max_length=64)],
    db_dir: Annotated[str | None, Field(max_length=4096)] = None,
) -> AgentSubmitResult:
    """Submit translations for exactly the blocks leased in one package."""
    service = AgentTranslationService(
        config=UBTConfig.from_env().model_copy(update={"db_dir": _agent_db_dir(db_dir)})
    )
    return await service.submit(
        AgentSubmitRequest(
            job_id=_check_job_id(job_id),
            package_id=package_id,
            lease_token=lease_token,
            blocks=blocks,
        )
    )


@mcp.tool(
    title="Finish Agent translation",
    annotations=ToolAnnotations(
        read_only_hint=False,
        destructive_hint=False,
        idempotent_hint=True,
        open_world_hint=False,
    ),
)
@_mcp_error_boundary
async def ubt_agent_finish(
    job_id: Annotated[str, Field(min_length=1, max_length=80)],
    db_dir: Annotated[str | None, Field(max_length=4096)] = None,
) -> AgentFinishResult:
    """Run deterministic quality gates and render a fully submitted Agent job."""
    service = AgentTranslationService(
        config=UBTConfig.from_env().model_copy(update={"db_dir": _agent_db_dir(db_dir)})
    )
    async with _agent_heavy_semaphore:
        return await service.finish(AgentFinishRequest(job_id=_check_job_id(job_id)))


@mcp.tool(
    title="Translate with a configured provider",
    annotations=ToolAnnotations(
        read_only_hint=False,
        destructive_hint=False,
        idempotent_hint=True,
        open_world_hint=True,
    ),
)
@_mcp_error_boundary
async def ubt_translate_book(
    input_path: str,
    target_lang: str = "zh",
    profile: str = "auto",
    source_lang: str = "en",
    output_path: str | None = None,
    job_id: str | None = None,
    draft_model: str | None = None,
    repair_model: str | None = None,
    # None-defaults throughout: ``execute_job`` layers only non-None request
    # overrides on the operator config, so an unset tool arg never overwrites
    # UBT_EXEC_MODE / UBT_FORMULA_MODE (same convention as the CLI).
    pdf_engine: str | None = None,
    dual_mode: str | None = None,
    delivery_mode: str | None = None,
    allow_degrade: bool | None = None,
    db_dir: str | None = None,
    preset: str | None = None,
    glossary: str | None = None,
    # Same cap as ``ubt_agent_prepare``: a page list is a short expression
    # ("1-10,14"), and without a bound a multi-megabyte string was parsed by
    # ``parse_page_ranges`` before anything could reject it.
    pages: Annotated[str | None, Field(max_length=256)] = None,
    # Column count of the delivered layout (1 or 2). REST carries the same field
    # and the CLI spells it ``--columns``; leaving it off this surface meant an
    # agent could not set a layout the other two doors offered.
    layout_columns: int | None = None,
    # Run scoping and resume controls — the same keys the REST payload carries.
    # ``start_chapter``/``max_chapters`` are run-only: they ride into
    # ``orchestrator.run`` via the shared ``run_kwargs_from_request``. ``fresh``
    # is a UBTConfig field (discard prior ledger state instead of resuming).
    start_chapter: int | None = None,
    max_chapters: int | None = None,
    fresh: bool | None = None,
    # Engine knobs — parity with the REST ``JobSpec``, which carries
    # the same set. None-defaults for the same reason as above; note that a
    # ``False`` default on a bool would be a *silent override* of the
    # operator's ``UBT_*`` environment, so the optionals stay ``bool | None``.
    budget_usd: float | None = None,
    max_concurrency: int | None = None,
    batch_limit: int | None = None,
    macro_chunk_size: int | None = None,
    short_max_pages: int | None = None,
    enable_rolling_summary: bool | None = None,
    chapter_streaming_enabled: bool | None = None,
    translate_chrome: bool | None = None,
    emit_both: bool | None = None,
    ocr_mode: str | None = None,
    domain: str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Translate a document end to end. Returns immediately with a job_id; poll ubt_job_status."""
    _sync_manager_cap()
    _check_lang(target_lang, "target_lang")
    _check_lang(source_lang, "source_lang")
    profile = _check_profile(profile)
    pages = _check_pages(pages)
    resolved = _resolve_input(input_path)
    jid = _check_job_id(job_id) if job_id else ""
    # The knobs a retry must repeat verbatim for idempotent reuse. output_path
    # is resolved after this check (a completed run's file exists, and the
    # retry must still be recognized); dry_run is compared separately because
    # intake auto-rehearses when the operator has no provider credential.
    requested: dict[str, Any] = {
        "input_path": str(resolved),
        "target_lang": target_lang,
        "source_lang": source_lang,
        "profile": profile,
        "draft_model": draft_model,
        "repair_model": repair_model,
        "pdf_engine": pdf_engine,
        "dual_mode": dual_mode,
        "delivery_mode": delivery_mode,
        "allow_degrade": allow_degrade,
        "preset": preset,
        "glossary": str(_resolve_input(glossary)) if glossary else None,
        "pages": pages,
        "layout_columns": layout_columns,
        "start_chapter": start_chapter,
        "max_chapters": max_chapters,
        "fresh": fresh,
        "budget_usd": budget_usd,
        "max_concurrency": max_concurrency,
        "batch_limit": batch_limit,
        "macro_chunk_size": macro_chunk_size,
        "short_max_pages": short_max_pages,
        "enable_rolling_summary": enable_rolling_summary,
        "chapter_streaming_enabled": chapter_streaming_enabled,
        "translate_chrome": translate_chrome,
        "emit_both": emit_both,
        "ocr_mode": ocr_mode,
        "domain": domain,
    }
    # Idempotency comes before any output-file guard. A retry of an already
    # accepted job must return that job even though its deliverable now exists;
    # otherwise the retry reports "output_path already exists" and hides the
    # successful run it was trying to recover.
    existing = _MANAGER.get_job(jid) if jid else None
    if existing is not None and existing.status not in (
        JobStatus.FAILED,
        JobStatus.CANCELLED,
    ):
        prior = existing.request.model_dump(mode="json")
        if prior.get("input_path") != str(resolved):
            raise ToolError(
                f"job_id {jid} is already bound to a different input document; "
                "use a different job_id"
            )
        # Shared with the REST intake: the id names one request, and both
        # surfaces must agree on which keys make a retry a different run.
        changed = submission_mismatch(prior, requested)
        if changed:
            raise ToolError(
                f"job_id {jid} already exists with different arguments: "
                + ", ".join(changed)
                + "; use a different job_id"
            )
        if dry_run and not existing.request.dry_run:
            raise ToolError(
                f"job_id {jid} already runs as a real translation; "
                "rehearsal needs a different job_id"
            )
        return {
            "job_id": existing.job_id,
            "status": existing.status,
            "rehearsal": bool(existing.request.dry_run),
            "reused": True,
        }
    if output_path is not None:
        resolved_out = _safe_output_path(output_path)
        target_candidate = resolve_target_output(resolved_out, resolved)
        try:
            same_as_input = target_candidate.resolve() == Path(resolved).resolve()
        except OSError:
            same_as_input = False
        if same_as_input:
            # fresh=True resumes the ledger; it is not a licence to overwrite
            # the source document itself.
            raise ToolError("output_path equals the input document; refusing to overwrite it")
        # ``fresh`` resumes THIS job's ledger; it is not a licence to overwrite a
        # file the caller merely names. REST refuses the identical request, so
        # MCP must too. The one allowed overwrite is a re-run of the same job_id
        # whose prior run already resolved to this exact deliverable — the shared
        # authority answers that, and the CLI and REST consult the same helper.
        if target_candidate.exists() and (
            not fresh
            or not own_prior_deliverable(
                target_candidate,
                prior_output_of(_MANAGER.get_job(job_id) if job_id else None),
                input_path=resolved,
            )
        ):
            raise ToolError(f"output_path already exists; refusing to overwrite it: {output_path}")
        output_path = str(target_candidate)
    else:
        # The implicit deliverable defaults to ~/Documents/UBT, which is outside
        # the MCP sandbox; REST relocates it inside the allowlist, so MCP must
        # too instead of writing outside its own contract.
        output_path = _default_output_in_sandbox(
            resolved,
            monolingual=(dual_mode == "mono"),
            pages=parse_page_ranges(pages) if pages else None,
        )
        if Path(output_path).exists() and (
            not fresh
            or not own_prior_deliverable(
                Path(output_path),
                prior_output_of(_MANAGER.get_job(job_id) if job_id else None),
                input_path=resolved,
            )
        ):
            raise ToolError(f"output_path already exists; refusing to overwrite it: {output_path}")
    base_config = UBTConfig.from_env()
    if db_dir:
        # A server-side path: it rides on the base config rather than the request
        # (whose model is ``extra="forbid"`` for REST parity). The shared
        # ``execute_job`` applies the request overrides on top of this config.
        base_config = apply_config_overrides(
            base_config, {"db_dir": str(_safe_output_path(db_dir))}
        )
    # Rehearsal when asked, or when a *remote* endpoint has no credential: a
    # keyless stdio server must label mock output instead of returning it as a
    # delivery (same rule as the REST intake). A loopback endpoint needs no
    # credential, so it is not a reason to rehearse.
    rehearsal = dry_run or (
        credential_required(base_config) and not has_real_credential(base_config)
    )
    payload: dict[str, Any] = {
        **requested,
        "output_path": output_path,
        "dry_run": rehearsal,
        # Mark an intake-forced rehearsal like the REST intake does: if this
        # keyless run later fails and the operator resumes the ledger from the
        # console with a configured key, resume runs for real instead of
        # echoing another mock delivery. A client-requested dry_run stays
        # rehearsal on resume.
        "rehearsal_auto": bool(rehearsal and not dry_run),
    }
    # Reject an out-of-vocabulary enum here, synchronously: otherwise the tool
    # returned a job_id and the job only failed once the background task tried to
    # apply the value (REST 422s upfront, so this restores parity).
    validate_request_enums(payload)
    request = JobSpec.model_validate(payload)
    # The claim protocol REST enforces, from the other side of the same
    # ``db_dir``: this process's manager cannot see a run the REST server (or a
    # CLI translate) already started, so two pipelines would write — and bill —
    # one deliverable. The in-memory scan covers this process's own window
    # before a job's ledger exists; the shared ledger scan is the durable
    # record every writer observes.
    async with _MANAGER.claim_gate:
        in_process = await asyncio.to_thread(
            output_path_claimant, _MANAGER, None, jid, Path(output_path)
        )
        cross_process = await asyncio.to_thread(
            ledger_output_path_claimant,
            Path(base_config.db_dir),
            jid,
            Path(output_path),
        )
        claimant = in_process or cross_process
        if claimant is not None:
            raise ToolError(f"output_path already claimed by live job {claimant}")
        # One bucket per process, not per job: ``rate_limit_rpm`` is a
        # per-credential budget, so a per-job bucket multiplied it by the number of
        # concurrent MCP translations against the same key. ``JobManager`` passes
        # this through to every orchestrator it builds.
        if _MANAGER.rate_limiter is None:
            _MANAGER.rate_limiter = _shared_rate_limiter()
        record = _MANAGER.create_job(request, job_id=jid or None)
        record.task = asyncio.create_task(_MANAGER.execute_job(record, base_config))
    return {"job_id": record.job_id, "status": JobStatus.SUBMITTED, "rehearsal": rehearsal}


# A per-job ledger goes quiet only when nothing writes checkpoints to it
# anymore; during a live run the pipeline flushes continuously. A non-terminal
# row past this window is reported FAILED in the disk fallback (mirroring the
# REST fallback); a fresh mtime keeps it RUNNING, because a live run in another
# process must not be told to re-run.
_LEDGER_STALENESS_S = 300.0


def _ledger_is_stale(db_path: Path) -> bool:
    """True when the per-job ledger has had no write within the staleness window."""
    try:
        return (time.time() - db_path.stat().st_mtime) > _LEDGER_STALENESS_S
    except OSError:
        return True


@mcp.tool(
    title="Poll job status",
    annotations=ToolAnnotations(
        read_only_hint=True,
        destructive_hint=False,
        idempotent_hint=True,
        open_world_hint=False,
    ),
)
@_mcp_error_boundary
async def ubt_job_status(job_id: str, db_dir: str | None = None) -> dict[str, Any]:
    """Poll translation progress. Falls back to the SQLite ledger when the job is unknown in memory."""
    jid = _check_job_id(job_id)
    rec = _MANAGER.get_job(jid)
    if rec is not None:
        live: dict[str, Any] = {
            "job_id": jid,
            "status": rec.status,
            "total": rec.progress.total_blocks,
            "completed": rec.progress.completed_blocks,
            "repaired": rec.progress.repaired_blocks,
            "failed": rec.progress.failed_blocks,
            "needs_human": rec.progress.needs_human_blocks,
            "blocked_human": rec.progress.blocked_human_blocks,
            "delivery_verdict": delivery_verdict_from_blocks(
                failed_blocks=rec.progress.failed_blocks,
                blocked_human_blocks=rec.progress.blocked_human_blocks,
                needs_human_blocks=rec.progress.needs_human_blocks,
                completed_blocks=rec.progress.completed_blocks,
            ),
            "avg_qe_score": rec.progress.current_avg_qe,
            "output_file": sanitize_display_path(rec.progress.output_file),
            "report_file": sanitize_display_path(rec.progress.report_file),
            "artifact_report_file": sanitize_display_path(rec.progress.artifact_report_file),
            "rehearsal": rec.request.dry_run,
        }
        if rec.error:
            live["error"] = rec.error
        return live
    # Disk fallback (mirrors REST status fallback; never fabricates cost).
    # db_dir goes through the same traversal guard ubt_job_submit applies:
    # SQLiteJobLedger opens its target read-write with schema init, so a
    # raw caller path is exactly what the guard exists for.
    base = _safe_output_path(str(db_dir)) if db_dir else UBTConfig.from_env().db_dir
    db_path = base / f"{jid}.sqlite"
    if not db_path.exists():
        return {"job_id": jid, "status": "unknown", "error": f"no such job: {jid}"}
    ledger = SQLiteJobLedger(db_path, read_only=True)
    try:
        # Off-loop: a GB-scale ledger read blocks the event loop for 10-35 ms
        # per poll; MCP status is an async endpoint, so
        # unlike the REST sync endpoints it does not get a threadpool for free.
        stats = await asyncio.to_thread(ledger.get_job_stats, jid)
        if not stats:
            return {"job_id": jid, "status": "empty"}
        progress = await asyncio.to_thread(
            ProgressSnapshot.from_ledger,
            stats,
            metadata=lambda k: ledger.get_job_metadata_value(jid, k),
        )
        agent_session = await asyncio.to_thread(ledger.get_job_metadata_value, jid, "agent_session")
        # Honor the persisted terminal status first — a job that
        # FAILED before the restart must not read as "running" forever to a
        # polling agent.
        persisted = await asyncio.to_thread(ledger.get_job_status, jid)
        total_b = progress.total_blocks
        done_b = (
            progress.completed_blocks
            + progress.failed_blocks
            + progress.needs_human_blocks
            + progress.blocked_human_blocks
        )
        agent_state = (
            str(agent_session.get("state"))
            if isinstance(agent_session, dict) and agent_session.get("state")
            else None
        )
        # One shared decision tree with the REST /status fallback and /jobs
        # (ubt.core.engine.status_projection). In SQLite WAL mode with an open
        # connection the main .sqlite file's mtime is never touched, so an
        # mtime-only check misclassifies active runs as FAILED; the lease is
        # asked first, and this surface's quiet-grace window (a ledger written
        # within the staleness window is a live run in another process, not a
        # crash) is the knob the tree exposes.
        holder = await asyncio.to_thread(LedgerWriterLock.lease_holder, db_path, jid)
        quiet_grace = holder is not None or not await asyncio.to_thread(_ledger_is_stale, db_path)
        projected = project_ledger_status(
            stored=str(persisted or ""),
            total=total_b,
            done=done_b,
            agent_state=agent_state,
            has_live_writer=holder is not None,
            assume_running_when_unwritten=quiet_grace,
        )
        status = projected.status
        interrupted = projected.interrupted
        disk: dict[str, Any] = {
            "job_id": jid,
            "status": status,
            "total": progress.total_blocks,
            "completed": progress.completed_blocks,
            "repaired": progress.repaired_blocks,
            "failed": progress.failed_blocks,
            "needs_human": progress.needs_human_blocks,
            "blocked_human": progress.blocked_human_blocks,
            "delivery_verdict": delivery_verdict_from_blocks(
                failed_blocks=progress.failed_blocks,
                blocked_human_blocks=progress.blocked_human_blocks,
                needs_human_blocks=progress.needs_human_blocks,
                completed_blocks=progress.completed_blocks,
            ),
            "avg_qe_score": progress.current_avg_qe,
            "output_file": sanitize_display_path(progress.output_file),
            "report_file": sanitize_display_path(progress.report_file),
            "artifact_report_file": sanitize_display_path(progress.artifact_report_file),
            "agent_state": agent_state,
            "next_action": (
                "ubt_agent_finish"
                if agent_state == "awaiting_agent"
                and progress.drafted_blocks == 0
                and progress.total_blocks > 0
                else ("ubt_agent_claim" if agent_state == "awaiting_agent" else None)
            ),
        }
        if status == JobStatus.FAILED.value:
            disk["error"] = (
                "Job was interrupted before it reached a terminal state (no ledger "
                "write within the staleness window); re-run it to resume."
                if interrupted
                else "job terminated with status=failed before the restart"
            )
        return disk
    finally:
        ledger.close()


@mcp.tool(
    title="Cancel job",
    annotations=ToolAnnotations(
        read_only_hint=False,
        destructive_hint=True,
        idempotent_hint=True,
        open_world_hint=False,
    ),
)
@_mcp_error_boundary
async def ubt_cancel_job(job_id: str, db_dir: str | None = None) -> dict[str, Any]:
    """Cancel an in-flight translation job. Idempotent: terminal jobs return their status as-is.

    When the writer lock stays held past the wait budget, the response is
    ``status=running`` with ``cancel_pending=true``: the cancel is scheduled and
    the running pipeline owns the terminal write.
    """
    jid = _check_job_id(job_id)
    rec = _MANAGER.get_job(jid)
    base = _safe_output_path(str(db_dir)) if db_dir else UBTConfig.from_env().db_dir
    db_path = base / f"{jid}.sqlite"

    # Everything below (mkdir/chmod, WAL pragmas, schema migration, reads and
    # the finalize write) is blocking AND the migration must not race a
    # pipeline that holds the writer lock on an older (pre-v13) database:
    # mirror the REST cancel surface — acquire the lock first, then construct
    # the ledger under it, all in one worker thread off the event loop.
    def _cancel_locked() -> dict[str, Any]:
        lock = LedgerWriterLock(db_path, jid)
        deadline = time.monotonic() + CANCEL_LOCK_WAIT_SECONDS
        while True:
            try:
                lock.acquire()
                break
            except LedgerWriterLockConflictError:
                if time.monotonic() >= deadline:
                    logger.info(
                        "MCP cancel for %s: writer lock still held; the running "
                        "pipeline will finalize it.",
                        jid,
                    )
                    # ``RUNNING`` alone would read as "cancel ignored"; the
                    # flag distinguishes "cancel is scheduled, the running
                    # pipeline owns the terminal write" from an untouched job.
                    return {"job_id": jid, "status": JobStatus.RUNNING, "cancel_pending": True}
                time.sleep(0.1)
        try:
            ledger = SQLiteJobLedger(db_path)
            ledger.bind_writer_lock(lock)
            try:
                status = ledger.get_job_status(jid)
                if status is None:
                    raise ToolError(f"no such job: {jid}")
                if status in TERMINAL_JOB_STATUSES:
                    return {"job_id": jid, "status": status}
                ledger.finalize_job(jid, status=JobStatus.CANCELLED)
                return {"job_id": jid, "status": JobStatus.CANCELLED}
            finally:
                ledger.close()
        finally:
            lock.release()

    def _finalize_in_background() -> None:
        """Land the terminal row a cancelled task may never reach.

        ``task.cancel()`` only schedules the cancellation: a task that was
        still queued to start never touches the ledger at all, and one that is
        unwinding may be killed before its own finalize. The REST cancel
        handler has always written this row; the MCP in-memory branch returned
        immediately, leaving the job non-terminal until the 300s staleness
        fallback told every reader it had failed.
        """
        try:
            if db_path.exists():
                _cancel_locked()
        except Exception as exc:  # noqa: BLE001 - a background write must not escape
            logger.debug("Could not persist cancellation for %s: %s", jid, exc)

    if rec is not None:
        if rec.status not in (JobStatus.SUBMITTED, JobStatus.RUNNING):
            return {"job_id": jid, "status": rec.status}
        rec.status = JobStatus.CANCELLED
        task = rec.task
        if task is not None and not task.done():
            task.cancel()
        # Strong reference: the event loop holds only weak refs, so an
        # unreferenced task can be collected before the thread pool finishes.
        finalize = asyncio.create_task(asyncio.to_thread(_finalize_in_background))
        _cancel_finalize_tasks.add(finalize)
        finalize.add_done_callback(_cancel_finalize_tasks.discard)
        return {"job_id": jid, "status": JobStatus.CANCELLED}

    if not db_path.exists():
        raise ToolError(f"no such job: {jid}")
    return await asyncio.to_thread(_cancel_locked)


@mcp.tool(
    title="Inspect document",
    annotations=ToolAnnotations(
        read_only_hint=True,
        destructive_hint=False,
        idempotent_hint=True,
        open_world_hint=False,
    ),
)
@_mcp_error_boundary
async def ubt_inspect_book(input_path: str) -> dict[str, Any]:
    """Return a document manifest (title/doc_id/chapters) as JSON-serializable dict."""
    resolved = _resolve_input(input_path)
    # Same engine the pipeline resolves, so the manifest matches real parsing.
    adapter = get_adapter_for_path(resolved, pdf_engine=UBTConfig.from_env().pdf_engine)
    manifest = await adapter.extract_manifest(resolved)
    return {
        "title": manifest.title,
        "doc_id": manifest.doc_id,
        "source_path": str(resolved),
        "chapters": [
            {"chapter_id": c.chapter_id, "title": c.title, "spine_index": c.spine_index}
            for c in manifest.chapters
        ],
    }


@mcp.tool(
    title="Assess document",
    annotations=ToolAnnotations(
        read_only_hint=True,
        destructive_hint=False,
        idempotent_hint=True,
        open_world_hint=False,
    ),
)
@_mcp_error_boundary
async def ubt_assess_book(
    input_path: str,
    target_lang: str = "zh",
    source_lang: str = "en",
    deep: bool = False,
    pages: str | None = None,
    preset: str | None = None,
    provider: str | None = None,
    ocr_mode: str | None = None,
) -> dict[str, Any]:
    """Profile a cold document into a quote (route, expected cost, risks) before translating."""
    _check_lang(target_lang, "target_lang")
    _check_lang(source_lang, "source_lang")
    if pages is not None:
        _check_pages(pages)
    from ubt.core.assess import assess_document_async
    from ubt.core.job_options import apply_config_overrides, overrides_from_request

    resolved = _resolve_input(input_path)
    config = UBTConfig.from_env()
    req_overrides: dict[str, Any] = {}
    if pages is not None:
        req_overrides["pages"] = pages
    if preset is not None:
        req_overrides["preset"] = preset
    if provider is not None:
        req_overrides["provider"] = provider
    if ocr_mode is not None:
        req_overrides["ocr_mode"] = ocr_mode
    if req_overrides:
        config = apply_config_overrides(config, overrides_from_request(req_overrides))

    async def _assess() -> dict[str, Any]:
        report = await assess_document_async(
            resolved,
            config,
            deep=deep,
            target_lang=target_lang,
            source_lang=source_lang,
        )
        return report.to_dict()

    if deep:
        # Queue behind the deep-ingest ceiling (see _DEEP_ASSESS_SLOTS).
        async with _deep_assess_semaphore:
            return await _assess()
    return await _assess()


@mcp.tool(
    title="List translation issues",
    annotations=ToolAnnotations(
        read_only_hint=True,
        destructive_hint=False,
        idempotent_hint=True,
        open_world_hint=False,
    ),
)
@_mcp_error_boundary
async def ubt_list_issues(
    job_id: str,
    issue_kind: str | None = None,
    limit: int = 50,
    db_dir: str | None = None,
) -> dict[str, Any]:
    """List translation issues/defects for human-in-the-loop (HITL) review.

    Scans the finalized blocks in the job's ledger, classifies defect flags
    into workbench issue kinds (e.g. terminology, numeric, formula, omission,
    fabrication, repetition, structure, echo, review, critical, render), and
    returns defect counts and matching segment details.
    """
    jid = _check_job_id(job_id)
    base = _safe_output_path(str(db_dir)) if db_dir else UBTConfig.from_env().db_dir
    db_path = base / f"{jid}.sqlite"
    if not db_path.exists():
        raise ToolError(f"no such job ledger: {jid}")

    def _query() -> dict[str, Any]:
        from ubt.api.review import ISSUE_KINDS, segment_issue_kinds, serialize_segment

        ledger = SQLiteJobLedger(db_path, read_only=True)
        try:
            blocks = ledger.get_all_blocks(jid)
        finally:
            ledger.close()

        counts: dict[str, int] = dict.fromkeys(ISSUE_KINDS, 0)
        matching_segments: list[dict[str, Any]] = []

        max_limit = max(1, min(limit, 500))
        for block in blocks:
            kinds = segment_issue_kinds(block)
            for k in kinds:
                counts[k] = counts.get(k, 0) + 1
            if issue_kind:
                if issue_kind in kinds and len(matching_segments) < max_limit:
                    matching_segments.append(serialize_segment(block))
            elif kinds and len(matching_segments) < max_limit:
                matching_segments.append(serialize_segment(block))

        return {
            "job_id": jid,
            "total_issues": sum(counts.values()),
            "counts": counts,
            "segments_count": len(matching_segments),
            "segments": matching_segments,
        }

    return await asyncio.to_thread(_query)


@mcp.tool(
    title="Edit segment",
    annotations=ToolAnnotations(
        read_only_hint=False,
        destructive_hint=False,
        idempotent_hint=True,
        open_world_hint=False,
    ),
)
@_mcp_error_boundary
async def ubt_edit_segment(
    job_id: str,
    block_id: str,
    target_text: str,
    db_dir: str | None = None,
) -> dict[str, Any]:
    """Apply a human/agent post-edit revision to a segment.

    Updates the ledger block status to REPAIRED, stamps the human_pe_imported
    flag, clears obsolete machine quality verdicts, and feeds the accepted
    bilingual pair back into the shared Translation Memory (TM) with human_pe
    provenance.
    """
    jid = _check_job_id(job_id)
    if not block_id or not block_id.strip():
        raise ToolError("block_id must be non-empty")
    if not target_text or not target_text.strip():
        raise ToolError("target_text must be non-empty")

    base = _safe_output_path(str(db_dir)) if db_dir else UBTConfig.from_env().db_dir
    db_path = base / f"{jid}.sqlite"
    if not db_path.exists():
        raise ToolError(f"no such job ledger: {jid}")

    def _edit() -> dict[str, Any]:
        from ubt.api.review import (
            ReviewBlockNotFound,
            ReviewEditConflict,
            ReviewEditError,
            apply_human_edit,
            serialize_segment,
        )

        tm_path = base / "tm.sqlite"
        try:
            result = apply_human_edit(
                db_path,
                jid,
                block_id.strip(),
                target_text,
                tm_path=tm_path if tm_path.parent.exists() else None,
            )
        except ReviewBlockNotFound as exc:
            raise ToolError(f"Block not found: {exc}") from exc
        except ReviewEditConflict as exc:
            raise ToolError(f"Job is locked by another writer: {exc}") from exc
        except ReviewEditError as exc:
            raise ToolError(f"Invalid edit: {exc}") from exc

        ledger = SQLiteJobLedger(db_path, read_only=True)
        try:
            updated_block = ledger.get_block(block_id.strip(), job_id=jid)
            updated_segment = serialize_segment(updated_block) if updated_block else None
        finally:
            ledger.close()

        return {
            "job_id": jid,
            "block_id": block_id.strip(),
            "changed": result.get("changed", True),
            "tm_written": result.get("tm_written", 0),
            "segment": updated_segment,
        }

    return await asyncio.to_thread(_edit)


@mcp.tool(
    title="Propagate terminology fix",
    annotations=ToolAnnotations(
        read_only_hint=False,
        destructive_hint=False,
        idempotent_hint=True,
        open_world_hint=False,
    ),
)
@_mcp_error_boundary
async def ubt_propagate_term(
    job_id: str,
    block_id: str,
    surface: str,
    expected: str,
    scope: str = "book",
    db_dir: str | None = None,
) -> dict[str, Any]:
    """Replace an offending term surface with ``expected`` across matching blocks and feed TM."""
    jid = _check_job_id(job_id)
    if not block_id.strip() or not surface.strip() or not expected.strip():
        raise ToolError("block_id, surface, and expected must be non-empty")
    if scope not in {"block", "chapter", "book"}:
        raise ToolError("scope must be one of: block, chapter, book")

    base = _safe_output_path(str(db_dir)) if db_dir else UBTConfig.from_env().db_dir
    db_path = base / f"{jid}.sqlite"
    if not db_path.exists():
        raise ToolError(f"no such job ledger: {jid}")

    def _propagate() -> dict[str, Any]:
        from ubt.api.review import (
            ReviewBlockNotFound,
            ReviewEditConflict,
            ReviewEditError,
            apply_term_propagation,
        )

        tm_path = base / "tm.sqlite"
        try:
            result = apply_term_propagation(
                db_path,
                jid,
                block_id.strip(),
                surface,
                expected,
                scope=scope,
                tm_path=tm_path if tm_path.parent.exists() else None,
            )
        except ReviewBlockNotFound as exc:
            raise ToolError(f"Block not found: {exc}") from exc
        except ReviewEditConflict as exc:
            raise ToolError(f"Job is locked by another writer: {exc}") from exc
        except ReviewEditError as exc:
            raise ToolError(f"Invalid term propagation: {exc}") from exc
        return {"job_id": jid, **result}

    return await asyncio.to_thread(_propagate)


@mcp.tool(
    title="Re-render deliverable",
    annotations=ToolAnnotations(
        read_only_hint=False,
        destructive_hint=False,
        idempotent_hint=True,
        open_world_hint=False,
    ),
)
@_mcp_error_boundary
async def ubt_re_export(job_id: str, db_dir: str | None = None) -> dict[str, Any]:
    """Re-render a finished job's deliverable from its current ledger text.

    A human edit (``ubt_edit_segment``) lands in the ledger, but the delivered
    file was rendered before it. This re-runs only the export stage over the
    current text — every block is already terminal, so no token is spent — and
    overwrites the deliverable in place. Refused (409-equivalent ToolError)
    while another writer holds the job (a live run, a concurrent edit).
    """
    from ubt.core.engine.re_export import ReExportError, re_export_job

    jid = _check_job_id(job_id)
    base = _safe_output_path(str(db_dir)) if db_dir else UBTConfig.from_env().db_dir
    db_path = base / f"{jid}.sqlite"
    if not db_path.exists():
        raise ToolError(f"no such job: {jid}")
    try:
        event = await re_export_job(
            db_path=db_path,
            job_id=jid,
            config=UBTConfig.from_env(),
            router=_MANAGER.router,
            qe_runner=_MANAGER.qe_runner,
        )
    except ReExportError as exc:
        raise ToolError(str(exc)) from exc
    except LedgerWriterLockConflictError as exc:
        raise ToolError(f"job {jid} is being written by another process: {exc}") from exc
    return {
        "job_id": jid,
        "artifact_path": sanitize_display_path(str(event.artifact_path or "")),
        "message": event.message,
    }


@mcp.tool(
    title="List jobs",
    annotations=ToolAnnotations(
        read_only_hint=True,
        destructive_hint=False,
        idempotent_hint=True,
        open_world_hint=False,
    ),
)
@_mcp_error_boundary
async def ubt_list_jobs(db_dir: str | None = None, limit: int = 50) -> dict[str, Any]:
    """List jobs found on disk (newest first), with status and artifact path.

    The MCP counterpart of the console's queue table: it enumerates the
    per-job ledgers under the database directory, so an agent can discover a
    job id it did not submit itself (or one submitted in an earlier session)
    before calling ``ubt_job_status`` or ``ubt_re_export``.
    """
    from ubt.api.job_catalog import list_job_summaries

    base = _safe_output_path(str(db_dir)) if db_dir else UBTConfig.from_env().db_dir
    if not base.is_dir():
        return {"jobs": [], "total": 0}

    summaries = await asyncio.to_thread(list_job_summaries, base)
    capped = summaries[: max(1, min(int(limit), 500))]
    return {"jobs": capped, "total": len(summaries)}


@mcp.tool(
    title="Run diagnostics",
    annotations=ToolAnnotations(
        read_only_hint=True,
        destructive_hint=False,
        idempotent_hint=True,
        open_world_hint=False,
    ),
)
@_mcp_error_boundary
async def ubt_doctor(deep: bool = False) -> dict[str, Any]:
    """Preflight checks, from the same checklist the CLI and console run.

    This tool used to carry its own five-check copy (key, ledger dir, three
    imports, typst). The CLI and ``/system/doctor`` share
    ``collect_checks``, so the MCP surface was the one door that could report
    OK for an environment the other two call broken (and vice versa). ``deep``
    adds the process/memory sampling the CLI offers.
    """
    from ubt.cli.commands.doctor import collect_checks

    config = UBTConfig.from_env()
    # Off-loop: font/WAL probing and (with ``deep``) process sampling block.
    checks = await asyncio.to_thread(collect_checks, config, probe=False, deep=deep)
    summary = {"fail": 0, "warn": 0, "ok": 0, "skip": 0}
    for check in checks:
        summary[check.status.lower()] += 1
    status = "fail" if summary["fail"] else ("warn" if summary["warn"] else "ok")
    return {
        # ``ok`` is kept for callers written against the old shape.
        "ok": summary["fail"] == 0,
        "status": status,
        "summary": summary,
        "checks": [
            {
                "group": check.group,
                "name": check.name,
                "status": check.status,
                "detail": check.detail,
                "fix": check.fix,
            }
            for check in checks
        ],
    }


def main() -> None:
    from ubt.app.bootstrap import install_services

    install_services()
    """Stdio entry point (``ubt-mcp`` script + ``python -m ubt.mcp``)."""
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
