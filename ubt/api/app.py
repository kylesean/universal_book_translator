"""UBT REST + SSE FastAPI application with Security-by-Default."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import re
import secrets
import shutil
import threading
import time
import uuid
from collections import defaultdict
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import urlparse

import uvicorn
from fastapi import (
    APIRouter,
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
    status,
)
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.gzip import GZipMiddleware
from starlette.middleware.trustedhost import TrustedHostMiddleware

from ubt import __version__
from ubt.api.helpers import (
    assess_document_file,
    parse_glossary_import,
    parse_pages_spec,
    parse_tm_import,
    probe_provider_connectivity,
    render_pdf_page_png,
    validate_provider_url,
)
from ubt.api.schemas import (
    AssessResponse,
    AuthSessionRequest,
    BulkEvictTmRequest,
    CascadePolishRequest,
    ClaimWorkRequest,
    ClaimWorkResponse,
    CreateJobRequest,
    EditBlockRequest,
    ExpandScopeRequest,
    ExpandScopeResponse,
    ExportJobRequest,
    PrescanBookMemoryRequest,
    ProviderProbeResult,
    RecompileRequest,
    RefineBlockRequest,
    ScoreQeRequest,
    SubmitWorkRequest,
    SystemInfoResponse,
    UpdateBookMemoryRequest,
    UpsertEntitiesRequest,
    UpsertGlossaryRequest,
    UpsertProviderRequest,
)
from ubt.core.exceptions import DocumentParseError
from ubt.engine import (
    BlockEditResult,
    BlockRefineResult,
    CascadeReport,
    DoctorCheckItem,
    DoctorReport,
    ExportResult,
    GlossaryCandidate,
    IncrementalRecompilePlan,
    MockLlmClient,
    OpenAICompatibleClient,
    Settings,
    SubmitWorkResult,
    TranslationEngine,
    collect_doctor_report,
    comet_available,
    qe_local_available,
)
from ubt.formats import (
    SUPPORTED_SUFFIXES,
    LayoutVariant,
    PdfParserMode,
    PdfRenderMode,
)
from ubt.render.facsimile import babeldoc_available
from ubt.store import (
    ArtifactRecord,
    BlockRecord,
    BlockState,
    BookMemoryRecord,
    GateResultRecord,
    GlossaryTerm,
    JobRecord,
    JobSummary,
    ProviderRecord,
    ProviderRole,
    QeScoreRecord,
    QeSummary,
    TmEntry,
)

logger = logging.getLogger(__name__)
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
_SAFE_JOB_ID_RE = re.compile(r"^job_[0-9a-f]{12}$")


_SKIP_GZIP_SUFFIXES = ("/events", "/preview-pdf", "/image")


class _SelectiveGZipMiddleware:
    """Apply GZip compression to JSON/HTML/JS/CSS while never compressing PDFs, PNGs, or SSE."""

    def __init__(self, app: Any, *, minimum_size: int = 1024) -> None:
        self._app = app
        self._gzip = GZipMiddleware(app, minimum_size=minimum_size)

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope.get("type") == "http":
            path = str(scope.get("path") or "")
            if path.endswith(_SKIP_GZIP_SUFFIXES) or "/artifacts/" in path:
                await self._app(scope, receive, send)
                return
        await self._gzip(scope, receive, send)


def _validate_job_id(job_id: str) -> str:
    if not _SAFE_JOB_ID_RE.fullmatch(job_id):
        raise HTTPException(status_code=400, detail=f"Invalid job_id format: {job_id!r}")
    return job_id


def assert_safe_bind(host: str, token: str | None) -> None:
    """Enforce Security-by-Default: refuse non-loopback bind unless explicit API token is set."""
    if host.strip().lower() not in _LOOPBACK_HOSTS and not (token and token.strip()):
        raise RuntimeError(
            f"Refusing to bind UBT API to non-loopback host {host!r} without an explicit "
            "UBT_API_TOKEN (or --auth-token)."
        )


def create_app(settings: Settings | None = None) -> FastAPI:
    """Construct the UBT FastAPI application."""
    cfg = settings or Settings()
    engine = TranslationEngine(cfg)
    active_tasks: dict[str, asyncio.Task[None]] = {}
    waiters_lock = threading.Lock()
    event_waiters: dict[str, set[tuple[asyncio.AbstractEventLoop, asyncio.Event]]] = defaultdict(
        set
    )

    def _on_store_event(job_id: str) -> None:
        with waiters_lock:
            subs = list(event_waiters.get(job_id, ()))
        for loop, ev in subs:
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(ev.set)

    engine.store.add_event_listener(_on_store_event)

    @asynccontextmanager
    async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
        recovered = await engine.store.run(engine.store.recover_interrupted_jobs)
        if recovered:
            logger.info(
                "Recovered %d interrupted job(s) into paused state: %s",
                len(recovered),
                ", ".join(recovered),
            )
        try:
            yield
        finally:
            engine.store.remove_event_listener(_on_store_event)
            pending = list(active_tasks.values())
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
            active_tasks.clear()
            engine.close()

    app = FastAPI(
        title="Universal Book Translator API",
        version=__version__,
        description="Universal Book Translator REST + SSE API.",
        lifespan=_lifespan,
    )
    app.state.engine = engine
    app.state.settings = cfg

    # DNS Rebinding protection via TrustedHostMiddleware
    allowed_hosts = ["127.0.0.1", "localhost", "::1", "testserver"]
    if cfg.api_host not in {"0.0.0.0", "::", "*"} and cfg.api_host not in allowed_hosts:
        allowed_hosts.append(cfg.api_host)
    extra_hosts = os.environ.get("UBT_ALLOWED_HOSTS", "")
    for h in extra_hosts.split(","):
        cleaned_h = h.strip()
        if cleaned_h and cleaned_h not in allowed_hosts:
            allowed_hosts.append(cleaned_h)
    if "*" not in allowed_hosts:
        app.add_middleware(TrustedHostMiddleware, allowed_hosts=allowed_hosts)
    # Compress JSON/HTML/JS/CSS responses >= 1 KiB without touching binary PDF/PNG/artifacts or SSE
    app.add_middleware(_SelectiveGZipMiddleware, minimum_size=1024)

    # Server-side revocable session store (random session IDs -> expiry) & login rate limiter
    expected_token = cfg.api_token.get_secret_value().strip() if cfg.api_token else ""
    session_ttl_s = 12 * 3600.0
    max_sessions = 4096
    max_failure_buckets = 4096
    sessions: dict[str, float] = {}
    auth_failures: dict[str, list[float]] = defaultdict(list)

    def _prune_auth_maps(now: float) -> None:
        if len(sessions) > max_sessions // 2:
            expired = [sid for sid, exp in sessions.items() if exp <= now]
            for sid in expired:
                sessions.pop(sid, None)
            while len(sessions) >= max_sessions:
                sessions.pop(next(iter(sessions)), None)
        if len(auth_failures) > max_failure_buckets // 2:
            stale_ips = [
                ip
                for ip, stamps in auth_failures.items()
                if not any(now - t < 60.0 for t in stamps)
            ]
            for ip in stale_ips:
                auth_failures.pop(ip, None)
            while len(auth_failures) >= max_failure_buckets:
                auth_failures.pop(next(iter(auth_failures)), None)

    def _is_authenticated(request: Request) -> bool:
        if not expected_token:
            return True
        auth_header = request.headers.get("authorization", "")
        bearer = auth_header[7:].strip() if auth_header.lower().startswith("bearer ") else ""
        api_key = request.headers.get("x-api-key", "").strip()
        direct = bearer or api_key
        if direct and secrets.compare_digest(direct, expected_token):
            return True
        sid = request.cookies.get("ubt_session", "").strip()
        if sid:
            exp = sessions.get(sid)
            if exp is not None and exp > time.monotonic():
                return True
            sessions.pop(sid, None)
        return False

    def _origin_allowed(request: Request) -> bool:
        origin = request.headers.get("origin", "").strip()
        if not origin:
            return True
        parsed = urlparse(origin)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            return False
        req_host = (request.headers.get("host") or "").strip().lower()
        req_scheme = (
            request.headers.get("x-forwarded-proto", "").split(",")[0].strip().lower()
            or request.url.scheme.lower()
        )
        if parsed.netloc.lower() == req_host and parsed.scheme.lower() == req_scheme:
            return True
        # Permit loopback dev origins (e.g. Vite :3000 -> FastAPI :8000) only when bound to loopback
        return cfg.api_host in _LOOPBACK_HOSTS and parsed.hostname in {
            "127.0.0.1",
            "localhost",
            "::1",
        }

    @app.middleware("http")
    async def _auth_middleware(request: Request, call_next: Any) -> Any:
        if request.url.path.startswith("/api/"):
            if request.method in {"POST", "PUT", "PATCH", "DELETE"} and not _origin_allowed(
                request
            ):
                return JSONResponse(
                    status_code=status.HTTP_403_FORBIDDEN,
                    content={"detail": "Cross-origin state-changing request rejected."},
                )
            if (
                expected_token
                and request.url.path
                not in {"/api/system/health", "/api/system/info", "/api/auth/session"}
                and not _is_authenticated(request)
            ):
                return JSONResponse(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    content={"detail": "Unauthorized: valid Bearer token or X-API-Key required."},
                )
        response = await call_next(request)
        if request.url.path.startswith("/assets/"):
            response.headers.setdefault("Cache-Control", "public, max-age=31536000, immutable")
        return response

    router = APIRouter(prefix="/api")

    def _schedule_job_background(
        job_id: str,
        *,
        dry_run: bool,
        provider_name: str | None = None,
        repair_flagged: bool = False,
        strong_model: str | None = None,
        strong_provider: str | None = None,
        enable_cascade: bool | None = None,
    ) -> bool:
        existing = active_tasks.get(job_id)
        if existing is not None and not existing.done():
            return False
        task = asyncio.create_task(
            _run_job_background(
                job_id,
                dry_run=dry_run,
                provider_name=provider_name,
                repair_flagged=repair_flagged,
                strong_model=strong_model,
                strong_provider=strong_provider,
                enable_cascade=enable_cascade,
            )
        )
        active_tasks[job_id] = task

        def _done(_t: asyncio.Task[None]) -> None:
            active_tasks.pop(job_id, None)

        task.add_done_callback(_done)
        return True

    async def _run_job_background(
        job_id: str,
        *,
        dry_run: bool,
        provider_name: str | None = None,
        repair_flagged: bool = False,
        strong_model: str | None = None,
        strong_provider: str | None = None,
        enable_cascade: bool | None = None,
    ) -> None:
        client: Any = None
        strong_resolved: tuple[Any, int, str] | None = None
        try:
            job = await engine.store.run(engine.store.get_job, job_id)
            if job is None:
                return
            client, max_conc = await engine.store.run(
                engine.resolve_llm_client,
                target_lang=job.target_lang,
                dry_run=dry_run,
                provider_name=provider_name,
            )
            eff_cascade = False if dry_run else enable_cascade
            if eff_cascade is not False and (strong_model or strong_provider):
                strong_resolved = await engine.store.run(
                    engine.resolve_strong_llm_client,
                    target_lang=job.target_lang,
                    dry_run=dry_run,
                    strong_provider_name=strong_provider,
                    strong_model=strong_model,
                )
            await engine.run_llm_worker(
                job_id,
                llm_client=client,
                concurrency=max_conc,
                repair_flagged=repair_flagged,
                strong_client=strong_resolved[0] if strong_resolved else None,
                strong_concurrency=strong_resolved[1] if strong_resolved else None,
                strong_model_name=strong_resolved[2] if strong_resolved else "",
                enable_cascade=eff_cascade,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - background worker must record failure status
            await engine.store.run(engine.store.set_job_status, job_id, "failed", detail=str(exc))
        finally:
            if isinstance(client, OpenAICompatibleClient):
                await client.aclose()
            if strong_resolved and isinstance(strong_resolved[0], OpenAICompatibleClient):
                await strong_resolved[0].aclose()

    def _allowed_source_roots() -> list[Path]:
        allowed = cfg.parsed_allowed_dirs()
        if not allowed:
            return [cfg.data_dir.resolve()]
        data_root = cfg.data_dir.resolve()
        if data_root not in allowed:
            return [*allowed, data_root]
        return allowed

    def _validate_local_source(raw_path: str) -> Path:
        resolved = Path(raw_path).expanduser().resolve()
        if not resolved.is_file():
            raise HTTPException(status_code=404, detail="Source file not found")
        allowed = cfg.parsed_allowed_dirs()
        if not allowed:
            allowed = [cfg.data_dir.resolve()]
        if not any(resolved.is_relative_to(root) for root in allowed):
            raise HTTPException(
                status_code=403,
                detail="Source path is outside allowed directories (default: UBT_DATA_DIR)",
            )
        return resolved

    async def _read_bounded_upload(upload: UploadFile, max_bytes: int, label: str) -> bytes:
        data = await upload.read(max_bytes + 1)
        if len(data) > max_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"{label} exceeds {max_bytes // (1024 * 1024)} MiB limit",
            )
        return data

    # --- System ------------------------------------------------------------

    @router.get("/system/health")
    async def system_health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @router.get("/system/info", response_model=SystemInfoResponse)
    async def system_info(request: Request) -> SystemInfoResponse:
        if expected_token and not _is_authenticated(request):
            return SystemInfoResponse(version=__version__, auth_enabled=True)
        default_prov = await engine.store.run(engine.store.get_default_provider, role="fast")
        strong_prov = await engine.store.run(engine.store.get_default_provider, role="strong")
        vision_prov = await engine.store.run(engine.store.get_default_provider, role="vision")
        if default_prov is not None:
            active_model = default_prov.model
            active_base = default_prov.api_base
            key_ok = default_prov.api_key_set
        else:
            active_model = cfg.model
            active_base = cfg.api_base
            key_ok = bool(cfg.api_key and cfg.api_key.get_secret_value().strip())
        eff_strong_model = strong_prov.model if strong_prov is not None else cfg.strong_model
        eff_vision_model = vision_prov.model if vision_prov is not None else (cfg.vlm_model or None)
        eff_vision_base = (
            vision_prov.api_base if vision_prov is not None else (cfg.vlm_endpoint or None)
        )
        return SystemInfoResponse(
            version=__version__,
            auth_enabled=bool(expected_token),
            data_dir=str(cfg.data_dir),
            model=active_model,
            api_base=active_base,
            api_key_configured=key_ok,
            pdf_parser_default=cfg.pdf_parser,
            facsimile_available=babeldoc_available(),
            qe_local_available=qe_local_available(),
            comet_available=comet_available(),
            strong_model=eff_strong_model,
            strong_provider=strong_prov.name if strong_prov is not None else None,
            vision_model=eff_vision_model,
            vision_provider=vision_prov.name if vision_prov is not None else None,
            vision_api_base=eff_vision_base,
            cascade_enabled=cfg.cascade_enabled,
            cascade_qe_threshold=cfg.cascade_qe_threshold,
            cascade_max_fraction=cfg.cascade_max_fraction,
        )

    # --- Model Providers ---------------------------------------------------

    @router.get("/providers", response_model=list[ProviderRecord])
    async def list_providers(role: ProviderRole | None = None) -> list[ProviderRecord]:
        return await engine.store.run(engine.store.list_providers, role=role)

    @router.put("/providers/{name}", response_model=ProviderRecord)
    async def upsert_provider(name: str, req: UpsertProviderRequest) -> ProviderRecord:
        try:
            clean_url = validate_provider_url(req.api_base)
            return await engine.store.run(
                engine.store.upsert_provider,
                name=name,
                api_base=clean_url,
                model=req.model,
                role=req.role,
                vlm_preset=req.vlm_preset,
                api_key=req.api_key,
                timeout_s=req.timeout_s,
                max_concurrency=req.max_concurrency,
                is_default=req.is_default,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/providers/{name}/default", response_model=ProviderRecord)
    async def set_default_provider(name: str) -> ProviderRecord:
        rec = await engine.store.run(engine.store.set_default_provider, name)
        if rec is None:
            raise HTTPException(status_code=404, detail=f"Provider not found: {name}")
        return rec

    @router.post("/providers/{name}/test", response_model=ProviderProbeResult)
    async def test_provider(name: str) -> ProviderProbeResult:
        prov = await engine.store.run(engine.store.get_provider, name)
        if prov is None:
            raise HTTPException(status_code=404, detail=f"Provider not found: {name}")
        res = await probe_provider_connectivity(
            prov.api_base, prov.api_key, timeout_s=min(15.0, prov.timeout_s)
        )
        return ProviderProbeResult(**res)

    @router.delete("/providers/{name}")
    async def delete_provider(name: str) -> dict[str, bool]:
        ok = await engine.store.run(engine.store.delete_provider, name)
        if not ok:
            raise HTTPException(status_code=404, detail=f"Provider not found: {name}")
        return {"deleted": True}

    @router.post("/auth/session")
    async def create_auth_session(request: Request, req: AuthSessionRequest) -> JSONResponse:
        client_ip = request.client.host if request.client else "unknown"
        now = time.monotonic()
        _prune_auth_maps(now)
        recent = [ts for ts in auth_failures[client_ip] if now - ts < 60.0]
        auth_failures[client_ip] = recent
        if len(recent) >= 10:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Too many failed login attempts; retry after 60 seconds.",
            )
        if expected_token and not secrets.compare_digest(req.token.strip(), expected_token):
            auth_failures[client_ip].append(now)
            raise HTTPException(status_code=401, detail="Invalid API token")
        auth_failures.pop(client_ip, None)
        resp = JSONResponse({"authenticated": True})
        if expected_token:
            sid = secrets.token_urlsafe(32)
            sessions[sid] = now + session_ttl_s
            is_https = (
                request.url.scheme == "https"
                or request.headers.get("x-forwarded-proto", "").lower() == "https"
            )
            resp.set_cookie(
                key="ubt_session",
                value=sid,
                httponly=True,
                samesite="lax",
                secure=is_https,
                path="/api",
                max_age=int(session_ttl_s),
            )
        return resp

    @router.delete("/auth/session")
    async def delete_auth_session(request: Request) -> JSONResponse:
        sid = request.cookies.get("ubt_session", "").strip()
        if sid:
            sessions.pop(sid, None)
        resp = JSONResponse({"authenticated": False})
        resp.delete_cookie(key="ubt_session", path="/api")
        return resp

    @router.get("/system/doctor", response_model=DoctorReport)
    async def system_doctor() -> DoctorReport:
        fast_prov = await engine.store.run(engine.store.get_default_provider, role="fast")
        strong_prov = await engine.store.run(engine.store.get_default_provider, role="strong")
        vision_prov = await engine.store.run(engine.store.get_default_provider, role="vision")
        return await asyncio.to_thread(
            collect_doctor_report,
            cfg,
            fast_provider=fast_prov,
            strong_provider=strong_prov,
            vision_provider=vision_prov,
        )

    # --- Jobs --------------------------------------------------------------

    @router.get("/jobs", response_model=list[JobRecord])
    async def list_jobs(limit: int = 100) -> list[JobRecord]:
        return await engine.store.run(engine.store.list_jobs, limit=max(1, min(limit, 500)))

    @router.post("/jobs", response_model=JobSummary, status_code=status.HTTP_201_CREATED)
    async def create_job(req: CreateJobRequest) -> JobSummary:
        src = _validate_local_source(req.source_path)
        try:
            page_set = parse_pages_spec(req.pages)
            summary = await asyncio.to_thread(
                engine.create_job,
                src,
                target_lang=req.target_lang,
                profile=req.profile,
                pdf_parser=req.pdf_parser,
                pdf_render_mode=req.pdf_render_mode,
                pages=page_set,
                pdf_password=req.pdf_password,
                trial_sections=req.trial_sections,
                section_ids=req.section_ids,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if req.run_llm:
            await engine.store.run(
                engine.store.set_job_status,
                summary.job.job_id,
                "running",
                detail="Running translation worker",
            )
            _schedule_job_background(
                summary.job.job_id,
                dry_run=req.dry_run,
                provider_name=req.provider,
                strong_model=req.strong_model,
                strong_provider=req.strong_provider,
                enable_cascade=req.enable_cascade,
            )
            refreshed = await engine.store.run(engine.store.get_job_summary, summary.job.job_id)
            if refreshed is not None:
                return refreshed
        return summary

    @router.post("/jobs/assess", response_model=AssessResponse)
    async def assess_upload(
        file: Annotated[UploadFile, File()],
        pages: Annotated[str | None, Form()] = None,
        pdf_password: Annotated[str | None, Form()] = None,
    ) -> AssessResponse:
        raw_name = Path(file.filename or "document.md").name
        suffix = Path(raw_name).suffix.lower()
        if suffix not in SUPPORTED_SUFFIXES:
            raise HTTPException(status_code=400, detail=f"Unsupported file extension: {suffix!r}")
        max_bytes = cfg.max_upload_mb * 1024 * 1024
        tmp_dir = cfg.data_dir / "uploads" / f"assess_{uuid.uuid4().hex[:8]}"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = tmp_dir / f"probe{suffix}"
        written = 0
        try:
            with tmp_path.open("wb") as fh:
                while chunk := await file.read(65536):
                    written += len(chunk)
                    if written > max_bytes:
                        raise HTTPException(
                            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                            detail=f"Upload exceeds {cfg.max_upload_mb} MiB limit",
                        )
                    fh.write(chunk)
            if written == 0:
                raise HTTPException(status_code=400, detail="Uploaded file is empty")
            page_set = parse_pages_spec(pages)
            result = await asyncio.to_thread(
                assess_document_file,
                tmp_path,
                filename=raw_name,
                pages=page_set,
                pdf_password=pdf_password or None,
            )
            return AssessResponse(**result)
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            tmp_path.unlink(missing_ok=True)
            with contextlib.suppress(OSError):
                tmp_dir.rmdir()

    @router.post("/jobs/upload", response_model=JobSummary, status_code=status.HTTP_201_CREATED)
    async def upload_job(
        file: Annotated[UploadFile, File()],
        target_lang: Annotated[str, Form()] = "zh",
        profile: Annotated[str, Form()] = "general",
        pdf_parser: Annotated[PdfParserMode, Form()] = "auto",
        pdf_render_mode: Annotated[PdfRenderMode | None, Form()] = None,
        pages: Annotated[str | None, Form()] = None,
        pdf_password: Annotated[str | None, Form()] = None,
        trial_sections: Annotated[int | None, Form()] = None,
        section_ids: Annotated[str | None, Form()] = None,
        provider: Annotated[str | None, Form()] = None,
        strong_model: Annotated[str | None, Form()] = None,
        strong_provider: Annotated[str | None, Form()] = None,
        enable_cascade: Annotated[bool | None, Form()] = None,
        run_llm: Annotated[bool, Form()] = False,
        dry_run: Annotated[bool, Form()] = False,
        glossary_file: Annotated[UploadFile | None, File()] = None,
    ) -> JobSummary:
        raw_name = Path(file.filename or "document.md").name
        suffix = Path(raw_name).suffix.lower()
        if suffix not in SUPPORTED_SUFFIXES:
            raise HTTPException(status_code=400, detail=f"Unsupported file extension: {suffix!r}")
        # Validate optional glossary before persisting upload or creating a job so
        # malformed glossary payloads never leave behind orphaned jobs/files.
        parsed_glossary: list[tuple[str, str, bool, str]] = []
        if glossary_file is not None:
            g_bytes = await _read_bounded_upload(glossary_file, 2 * 1024 * 1024, "Glossary upload")
            try:
                parsed_glossary = parse_glossary_import(
                    g_bytes, glossary_file.filename or "glossary.csv"
                )
            except Exception as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

        safe_stem = _SAFE_FILENAME_RE.sub("_", Path(raw_name).stem).strip("._") or "document"
        upload_dir = cfg.data_dir / "uploads" / uuid.uuid4().hex[:8]
        upload_dir.mkdir(parents=True, exist_ok=True)
        dest = upload_dir / f"{safe_stem}{suffix}"

        max_bytes = cfg.max_upload_mb * 1024 * 1024
        written_bytes = 0
        created_ok = False
        try:
            with dest.open("wb") as out_fh:
                while chunk := await file.read(65536):
                    written_bytes += len(chunk)
                    if written_bytes > max_bytes:
                        raise HTTPException(
                            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                            detail=f"Upload exceeds {cfg.max_upload_mb} MiB limit",
                        )
                    out_fh.write(chunk)
            if written_bytes == 0:
                raise HTTPException(status_code=400, detail="Uploaded file is empty")

            page_set = parse_pages_spec(pages)
            parsed_sec_ids = (
                [s.strip() for s in section_ids.split(",") if s.strip()] if section_ids else None
            )
            summary = await asyncio.to_thread(
                engine.create_job,
                dest,
                target_lang=target_lang,
                profile=profile,
                pdf_parser=pdf_parser,
                pdf_render_mode=pdf_render_mode,
                pages=page_set,
                pdf_password=pdf_password or None,
                trial_sections=trial_sections,
                section_ids=parsed_sec_ids,
            )
            created_ok = True
            if parsed_glossary:
                await engine.store.run(
                    engine.store.upsert_glossary_terms_batch,
                    summary.job.job_id,
                    parsed_glossary,
                )
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            if not created_ok:
                shutil.rmtree(upload_dir, ignore_errors=True)
        if run_llm:
            await engine.store.run(
                engine.store.set_job_status,
                summary.job.job_id,
                "running",
                detail="Running translation worker",
            )
            _schedule_job_background(
                summary.job.job_id,
                dry_run=dry_run,
                provider_name=provider or None,
                strong_model=strong_model or None,
                strong_provider=strong_provider or None,
                enable_cascade=enable_cascade,
            )
            refreshed = await engine.store.run(engine.store.get_job_summary, summary.job.job_id)
            if refreshed is not None:
                return refreshed
        return summary

    @router.get("/jobs/{job_id}", response_model=JobSummary)
    async def get_job(job_id: str) -> JobSummary:
        _validate_job_id(job_id)
        summary = await engine.store.run(engine.store.get_job_summary, job_id)
        if summary is None:
            raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
        return summary

    @router.delete("/jobs/{job_id}")
    async def delete_job(job_id: str) -> dict[str, bool]:
        _validate_job_id(job_id)
        task = active_tasks.pop(job_id, None)
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(TimeoutError, asyncio.CancelledError, Exception):
                await asyncio.wait_for(asyncio.shield(task), timeout=5.0)
        deleted = await engine.store.run(engine.delete_job, job_id)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
        return {"deleted": True}

    @router.post("/jobs/{job_id}/pause")
    async def pause_job(job_id: str) -> dict[str, str]:
        _validate_job_id(job_id)
        job = await engine.store.run(engine.store.get_job, job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
        task = active_tasks.pop(job_id, None)
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(TimeoutError, asyncio.CancelledError, Exception):
                await asyncio.wait_for(asyncio.shield(task), timeout=5.0)
        await engine.store.run(engine.store.pause_job, job_id, detail="Paused via API")
        return {"job_id": job_id, "status": "paused"}

    @router.post("/jobs/{job_id}/cancel")
    async def cancel_job(job_id: str) -> dict[str, str]:
        _validate_job_id(job_id)
        job = await engine.store.run(engine.store.get_job, job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
        task = active_tasks.pop(job_id, None)
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(TimeoutError, asyncio.CancelledError, Exception):
                await asyncio.wait_for(asyncio.shield(task), timeout=5.0)
        await engine.store.run(
            engine.store.set_job_status, job_id, "cancelled", detail="Cancelled via API"
        )
        return {"job_id": job_id, "status": "cancelled"}

    @router.post("/jobs/{job_id}/run")
    async def run_job(
        job_id: str,
        dry_run: bool = False,
        provider: str | None = None,
        repair_flagged: bool = False,
        strong_model: str | None = None,
        strong_provider: str | None = None,
        enable_cascade: bool | None = None,
    ) -> dict[str, Any]:
        _validate_job_id(job_id)
        job = await engine.store.run(engine.store.get_job, job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
        existing = active_tasks.get(job_id)
        if existing is not None and not existing.done():
            return {"job_id": job_id, "status": "running", "already_running": True}
        detail = (
            "Repairing flagged blocks individually"
            if repair_flagged
            else "Resumed translation worker"
            if job.status == "paused"
            else "Running translation worker"
        )
        await engine.store.run(engine.store.set_job_status, job_id, "running", detail=detail)
        started = _schedule_job_background(
            job_id,
            dry_run=dry_run,
            provider_name=provider,
            repair_flagged=repair_flagged,
            strong_model=strong_model,
            strong_provider=strong_provider,
            enable_cascade=enable_cascade,
        )
        return {
            "job_id": job_id,
            "status": "running",
            "already_running": not started,
        }

    @router.post("/jobs/{job_id}/cascade", response_model=CascadeReport)
    async def cascade_polish_job(
        job_id: str, req: CascadePolishRequest | None = None
    ) -> CascadeReport:
        _validate_job_id(job_id)
        body = req or CascadePolishRequest()
        job = await engine.store.run(engine.store.get_job, job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
        if body.dry_run:
            strong_client: Any = MockLlmClient(job.target_lang)
            strong_conc = 1
            strong_name = body.strong_model or cfg.strong_model or "mock-strong"
        else:
            resolved = await engine.store.run(
                engine.resolve_strong_llm_client,
                target_lang=job.target_lang,
                dry_run=False,
                strong_provider_name=body.strong_provider,
                strong_model=body.strong_model,
            )
            if resolved is None:
                raise HTTPException(
                    status_code=400,
                    detail="No strong model configured (pass strong_model, strong_provider, or set UBT_STRONG_MODEL)",
                )
            strong_client, strong_conc, strong_name = resolved
        try:
            return await engine.run_cascade_polish(
                job_id,
                strong_client=strong_client,
                strong_model_name=strong_name,
                concurrency=strong_conc,
                qe_threshold=body.qe_threshold,
                max_fraction=body.max_fraction,
            )
        finally:
            if isinstance(strong_client, OpenAICompatibleClient):
                await strong_client.aclose()

    @router.post("/jobs/{job_id}/expand-scope", response_model=ExpandScopeResponse)
    async def expand_job_scope(
        job_id: str, req: ExpandScopeRequest | None = None
    ) -> ExpandScopeResponse:
        _validate_job_id(job_id)
        body = req or ExpandScopeRequest()
        try:
            res = await engine.store.run(
                engine.expand_job_scope,
                job_id,
                section_ids=body.section_ids,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        started = False
        if body.execute and res["scheduled_work_units"] > 0:
            existing = active_tasks.get(job_id)
            if existing is None or existing.done():
                await engine.store.run(
                    engine.store.set_job_status,
                    job_id,
                    "running",
                    detail=f"Expanded scope (+{len(res['added_sections'])} section(s))",
                )
                started = _schedule_job_background(
                    job_id,
                    dry_run=body.dry_run,
                    provider_name=body.provider,
                    strong_model=body.strong_model,
                    strong_provider=body.strong_provider,
                    enable_cascade=body.enable_cascade,
                )
        return ExpandScopeResponse(**res, started=started)

    @router.get("/jobs/{job_id}/stale", response_model=IncrementalRecompilePlan)
    async def inspect_stale_job_blocks(job_id: str) -> IncrementalRecompilePlan:
        _validate_job_id(job_id)
        try:
            return await engine.store.run(engine.inspect_stale_blocks, job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.post("/jobs/{job_id}/recompile", response_model=IncrementalRecompilePlan)
    async def recompile_stale_job_blocks(
        job_id: str, req: RecompileRequest | None = None
    ) -> IncrementalRecompilePlan:
        _validate_job_id(job_id)
        body = req or RecompileRequest()
        try:
            plan = await engine.store.run(
                engine.plan_incremental_recompile,
                job_id,
                block_ids=body.block_ids,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        if body.execute and plan.scheduled_work_units > 0:
            existing = active_tasks.get(job_id)
            if existing is None or existing.done():
                await engine.store.run(
                    engine.store.set_job_status,
                    job_id,
                    "running",
                    detail=f"Incremental recompile ({plan.stale_blocks} stale block(s))",
                )
                _schedule_job_background(
                    job_id,
                    dry_run=body.dry_run,
                    provider_name=body.provider,
                    strong_model=body.strong_model,
                    strong_provider=body.strong_provider,
                    enable_cascade=body.enable_cascade,
                )
        return plan

    @router.get("/jobs/{job_id}/events")
    async def stream_job_events(
        request: Request,
        job_id: str,
        after_seq: int = Query(default=0, ge=0),
    ) -> StreamingResponse:
        _validate_job_id(job_id)
        job = await engine.store.run(engine.store.get_job, job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")

        last_id_hdr = request.headers.get("last-event-id", "").strip()
        cursor = after_seq
        if cursor == 0 and last_id_hdr.isdigit():
            cursor = int(last_id_hdr)

        async def _gen() -> AsyncIterator[str]:
            nonlocal cursor
            last_ping = time.monotonic()
            loop = asyncio.get_running_loop()
            wake_event = asyncio.Event()
            sub = (loop, wake_event)
            batch_limit = 200
            with waiters_lock:
                event_waiters[job_id].add(sub)
            try:
                while True:
                    wake_event.clear()
                    # Drain all available events in batches before checking terminal status
                    # so reconnect/catch-up never silently drops events beyond 200.
                    while True:
                        events = await engine.store.run(
                            engine.store.list_events,
                            job_id,
                            after_seq=cursor,
                            limit=batch_limit,
                        )
                        for ev in events:
                            cursor = max(cursor, ev.seq)
                            yield (
                                f"id: {ev.seq}\n"
                                f"event: {ev.kind}\n"
                                f"data: {json.dumps(ev.model_dump(mode='json'), ensure_ascii=False)}\n\n"
                            )
                            last_ping = time.monotonic()
                        if len(events) < batch_limit:
                            break
                        if await request.is_disconnected():
                            return

                    cur_job = await engine.store.run(engine.store.get_job, job_id)
                    if cur_job is None or cur_job.status != "running":
                        end_payload = json.dumps(
                            {"job_id": job_id, "status": cur_job.status if cur_job else "deleted"}
                        )
                        yield f"event: stream_end\ndata: {end_payload}\n\n"
                        return

                    if await request.is_disconnected():
                        return

                    if time.monotonic() - last_ping >= 15.0:
                        yield ": keepalive\n\n"
                        last_ping = time.monotonic()

                    with contextlib.suppress(TimeoutError):
                        await asyncio.wait_for(wake_event.wait(), timeout=2.0)
            finally:
                with waiters_lock:
                    bucket = event_waiters.get(job_id)
                    if bucket is not None:
                        bucket.discard(sub)
                        if not bucket:
                            event_waiters.pop(job_id, None)

        return StreamingResponse(
            _gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    # --- Blocks & Issues ---------------------------------------------------

    @router.get("/jobs/{job_id}/blocks", response_model=list[BlockRecord])
    async def list_blocks(
        job_id: str,
        status_filter: BlockState | None = None,
        sort_by: Literal["seq", "risk"] = "seq",
    ) -> list[BlockRecord]:
        _validate_job_id(job_id)
        job = await engine.store.run(engine.store.get_job, job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
        records = await engine.store.run(
            engine.store.list_blocks,
            job_id,
            status=status_filter,
            sort_by=sort_by,
        )
        doc = await engine.store.run(engine.store.get_document, job_id)
        if doc is None:
            return records
        page_by_block = {
            b.block_id: b.anchor.page
            for b in doc.blocks
            if b.anchor is not None and b.anchor.page is not None
        }
        return [
            r.model_copy(update={"page": page_by_block.get(r.block_id)})
            if r.block_id in page_by_block
            else r
            for r in records
        ]

    @router.get("/jobs/{job_id}/pages/{page_num}/image")
    async def source_page_image(job_id: str, page_num: int, dpi: int = 144) -> Response:
        _validate_job_id(job_id)
        job = await engine.store.run(engine.store.get_job, job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
        if job.source_format.lower() != "pdf":
            raise HTTPException(
                status_code=400, detail="Source page preview is only available for PDF jobs"
            )
        src_path = Path(job.source_path).expanduser().resolve()
        if not any(src_path.is_relative_to(root) for root in _allowed_source_roots()):
            raise HTTPException(status_code=403, detail="Source PDF is outside allowed directories")
        if not src_path.is_file():
            raise HTTPException(status_code=404, detail="Source PDF no longer available on disk")
        try:
            png_bytes = await asyncio.to_thread(render_pdf_page_png, src_path, page_num, dpi=dpi)
        except IndexError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=500, detail=f"Failed to render PDF page: {exc}"
            ) from exc
        return Response(
            content=png_bytes,
            media_type="image/png",
            headers={
                "X-Content-Type-Options": "nosniff",
                "Cache-Control": "private, max-age=300",
            },
        )

    @router.get("/jobs/{job_id}/pages/{page_num}/preview-pdf")
    async def get_page_preview_pdf(
        job_id: str,
        page_num: int,
        layout: LayoutVariant | None = None,
    ) -> FileResponse:
        _validate_job_id(job_id)
        if page_num < 1 or page_num > 50000:
            raise HTTPException(status_code=400, detail="Invalid page number")
        try:
            pdf_path = await asyncio.to_thread(
                engine.render_page_preview_pdf,
                job_id,
                page_num,
                layout=layout,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=500, detail=f"Failed to compile single-page PDF preview: {exc}"
            ) from exc
        return FileResponse(
            path=str(pdf_path),
            media_type="application/pdf",
            content_disposition_type="inline",
            headers={
                "X-Content-Type-Options": "nosniff",
                "Cache-Control": "no-store",
                "Content-Security-Policy": "frame-ancestors 'self'",
            },
        )

    @router.patch("/jobs/{job_id}/blocks/{block_id}", response_model=BlockEditResult)
    async def edit_block(job_id: str, block_id: str, req: EditBlockRequest) -> BlockEditResult:
        _validate_job_id(job_id)
        try:
            return await engine.store.run(engine.edit_block, job_id, block_id, req.translated_text)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.post("/jobs/{job_id}/blocks/{block_id}/refine", response_model=BlockRefineResult)
    async def refine_block(
        job_id: str, block_id: str, req: RefineBlockRequest | None = None
    ) -> BlockRefineResult:
        _validate_job_id(job_id)
        body = req or RefineBlockRequest()
        job = await engine.store.run(engine.store.get_job, job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
        client, _ = await engine.store.run(
            engine.resolve_llm_client,
            target_lang=job.target_lang,
            dry_run=body.dry_run,
            provider_name=body.provider,
        )
        try:
            return await engine.refine_block(job_id, block_id, llm_client=client, apply=body.apply)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            if isinstance(client, OpenAICompatibleClient):
                await client.aclose()

    @router.get("/jobs/{job_id}/qe", response_model=QeSummary)
    async def get_qe_summary(job_id: str) -> QeSummary:
        _validate_job_id(job_id)
        job = await engine.store.run(engine.store.get_job, job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
        return await engine.store.run(engine.store.get_qe_summary, job_id)

    @router.get("/jobs/{job_id}/qe/scores", response_model=list[QeScoreRecord])
    async def list_qe_scores(
        job_id: str,
        min_risk: float | None = None,
        limit: int = 200,
    ) -> list[QeScoreRecord]:
        _validate_job_id(job_id)
        job = await engine.store.run(engine.store.get_job, job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
        return await engine.store.run(
            engine.store.list_qe_scores,
            job_id,
            sort_by_risk=True,
            min_risk=min_risk,
            limit=max(1, min(limit, 1000)),
        )

    @router.post("/jobs/{job_id}/qe/score", response_model=QeSummary)
    async def score_job_qe(job_id: str, req: ScoreQeRequest | None = None) -> QeSummary:
        _validate_job_id(job_id)
        body = req or ScoreQeRequest()
        job = await engine.store.run(engine.store.get_job, job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
        client: Any | None = None
        if body.backend in {"llm_critique", "hybrid"}:
            client, _ = await engine.store.run(
                engine.resolve_llm_client,
                target_lang=job.target_lang,
                dry_run=body.dry_run,
                provider_name=body.provider,
            )
        try:
            return await engine.score_job_qe(
                job_id,
                backend=body.backend,
                model_name=body.model_name,
                llm_client=client,
                critique_top_k=body.critique_top_k,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        finally:
            if isinstance(client, OpenAICompatibleClient):
                await client.aclose()

    @router.get("/jobs/{job_id}/issues", response_model=list[GateResultRecord])
    async def list_issues(job_id: str) -> list[GateResultRecord]:
        _validate_job_id(job_id)
        job = await engine.store.run(engine.store.get_job, job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
        return await engine.store.run(engine.store.list_gate_results, job_id, only_failed=True)

    @router.get("/jobs/{job_id}/glossary-candidates", response_model=list[GlossaryCandidate])
    async def list_glossary_candidates(
        job_id: str,
        limit: int = Query(default=30, ge=1, le=100),
        min_occurrences: int = Query(default=2, ge=1, le=50),
    ) -> list[GlossaryCandidate]:
        _validate_job_id(job_id)
        try:
            return await engine.store.run(
                engine.suggest_glossary_candidates,
                job_id,
                limit=limit,
                min_occurrences=min_occurrences,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    # --- Book Memory (Whole-Book Brief, Chapters & Shared Entity Ledger) ---

    @router.get("/jobs/{job_id}/memory", response_model=BookMemoryRecord)
    async def get_book_memory(job_id: str) -> BookMemoryRecord:
        _validate_job_id(job_id)
        try:
            return await engine.store.run(engine.get_book_memory, job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.put("/jobs/{job_id}/memory", response_model=BookMemoryRecord)
    async def update_book_memory(job_id: str, req: UpdateBookMemoryRequest) -> BookMemoryRecord:
        _validate_job_id(job_id)
        try:
            return await engine.store.run(
                engine.update_book_memory,
                job_id,
                book_summary=req.book_summary,
                style_guide=req.style_guide,
                chapters=req.chapters,
                entities=req.entities,
                source="agent",
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.post("/jobs/{job_id}/memory/entities", response_model=BookMemoryRecord)
    async def upsert_book_memory_entities(
        job_id: str, req: UpsertEntitiesRequest
    ) -> BookMemoryRecord:
        _validate_job_id(job_id)
        try:
            return await engine.store.run(
                engine.upsert_book_memory_entities,
                job_id,
                req.entities,
                override_locked=req.override_locked,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.post("/jobs/{job_id}/memory/prescan", response_model=BookMemoryRecord)
    async def prescan_book_memory(
        job_id: str, req: PrescanBookMemoryRequest | None = None
    ) -> BookMemoryRecord:
        _validate_job_id(job_id)
        body = req or PrescanBookMemoryRequest()
        job = await engine.store.run(engine.store.get_job, job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
        client, _ = await engine.store.run(
            engine.resolve_llm_client,
            target_lang=job.target_lang,
            dry_run=body.dry_run,
            provider_name=body.provider,
        )
        try:
            return await engine.prescan_book_memory(job_id, llm_client=client, force=body.force)
        finally:
            if isinstance(client, OpenAICompatibleClient):
                await client.aclose()

    # --- Unified WorkUnit Endpoints ----------------------------------------

    @router.post("/jobs/{job_id}/work/claim", response_model=ClaimWorkResponse)
    async def claim_work(job_id: str, req: ClaimWorkRequest) -> ClaimWorkResponse:
        _validate_job_id(job_id)
        try:
            pkgs = await engine.store.run(
                engine.claim_work,
                job_id,
                worker_id=req.worker_id,
                limit=req.limit,
                lease_seconds=req.lease_seconds,
            )
            return ClaimWorkResponse(job_id=job_id, packages=pkgs)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.post("/jobs/{job_id}/work/submit", response_model=SubmitWorkResult)
    async def submit_work(job_id: str, req: SubmitWorkRequest) -> SubmitWorkResult:
        _validate_job_id(job_id)
        try:
            return await engine.store.run(
                engine.submit_work,
                job_id,
                work_unit_id=req.work_unit_id,
                claim_token=req.claim_token,
                translations=req.translations,
                discovered_entities=req.discovered_entities,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

    # --- Export & Artifacts ------------------------------------------------

    @router.post("/jobs/{job_id}/export", response_model=ExportResult)
    async def export_job(job_id: str, req: ExportJobRequest) -> ExportResult:
        _validate_job_id(job_id)
        try:
            return await asyncio.to_thread(
                engine.verify_and_export,
                job_id,
                export_format=req.export_format,
                layout=req.layout,
                allow_issues=req.allow_issues,
                font_family=req.font_family,
                fallback_to_reflow=req.fallback_to_reflow,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except DocumentParseError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @router.get("/jobs/{job_id}/artifacts", response_model=list[ArtifactRecord])
    async def list_artifacts(job_id: str) -> list[ArtifactRecord]:
        _validate_job_id(job_id)
        job = await engine.store.run(engine.store.get_job, job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
        return await engine.store.run(engine.store.list_artifacts, job_id)

    @router.get("/jobs/{job_id}/artifacts/{artifact_id}")
    async def download_artifact(
        job_id: str, artifact_id: str, inline: bool = False
    ) -> FileResponse:
        _validate_job_id(job_id)
        arts = await engine.store.run(engine.store.list_artifacts, job_id)
        art = next((a for a in arts if a.artifact_id == artifact_id), None)
        if art is None:
            raise HTTPException(status_code=404, detail=f"Artifact not found: {artifact_id}")
        art_path = Path(art.path).resolve()
        allowed_dir = cfg.artifacts_dir(job_id).resolve()
        try:
            art_path.relative_to(allowed_dir)
        except ValueError as exc:
            raise HTTPException(
                status_code=403, detail="Artifact path outside job directory"
            ) from exc
        if not art_path.is_file():
            raise HTTPException(status_code=404, detail="Artifact file missing on disk")
        if inline:
            csp = "frame-ancestors 'self'" if art.format.lower() == "pdf" else "sandbox"
            return FileResponse(
                path=str(art_path),
                content_disposition_type="inline",
                headers={
                    "X-Content-Type-Options": "nosniff",
                    "Content-Security-Policy": csp,
                },
            )
        return FileResponse(
            path=str(art_path),
            filename=art_path.name,
            headers={"X-Content-Type-Options": "nosniff"},
        )

    # --- Glossaries --------------------------------------------------------

    @router.get("/glossaries", response_model=list[GlossaryTerm])
    async def list_glossaries(scope: str | None = None) -> list[GlossaryTerm]:
        return await engine.store.run(engine.store.list_glossary_terms, scope=scope)

    @router.post("/glossaries", response_model=GlossaryTerm, status_code=status.HTTP_201_CREATED)
    async def upsert_glossary(req: UpsertGlossaryRequest) -> GlossaryTerm:
        if not req.source_term.strip() or not req.target_term.strip():
            raise HTTPException(status_code=400, detail="source_term and target_term are required")
        return await engine.store.run(
            engine.store.upsert_glossary_term,
            scope=req.scope,
            source_term=req.source_term,
            target_term=req.target_term,
            strict=req.strict,
            notes=req.notes,
        )

    @router.delete("/glossaries/{term_id}")
    async def delete_glossary(term_id: int) -> dict[str, bool]:
        ok = await engine.store.run(engine.store.delete_glossary_term, term_id)
        if not ok:
            raise HTTPException(status_code=404, detail=f"Glossary term {term_id} not found")
        return {"deleted": True}

    @router.post("/glossaries/import")
    async def import_glossary(
        file: Annotated[UploadFile, File()],
        scope: Annotated[str, Form()] = "global",
    ) -> dict[str, int]:
        raw = await _read_bounded_upload(file, 5 * 1024 * 1024, "Glossary import")
        try:
            parsed = parse_glossary_import(raw, file.filename or "glossary.csv")
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        imported = await engine.store.run(
            engine.store.upsert_glossary_terms_batch,
            scope,
            parsed,
        )
        return {"imported": imported}

    @router.get("/glossaries/export")
    async def export_glossary(scope: str | None = None) -> Response:
        terms = await engine.store.run(engine.store.list_glossary_terms, scope=scope)
        payload = json.dumps(
            [t.model_dump(mode="json") for t in terms], ensure_ascii=False, indent=2
        )
        return Response(
            content=payload.encode("utf-8"),
            media_type="application/json",
            headers={
                "Content-Disposition": 'attachment; filename="ubt_glossary.json"',
                "X-Content-Type-Options": "nosniff",
            },
        )

    # --- Translation Memory ------------------------------------------------

    @router.get("/tm", response_model=list[TmEntry])
    async def list_tm(
        q: str | None = None,
        limit: int = Query(default=200, ge=1, le=500),
    ) -> list[TmEntry]:
        return await engine.store.run(engine.store.list_tm_entries, query=q, limit=limit)

    @router.delete("/tm/{tm_id}")
    async def delete_tm(tm_id: int) -> dict[str, bool]:
        ok = await engine.store.run(engine.store.delete_tm_entry, tm_id)
        if not ok:
            raise HTTPException(status_code=404, detail=f"TM entry {tm_id} not found")
        return {"deleted": True}

    @router.post("/tm/import")
    async def import_tm(
        file: Annotated[UploadFile, File()],
        source_lang: Annotated[str, Form()] = "en",
        target_lang: Annotated[str, Form()] = "zh",
    ) -> dict[str, int]:
        raw = await _read_bounded_upload(file, 10 * 1024 * 1024, "TM import")
        try:
            parsed = parse_tm_import(
                raw,
                file.filename or "tm.json",
                default_source_lang=source_lang,
                default_target_lang=target_lang,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        imported = await engine.store.run(engine.store.put_tm_entries_batch, parsed)
        return {"imported": imported}

    @router.get("/tm/export")
    async def export_tm(q: str | None = None) -> Response:
        entries = await engine.store.run(engine.store.list_tm_entries, query=q, limit=5000)
        payload = json.dumps(
            [e.model_dump(mode="json") for e in entries], ensure_ascii=False, indent=2
        )
        return Response(
            content=payload.encode("utf-8"),
            media_type="application/json",
            headers={
                "Content-Disposition": 'attachment; filename="ubt_tm.json"',
                "X-Content-Type-Options": "nosniff",
            },
        )

    @router.post("/tm/evict")
    async def evict_tm(req: BulkEvictTmRequest) -> dict[str, int]:
        deleted = await engine.store.run(
            engine.store.bulk_evict_tm, query=req.query, target_lang=req.target_lang
        )
        return {"deleted": deleted}

    app.include_router(router)

    # Serve prebuilt Web Console bundle (packaged wheel `ubt/api/static` first,
    # then automatic fallback to local source checkout `web/dist`, else onboarding HTML).
    static_dir = _resolve_console_static_dir()
    if static_dir is not None:
        index_html = static_dir / "index.html"
        assets_dir = static_dir / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="console-assets")

        _spa_roots = frozenset({"", "wizard", "jobs", "assets", "system"})

        @app.get("/{full_path:path}", include_in_schema=False)
        async def spa_fallback(full_path: str) -> FileResponse:
            if full_path.startswith("api/"):
                raise HTTPException(status_code=404, detail="API endpoint not found")
            sec_headers = {
                "X-Content-Type-Options": "nosniff",
                "X-Frame-Options": "DENY",
            }
            candidate = (static_dir / full_path).resolve()
            if full_path and candidate.is_relative_to(static_dir.resolve()) and candidate.is_file():
                return FileResponse(str(candidate), headers=sec_headers)
            top_segment = full_path.strip("/").split("/", 1)[0]
            if top_segment not in _spa_roots:
                raise HTTPException(status_code=404, detail="Not found")
            return FileResponse(str(index_html), headers=sec_headers)
    else:

        @app.get("/", include_in_schema=False)
        async def console_not_built() -> HTMLResponse:
            html = (
                "<!doctype html><html lang='en'><head><meta charset='utf-8'/>"
                "<title>Universal Book Translator — Console Not Built</title>"
                "<style>body{font-family:system-ui,-apple-system,sans-serif;max-width:640px;"
                "margin:4rem auto;padding:0 1.5rem;line-height:1.6;color:#111;background:#fafafa}"
                "code,pre{font-family:ui-monospace,monospace;background:#eee;padding:.15rem .35rem;"
                "border-radius:4px}pre{padding:.85rem 1rem;overflow:auto}</style></head><body>"
                "<h1>Universal Book Translator API is running</h1>"
                "<p>The Web Console assets (<code>web/dist</code>) have not been built yet.</p>"
                "<pre>cd web &amp;&amp; bun install &amp;&amp; bun run build</pre>"
                "<p>Then reload this page, or explore the REST API directly at "
                "<a href='/docs'>/docs</a> and <a href='/api/system/doctor'>/api/system/doctor</a>.</p>"
                "</body></html>"
            )
            return HTMLResponse(
                content=html,
                status_code=200,
                headers={"X-Content-Type-Options": "nosniff", "X-Frame-Options": "DENY"},
            )

    return app


def _resolve_console_static_dir() -> Path | None:
    """Resolve compiled SPA directory (packaged ``ubt/api/static`` first, else ``web/dist``)."""
    pkg_static = Path(__file__).parent / "static"
    if pkg_static.is_dir() and (pkg_static / "index.html").is_file():
        return pkg_static
    dev_dist = Path(__file__).resolve().parents[2] / "web" / "dist"
    if dev_dist.is_dir() and (dev_dist / "index.html").is_file():
        return dev_dist
    return None


def run_server(
    *,
    host: str | None = None,
    port: int | None = None,
    auth_token: str | None = None,
    reload: bool = False,
) -> None:
    """Start the UBT uvicorn server with Security-by-Default host/token enforcement."""
    cfg = Settings()
    resolved_host = host or cfg.api_host
    resolved_port = port or cfg.api_port
    resolved_token = auth_token or (cfg.api_token.get_secret_value() if cfg.api_token else None)
    assert_safe_bind(resolved_host, resolved_token)
    if reload:
        if auth_token:
            os.environ["UBT_API_TOKEN"] = auth_token
        pkg_dir = str(Path(__file__).resolve().parents[1])
        uvicorn.run(
            "ubt.api.app:create_app",
            factory=True,
            host=resolved_host,
            port=resolved_port,
            reload=True,
            reload_dirs=[pkg_dir],
        )
        return
    if auth_token:
        from pydantic import SecretStr

        cfg = cfg.model_copy(update={"api_token": SecretStr(auth_token)})
    uvicorn.run(create_app(cfg), host=resolved_host, port=resolved_port)


__all__ = [
    "DoctorCheckItem",
    "DoctorReport",
    "assert_safe_bind",
    "collect_doctor_report",
    "create_app",
    "run_server",
]
