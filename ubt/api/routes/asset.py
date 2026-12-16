"""The asset surface: glossary and translation-memory CRUD, model profiles."""

from __future__ import annotations

import asyncio
import re
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

from fastapi import Cookie, FastAPI, File, Header, HTTPException, UploadFile, status
from fastapi.responses import JSONResponse

from ubt.api.assets import (
    GlossaryFormatError,
    GlossaryImportRequest,
    TMImportError,
    add_glossary_term,
    detect_glossary_conflicts,
    evict_matching_tm_entries,
    evict_tm_entries,
    import_glossary_entries,
    import_tm_entries,
    list_tm_entries,
    parse_glossary_payload,
    parse_tm_payload,
    read_glossary_terms,
    remove_glossary_term,
)
from ubt.api.config_source import ensure_shared_glossary_file
from ubt.api.models import (
    GlossaryConflictsResponse,
    GlossaryDeleteResponse,
    GlossaryResponse,
    GlossaryTermRequest,
    TMBulkEvictRequest,
    TMevictRequest,
    TMImportRequest,
    TMListResponse,
)
from ubt.api.routes.shared import UNPROCESSABLE_ENTITY
from ubt.api.scope import ApiScope
from ubt.api.security import resolve_secure_path, verify_api_key
from ubt.core.fs_perms import ensure_private_dir
from ubt.core.memory.tm import TMEvictScopeChangedError
from ubt.core.router import ModelProfile, get_default_registry


def register_asset_routes(api_app: FastAPI, scope: ApiScope) -> None:
    """Routes for the asset surface."""
    app_config = scope.config
    _tenant_allows = scope.tenant_allows
    _tenant_allows_async = scope.tenant_allows_async
    _artifact_path = scope.artifact_path
    _artifact_path_async = scope.artifact_path_async
    _primary_output_file = scope.primary_output_file
    _job_db_path = scope.job_db_path
    _job_is_running = scope.job_is_running
    _read_job_blocks = scope.read_job_blocks
    _managed_dir = scope.managed_dir

    def _resolved_glossary_path() -> Path:
        # ``scope.config`` is the live ConfigSource view. The boot snapshot is
        # deliberately stale after the console creates a glossary.
        current = scope.config
        configured = current.glossary_path
        if configured is None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=(
                    "No glossary file is configured. Set glossary_path in ubt.toml "
                    "or pass --glossary."
                ),
            )
        return resolve_secure_path(configured, must_exist=True, config=current)

    def _enable_shared_glossary() -> Path:
        """Create and activate the console-managed glossary, then reload config."""
        before = scope.config
        path = ensure_shared_glossary_file(before)
        if scope.source is not None:
            scope.source.invalidate()
        current = scope.config
        if current.glossary_path is None:
            raise ValueError(
                "The glossary was created but ubt.toml did not reload its glossary_path. "
                "Check UBT_GLOSSARY_PATH and the server logs."
            )
        return resolve_secure_path(path, must_exist=True, config=current)

    def _tm_path() -> Path:
        return app_config.db_dir / "tm.sqlite"

    @api_app.get(
        "/api/v1/model-profiles",
        response_model=list[ModelProfile],
        tags=["Model Profiles"],
    )
    @api_app.get(
        "/model-profiles",
        response_model=list[ModelProfile],
        tags=["Model Profiles"],
        include_in_schema=False,
    )
    async def list_model_profiles() -> list[ModelProfile]:
        """List all currently registered model capability profiles."""
        return get_default_registry().list_profiles()

    @api_app.post(
        "/api/v1/model-profiles",
        response_model=ModelProfile,
        tags=["Model Profiles"],
    )
    @api_app.post(
        "/model-profiles",
        response_model=ModelProfile,
        tags=["Model Profiles"],
        include_in_schema=False,
    )
    async def register_model_profile(
        profile: ModelProfile,
        x_api_key: str | None = Header(default=None),
        ubt_session: str | None = Cookie(default=None),
    ) -> ModelProfile:
        """Register a custom model capability profile (built-in profiles cannot be overridden)."""
        verify_api_key(x_api_key, ubt_session=ubt_session, _config=app_config)
        try:
            get_default_registry().register(profile, override=False)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=str(exc),
            ) from exc
        return profile

    @api_app.get("/assets/glossary", response_model=GlossaryResponse, tags=["Assets"])
    async def get_glossary() -> JSONResponse:
        path = _resolved_glossary_path()
        try:
            terms = await asyncio.to_thread(read_glossary_terms, path)
        except GlossaryFormatError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        return JSONResponse({"path": path.name, "terms": terms})

    @api_app.post("/assets/glossary/enable", response_model=GlossaryResponse, tags=["Assets"])
    async def enable_glossary() -> JSONResponse:
        """Enable the shared glossary without requiring a hand-edited config."""
        try:
            path = await asyncio.to_thread(_enable_shared_glossary)
            terms = await asyncio.to_thread(read_glossary_terms, path)
        except GlossaryFormatError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        except (OSError, ValueError) as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
        return JSONResponse({"path": path.name, "terms": terms})

    @api_app.post("/assets/glossary", response_model=GlossaryResponse, tags=["Assets"])
    async def upsert_glossary_term(req: GlossaryTermRequest) -> JSONResponse:
        if not req.target.strip():
            raise HTTPException(
                status_code=UNPROCESSABLE_ENTITY,
                detail="target is required when adding a term",
            )
        path = _resolved_glossary_path()
        try:
            await asyncio.to_thread(add_glossary_term, path, req.source, req.target)
            terms = await asyncio.to_thread(read_glossary_terms, path)
        except GlossaryFormatError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        return JSONResponse({"path": path.name, "terms": terms})

    @api_app.delete("/assets/glossary", response_model=GlossaryDeleteResponse, tags=["Assets"])
    async def delete_glossary_term(source: str) -> JSONResponse:
        path = _resolved_glossary_path()
        try:
            removed = await asyncio.to_thread(remove_glossary_term, path, source)
            terms = await asyncio.to_thread(read_glossary_terms, path)
        except GlossaryFormatError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        return JSONResponse({"path": path.name, "removed": removed, "terms": terms})

    @api_app.get(
        "/assets/glossary/conflicts",
        response_model=GlossaryConflictsResponse,
        tags=["Assets"],
    )
    async def get_glossary_conflicts() -> JSONResponse:
        """Sources configured with more than one target rendering."""
        path = _resolved_glossary_path()
        try:
            terms = await asyncio.to_thread(read_glossary_terms, path)
        except GlossaryFormatError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        return JSONResponse({"conflicts": detect_glossary_conflicts(terms)})

    @api_app.post("/assets/glossary/import", tags=["Assets"])
    async def import_glossary(req: GlossaryImportRequest) -> JSONResponse:
        """Bulk-import CSV/TSV/JSON pairs into the configured glossary file.

        Mirrors the TM import: parsing is strict, so a malformed payload is a
        422 rather than a silent partial import, and the file's existing format
        is preserved row-for-row. Pairs with an empty side are skipped.
        """
        path = _resolved_glossary_path()
        try:
            pairs = await asyncio.to_thread(parse_glossary_payload, req.content, req.format)
            imported = await asyncio.to_thread(import_glossary_entries, path, pairs)
        except GlossaryFormatError as exc:
            raise HTTPException(status_code=UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
        return JSONResponse({"parsed": len(pairs), "imported": imported})

    @api_app.post("/assets/glossary/upload", tags=["Assets"])
    async def upload_glossary_file(
        file: Annotated[UploadFile, File()],
    ) -> JSONResponse:
        """Stage a per-book glossary; returns the path a job submit accepts.

        The console cannot send a filesystem path (browsers do not expose one),
        and asking the operator to type a server-side path was a CLI reflex
        wearing a web form. This stages the bytes the same way ``/jobs/upload``
        stages source documents — timestamped, collision-free, inside the
        managed uploads dir — and the returned ``path`` goes into the job's
        ``glossary`` field untouched.
        """
        original_name = Path(file.filename or "").name.strip()
        if not original_name:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Missing file name",
            )
        suffix = Path(original_name).suffix.lower()
        if suffix not in (".csv", ".tsv", ".json"):
            raise HTTPException(
                status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                detail="Unsupported glossary format. Supported: .csv, .tsv, .json.",
            )
        # A terminology table beyond 10 MB is not a glossary but a corpus;
        # refusing it here keeps a mistaken pick from parking on the disk.
        glossary_max_bytes = 10 * 1024 * 1024
        stem = (
            re.sub(r"[^\w.\- ]+", "_", Path(original_name).stem, flags=re.UNICODE).strip()
            or "glossary"
        )
        uploads_dir = ensure_private_dir(scope.uploads_dir())
        dest = (
            uploads_dir / f"{datetime.now(UTC):%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:8]}-{stem}{suffix}"
        )
        size = 0
        try:
            with dest.open("wb") as out:
                while chunk := await file.read(1024 * 1024):
                    size += len(chunk)
                    if size > glossary_max_bytes:
                        raise HTTPException(
                            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                            detail="Uploaded glossary exceeds the 10 MB limit",
                        )
                    out.write(chunk)
        except HTTPException:
            dest.unlink(missing_ok=True)
            raise
        return JSONResponse({"path": str(dest), "name": original_name})

    @api_app.get("/assets/tm", response_model=TMListResponse, tags=["Assets"])
    async def get_translation_memory(
        limit: int = 50,
        offset: int = 0,
        src_lang: str | None = None,
        tgt_lang: str | None = None,
        query: str | None = None,
        provenance: str | None = None,
        usage: str | None = None,
        sort: str = "newest",
    ) -> JSONResponse:
        try:
            data = await asyncio.to_thread(
                list_tm_entries,
                _tm_path(),
                limit=min(max(limit, 1), 200),
                offset=max(offset, 0),
                src_lang=src_lang,
                tgt_lang=tgt_lang,
                query=query,
                provenance=provenance,
                usage=usage,
                sort=sort,
            )
        except ValueError as exc:
            raise HTTPException(status_code=UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
        return JSONResponse(data)

    @api_app.post("/assets/tm/evict", tags=["Assets"])
    async def evict_translation_memory(req: TMevictRequest) -> JSONResponse:
        removed = await asyncio.to_thread(evict_tm_entries, _tm_path(), req.ids)
        return JSONResponse({"removed": removed})

    @api_app.post("/assets/tm/evict-matching", tags=["Assets"])
    async def evict_matching_translation_memory(req: TMBulkEvictRequest) -> JSONResponse:
        try:
            removed = await asyncio.to_thread(
                evict_matching_tm_entries,
                _tm_path(),
                expected_total=req.expected_total,
                src_lang=req.src_lang,
                tgt_lang=req.tgt_lang,
                query=req.query,
                provenance=req.provenance,
                usage=req.usage,
            )
        except TMEvictScopeChangedError as exc:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=(
                    "The filtered translation-memory scope changed after it was "
                    f"previewed. Nothing was deleted. {exc}"
                ),
            ) from exc
        except ValueError as exc:
            raise HTTPException(
                status_code=UNPROCESSABLE_ENTITY,
                detail=str(exc),
            ) from exc
        return JSONResponse({"removed": removed})

    @api_app.post("/assets/tm/import", tags=["Assets"])
    async def import_translation_memory(req: TMImportRequest) -> JSONResponse:
        """Import TMX/JSON pairs into the shared TM (machine provenance by default).

        An import is unverified, so the default ``machine`` provenance cannot
        downgrade an existing ``human_pe`` row (the store's writeback enforces
        that). Parsing is strict: a malformed payload is a 422, not a silent
        empty import.
        """
        try:
            rows = await asyncio.to_thread(parse_tm_payload, req.content, req.format)
            imported = await asyncio.to_thread(
                import_tm_entries,
                _tm_path(),
                rows,
                default_src_lang=req.src_lang,
                default_tgt_lang=req.tgt_lang,
                provenance=req.provenance,
            )
        except TMImportError as exc:
            raise HTTPException(status_code=UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
        return JSONResponse({"parsed": len(rows), "imported": imported})
