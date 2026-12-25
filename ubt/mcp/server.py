"""UBT MCP stdio server: 13 orthogonal tools directly backed by TranslationEngine.

Every external Agent (Claude / Codex / Cursor) drives the exact same WorkUnit
protocol (``create -> book_memory -> claim -> submit -> qe_review -> edit -> recompile -> verify_and_export``)
as the built-in LLM worker — zero duplicated orchestration logic.
"""

from __future__ import annotations

import atexit
import threading
from pathlib import Path
from typing import Any, Literal

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from ubt.core import parse_pages_spec
from ubt.engine import (
    OpenAICompatibleClient,
    Settings,
    TranslationEngine,
)
from ubt.formats import ExportFormat, LayoutVariant, PdfParserMode, PdfRenderMode
from ubt.store import ChapterMemory, EntityEntry

mcp = MCPServer(
    name="universal-book-translator",
    instructions=(
        "Universal Book Translator. Call ubt_create_job to parse a book into an immutable "
        "AST + WorkUnits + heuristic Book Memory, optionally enrich the shared book summary "
        "and entity ledger via ubt_book_memory, then either call ubt_run_llm_job for automatic "
        "LLM translation (with optional strong-model cascade) OR loop ubt_claim_work -> translate "
        "-> ubt_submit_work as an agent, inspect/refine riskiest blocks via ubt_qe_review, fix "
        "gate issues with ubt_edit_block, surgically re-translate stale blocks after glossary or "
        "memory updates via ubt_recompile_stale, and finalize with ubt_verify_and_export."
    ),
)

_ENGINE_CACHE_LOCK = threading.RLock()
_ENGINE_CACHE: dict[str, TranslationEngine] = {}


def _close_cached_engines() -> None:
    with _ENGINE_CACHE_LOCK:
        for eng in _ENGINE_CACHE.values():
            eng.close()
        _ENGINE_CACHE.clear()


atexit.register(_close_cached_engines)


def _engine(settings: Settings | None = None) -> tuple[TranslationEngine, Settings]:
    """Return a cached TranslationEngine keyed by resolved DB path, refreshed with latest Settings."""
    cfg = settings or Settings()
    key = str(cfg.db_path.expanduser().resolve())
    with _ENGINE_CACHE_LOCK:
        eng = _ENGINE_CACHE.get(key)
        if eng is None:
            eng = TranslationEngine(cfg)
            _ENGINE_CACHE[key] = eng
        else:
            eng._settings = cfg  # keep mutable runtime env overrides fresh
        return eng, cfg


def _validate_source_path(source_path: str, settings: Settings) -> Path:
    resolved = Path(source_path).expanduser().resolve()
    allowed = settings.parsed_allowed_dirs()
    if not allowed:
        allowed = [settings.data_dir.resolve()]
    if not any(resolved.is_relative_to(root) for root in allowed):
        raise ToolError(
            "Source path is outside allowed directories (configure UBT_ALLOWED_DIRS or place under UBT_DATA_DIR)"
        )
    if not resolved.is_file():
        raise ToolError(f"Source file does not exist: {Path(source_path).name}")
    return resolved


def _parse_pages_spec(spec: str | None) -> set[int] | None:
    try:
        return parse_pages_spec(spec)
    except ValueError as exc:
        raise ToolError(str(exc)) from exc


@mcp.tool()
def ubt_create_job(
    source_path: str,
    target_lang: str = "zh",
    profile: str = "general",
    pdf_parser: PdfParserMode = "auto",
    pdf_render_mode: PdfRenderMode | None = None,
    pages: str | None = None,
    pdf_password: str | None = None,
    trial_sections: int | None = None,
    section_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Parse a book (PDF/EPUB/DOCX/HTML/Markdown) into AST + BlobStore and plan WorkUnits."""
    eng, cfg = _engine()
    try:
        src = _validate_source_path(source_path, cfg)
        page_set = _parse_pages_spec(pages)
        summary = eng.create_job(
            src,
            target_lang=target_lang,
            profile=profile,
            pdf_parser=pdf_parser,
            pdf_render_mode=pdf_render_mode,
            pages=page_set,
            pdf_password=pdf_password,
            trial_sections=trial_sections,
            section_ids=section_ids,
        )
        return summary.model_dump(mode="json")
    except ToolError:
        raise
    except Exception as exc:
        raise ToolError(str(exc)) from exc


@mcp.tool()
def ubt_claim_work(
    job_id: str,
    worker_id: str = "mcp-agent",
    limit: int = 1,
    lease_seconds: int = 600,
) -> dict[str, Any]:
    """Claim up to ``limit`` pending WorkUnits with stable cacheable prefix, context, and glossary."""
    eng, _ = _engine()
    try:
        pkgs = eng.claim_work(
            job_id,
            worker_id=worker_id,
            limit=max(1, min(limit, 8)),
            lease_seconds=max(30, min(lease_seconds, 3600)),
        )
        return {"job_id": job_id, "packages": [p.model_dump(mode="json") for p in pkgs]}
    except Exception as exc:
        raise ToolError(str(exc)) from exc


@mcp.tool()
def ubt_submit_work(
    job_id: str,
    work_unit_id: str,
    claim_token: str,
    translations: dict[str, str],
    discovered_entities: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Submit block translations for a claimed WorkUnit (and optional newly discovered entities)."""
    eng, _ = _engine()
    try:
        parsed_entities = (
            [EntityEntry.model_validate(item) for item in discovered_entities]
            if discovered_entities
            else None
        )
        res = eng.submit_work(
            job_id,
            work_unit_id=work_unit_id,
            claim_token=claim_token,
            translations=translations,
            discovered_entities=parsed_entities,
        )
        return res.model_dump(mode="json")
    except Exception as exc:
        raise ToolError(str(exc)) from exc


@mcp.tool()
async def ubt_book_memory(
    job_id: str,
    action: Literal["get", "prescan", "update", "upsert_entities"] = "get",
    book_summary: str | None = None,
    style_guide: str | None = None,
    chapters: list[dict[str, Any]] | None = None,
    entities: list[dict[str, Any]] | None = None,
    override_locked: bool = False,
    force: bool = False,
    dry_run: bool = False,
    provider: str | None = None,
) -> dict[str, Any]:
    """Inspect, LLM pre-scan, or dynamically update the shared Book Memory (summaries + entity ledger)."""
    eng, _ = _engine()
    try:
        if action == "get":
            mem = await eng.store.run(eng.get_book_memory, job_id)
            return mem.model_dump(mode="json")
        if action == "update":
            parsed_chapters = (
                [ChapterMemory.model_validate(c) for c in chapters]
                if chapters is not None
                else None
            )
            parsed_entities = (
                [EntityEntry.model_validate(e) for e in entities] if entities is not None else None
            )
            mem = await eng.store.run(
                eng.update_book_memory,
                job_id,
                book_summary=book_summary,
                style_guide=style_guide,
                chapters=parsed_chapters,
                entities=parsed_entities,
                source="agent",
            )
            return mem.model_dump(mode="json")
        if action == "upsert_entities":
            if not entities:
                raise ToolError("entities list is required for upsert_entities")
            parsed_entities = [EntityEntry.model_validate(e) for e in entities]
            mem = await eng.store.run(
                eng.upsert_book_memory_entities,
                job_id,
                parsed_entities,
                override_locked=override_locked,
            )
            return mem.model_dump(mode="json")
        if action == "prescan":
            job = await eng.store.run(eng.store.get_job, job_id)
            if job is None:
                raise ToolError(f"Job not found: {job_id}")
            client, _ = await eng.store.run(
                eng.resolve_llm_client,
                target_lang=job.target_lang,
                dry_run=dry_run,
                provider_name=provider,
            )
            try:
                mem = await eng.prescan_book_memory(job_id, llm_client=client, force=force)
                return mem.model_dump(mode="json")
            finally:
                if isinstance(client, OpenAICompatibleClient):
                    await client.aclose()
        raise ToolError(f"Unknown book_memory action: {action!r}")
    except ToolError:
        raise
    except Exception as exc:
        raise ToolError(str(exc)) from exc


@mcp.tool()
def ubt_verify_and_export(
    job_id: str,
    export_format: ExportFormat = "pdf",
    layout: LayoutVariant = "single",
    allow_issues: bool = False,
    font_family: str | None = None,
    fallback_to_reflow: bool = True,
) -> dict[str, Any]:
    """Run whole-job hard-invariant verification and export deliverable (Typst single/two-col/bilingual or BabelDOC facsimile/facsimile-bilingual)."""
    eng, _ = _engine()
    try:
        res = eng.verify_and_export(
            job_id,
            export_format=export_format,
            layout=layout,
            allow_issues=allow_issues,
            font_family=font_family,
            fallback_to_reflow=fallback_to_reflow,
        )
        return res.model_dump(mode="json")
    except Exception as exc:
        raise ToolError(str(exc)) from exc


@mcp.tool()
async def ubt_run_llm_job(
    job_id: str,
    dry_run: bool = False,
    concurrency: int | None = None,
    provider: str | None = None,
    repair_flagged: bool = False,
    strong_model: str | None = None,
    strong_provider: str | None = None,
    enable_cascade: bool | None = None,
) -> dict[str, Any]:
    """Run the built-in concurrent LLM worker (with optional Stage-B strong-model cascade) over ``job_id``."""
    eng, _ = _engine()
    try:
        job = await eng.store.run(eng.store.get_job, job_id)
        if job is None:
            raise ToolError(f"Job not found: {job_id}")
        client, prov_conc = await eng.store.run(
            eng.resolve_llm_client,
            target_lang=job.target_lang,
            dry_run=dry_run,
            provider_name=provider,
        )
        strong_resolved = None
        eff_cascade = False if dry_run else enable_cascade
        if eff_cascade is not False and (strong_model or strong_provider):
            strong_resolved = await eng.store.run(
                eng.resolve_strong_llm_client,
                target_lang=job.target_lang,
                dry_run=dry_run,
                strong_provider_name=strong_provider,
                strong_model=strong_model,
            )
        try:
            summary = await eng.run_llm_worker(
                job_id,
                llm_client=client,
                concurrency=concurrency if concurrency is not None else prov_conc,
                repair_flagged=repair_flagged,
                strong_client=strong_resolved[0] if strong_resolved else None,
                strong_concurrency=strong_resolved[1] if strong_resolved else None,
                strong_model_name=strong_resolved[2] if strong_resolved else "",
                enable_cascade=eff_cascade,
            )
            return summary.model_dump(mode="json")
        finally:
            if isinstance(client, OpenAICompatibleClient):
                await client.aclose()
            if strong_resolved and isinstance(strong_resolved[0], OpenAICompatibleClient):
                await strong_resolved[0].aclose()
    except ToolError:
        raise
    except Exception as exc:
        raise ToolError(str(exc)) from exc


@mcp.tool()
def ubt_job_status(job_id: str) -> dict[str, Any]:
    """Return full progress, work-unit counts, open gate issues, and artifacts for ``job_id``."""
    eng, _ = _engine()
    summary = eng.store.get_job_summary(job_id)
    if summary is None:
        raise ToolError(f"Job not found: {job_id}")
    return summary.model_dump(mode="json")


@mcp.tool()
def ubt_list_jobs(limit: int = 50) -> dict[str, Any]:
    """List recent translation jobs in the SqliteJobStore."""
    eng, _ = _engine()
    jobs = eng.store.list_jobs(limit=max(1, min(limit, 200)))
    return {"jobs": [j.model_dump(mode="json") for j in jobs]}


@mcp.tool()
async def ubt_qe_review(
    job_id: str,
    action: Literal["summary", "score", "top_risk", "refine"] = "summary",
    block_id: str | None = None,
    backend: Literal[
        "auto", "heuristic", "metricx", "cometkiwi", "xcomet", "llm_critique", "hybrid"
    ] = "auto",
    critique_top_k: int = 5,
    limit: int = 20,
    apply: bool = False,
    dry_run: bool = False,
    provider: str | None = None,
) -> dict[str, Any]:
    """Run tiered semantic Quality Estimation (QE), inspect riskiest blocks, or AI-refine one block."""
    eng, _ = _engine()
    try:
        job = await eng.store.run(eng.store.get_job, job_id)
        if job is None:
            raise ToolError(f"Job not found: {job_id}")
        if action == "summary":
            summ = await eng.store.run(eng.store.get_qe_summary, job_id)
            return summ.model_dump(mode="json")
        if action == "top_risk":
            scores = await eng.store.run(
                eng.store.list_qe_scores,
                job_id,
                sort_by_risk=True,
                limit=max(1, min(limit, 100)),
            )
            return {"job_id": job_id, "scores": [s.model_dump(mode="json") for s in scores]}
        if action == "score":
            client: Any | None = None
            if backend in {"llm_critique", "hybrid"}:
                client, _ = await eng.store.run(
                    eng.resolve_llm_client,
                    target_lang=job.target_lang,
                    dry_run=dry_run,
                    provider_name=provider,
                )
            try:
                summ = await eng.score_job_qe(
                    job_id,
                    backend=backend,
                    llm_client=client,
                    critique_top_k=critique_top_k,
                )
                return summ.model_dump(mode="json")
            finally:
                if isinstance(client, OpenAICompatibleClient):
                    await client.aclose()
        if action == "refine":
            if not block_id:
                raise ToolError("block_id is required for action='refine'")
            client, _ = await eng.store.run(
                eng.resolve_llm_client,
                target_lang=job.target_lang,
                dry_run=dry_run,
                provider_name=provider,
            )
            try:
                res = await eng.refine_block(job_id, block_id, llm_client=client, apply=apply)
                return res.model_dump(mode="json")
            finally:
                if isinstance(client, OpenAICompatibleClient):
                    await client.aclose()
        raise ToolError(f"Unknown qe_review action: {action!r}")
    except ToolError:
        raise
    except Exception as exc:
        raise ToolError(str(exc)) from exc


@mcp.tool()
def ubt_list_issues(job_id: str) -> dict[str, Any]:
    """List all failed hard-invariant gate findings for ``job_id``."""
    eng, _ = _engine()
    if eng.store.get_job(job_id) is None:
        raise ToolError(f"Job not found: {job_id}")
    findings = eng.store.list_gate_results(job_id, only_failed=True)
    return {"job_id": job_id, "issues": [f.model_dump(mode="json") for f in findings]}


@mcp.tool()
def ubt_edit_block(job_id: str, block_id: str, translated_text: str) -> dict[str, Any]:
    """Update a single block translation and immediately re-run hard-invariant verification."""
    eng, _ = _engine()
    try:
        res = eng.edit_block(job_id, block_id, translated_text)
        return res.model_dump(mode="json")
    except Exception as exc:
        raise ToolError(str(exc)) from exc


@mcp.tool()
def ubt_glossary(
    action: Literal["list", "upsert", "delete"] = "list",
    scope: str = "global",
    source_term: str = "",
    target_term: str = "",
    strict: bool = True,
    term_id: int | None = None,
) -> dict[str, Any]:
    """Manage global or job-scoped glossary terms."""
    eng, _ = _engine()
    if action == "list":
        terms = eng.store.list_glossary_terms(scope=None if scope == "all" else scope)
        return {"terms": [t.model_dump(mode="json") for t in terms]}
    if action == "upsert":
        if not source_term.strip() or not target_term.strip():
            raise ToolError("source_term and target_term are required for upsert")
        term = eng.store.upsert_glossary_term(
            scope=scope, source_term=source_term, target_term=target_term, strict=strict
        )
        return {"term": term.model_dump(mode="json")}
    if action == "delete":
        if term_id is None:
            raise ToolError("term_id is required for delete")
        return {"deleted": eng.store.delete_glossary_term(term_id)}
    raise ToolError(f"Unknown glossary action: {action!r}")


@mcp.tool()
async def ubt_recompile_stale(
    job_id: str,
    action: Literal["inspect", "plan", "execute"] = "inspect",
    block_ids: list[str] | None = None,
    dry_run: bool = False,
    provider: str | None = None,
    strong_model: str | None = None,
    enable_cascade: bool | None = None,
) -> dict[str, Any]:
    """Inspect, plan, or execute content-addressed incremental recompilation for stale blocks.

    Use after updating glossary terms or Book Memory entities so ONLY affected blocks
    are invalidated and re-translated (zero wasted work on unchanged blocks).
    """
    eng, _ = _engine()
    try:
        if action == "inspect":
            plan = await eng.store.run(eng.inspect_stale_blocks, job_id)
            return plan.model_dump(mode="json")
        plan = await eng.store.run(eng.plan_incremental_recompile, job_id, block_ids=block_ids)
        if action == "plan" or plan.scheduled_work_units == 0:
            return plan.model_dump(mode="json")
        job = await eng.store.run(eng.store.get_job, job_id)
        if job is None:
            raise ToolError(f"Job not found: {job_id}")
        client, prov_conc = await eng.store.run(
            eng.resolve_llm_client,
            target_lang=job.target_lang,
            dry_run=dry_run,
            provider_name=provider,
        )
        strong_resolved = None
        eff_cascade = False if dry_run else enable_cascade
        if eff_cascade is not False and strong_model:
            strong_resolved = await eng.store.run(
                eng.resolve_strong_llm_client,
                target_lang=job.target_lang,
                dry_run=dry_run,
                strong_model=strong_model,
            )
        try:
            summary = await eng.run_llm_worker(
                job_id,
                llm_client=client,
                concurrency=prov_conc,
                strong_client=strong_resolved[0] if strong_resolved else None,
                strong_concurrency=strong_resolved[1] if strong_resolved else None,
                strong_model_name=strong_resolved[2] if strong_resolved else "",
                enable_cascade=eff_cascade,
            )
            out = plan.model_dump(mode="json")
            out["summary"] = summary.model_dump(mode="json")
            return out
        finally:
            if isinstance(client, OpenAICompatibleClient):
                await client.aclose()
            if strong_resolved and isinstance(strong_resolved[0], OpenAICompatibleClient):
                await strong_resolved[0].aclose()
    except ToolError:
        raise
    except Exception as exc:
        raise ToolError(str(exc)) from exc


__all__ = [
    "mcp",
    "ubt_book_memory",
    "ubt_claim_work",
    "ubt_create_job",
    "ubt_edit_block",
    "ubt_glossary",
    "ubt_job_status",
    "ubt_list_issues",
    "ubt_list_jobs",
    "ubt_qe_review",
    "ubt_recompile_stale",
    "ubt_run_llm_job",
    "ubt_submit_work",
    "ubt_verify_and_export",
]
