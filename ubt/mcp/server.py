"""UBT v2 MCP stdio server: 10 orthogonal tools directly backed by TranslationEngine.

Every external Agent (Claude / Codex / Cursor) drives the exact same WorkUnit
protocol (``create -> claim -> submit -> edit -> verify_and_export``) as the
built-in LLM worker — zero duplicated orchestration logic.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from ubt.engine import (
    MockLlmClient,
    OpenAICompatibleClient,
    Settings,
    TranslationEngine,
)
from ubt.formats import ExportFormat, LayoutVariant, PdfParserMode

mcp = MCPServer(
    name="universal-book-translator",
    instructions=(
        "Universal Book Translator. Call ubt_create_job to parse a book into an immutable "
        "AST + WorkUnits, then either call ubt_run_llm_job for automatic LLM translation OR loop "
        "ubt_claim_work -> translate -> ubt_submit_work as an agent, fix any gate issues with "
        "ubt_edit_block, and finalize with ubt_verify_and_export."
    ),
)


def _engine(settings: Settings | None = None) -> TranslationEngine:
    return TranslationEngine(settings or Settings())


def _validate_source_path(source_path: str, settings: Settings) -> Path:
    resolved = Path(source_path).expanduser().resolve()
    if not resolved.is_file():
        raise ToolError(f"Source file does not exist: {resolved}")
    allowed = settings.parsed_allowed_dirs()
    if not allowed:
        allowed = [settings.data_dir.resolve(), Path.cwd().resolve()]
    if not any(resolved.is_relative_to(root) for root in allowed):
        raise ToolError(f"Source path {resolved} is outside allowed directories")
    return resolved


@mcp.tool()
def ubt_create_job(
    source_path: str,
    target_lang: str = "zh",
    profile: str = "general",
    pdf_parser: PdfParserMode = "auto",
    pages: str | None = None,
) -> dict[str, Any]:
    """Parse a book (PDF/EPUB/DOCX/HTML/Markdown) into AST + BlobStore and plan WorkUnits."""
    eng = _engine()
    try:
        src = _validate_source_path(source_path, eng.settings)
        page_set = _parse_pages_spec(pages)
        summary = eng.create_job(
            src,
            target_lang=target_lang,
            profile=profile,
            pdf_parser=pdf_parser,
            pages=page_set,
        )
        return summary.model_dump(mode="json")
    except ToolError:
        raise
    except Exception as exc:
        raise ToolError(str(exc)) from exc
    finally:
        eng.close()


@mcp.tool()
def ubt_claim_work(
    job_id: str,
    worker_id: str = "mcp-agent",
    limit: int = 1,
    lease_seconds: int = 600,
) -> dict[str, Any]:
    """Claim up to ``limit`` pending WorkUnits with stable cacheable prefix, context, and glossary."""
    eng = _engine()
    try:
        pkgs = eng.claim_work(
            job_id,
            worker_id=worker_id,
            limit=max(1, min(limit, 8)),
            lease_seconds=lease_seconds,
        )
        return {"job_id": job_id, "packages": [p.model_dump(mode="json") for p in pkgs]}
    except Exception as exc:
        raise ToolError(str(exc)) from exc
    finally:
        eng.close()


@mcp.tool()
def ubt_submit_work(
    job_id: str,
    work_unit_id: str,
    claim_token: str,
    translations: dict[str, str],
) -> dict[str, Any]:
    """Submit block translations for a claimed WorkUnit and receive immediate hard-invariant gate results."""
    eng = _engine()
    try:
        res = eng.submit_work(
            job_id,
            work_unit_id=work_unit_id,
            claim_token=claim_token,
            translations=translations,
        )
        return res.model_dump(mode="json")
    except Exception as exc:
        raise ToolError(str(exc)) from exc
    finally:
        eng.close()


@mcp.tool()
def ubt_verify_and_export(
    job_id: str,
    export_format: ExportFormat = "pdf",
    layout: LayoutVariant = "single",
    allow_issues: bool = False,
) -> dict[str, Any]:
    """Run whole-job hard-invariant verification and compile/export the deliverable artifact."""
    eng = _engine()
    try:
        res = eng.verify_and_export(
            job_id,
            export_format=export_format,
            layout=layout,
            allow_issues=allow_issues,
        )
        return res.model_dump(mode="json")
    except Exception as exc:
        raise ToolError(str(exc)) from exc
    finally:
        eng.close()


@mcp.tool()
async def ubt_run_llm_job(
    job_id: str,
    dry_run: bool = False,
    concurrency: int | None = None,
) -> dict[str, Any]:
    """Run the built-in concurrent LLM worker over all pending WorkUnits of ``job_id``."""
    eng = _engine()
    try:
        job = eng.store.get_job(job_id)
        if job is None:
            raise ToolError(f"Job not found: {job_id}")
        client = (
            MockLlmClient(target_lang=job.target_lang)
            if dry_run
            else OpenAICompatibleClient(
                model=eng.settings.model,
                api_base=eng.settings.api_base,
                api_key=eng.settings.api_key.get_secret_value() if eng.settings.api_key else "",
                timeout_s=eng.settings.request_timeout_s,
            )
        )
        summary = await eng.run_llm_worker(job_id, llm_client=client, concurrency=concurrency)
        return summary.model_dump(mode="json")
    except ToolError:
        raise
    except Exception as exc:
        raise ToolError(str(exc)) from exc
    finally:
        eng.close()


@mcp.tool()
def ubt_job_status(job_id: str) -> dict[str, Any]:
    """Return full progress, work-unit counts, open gate issues, and artifacts for ``job_id``."""
    eng = _engine()
    try:
        summary = eng.store.get_job_summary(job_id)
        if summary is None:
            raise ToolError(f"Job not found: {job_id}")
        return summary.model_dump(mode="json")
    finally:
        eng.close()


@mcp.tool()
def ubt_list_jobs(limit: int = 50) -> dict[str, Any]:
    """List recent translation jobs in the v2 SqliteJobStore."""
    eng = _engine()
    try:
        jobs = eng.store.list_jobs(limit=max(1, min(limit, 200)))
        return {"jobs": [j.model_dump(mode="json") for j in jobs]}
    finally:
        eng.close()


@mcp.tool()
def ubt_list_issues(job_id: str) -> dict[str, Any]:
    """List all failed hard-invariant gate findings for ``job_id``."""
    eng = _engine()
    try:
        findings = eng.store.list_gate_results(job_id, only_failed=True)
        return {"job_id": job_id, "issues": [f.model_dump(mode="json") for f in findings]}
    finally:
        eng.close()


@mcp.tool()
def ubt_edit_block(job_id: str, block_id: str, translated_text: str) -> dict[str, Any]:
    """Update a single block translation and immediately re-run hard-invariant verification."""
    eng = _engine()
    try:
        res = eng.edit_block(job_id, block_id, translated_text)
        return res.model_dump(mode="json")
    except Exception as exc:
        raise ToolError(str(exc)) from exc
    finally:
        eng.close()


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
    eng = _engine()
    try:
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
    finally:
        eng.close()


_MAX_PAGE_SPEC_COUNT = 10_000
_MAX_PAGE_NUMBER = 100_000


def _parse_pages_spec(spec: str | None) -> set[int] | None:
    if not spec or not spec.strip():
        return None
    out: set[int] = set()
    for part in spec.split(","):
        p = part.strip()
        if not p:
            continue
        if "-" in p:
            lo_s, hi_s = p.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            if lo < 1 or hi < lo or hi > _MAX_PAGE_NUMBER or (hi - lo + 1) > _MAX_PAGE_SPEC_COUNT:
                raise ToolError(f"Invalid or oversized page range: {p!r}")
            out.update(range(lo, hi + 1))
        else:
            val = int(p)
            if val < 1 or val > _MAX_PAGE_NUMBER:
                raise ToolError(f"Invalid page number: {p!r}")
            out.add(val)
        if len(out) > _MAX_PAGE_SPEC_COUNT:
            raise ToolError(f"Page specification exceeds {_MAX_PAGE_SPEC_COUNT} pages cap")
    return out


__all__ = [
    "mcp",
    "ubt_claim_work",
    "ubt_create_job",
    "ubt_edit_block",
    "ubt_glossary",
    "ubt_job_status",
    "ubt_list_issues",
    "ubt_list_jobs",
    "ubt_run_llm_job",
    "ubt_submit_work",
    "ubt_verify_and_export",
]
