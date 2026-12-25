"""UBT CLI: 10 crisp, orthogonal commands backed by TranslationEngine.

1. ``ubt translate`` — parse, translate (LLM or dry-run), verify, and export
2. ``ubt status`` — inspect jobs or single-job progress/issues/artifacts
3. ``ubt export`` — re-export an existing job into PDF/EPUB/HTML/Markdown/DOCX
4. ``ubt recompile`` — content-addressed incremental diff & surgical re-translation of stale blocks
5. ``ubt qe`` — run tiered semantic Quality Estimation (QE) & list riskiest blocks
6. ``ubt glossary`` — manage global or job-scoped terminology
7. ``ubt serve`` — launch Security-by-Default REST + SSE API & Web Console
8. ``ubt mcp`` — start the 13-tool MCP stdio server for external Agents
9. ``ubt config`` — inspect or initialize settings
10. ``ubt doctor`` — verify Python, PyMuPDF, Typst, MiTeX, BabelDOC, QE, and API config
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Annotated, Any, Literal

import typer
from rich.console import Console
from rich.markup import escape as rich_escape
from rich.table import Table

from ubt import __version__
from ubt.core import parse_pages_spec
from ubt.engine import (
    OpenAICompatibleClient,
    Settings,
    TranslationEngine,
    collect_doctor_report,
)
from ubt.formats import FACSIMILE_LAYOUTS, ExportFormat, LayoutVariant, PdfParserMode
from ubt.store import JobSummary

console = Console()

app = typer.Typer(
    name="ubt",
    help="Universal Book Translator — Book & Long-Form Document Translation Compiler.",
    no_args_is_help=True,
)
glossary_app = typer.Typer(help="Manage global or job-scoped glossary terms.")
config_app = typer.Typer(help="Inspect or initialize UBT configuration.")
app.add_typer(glossary_app, name="glossary")
app.add_typer(config_app, name="config")


@app.command("translate")
def translate_command(
    source: Annotated[Path, typer.Argument(help="Source book path (PDF/EPUB/DOCX/HTML/MD).")],
    to: Annotated[
        str, typer.Option("--to", "-l", help="Target language code (e.g. zh, en, ja).")
    ] = "zh",
    export_format: Annotated[
        ExportFormat,
        typer.Option("--format", "-f", help="Output format: pdf|epub|html|markdown|docx."),
    ] = "pdf",
    layout: Annotated[
        LayoutVariant,
        typer.Option(
            "--layout",
            help="Layout variant: single|two-col|bilingual|facsimile|facsimile-bilingual.",
        ),
    ] = "single",
    parser: Annotated[
        PdfParserMode,
        typer.Option("--parser", help="PDF parser: auto|vision|fast|facsimile."),
    ] = "auto",
    profile: Annotated[
        str, typer.Option("--profile", help="Translation style profile.")
    ] = "general",
    output: Annotated[
        Path | None, typer.Option("--output", "-o", help="Explicit output file path.")
    ] = None,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Use deterministic mock LLM (0 API cost).")
    ] = False,
    allow_issues: Annotated[
        bool, typer.Option("--allow-issues", help="Export even if gate issues remain.")
    ] = False,
    pdf_password: Annotated[
        str | None, typer.Option("--pdf-password", help="Password for encrypted PDF.")
    ] = None,
    pages: Annotated[
        str | None, typer.Option("--pages", help="Optional 1-indexed page subset (e.g. 1-5,10).")
    ] = None,
    font_family: Annotated[
        str | None, typer.Option("--font-family", help="Optional primary font family override.")
    ] = None,
    provider: Annotated[
        str | None,
        typer.Option("--provider", help="Named provider from SQLite store (defaults to default)."),
    ] = None,
    strong_model: Annotated[
        str | None,
        typer.Option(
            "--strong-model",
            help="Optional strong model for Stage-B cascade polish (e.g. bonsai25-27b).",
        ),
    ] = None,
    strong_provider: Annotated[
        str | None,
        typer.Option(
            "--strong-provider",
            help="Optional named strong provider from SQLite store for Stage-B cascade polish.",
        ),
    ] = None,
    no_cascade: Annotated[
        bool,
        typer.Option("--no-cascade", help="Disable Stage-B strong-model cascade escalation."),
    ] = False,
) -> None:
    """Parse, translate, verify hard invariants, and export a book."""
    settings = Settings()
    engine = TranslationEngine(settings)
    try:
        summary = engine.create_job(
            source,
            target_lang=to,
            profile=profile,
            pdf_parser=parser,
            pdf_render_mode="facsimile" if layout in FACSIMILE_LAYOUTS else "reflow",
            pages=parse_pages_spec(pages),
            pdf_password=pdf_password,
        )
        job_id = summary.job.job_id
        console.print(
            f"[bold cyan]Job {job_id}[/] planned: {summary.translatable_blocks} translatable blocks "
            f"in {summary.total_work_units} work unit(s)."
        )

        client, max_conc = engine.resolve_llm_client(
            target_lang=to, dry_run=dry_run, provider_name=provider
        )
        strong_resolved = (
            None
            if no_cascade
            else engine.resolve_strong_llm_client(
                target_lang=to,
                dry_run=dry_run,
                strong_provider_name=strong_provider,
                strong_model=strong_model,
            )
        )

        async def _run() -> JobSummary:
            try:
                return await engine.run_llm_worker(
                    job_id,
                    llm_client=client,
                    concurrency=max_conc,
                    strong_client=strong_resolved[0] if strong_resolved else None,
                    strong_concurrency=strong_resolved[1] if strong_resolved else None,
                    strong_model_name=strong_resolved[2] if strong_resolved else "",
                    enable_cascade=not no_cascade,
                )
            finally:
                if isinstance(client, OpenAICompatibleClient):
                    await client.aclose()
                if strong_resolved and isinstance(strong_resolved[0], OpenAICompatibleClient):
                    await strong_resolved[0].aclose()

        done = asyncio.run(_run())
        console.print(
            f"Verified: [green]{done.verified_blocks}/{done.translatable_blocks}[/] | "
            f"Critical: {done.open_critical_issues} | Major: {done.open_major_issues}"
        )

        exp = engine.verify_and_export(
            job_id,
            export_format=export_format,
            layout=layout,
            output_path=output,
            allow_issues=allow_issues,
            font_family=font_family,
        )
        console.print(
            f"[bold green]Exported[/] {exp.artifact.path} ({exp.artifact.size_bytes} bytes)"
        )
    except Exception as exc:
        console.print(f"[bold red]Error:[/] {rich_escape(str(exc))}")
        raise typer.Exit(code=1) from exc
    finally:
        engine.close()


@app.command("status")
def status_command(
    job_id: Annotated[
        str | None, typer.Argument(help="Optional job ID; omit to list all jobs.")
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """Show job list or detailed status for one job."""
    engine = TranslationEngine(Settings())
    try:
        if job_id is None:
            jobs = engine.store.list_jobs()
            if as_json:
                typer.echo(
                    json.dumps(
                        [j.model_dump(mode="json") for j in jobs], ensure_ascii=False, indent=2
                    )
                )
                return
            tbl = Table(title="UBT Jobs")
            tbl.add_column("Job ID")
            tbl.add_column("Status")
            tbl.add_column("Format")
            tbl.add_column("Target")
            tbl.add_column("Title")
            for j in jobs:
                tbl.add_row(j.job_id, j.status, j.source_format, j.target_lang, j.title)
            console.print(tbl)
            return

        summary = engine.store.get_job_summary(job_id)
        if summary is None:
            console.print(f"[red]Job not found:[/] {rich_escape(job_id)}")
            raise typer.Exit(code=1)
        if as_json:
            typer.echo(summary.model_dump_json(indent=2))
            return
        console.print(
            f"[bold]{summary.job.job_id}[/] ({summary.job.status}) — {summary.job.title}\n"
            f"  Blocks: {summary.verified_blocks}/{summary.translatable_blocks} verified "
            f"({summary.needs_review_blocks} needs_review, {summary.pending_blocks} pending)\n"
            f"  Issues: {summary.open_critical_issues} critical, {summary.open_major_issues} major\n"
            f"  Artifacts: {len(summary.artifacts)}"
        )
    finally:
        engine.close()


@app.command("export")
def export_command(
    job_id: Annotated[str, typer.Argument(help="Existing job ID to export.")],
    export_format: Annotated[
        ExportFormat, typer.Option("--format", "-f", help="pdf|epub|html|markdown|docx")
    ] = "pdf",
    layout: Annotated[
        LayoutVariant,
        typer.Option("--layout", help="single|two-col|bilingual|facsimile|facsimile-bilingual"),
    ] = "single",
    output: Annotated[Path | None, typer.Option("--output", "-o", help="Output file path.")] = None,
    allow_issues: Annotated[bool, typer.Option("--allow-issues")] = False,
) -> None:
    """Re-export an existing translated job into any supported deliverable format."""
    engine = TranslationEngine(Settings())
    try:
        res = engine.verify_and_export(
            job_id,
            export_format=export_format,
            layout=layout,
            output_path=output,
            allow_issues=allow_issues,
        )
        console.print(
            f"[bold green]Exported[/] {res.artifact.path} ({res.artifact.size_bytes} bytes)"
        )
    except Exception as exc:
        console.print(f"[bold red]Export failed:[/] {rich_escape(str(exc))}")
        raise typer.Exit(code=1) from exc
    finally:
        engine.close()


@app.command("recompile")
def recompile_command(
    job_id: Annotated[str, typer.Argument(help="Existing job ID to inspect or recompile.")],
    execute: Annotated[
        bool,
        typer.Option(
            "--execute",
            "-x",
            help="Invalidate stale blocks and immediately re-translate ONLY the affected subset.",
        ),
    ] = False,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Use deterministic mock LLM (0 API cost).")
    ] = False,
    provider: Annotated[str | None, typer.Option("--provider")] = None,
    strong_model: Annotated[
        str | None,
        typer.Option("--strong-model", help="Optional strong model for Stage-B cascade polish."),
    ] = None,
    strong_provider: Annotated[str | None, typer.Option("--strong-provider")] = None,
    no_cascade: Annotated[bool, typer.Option("--no-cascade")] = False,
    export_format: Annotated[
        ExportFormat | None,
        typer.Option("--format", "-f", help="Optional format to re-export after execution."),
    ] = None,
    layout: Annotated[LayoutVariant, typer.Option("--layout")] = "single",
    output: Annotated[Path | None, typer.Option("--output", "-o")] = None,
    allow_issues: Annotated[bool, typer.Option("--allow-issues")] = False,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Inspect or execute content-addressed incremental recompilation of stale blocks."""
    engine = TranslationEngine(Settings())
    try:
        job = engine.store.get_job(job_id)
        if job is None:
            console.print(f"[red]Job not found:[/] {rich_escape(job_id)}")
            raise typer.Exit(code=1)

        if not execute:
            plan = engine.inspect_stale_blocks(job_id)
            if as_json:
                typer.echo(plan.model_dump_json(indent=2))
                return
            console.print(
                f"[bold]Incremental Diff ({job_id})[/] — "
                f"unchanged=[green]{plan.unchanged_blocks}[/] "
                f"stale=[yellow]{plan.stale_blocks}[/] "
                f"pending={plan.pending_blocks} / total={plan.total_translatable}"
            )
            if plan.samples:
                tbl = Table(title="Stale Block Samples")
                tbl.add_column("Block")
                tbl.add_column("Section")
                tbl.add_column("Reason")
                tbl.add_column("Matched Terms")
                for s in plan.samples:
                    tbl.add_row(
                        s.block_id,
                        s.section_id,
                        s.reason,
                        ", ".join(s.matched_terms[:5]),
                    )
                console.print(tbl)
            return

        plan = engine.plan_incremental_recompile(job_id)
        done: JobSummary | None = None
        if plan.scheduled_work_units > 0:
            client, max_conc = engine.resolve_llm_client(
                target_lang=job.target_lang, dry_run=dry_run, provider_name=provider
            )
            strong_resolved = (
                None
                if no_cascade
                else engine.resolve_strong_llm_client(
                    target_lang=job.target_lang,
                    dry_run=dry_run,
                    strong_provider_name=strong_provider,
                    strong_model=strong_model,
                )
            )

            async def _run() -> JobSummary:
                try:
                    return await engine.run_llm_worker(
                        job_id,
                        llm_client=client,
                        concurrency=max_conc,
                        strong_client=strong_resolved[0] if strong_resolved else None,
                        strong_concurrency=strong_resolved[1] if strong_resolved else None,
                        strong_model_name=strong_resolved[2] if strong_resolved else "",
                        enable_cascade=not no_cascade,
                    )
                finally:
                    if isinstance(client, OpenAICompatibleClient):
                        await client.aclose()
                    if strong_resolved and isinstance(strong_resolved[0], OpenAICompatibleClient):
                        await strong_resolved[0].aclose()

            done = asyncio.run(_run())

        exported_path: str | None = None
        if export_format is not None:
            exp = engine.verify_and_export(
                job_id,
                export_format=export_format,
                layout=layout,
                output_path=output,
                allow_issues=allow_issues,
            )
            exported_path = exp.artifact.path

        if as_json:
            typer.echo(
                json.dumps(
                    {
                        "plan": plan.model_dump(mode="json"),
                        "summary": done.model_dump(mode="json") if done else None,
                        "exported_path": exported_path,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return
        console.print(
            f"[bold green]Incremental recompile complete[/] — "
            f"reused {plan.unchanged_blocks}/{plan.total_translatable} unchanged blocks, "
            f"recompiled {plan.stale_blocks} stale block(s) across "
            f"{plan.scheduled_work_units} work unit(s)."
        )
        if exported_path:
            console.print(f"[bold green]Exported[/] {exported_path}")
    except typer.Exit:
        raise
    except Exception as exc:
        console.print(f"[bold red]Recompile failed:[/] {rich_escape(str(exc))}")
        raise typer.Exit(code=1) from exc
    finally:
        engine.close()


@app.command("qe")
def qe_command(
    job_id: Annotated[str, typer.Argument(help="Existing job ID to score for semantic quality.")],
    backend: Annotated[
        Literal["auto", "heuristic", "metricx", "cometkiwi", "xcomet", "llm_critique", "hybrid"],
        typer.Option(
            "--backend",
            "-b",
            help="QE backend: auto|heuristic|metricx|cometkiwi|xcomet|llm_critique|hybrid",
        ),
    ] = "auto",
    top_k: Annotated[
        int, typer.Option("--top-k", help="Top-K riskiest blocks for LLM critique.")
    ] = 5,
    limit: Annotated[int, typer.Option("--limit", help="Max riskiest blocks to display.")] = 15,
    provider: Annotated[str | None, typer.Option("--provider")] = None,
    dry_run: Annotated[bool, typer.Option("--dry-run")] = False,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Run tiered semantic Quality Estimation (QE) and list the riskiest blocks."""
    engine = TranslationEngine(Settings())
    try:
        job = engine.store.get_job(job_id)
        if job is None:
            console.print(f"[red]Job not found:[/] {rich_escape(job_id)}")
            raise typer.Exit(code=1)
        client: Any | None = None
        if backend in {"llm_critique", "hybrid"}:
            client, _ = engine.resolve_llm_client(
                target_lang=job.target_lang, dry_run=dry_run, provider_name=provider
            )

        async def _run() -> Any:
            try:
                return await engine.score_job_qe(
                    job_id,
                    backend=backend,
                    llm_client=client,
                    critique_top_k=top_k,
                )
            finally:
                if isinstance(client, OpenAICompatibleClient):
                    await client.aclose()

        summary = asyncio.run(_run())
        scores = engine.store.list_qe_scores(job_id, sort_by_risk=True, limit=max(1, limit))
        if as_json:
            typer.echo(
                json.dumps(
                    {
                        "summary": summary.model_dump(mode="json"),
                        "top_risk": [s.model_dump(mode="json") for s in scores],
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return
        console.print(
            f"[bold]QE Summary ({summary.backend})[/] — scored {summary.scored_blocks}/{summary.total_translatable} | "
            f"avg={summary.avg_score:.3f} | critical={summary.critical_risk_blocks} high={summary.high_risk_blocks} "
            f"medium={summary.medium_risk_blocks} low={summary.low_risk_blocks}"
        )
        tbl = Table(title="Highest-Risk Blocks")
        tbl.add_column("Block")
        tbl.add_column("Score")
        tbl.add_column("Risk")
        tbl.add_column("Spans")
        tbl.add_column("Summary")
        for s in scores:
            tbl.add_row(
                s.block_id,
                f"{s.score:.2f}",
                s.risk_level,
                str(len(s.error_spans)),
                s.summary[:80],
            )
        console.print(tbl)
    except typer.Exit:
        raise
    except Exception as exc:
        console.print(f"[bold red]QE failed:[/] {rich_escape(str(exc))}")
        raise typer.Exit(code=1) from exc
    finally:
        engine.close()


@glossary_app.command("list")
def glossary_list(scope: str | None = None) -> None:
    """List glossary terms."""
    engine = TranslationEngine(Settings())
    try:
        terms = engine.store.list_glossary_terms(scope=scope)
        tbl = Table(title="Glossary Terms")
        tbl.add_column("ID")
        tbl.add_column("Scope")
        tbl.add_column("Source")
        tbl.add_column("Target")
        tbl.add_column("Strict")
        for t in terms:
            tbl.add_row(
                str(t.id), t.scope, t.source_term, t.target_term, "yes" if t.strict else "no"
            )
        console.print(tbl)
    finally:
        engine.close()


@glossary_app.command("upsert")
def glossary_upsert(
    source_term: str,
    target_term: str,
    scope: str = "global",
    strict: bool = True,
) -> None:
    """Add or update a glossary term."""
    engine = TranslationEngine(Settings())
    try:
        term = engine.store.upsert_glossary_term(
            scope=scope, source_term=source_term, target_term=target_term, strict=strict
        )
        console.print(f"Saved term #{term.id}: {term.source_term} -> {term.target_term}")
    finally:
        engine.close()


@glossary_app.command("delete")
def glossary_delete(term_id: int) -> None:
    """Delete a glossary term by ID."""
    engine = TranslationEngine(Settings())
    try:
        ok = engine.store.delete_glossary_term(term_id)
        if not ok:
            console.print(f"[red]Term #{term_id} not found[/]")
            raise typer.Exit(code=1)
        console.print(f"Deleted term #{term_id}")
    finally:
        engine.close()


@app.command("serve")
def serve_command(
    host: Annotated[
        str, typer.Option("--host", help="Bind host (non-loopback requires --auth-token).")
    ] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", help="Bind port.")] = 8000,
    auth_token: Annotated[
        str | None, typer.Option("--auth-token", help="API bearer token.")
    ] = None,
    reload: Annotated[
        bool, typer.Option("--reload", help="Auto-reload server when Python files change.")
    ] = False,
) -> None:
    """Start the UBT REST + SSE server and Web Console."""
    from ubt.api.app import run_server

    try:
        run_server(host=host, port=port, auth_token=auth_token, reload=reload)
    except RuntimeError as exc:
        console.print(f"[bold red]Refused to start:[/] {rich_escape(str(exc))}")
        raise typer.Exit(code=1) from exc


@app.command("mcp")
def mcp_command() -> None:
    """Run the UBT stdio MCP server for external AI Agents."""
    from ubt.mcp._entrypoint import main as mcp_main

    mcp_main()


@config_app.command("show")
def config_show() -> None:
    """Show effective UBT settings (secrets redacted)."""
    cfg = Settings()
    payload = cfg.model_dump(mode="json")
    for secret_key in (
        "api_key",
        "api_token",
        "vlm_api_key",
        "vlm_fallback_api_key",
        "strong_api_key",
    ):
        if payload.get(secret_key):
            payload[secret_key] = "***"
    typer.echo(json.dumps(payload, indent=2, ensure_ascii=False))


@config_app.command("init")
def config_init() -> None:
    """Ensure the UBT data directory and SQLite store are initialized."""
    cfg = Settings()
    eng = TranslationEngine(cfg)
    eng.close()
    console.print(f"Initialized UBT workspace at {cfg.data_dir}")


@app.command("doctor")
def doctor_command(
    as_json: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """Check runtime prerequisites (Python, PyMuPDF, Typst, MiTeX, BabelDOC, QE, Cascade, LLM config)."""
    report = collect_doctor_report(Settings())
    if as_json:
        typer.echo(report.model_dump_json(indent=2))
        if not report.ok:
            raise typer.Exit(code=1)
        return
    tbl = Table(title=f"UBT v{__version__} Doctor")
    tbl.add_column("Check")
    tbl.add_column("Status")
    tbl.add_column("Detail")
    for c in report.checks:
        tbl.add_row(
            rich_escape(c.name),
            "[green]OK[/]" if c.ok else "[red]FAIL[/]",
            rich_escape(c.detail),
        )
    console.print(tbl)
    if not report.ok:
        raise typer.Exit(code=1)


__all__ = ["app"]
