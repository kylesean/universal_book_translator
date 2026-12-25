# UBT Operator Console & Review Workbench

Frontend for **Universal Book Translator (UBT)**: a local-first React 19 Single Page Application (SPA) designed as an operator cockpit and post-editing workbench for high-fidelity book and paper translation.

---

## Architecture & Views

Built with **React 19**, **TypeScript**, **Vite**, **Tailwind CSS**, **TanStack Query**, **Zustand**, and **shadcn/ui** primitives (Radix UI + CVA). API contracts are generated directly from FastAPI OpenAPI (`web/openapi.json` → `web/src/api/generated-types.ts`).

- **New Job Wizard (`src/views/wizard`)**: Drag-and-drop upload or sandboxed local path, instant preflight inspection (with chapter breakdown for EPUB/DOCX/MD/HTML), **chapter-scoped trial translation** (`Full` / `First 2` / `Custom`), PDF parser routing (`auto` / `facsimile` / `vision` / `fast`), and role-filtered Fast/Strong provider selection.
- **Mission Control (`src/views/mission-control`)**: Crash self-healing & **Pause / Resume** controls, real LLM **token / Prompt Cache % / throughput & ETA telemetry strip**, **live bilingual preview card**, live SSE progress telemetry, **content-addressed incremental recompile banner**, **Book Memory & Entity Ledger panel**, Stage-B strong-model cascade polish trigger, **1-click chapter trial expansion**, and unified deliverable export/preview.
- **Review Workbench (`src/views/review`)**: Virtualized CAT-style editor with side-by-side **source PDF page PNG** ↔ **single-page live translated PDF preview** toggle, BabelDOC `{vN}`/`<bN>` & native `<fN/>` anchor pills with 1-click re-insertion, KaTeX math rendering, tiered QE risk sorting with inline error-span highlights, one-click AI Refine, and reading-flow mode.
- **Quality Gate (`src/views/quality-gate`)**: Hard-invariant gate verdicts, stale-block recompile banner, inline quick post-edit, multi-format/layout/font export (Typst reflow + BabelDOC facsimile with graceful fallback notice), and CSP-sandboxed deliverable preview drawer.
- **Language Assets (`src/views/language-assets`)**: Global and job-scoped glossary CRUD (CSV/JSON import/export) and Translation Memory search/eviction, automatically flagging stale blocks for incremental recompile.
- **System Doctor (`src/views/doctor`)**: Runtime prerequisite diagnostics (Python, PyMuPDF, Typst, bundled MiTeX, BabelDOC sandbox, QE engine, VLM parser, strong-model cascade), **3-Role Model Hub** (`Fast` / `Strong` / `Vision` VLM presets + per-role defaults + live `/v1/models` probe), and `UBT_API_TOKEN` security status.

---

## Development

### Prerequisites

- [Bun](https://bun.sh/) (>= 1.2)
- Backend server running locally via `uv run ubt serve`

### Running Dev Server

1. Start the backend API server:
   ```bash
   uv run ubt serve --reload
   ```

2. Start the Vite dev server (proxies `/api` to `http://127.0.0.1:8000`):
   ```bash
   cd web
   bun install
   bun run dev
   ```

---

## Building, Testing & Packaging

```bash
cd web
bun run lint      # oxlint check
bun run test      # unit tests (web/src)
bun run build     # tsc -b + vite production bundle -> web/dist
bun run test:e2e  # real-browser Playwright E2E suite against live ubt serve
```

During Python wheel packaging, `hatch_build.py` bundles `web/dist` directly into the `ubt` package. In a local source checkout, `ubt serve` automatically resolves `web/dist` directly without extra copy steps (and displays a setup page at `/` if `web/dist` has not been built yet).

To sync TypeScript API types after backend schema changes:

```bash
uv run python scripts/generate_api_types.py
```
