# UBT Operator Console & Review Workbench

Frontend for **Universal Book Translator (UBT)**: a local-first React 19 Single Page Application (SPA) designed as an operator cockpit and post-editing workbench for high-fidelity book and paper translation.

---

## Architecture & Views

Built with **React 19**, **TypeScript**, **Vite**, **Tailwind CSS**, **TanStack Query**, **Zustand**, and **shadcn/ui** primitives (Radix UI + CVA). API contracts are generated directly from FastAPI OpenAPI (`web/openapi.json` → `web/src/api/generated-types.ts`).

- **New Job Wizard (`src/views/wizard`)**: Drag-and-drop upload or sandboxed local path, instant preflight inspection, PDF parser routing (`auto` / `facsimile` / `vision` / `fast`), and provider selection.
- **Mission Control (`src/views/mission-control`)**: Live SSE progress telemetry (including `cascade_escalated` and `incremental_recompile_planned`), **content-addressed incremental recompile banner**, **Book Memory & Term Candidates panel**, Stage-B strong-model cascade polish trigger, and unified deliverable export/preview.
- **Review Workbench (`src/views/review`)**: Virtualized CAT-style editor with side-by-side source PDF page preview, KaTeX math rendering, tiered QE risk sorting with inline error-span highlights, one-click AI Refine, and reading-flow mode.
- **Quality Gate (`src/views/quality-gate`)**: Hard-invariant gate verdicts, inline quick post-edit, multi-format/layout export (Typst reflow + BabelDOC facsimile with graceful fallback notice), and CSP-sandboxed deliverable preview drawer.
- **Language Assets (`src/views/language-assets`)**: Global and job-scoped glossary CRUD (CSV/JSON import/export) and Translation Memory search/eviction, automatically flagging stale blocks for incremental recompile.
- **System Doctor (`src/views/doctor`)**: Runtime prerequisite diagnostics (Python, PyMuPDF, Typst, bundled MiTeX, BabelDOC sandbox, QE engine, VLM parser, strong-model cascade), multi-provider CRUD + live `/v1/models` probe, and `UBT_API_TOKEN` security status.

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
bun run lint    # oxlint check
bun test        # unit tests
bun run build   # tsc -b + vite production bundle -> web/dist
```

During Python wheel packaging, `hatch_build.py` bundles `web/dist` directly into the `ubt` package, and `ubt serve` serves it automatically at `/`.

To sync TypeScript API types after backend schema changes:

```bash
uv run python scripts/generate_api_types.py
```
