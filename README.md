# Universal Book Translator (UBT)

**Book & long-form document translation compiler** — translating books, academic papers, and technical manuals through a deterministic compiler pipeline: single immutable Document AST, content-addressed `BlobStore`, unified `WorkUnit` protocol shared identically by built-in Structured-Outputs LLM workers and external MCP Agents, deterministic hard-invariant verification gates (+ non-blocking advisories), and Typst publication typesetting.

---

## Key Capabilities

- **Five Document Formats**: Unified `FormatCodec` for **PDF**, **EPUB 3**, **DOCX**, **HTML**, and **Markdown**.
  - **Unified PDF Semantic Parser (`auto` / `facsimile` / `vision` / `fast`)**: Single-source **BabelDOC canonical IL** (`facsimile`, 100% exact paragraph alignment in an isolated crash/memory subprocess sandbox); multimodal VLM vision parsing (`vision`) with native presets for **MinerU 2.5**, **PaddleOCR-VL-1.6**, **GLM-OCR**, and **DeepSeek-OCR 2** (HTML/OTSL tables, grounded figure `bbox` cropping, cross-page paragraph stitching); fast local PyMuPDF two-column extractor (`fast`); and automatic routing (`auto`) with zero PyTorch/Paddle/vLLM core bloat.
  - **Dual-Engine PDF Delivery (`reflow` Typst + Offline MiTeX / `facsimile` BabelDOC)**:
    - **Publication Reflow (`single`, `two-col`, `bilingual`)**: Editorial Chinese/Latin book & paper theme featuring Noto Serif/Sans CJK font pairing, `cjk-latin-spacing: auto`, Booktabs three-line tables, native `#outline` TOC replacement, crisp framed figures, and **offline vendored MiTeX (`@local/mitex:0.2.8`, Rust/WASM)** compiling LaTeX math natively inside Typst.
    - **Original-Layout Facsimile (`facsimile`, `facsimile-bilingual`)**: Optional **BabelDOC** (`uv sync --extra facsimile`, AGPL-3.0) overlay engine running inside an isolated subprocess sandbox with graceful Typst reflow fallback (reporting `fallback_used`), reusing UBT's verified AST translations, Book Memory, and Review Workbench edits with zero duplicate LLM calls.
    - Plus native **EPUB 3**, **HTML5**, **Markdown**, and **DOCX** deliverables.
- **Unified `WorkUnit` Engine, Fast/Strong Cascade & Content-Addressed Incremental Recompile**:
  - **Pre-Translation Book Memory**: Deterministic heuristic pre-scan at job creation + optional single-pass LLM pre-scan producing whole-book/chapter summaries, style guide, and a shared dynamic entity & terminology ledger — injected into `system_prefix` (preserving Prefix Prompt Caching) and per-chapter `ClaimedWorkPackage` context.
  - **Type-Aware Planner & 3-Tier Fast/Strong LLM Cascade**: Heterogeneous packing keeps prose, headings, TOC blocks, and large tables cleanly separated; Stage-A fast model translates at high concurrency while optional Stage-B strong model (`--strong-model` / `UBT_STRONG_MODEL`) polishes gate failures, headings/TOC, and riskiest QE blocks in one grouped pass with zero-regression guards.
  - **Content-Addressed Incremental Recompilation (`ubt recompile` / `ubt_recompile_stale`)**: Every block hashes its effective inputs (`source + target_lang + profile + matched glossary + Book Memory entities + chapter summary`). Updating a glossary term or entity diffs fingerprints in <1 ms and surgically re-translates ONLY affected blocks (reusing 95%+ unchanged blocks at zero LLM cost).
  - External AI Agents (Claude Code, Codex, Cursor, etc.) drive the exact same lease-protected workflow over **13-tool MCP stdio**.
- **Objective Hard-Invariant Gates (+ Non-Blocking Advisories)**:
  - **Blocking Hard Invariants**:
    1. `completeness_and_language` — catches empty/missing translations, `U+FFFD` corruption, new repetition loops, and extreme truncation/duplication (zero regex exemptions).
    2. `math_compile` — validates inline/display math formulas and Typst math syntax without false positives on currency (`$100`).
    3. `table_structure` — verifies column/row structural integrity across translated GFM tables.
    4. `artifact_integrity` — verifies compiled PDF/EPUB/DOCX/HTML/MD deliverables (XML well-formedness, embedded images, non-empty output).
    - Plus user-configured `glossary_enforcement` for explicit `strict=True` terms.
  - **Non-Blocking Advisories (`info`)**: Target-script absence on long blocks and `reference_conservation` (citations, footnotes, inline code, numbers) surface without false-positive export blocks.
- **Tiered Quality Estimation (QE) & Review Loop**:
  - **Layer 0 (Built-in, zero extra dependencies)**: Millisecond semantic-signal scorer catching untranslated source leakage, Book Memory/glossary drift, missing numbers/citations, length anomalies, and repetition loops with character-level error spans.
  - **Layer 1 (Optional local neural QE, `uv sync --extra qe`)**: Commercial-safe **MetricX-24-Hybrid** (Apache-2.0) plus BYO-Weights **COMETKiwi** / **XCOMET-XL** (word-level error spans).
  - **Layer 2 (Cloud Top-K LLM MQM Critique & Refine)**: Structured MQM critique over the riskiest Top-K blocks + one-click **AI Refine** right inside `ReviewWorkbench`, alongside risk-descending sorting and inline error-span highlighting.
- **Editorial Web Operator Console**: Full-featured React 19 + shadcn/ui console with Chinese/English localization, **3-Role Model Hub (`Fast` / `Strong` / `Vision` VLM)**, crash self-healing & graceful **Pause/Resume**, real LLM **token / Prompt Cache hit-rate / throughput & ETA telemetry**, live bilingual preview, **chapter-scoped trial translation & 1-click expansion**, side-by-side source PDF page & **single-page live translated PDF preview**, BabelDOC `{vN}`/`<bN>` anchor assist, risk-ranked QE workbench, and one-click artifact preview. `ubt serve` automatically resolves `ubt/api/static` (installed wheel/Docker) or local `web/dist` (source checkout).
- **Security-by-Default**: Loopback-only binding unless `UBT_API_TOKEN` is configured, revocable `HttpOnly` session cookies with login rate limiting, `Origin` CSRF & TrustedHost guards, CSP-sandboxed inline previews, XML/ZIP bomb defenses, and `UBT_ALLOWED_DIRS` local-path sandboxing.

---

## Architecture

```text
Source Document (PDF / EPUB / DOCX / HTML / MD)
  │
  ▼  1. Parse (ubt/formats/)
Immutable Document AST (ubt/ir/) + Content-Addressed BlobStore (<job_dir>/blobs/<sha256>)
  │
  ▼  2. Persist & Plan (ubt/store/)
Normalized SQLite WAL Store (schema v5, 12 tables: jobs, documents, blocks, work_units, gate_results, artifacts, glossary_terms, tm_entries, providers, book_memory, qe_scores, events)
  │
  ▼  3. Translate & Repair (ubt/engine/)
Unified TranslationEngine: Exact TM Pre-fill ─► WorkUnit Leases (LLM Structured Outputs OR MCP Agent) ─► Targeted Repair
  │
  ▼  4. Verify & Publish (ubt/gates/, ubt/render/typst/, ubt/formats/)
4 Blocking Hard-Invariant Gates (+ Strict Glossary & Advisories) ─► Typst PDF (single / two-col / bilingual) / EPUB 3 / HTML5 / DOCX / Markdown
```

### Strict 9-Layer DAG

```text
core (leaf) <- ir <- render <- formats <- store <- gates <- engine <- {api, mcp} <- cli
```

Enforced on every commit/CI run via `uv run python scripts/dump_compiler_edges.py` (0 layering violations, 0 top-level circular import SCCs).

---

## Quick Start

### Prerequisites

- **Python 3.12+** and [`uv`](https://docs.astral.sh/uv/)
- [**Typst**](https://github.com/typst/typst) binary on `PATH` (required for PDF typesetting export)
- [**Bun**](https://bun.sh/) (only needed when developing or building the Web Console from source)

### Install & Check Environment

```bash
# Core + dev dependencies (PyMuPDF + Typst + MiTeX + MCP, zero PyTorch/CUDA bloat)
uv sync --extra dev

# Optional: enable BabelDOC original-layout facsimile PDF engine (facsimile / facsimile-bilingual)
uv sync --extra dev --extra facsimile

# Optional: enable local neural QE models (MetricX-24-Hybrid Apache-2.0)
uv sync --extra dev --extra qe

# Verify Python, PyMuPDF, Typst, Vision VLM, and LLM configuration
uv run ubt doctor
```

### Start the Web Console

```bash
# Production / built-in console (loopback-only at http://127.0.0.1:8000)
uv run ubt serve

# Backend hot-reload during development
uv run ubt serve --reload

# Frontend development mode (hot reload at http://127.0.0.1:3000, proxying /api -> :8000)
cd web && bun install && bun run dev
```

Non-loopback binding requires an explicit API token:

```bash
UBT_API_TOKEN="your-secret-token" uv run ubt serve --host 0.0.0.0 --port 8000
```

---

## Web Operator Console

The Web Console provides six integrated views backed by `/api` REST + SSE endpoints:

| Route | View | Key Workflows |
| :--- | :--- | :--- |
| `/wizard` | **New Job Wizard** | Drag-and-drop upload or sandboxed local path, instant preflight assessment (with chapter breakdown for EPUB/DOCX/MD/HTML), **chapter-scoped trial translation** (`Full` / `First 2 Chapters` / `Custom`), PDF parser & delivery mode (`reflow` / `facsimile`), and role-filtered Fast/Strong provider selection. |
| `/jobs` | **Jobs Dashboard** | Search, status filtering (including `paused`), quick jump to live progress / review / quality gate, and job deletion. |
| `/jobs/:id` | **Mission Control** | Crash self-healing & **Pause / Resume** controls, real-time SSE progress streaming, **live LLM token / Prompt Cache % / throughput & ETA telemetry strip**, **live bilingual preview card**, Book Memory & Entity Ledger editor, Stage-B cascade polish, content-addressed incremental recompile banner, and **1-click chapter trial expansion**. |
| `/jobs/:id/review` | **Review Workbench** | Virtualized block editor with side-by-side **source PDF page PNG** ↔ **single-page live translated PDF preview** toggle (auto-synced even on single-source `facsimile` jobs), BabelDOC `{vN}`/`<bN>` & native `<fN/>` anchor pills with 1-click re-insertion, KaTeX math preview, QE risk sorting + AI Refine, and Reading Flow mode. |
| `/jobs/:id/quality` | **Quality Gate & Export** | Hard-invariant gate scorecards and advisory breakdown, filterable issue list with **inline quick post-edit drawer**, stale-block recompile banner, one-click re-export across formats/layouts/fonts, and CSP-sandboxed HTML/PDF preview drawer. |
| `/assets` | **Language Assets** | Strict/preferred Glossary CRUD with **CSV/JSON import & export**, plus Translation Memory search, bulk eviction, and inspection. |
| `/system` | **System Settings** | **3-Role Model Hub** (`Fast` bulk / `Strong` Stage-B cascade / `Vision` VLM OCR with protocol presets, independent per-role defaults, and live `/v1/models` connectivity probe), `ubt doctor` diagnostics, and API security status. |

---

## CLI (10 Orthogonal Commands)

```bash
# 1. Translate a document (--dry-run performs a 0-cost deterministic mock run; --strong-model enables Stage-B cascade)
uv run ubt translate book.pdf --to zh --format pdf --layout bilingual --dry-run

# 2. Inspect all jobs or a single job's progress & gate issues
uv run ubt status
uv run ubt status <job_id> --json

# 3. Re-export an existing job into another format or layout
uv run ubt export <job_id> --format epub --layout single

# 4. Content-addressed incremental diff & surgical re-translation of stale blocks
uv run ubt recompile <job_id>
uv run ubt recompile <job_id> --execute --format pdf

# 5. Run tiered semantic Quality Estimation (QE) & list highest-risk blocks
uv run ubt qe <job_id> --backend auto

# 6. Manage strict or preferred glossary terms
uv run ubt glossary upsert "Self-attention" "自注意力"
uv run ubt glossary list
uv run ubt glossary delete 1

# 7. Start the REST + SSE server and Web Console
uv run ubt serve --host 127.0.0.1 --port 8000

# 8. Launch the 13-tool MCP stdio server for external AI Agents
uv run ubt mcp

# 9. Initialize or inspect workspace settings (secrets redacted)
uv run ubt config init
uv run ubt config show

# 10. Diagnose runtime prerequisites (non-zero exit on failure)
uv run ubt doctor --json
```

---

## MCP Agent Server (13 Tools)

External AI Agents can operate UBT directly over stdio (`uv run ubt mcp`) using 13 orthogonal tools:

- **Job Lifecycle**: `ubt_create_job`, `ubt_run_llm_job`, `ubt_list_jobs`, `ubt_job_status`
- **Shared Book Memory**: `ubt_book_memory` (inspect, LLM pre-scan, update summaries/style guide, or dynamically upsert entities/terms shared with LLM workers)
- **Tiered QE Review**: `ubt_qe_review` (run Layer 0/1/2 semantic QE scoring, inspect riskiest blocks, or AI-refine high-risk blocks)
- **Incremental Recompilation**: `ubt_recompile_stale` (`inspect` / `plan` / `execute` surgical re-translation of stale blocks after glossary or Book Memory updates)
- **Lease-Protected Translation Loop**: `ubt_claim_work`, `ubt_submit_work`
- **Review & Verification**: `ubt_list_issues`, `ubt_edit_block`, `ubt_verify_and_export`
- **Terminology**: `ubt_glossary`

Example MCP client configuration:

```json
{
  "mcpServers": {
    "ubt": {
      "command": "uv",
      "args": ["--directory", "/path/to/universal_book_translator", "run", "ubt", "mcp"],
      "env": {
        "UBT_ALLOWED_DIRS": "/path/to/books"
      }
    }
  }
}
```

---

## Configuration & Environment Variables

Settings are loaded from environment variables (or `.env`) with the `UBT_` prefix. Model providers configured in the Web Console (`System Settings -> Models & Providers`) are persisted in `~/.ubt/ubt.sqlite` and override the default fallback settings when selected.

| Variable | Default | Description |
| :--- | :--- | :--- |
| `UBT_DATA_DIR` | `~/.ubt` | Workspace directory storing `ubt.sqlite` and per-job blobs/artifacts. |
| `UBT_API_BASE` | `https://api.openai.com/v1` | Fallback OpenAI-compatible API base URL (used if no UI provider is configured). |
| `UBT_MODEL` | `gpt-4o-mini` | Fallback model identifier. |
| `UBT_API_KEY` | *(none)* | Fallback API key (`SecretStr`). |
| `UBT_MAX_CONCURRENCY` | `4` | Max concurrent LLM work-unit requests (`1`–`32`). |
| `UBT_WORK_UNIT_MAX_CHARS` | `3500` | Target character budget per work unit (`200`–`20000`). |
| `UBT_MAX_REPAIR_ROUNDS` | `2` | Automated gate-driven repair passes (`0`–`5`). |
| `UBT_ENABLE_BOOK_MEMORY_PRESCAN` | `true` | Run LLM pre-translation Book Memory scan before WorkUnit #0. |
| `UBT_PDF_PARSER` | `auto` | Default PDF parser mode (`auto`, `facsimile`, `vision`, `fast`). |
| `UBT_VLM_ENDPOINT` / `UBT_VLM_MODEL` / `UBT_VLM_API_KEY` | *(none)* | OpenAI-compatible Vision VLM endpoint, model, and key for `vision`/`auto` PDF parsing. |
| `UBT_VLM_PRESET` | `auto` | Protocol preset (`auto`, `mineru`, `paddleocr`, `glm_ocr`, `deepseek_ocr`, `generic`). |
| `UBT_VLM_FALLBACK_ENDPOINT` / `UBT_VLM_FALLBACK_MODEL` | *(none)* | Optional secondary VLM for single-page truncation fallback. |
| `UBT_STRONG_MODEL` / `UBT_STRONG_API_BASE` / `UBT_STRONG_API_KEY` | *(none)* | Optional Stage-B strong model for fast/strong cascade polish. |
| `UBT_CASCADE_ENABLED` / `UBT_CASCADE_QE_THRESHOLD` / `UBT_CASCADE_MAX_FRACTION` | `true` / `0.88` / `0.15` | Stage-B strong-model cascade toggle, QE threshold, and budget cap. |
| `UBT_REQUEST_TIMEOUT_S` | `120.0` | Per-request LLM HTTP timeout in seconds (`5`–`600`). |
| `UBT_API_HOST` / `UBT_API_PORT` | `127.0.0.1` / `8000` | API server bind address and port. |
| `UBT_API_TOKEN` | *(none)* | Bearer / session token (mandatory when binding outside loopback). |
| `UBT_ALLOWED_HOSTS` | *(loopback only)* | Comma-separated Host header allowlist for `TrustedHostMiddleware` (set to your domain/LAN IP when binding non-loopback). |
| `UBT_ALLOWED_DIRS` | `""` | Comma-separated allowlist for local `source_path` access (defaults to `UBT_DATA_DIR`; uploads always work). |
| `UBT_MAX_UPLOAD_MB` | `100` | Maximum file upload size in MiB (`1`–`2048`). |

---

## Docker Deployment

The multi-stage [`Dockerfile`](Dockerfile) builds the React console, packages the Python wheel with a checksum-verified Typst binary, bundles Noto CJK/Latin fonts, and runs as non-root user `ubt` (`uid 10001`):

```bash
docker build -t ubt:local .
docker run -d \
  -p 8000:8000 \
  -v ubt_data:/data \
  -e UBT_API_TOKEN="change-me" \
  ubt:local
```

---

## Development & Verification

```bash
# Python lint, format, strict type checking, and DAG layering check
uv run ruff format --check ubt tests scripts/dump_compiler_edges.py
uv run ruff check ubt tests scripts/dump_compiler_edges.py
uv run mypy ubt
uv run python scripts/dump_compiler_edges.py

# Unit test suite
uv run pytest tests/unit -q

# Regenerate OpenAPI schema & TypeScript client types
uv run python scripts/generate_api_types.py

# Web Console lint, unit tests, production build & real-browser Playwright E2E
cd web && bun run lint && bun run test && bun run build && bun run test:e2e
```

---

## License

Copyright (C) 2026 Universal Book Translator Contributors.

Universal Book Translator is free software licensed under the **GNU Affero General Public License v3.0 or later** ([`AGPL-3.0-or-later`](LICENSE)), aligning with the copyleft obligations of bundled [PyMuPDF](https://pymupdf.readthedocs.io/) and optional [BabelDOC](https://github.com/funstory-ai/BabelDOC).

See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for the complete license inventory of bundled and optional third-party components (including Apache-2.0 vendored [MiTeX](https://github.com/mitex-rs/mitex), Typst, MetricX-24-Hybrid, and SIL OFL 1.1 Noto fonts).
