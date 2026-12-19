# Universal Book Translator (UBT)

**Book & long-form document translation compiler** — single immutable Document AST, content-addressed `BlobStore`, unified `WorkUnit` protocol shared identically by built-in Structured-Outputs LLM workers and external MCP Agents, deterministic hard-invariant verification gates, and Typst publication typesetting.

## Architecture

UBT is a book and long-form document translation compiler built around a single clean pipeline:

1. **Parse (`ubt/formats/`)**: Unified `FormatCodec` for **PDF** (three-tier `PdfParser`: `pymupdf` / `vlm` / optional offline `docling`), **EPUB 3**, **DOCX**, **HTML**, and **Markdown**, producing an immutable `Document` AST (`ubt/ir/`) and content-addressed image assets (`BlobStore` under `<job_dir>/blobs/<sha256>`).
2. **State & Hard-Invariant Gates (`ubt/store/`, `ubt/gates/`)**: Normalized 9-table SQLite WAL store (single-writer async actor) + 6 deterministic invariant gates (`completeness_and_language`, `math_compile`, `reference_conservation`, `table_structure`, `glossary_enforcement`, `artifact_integrity`).
3. **Unified Translation Engine (`ubt/engine/`)**: Single `TranslationEngine` (`create_job -> claim_work -> submit_work -> edit_block -> verify_and_export`) using strict JSON Schema Structured Outputs, Prefix Prompt Caching, exact TM pre-fill, and gate-driven targeted repair.
4. **Publish (`ubt/render/typst/`, `ubt/formats/`)**: Publication-grade **Typst** PDF typesetting (`single`, `two-col`, `bilingual`) plus native **EPUB 3**, **HTML5**, **Markdown**, and **DOCX** deliverables.

### Strict Layered DAG

```text
core (leaf) <- ir <- render <- formats <- store <- gates <- engine <- {api, mcp, cli}
```

Verified by `uv run python scripts/dump_compiler_edges.py` (0 layering violations, 0 top-level circular import SCCs).

## Quick Start

```bash
# Install core + dev dependencies (lightweight — PyMuPDF + Typst, no PyTorch/CUDA required)
uv sync --extra dev

# Optional: offline neural OCR/layout parser for scanned PDFs
uv sync --extra scan

# Optional: MCP stdio server for Claude / Codex / Cursor agents
uv sync --extra mcp

# Check environment prerequisites (Python, PyMuPDF, Typst, LLM config)
uv run ubt doctor
```

## CLI (8 Orthogonal Commands)

```bash
# Translate a book (use --dry-run for 0-cost deterministic mock run)
uv run ubt translate book.pdf --to zh --format pdf --layout bilingual --dry-run

# Inspect jobs and single-job progress/issues
uv run ubt status
uv run ubt status <job_id> --json

# Re-export an existing job into another format or layout
uv run ubt export <job_id> --format epub --layout single

# Manage strict or preferred glossary terms
uv run ubt glossary upsert "Self-attention" "自注意力"
uv run ubt glossary list

# Start the /api REST + SSE server & Web Console (loopback-only by default)
uv run ubt serve
# Non-loopback binding requires an explicit API token:
uv run ubt serve --host 0.0.0.0 --auth-token "$UBT_API_TOKEN"

# Launch the 10-tool MCP stdio server for external AI Agents
uv run ubt mcp

# Inspect / initialize workspace configuration
uv run ubt config init
uv run ubt config show
```

## Development & Verification

```bash
uv run ruff check ubt tests
uv run mypy ubt
uv run python scripts/dump_compiler_edges.py
uv run pytest tests/unit -q

# Frontend console (React 19 + TanStack Query + Zustand + Vite)
cd web && npm run lint && npm run build
```
