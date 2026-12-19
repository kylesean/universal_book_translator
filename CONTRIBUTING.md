# Contributing to Universal Book Translator (UBT)

## Development Setup

```bash
# Python backend + dev tools
uv sync --extra dev

# Web Console (React + TypeScript + Bun)
cd web && bun install
```

## Local Dev Servers

```bash
# Terminal 1: FastAPI backend (/api)
uv run ubt serve --host 127.0.0.1 --port 8000

# Terminal 2: Vite dev server (http://localhost:3000, proxies /api -> :8000)
cd web && bun run dev
```

## Quality Gates (Run Before Pushing)

```bash
uv run ruff check ubt tests scripts/dump_compiler_edges.py
uv run ruff format --check ubt tests scripts/dump_compiler_edges.py
uv run mypy ubt
uv run python scripts/dump_compiler_edges.py
uv run pytest tests/unit -q --tb=short
cd web && bun run lint && bun run build
```

## Architecture Layering

Imports must flow strictly downward along the 9-layer DAG enforced by `scripts/dump_compiler_edges.py`:

```
core (0) <- ir (1) <- render (2) <- formats (3) <- store (4) <- gates (5) <- engine (6) <- {api, mcp} (7) <- cli (8)
```
