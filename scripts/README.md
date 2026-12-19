# UBT v2 Maintenance Scripts

- [`dump_compiler_edges.py`](dump_compiler_edges.py) — Enforces the strict v2 layered DAG (`core <- ir <- render <- formats <- store <- gates <- engine <- {api, mcp} <- cli`) and checks for zero top-level circular imports via Tarjan SCC.
- [`generate_api_types.py`](generate_api_types.py) — Exports the `/api` FastAPI OpenAPI schema to `web/openapi.json` and generates TypeScript types at `web/src/api/generated-types.ts`.
- [`fetch_fonts.py`](fetch_fonts.py) — Fetches pinned Noto CJK/Latin font subsets into `fonts/` for wheel packaging via `hatch_build.py`.
