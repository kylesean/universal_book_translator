# Glossary & Strict Terminology Enforcement

UBT stores terminology locks in SQLite (`glossary_terms`), supporting both global scope (`scope="global"`) and per-job scope (`scope="<job_id>"`).

## How Strict Glossary Enforcement Works

1. Active glossary terms are injected into the cacheable system prompt prefix (`build_cacheable_system_prefix`).
2. Every translated block is checked deterministically by Gate 5 (`glossary_enforcement`): if a strict source term appears in the source block, its mandated target translation must appear in the translated block.
3. Violations trigger targeted repair rounds in the built-in LLM worker or surface in the Review Workbench & Quality Gate for human review.

## CLI Usage

```bash
# Add or update a strict global term
uv run ubt glossary upsert "Transformer" "变换器" --strict

# List active terms
uv run ubt glossary list

# Delete a term by ID
uv run ubt glossary delete 1
```

After editing a glossary term on an already-translated job, run content-addressed incremental recompilation so ONLY affected blocks re-translate:

```bash
uv run ubt recompile <job_id>            # inspect stale blocks (milliseconds)
uv run ubt recompile <job_id> --execute  # surgically re-translate ONLY stale blocks
```

## API & Web Console

- Manage terms visually under **Language Assets** (`/assets`) in the Web Console.
- Programmatic endpoints: `GET /api/glossaries`, `POST /api/glossaries`, `DELETE /api/glossaries/{term_id}`.
- MCP tool: `ubt_glossary(action="list"|"upsert"|"delete", ...)`.
