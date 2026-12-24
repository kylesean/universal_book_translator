#!/usr/bin/env python3
"""Export FastAPI OpenAPI schema to JSON and invoke openapi-typescript."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = REPO_ROOT / "web"
SCHEMA_PATH = WEB_DIR / "openapi.json"
OUT_PATH = WEB_DIR / "src" / "api" / "generated-types.ts"


def _resolve_openapi_ts_cmd() -> list[str]:
    local_bin = WEB_DIR / "node_modules" / ".bin" / "openapi-typescript"
    if local_bin.is_file():
        return [str(local_bin)]
    if shutil.which("bunx"):
        return ["bunx", "openapi-typescript"]
    return ["npx", "openapi-typescript"]


def main() -> None:
    print("[1/2] Generating OpenAPI schema from ubt.api.app...")
    from ubt.api.app import create_app
    from ubt.engine.config import Settings

    # Use an isolated temporary data_dir so schema generation never touches ~/.ubt/ubt.sqlite.
    with tempfile.TemporaryDirectory(prefix="ubt_openapi_") as tmp_dir:
        app = create_app(Settings(data_dir=Path(tmp_dir)))
        schema = app.openapi()
        app.state.engine.close()

    SCHEMA_PATH.write_text(json.dumps(schema, indent=2), encoding="utf-8")
    print(f"      Saved to {SCHEMA_PATH} (endpoints: {len(schema.get('paths', {}))})")

    print("[2/2] Running openapi-typescript...")
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    cmd = [*_resolve_openapi_ts_cmd(), str(SCHEMA_PATH), "-o", str(OUT_PATH)]
    res = subprocess.run(cmd, cwd=WEB_DIR, capture_output=True, text=True)
    if res.returncode != 0:
        print(f"Error: {res.stderr}", file=sys.stderr)
        sys.exit(res.returncode)
    print(f"      Success! TypeScript types generated at {OUT_PATH}")


if __name__ == "__main__":
    main()
