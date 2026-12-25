"""Isolated subprocess worker sandbox for BabelDOC native IL extraction and PDF compilation.

Running BabelDOC (Rust PDF parser + ONNX DocLayout + MuPDF C bindings) in an isolated
child process provides two critical production guarantees:
1. Native crashes, OOM kills, or runaway PDFs (even with relaxed parser limits) never
   take down the parent FastAPI server, MCP server, or CLI process.
2. 100% of ONNX Runtime and Rust parser heap memory is returned to the OS as soon as
   the export or extraction pass completes.

Protocol (JSON over temporary files, zero pickle):
    ``python -m ubt.render.facsimile.sandbox extract <req.json> <resp.json>``
    ``python -m ubt.render.facsimile.sandbox compile <req.json> <resp.json>``
"""

from __future__ import annotations

import contextlib
import json
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any

from ubt.core.env import subprocess_env
from ubt.core.exceptions import DocumentParseError


class FacsimileSandboxError(DocumentParseError):
    """Raised when the isolated BabelDOC subprocess fails, crashes, or times out."""


def run_sandbox_command(
    mode: str,
    payload: dict[str, Any],
    *,
    timeout_s: float = 600.0,
) -> dict[str, Any]:
    """Execute ``mode`` inside an isolated Python subprocess and return its JSON response."""
    with tempfile.TemporaryDirectory(prefix=f"ubt_fac_sandbox_{mode}_") as td:
        root = Path(td)
        req_path = root / "request.json"
        resp_path = root / "response.json"
        req_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

        env = subprocess_env(allow_hf_token=True)
        # Prevent local proxy env vars from interfering with loopback or offline asset probes
        for k in (
            "ALL_PROXY",
            "all_proxy",
            "HTTP_PROXY",
            "http_proxy",
            "HTTPS_PROXY",
            "https_proxy",
        ):
            env.pop(k, None)

        cmd = [
            sys.executable,
            "-m",
            "ubt.render.facsimile.sandbox",
            mode,
            str(req_path),
            str(resp_path),
        ]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=max(30.0, float(timeout_s)),
                env=env,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise FacsimileSandboxError(
                f"BabelDOC sandbox ({mode}) timed out after {timeout_s:.0f}s"
            ) from exc

        if resp_path.is_file():
            try:
                data = json.loads(resp_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                raise FacsimileSandboxError(
                    f"BabelDOC sandbox ({mode}) wrote corrupt response JSON: {exc}"
                ) from exc
            if isinstance(data, dict) and data.get("ok"):
                return data
            err_msg = (
                f"{data.get('error_type', 'Error')}: {data.get('error', 'unknown error')}"
                if isinstance(data, dict)
                else "unknown sandbox failure"
            )
            raise FacsimileSandboxError(f"BabelDOC sandbox ({mode}) failed: {err_msg}")

        stderr_tail = (proc.stderr or proc.stdout or "").strip()[-600:]
        if proc.returncode < 0:
            raise FacsimileSandboxError(
                f"BabelDOC sandbox ({mode}) crashed with signal {-proc.returncode}: {stderr_tail}"
            )
        raise FacsimileSandboxError(
            f"BabelDOC sandbox ({mode}) exited with code {proc.returncode}: {stderr_tail}"
        )


def _handle_extract(req: dict[str, Any]) -> dict[str, Any]:
    from ubt.render.facsimile.babeldoc_engine import _extract_babeldoc_native

    t0 = time.perf_counter()
    source_pdf = Path(req["source_pdf"]).resolve()
    with tempfile.TemporaryDirectory(prefix="ubt_babeldoc_extract_") as td:
        work_dir = Path(td) / "work"
        out_dir = Path(td) / "out"
        work_dir.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        paragraphs, relaxed = _extract_babeldoc_native(
            source_pdf=source_pdf,
            lang_in=str(req.get("lang_in") or "en"),
            lang_out=str(req.get("lang_out") or "zh"),
            pages=req.get("pages"),
            work_dir=work_dir,
            out_dir=out_dir,
        )
    return {
        "ok": True,
        "paragraphs": paragraphs,
        "used_relaxed_limits": relaxed,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


def _handle_compile(req: dict[str, Any]) -> dict[str, Any]:
    import shutil

    from ubt.ir import Document
    from ubt.render.facsimile.babeldoc_engine import _run_babeldoc_native
    from ubt.render.facsimile.matcher import UbtTranslationIndex

    t0 = time.perf_counter()
    source_pdf = Path(req["source_pdf"]).resolve()
    output_path = Path(req["output_path"]).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    document = Document.model_validate_json(req["document_json"])
    translations = {str(k): str(v) for k, v in dict(req["translations"]).items()}
    index = UbtTranslationIndex(document, translations)

    with tempfile.TemporaryDirectory(prefix="ubt_babeldoc_compile_") as td:
        work_dir = Path(td) / "work"
        out_dir = Path(td) / "out"
        work_dir.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        produced = _run_babeldoc_native(
            source_pdf=source_pdf,
            lang_in=str(req.get("lang_in") or "en"),
            lang_out=str(req.get("lang_out") or "zh"),
            index=index,
            bilingual=bool(req.get("bilingual", False)),
            pages=req.get("pages"),
            font_family=req.get("font_family"),
            work_dir=work_dir,
            out_dir=out_dir,
        )
        produced_path = Path(produced).resolve()
        if not produced_path.is_file() or produced_path.stat().st_size == 0:
            raise DocumentParseError(
                f"Facsimile PDF engine produced empty or missing output: {produced_path}"
            )
        shutil.copyfile(produced_path, output_path)

    return {
        "ok": True,
        "output_path": str(output_path),
        "stats": index.stats.to_dict(),
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    if len(args) != 3 or args[0] not in {"extract", "compile"}:
        sys.stderr.write(
            "Usage: python -m ubt.render.facsimile.sandbox <extract|compile> <req> <resp>\n"
        )
        return 2

    mode, req_file, resp_file = args[0], Path(args[1]), Path(args[2])
    try:
        req = json.loads(req_file.read_text(encoding="utf-8"))
        resp = _handle_extract(req) if mode == "extract" else _handle_compile(req)
        resp_file.write_text(json.dumps(resp, ensure_ascii=False), encoding="utf-8")
        return 0
    except Exception as exc:  # noqa: BLE001 - top-level subprocess boundary
        err_payload = {
            "ok": False,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc()[-1200:],
        }
        with contextlib.suppress(OSError):
            resp_file.write_text(json.dumps(err_payload, ensure_ascii=False), encoding="utf-8")
        sys.stderr.write(f"{type(exc).__name__}: {exc}\n")
        return 1


__all__ = ["FacsimileSandboxError", "run_sandbox_command"]

if __name__ == "__main__":
    raise SystemExit(main())
