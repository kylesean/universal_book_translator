"""Helper routines for UBT REST API (preflight, page preview, import/export, provider probe)."""

from __future__ import annotations

import csv
import io
import json
import tempfile
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
from defusedxml import ElementTree as SafeET

from ubt.core.text_decode import decode_markup
from ubt.core.xml_safety import strip_doctype_declarations
from ubt.formats import parse_document
from ubt.ir import BlobStore

_MAX_PAGE_SPEC_COUNT = 10_000
_MAX_PAGE_NUMBER = 100_000


def parse_pages_spec(spec: str | None) -> set[int] | None:
    """Parse a 1-based page specification like ``'1-5, 8, 12-14'`` with DoS bounds."""
    if not spec or not spec.strip():
        return None
    out: set[int] = set()
    for part in spec.split(","):
        token = part.strip()
        if not token:
            continue
        if "-" in token:
            lo_s, hi_s = token.split("-", 1)
            lo, hi = int(lo_s.strip()), int(hi_s.strip())
            if lo < 1 or hi < lo or hi > _MAX_PAGE_NUMBER or (hi - lo + 1) > _MAX_PAGE_SPEC_COUNT:
                raise ValueError(f"Invalid or oversized page range: {token!r}")
            out.update(range(lo, hi + 1))
        else:
            val = int(token)
            if val < 1 or val > _MAX_PAGE_NUMBER:
                raise ValueError(f"Invalid page number: {token!r}")
            out.add(val)
        if len(out) > _MAX_PAGE_SPEC_COUNT:
            raise ValueError(f"Page specification exceeds {_MAX_PAGE_SPEC_COUNT} pages cap")
    return out


def validate_provider_url(api_base: str) -> str:
    """Validate that a provider API base URL uses http(s) and has a host."""
    cleaned = api_base.strip().rstrip("/")
    parsed = urlparse(cleaned)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"Invalid provider api_base URL: {api_base!r}")
    return cleaned


def parse_glossary_import(raw: bytes, filename: str) -> list[tuple[str, str, bool, str]]:
    """Parse a JSON or CSV glossary payload into ``(source, target, strict, notes)`` rows."""
    text = decode_markup(raw).strip()
    if not text:
        return []
    rows: list[tuple[str, str, bool, str]] = []
    if filename.lower().endswith(".json") or text.startswith(("[", "{")):
        parsed = json.loads(text)
        items = parsed if isinstance(parsed, list) else parsed.get("terms", [])
        if not isinstance(items, list):
            raise ValueError("JSON glossary must be a list of term objects")
        for item in items:
            if not isinstance(item, dict):
                continue
            src = str(item.get("source_term") or item.get("source") or "").strip()
            trg = str(item.get("target_term") or item.get("target") or "").strip()
            if src and trg:
                strict = bool(item.get("strict", True))
                notes = str(item.get("notes") or "").strip()
                rows.append((src, trg, strict, notes))
        return rows

    reader = csv.DictReader(io.StringIO(text))
    if reader.fieldnames and any(
        f.strip().lower() in {"source", "source_term"} for f in reader.fieldnames
    ):
        for rec in reader:
            lower = {k.strip().lower(): (v or "").strip() for k, v in rec.items() if k}
            src = lower.get("source_term") or lower.get("source") or ""
            trg = lower.get("target_term") or lower.get("target") or ""
            if src and trg:
                strict_raw = lower.get("strict", "true").lower()
                strict = strict_raw not in {"0", "false", "no"}
                notes = lower.get("notes") or ""
                rows.append((src, trg, strict, notes))
        return rows

    for line_row in csv.reader(io.StringIO(text)):
        if len(line_row) >= 2 and line_row[0].strip() and line_row[1].strip():
            strict = (
                line_row[2].strip().lower() not in {"0", "false", "no"}
                if len(line_row) >= 3 and line_row[2].strip()
                else True
            )
            notes = line_row[3].strip() if len(line_row) >= 4 else ""
            rows.append((line_row[0].strip(), line_row[1].strip(), strict, notes))
    return rows


def parse_tm_import(
    raw: bytes,
    filename: str,
    *,
    default_source_lang: str = "en",
    default_target_lang: str = "zh",
) -> list[tuple[str, str, str, str]]:
    """Parse JSON or TMX translation memory into ``(src_lang, trg_lang, src_text, trg_text)``."""
    text = decode_markup(raw).strip()
    if not text:
        return []
    entries: list[tuple[str, str, str, str]] = []
    if filename.lower().endswith(".tmx") or text.startswith("<"):
        safe_xml = strip_doctype_declarations(text)
        root = SafeET.fromstring(safe_xml.encode("utf-8"))
        for tu in root.iter():
            if not tu.tag.lower().endswith("tu"):
                continue
            tuvs: list[tuple[str, str]] = []
            for child in tu:
                if not child.tag.lower().endswith("tuv"):
                    continue
                lang = (
                    child.attrib.get("{http://www.w3.org/XML/1998/namespace}lang")
                    or child.attrib.get("lang")
                    or ""
                ).strip()
                seg_text = ""
                for sub in child:
                    if sub.tag.lower().endswith("seg"):
                        seg_text = "".join(sub.itertext()).strip()
                        break
                if seg_text:
                    tuvs.append((lang, seg_text))
            if len(tuvs) >= 2:
                sl = tuvs[0][0] or default_source_lang
                tl = tuvs[1][0] or default_target_lang
                entries.append((sl, tl, tuvs[0][1], tuvs[1][1]))
        return entries

    parsed = json.loads(text)
    items = parsed if isinstance(parsed, list) else parsed.get("entries", [])
    if not isinstance(items, list):
        raise ValueError("JSON TM payload must be a list of entries")
    for item in items:
        if not isinstance(item, dict):
            continue
        src = str(item.get("source_text") or item.get("source") or "").strip()
        trg = str(item.get("target_text") or item.get("target") or "").strip()
        if src and trg:
            sl = str(item.get("source_lang") or default_source_lang).strip()
            tl = str(item.get("target_lang") or default_target_lang).strip()
            entries.append((sl, tl, src, trg))
    return entries


def assess_document_file(
    path: Path,
    *,
    filename: str,
    pages: set[int] | None = None,
    pdf_password: str | None = None,
) -> dict[str, Any]:
    """Run fast local preflight on an uploaded document (pages, blocks, estimated tokens)."""
    suffix = path.suffix.lower()
    page_count: int | None = None
    encrypted = False
    recommended_parser = "pymupdf"

    if suffix == ".pdf":
        import pymupdf

        with pymupdf.open(str(path)) as pdf:
            encrypted = bool(pdf.needs_pass)
            if encrypted:
                if (pdf_password and pdf.authenticate(pdf_password)) or (
                    not pdf_password and pdf.authenticate("")
                ):
                    encrypted = False
                else:
                    return {
                        "filename": filename,
                        "format": "pdf",
                        "page_count": int(len(pdf)),
                        "estimated_blocks": 0,
                        "estimated_chars": 0,
                        "estimated_tokens": 0,
                        "encrypted": True,
                        "recommended_parser": "auto",
                    }
            page_count = int(len(pdf))
            sample_n = min(5, page_count)
            low_text = 0
            for i in range(sample_n):
                if len(str(pdf[i].get_text("text") or "").strip()) < 40:
                    low_text += 1
            if sample_n > 0 and low_text * 2 >= sample_n:
                recommended_parser = "vlm"

    with tempfile.TemporaryDirectory(prefix="ubt_assess_") as tmp_dir:
        blobs = BlobStore(Path(tmp_dir) / "blobs")
        doc = parse_document(
            path,
            blobs,
            pdf_parser="pymupdf",
            pages=pages,
            pdf_password=pdf_password,
        )
    translatable = [b for b in doc.blocks if b.translatable]
    est_chars = sum(len(b.source_text) for b in translatable)
    # Conservative token estimate (~1 token per 3.5 chars, x2.3 for prompt + output)
    est_tokens = max(0, int((est_chars / 3.5) * 2.3))
    return {
        "filename": filename,
        "format": doc.source_format,
        "page_count": page_count,
        "estimated_blocks": len(translatable),
        "estimated_chars": est_chars,
        "estimated_tokens": est_tokens,
        "encrypted": encrypted,
        "recommended_parser": recommended_parser if suffix == ".pdf" else "auto",
    }


def render_pdf_page_png(pdf_path: Path, page_num: int, *, dpi: int = 144) -> bytes:
    """Render a 1-based page from ``pdf_path`` into PNG bytes via PyMuPDF."""
    import pymupdf

    with pymupdf.open(str(pdf_path)) as doc:
        if page_num < 1 or page_num > len(doc):
            raise IndexError(f"Page {page_num} out of range (1..{len(doc)})")
        page = doc[page_num - 1]
        pix = page.get_pixmap(dpi=max(72, min(dpi, 200)), alpha=False)
        return bytes(pix.tobytes("png"))


async def probe_provider_connectivity(
    api_base: str,
    api_key: str,
    *,
    timeout_s: float = 10.0,
) -> dict[str, Any]:
    """Send a lightweight GET ``/models`` probe to verify provider reachability & credentials."""
    clean_base = validate_provider_url(api_base)
    headers: dict[str, str] = {}
    if api_key.strip():
        headers["Authorization"] = f"Bearer {api_key.strip()}"
    t0 = time.monotonic()
    try:
        async with httpx.AsyncClient(timeout=timeout_s, trust_env=False) as client:
            resp = await client.get(f"{clean_base}/models", headers=headers)
        latency_ms = int((time.monotonic() - t0) * 1000)
        ok = 200 <= resp.status_code < 300
        detail = (
            f"HTTP {resp.status_code} OK ({latency_ms} ms)"
            if ok
            else f"HTTP {resp.status_code}: {resp.text[:160]}"
        )
        return {
            "ok": ok,
            "status_code": resp.status_code,
            "latency_ms": latency_ms,
            "detail": detail,
        }
    except Exception as exc:  # noqa: BLE001 - connectivity probe must return structured failure
        latency_ms = int((time.monotonic() - t0) * 1000)
        return {
            "ok": False,
            "status_code": None,
            "latency_ms": latency_ms,
            "detail": str(exc),
        }
