"""Helper routines for UBT REST API (preflight, page preview, import/export, provider probe)."""

from __future__ import annotations

import csv
import io
import ipaddress
import json
import tempfile
import time
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
from defusedxml import ElementTree as SafeET

from ubt.core.pages import parse_pages_spec
from ubt.core.text_decode import decode_markup
from ubt.core.xml_safety import strip_doctype_declarations
from ubt.formats import LayoutVariant, PdfRenderMode, parse_document
from ubt.ir import BlobStore
from ubt.render.facsimile import babeldoc_available

__all__ = [
    "assess_document_file",
    "parse_glossary_import",
    "parse_pages_spec",
    "parse_tm_import",
    "probe_provider_connectivity",
    "render_pdf_page_png",
    "validate_provider_url",
]


_BLOCKED_METADATA_HOSTS: frozenset[str] = frozenset(
    {"metadata.google.internal", "metadata.goog", "instance-data"}
)


def _is_blocked_metadata_host(hostname: str | None) -> bool:
    if not hostname:
        return True
    host = hostname.strip().lower().rstrip(".")
    if host in _BLOCKED_METADATA_HOSTS:
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    return ip.is_link_local or str(ip) == "fd00:ec2::254"


def _parse_strict_bool(value: Any, *, default: bool = True) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value).strip().lower() not in {"0", "false", "no", "off", ""}


def validate_provider_url(api_base: str) -> str:
    """Validate that a provider API base URL uses http(s) and avoids cloud metadata IPs."""
    cleaned = api_base.strip().rstrip("/")
    parsed = urlparse(cleaned)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"Invalid provider api_base URL: {api_base!r}")
    if _is_blocked_metadata_host(parsed.hostname):
        raise ValueError(f"Provider api_base host is blocked (metadata/link-local): {api_base!r}")
    return cleaned


def parse_glossary_import(raw: bytes, filename: str) -> list[tuple[str, str, bool, str]]:
    """Parse a JSON or CSV glossary payload into ``(source, target, strict, notes)`` rows."""
    text = decode_markup(raw).strip()
    if not text:
        return []
    rows: list[tuple[str, str, bool, str]] = []
    if filename.lower().endswith(".json") or text.startswith(("[", "{")):
        parsed = json.loads(text)
        if isinstance(parsed, list):
            items = parsed
        elif isinstance(parsed, dict):
            items = parsed.get("terms", [])
        else:
            raise ValueError("JSON glossary must be a list of term objects")
        if not isinstance(items, list):
            raise ValueError("JSON glossary must be a list of term objects")
        for item in items:
            if not isinstance(item, dict):
                continue
            src = str(item.get("source_term") or item.get("source") or "").strip()
            trg = str(item.get("target_term") or item.get("target") or "").strip()
            if src and trg:
                strict = _parse_strict_bool(item.get("strict", True), default=True)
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
    if isinstance(parsed, list):
        items = parsed
    elif isinstance(parsed, dict):
        items = parsed.get("entries", [])
    else:
        raise ValueError("JSON TM payload must be a list of entries")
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
    """Run fast local preflight on an uploaded document (pages, blocks, estimated tokens, engine recommendation)."""
    suffix = path.suffix.lower()
    page_count: int | None = None
    encrypted = False
    recommended_parser = "fast"
    has_facsimile = babeldoc_available()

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
                        "recommended_pdf_mode": "reflow",
                        "recommended_layout": "single",
                        "recommended_pdf_mode_reason": "encrypted_pdf",
                        "facsimile_available": has_facsimile,
                    }
            page_count = int(len(pdf))
            selected = [p for p in range(1, page_count + 1) if pages is None or p in pages]
            sample_step = max(1, len(selected) // 5) if selected else 1
            sample_pages = selected[::sample_step][:5]
            sample_set = set(sample_pages)
            low_text = 0
            multi_col_pages = 0
            visual_rich_pages = 0
            est_blocks = 0
            est_chars = 0

            # Single-pass zero-rasterization preflight: reuses each sampled page's block list
            # for scanned/multi-column detection AND block/char totals, and short-circuits
            # vector drawing scans as soon as layout classification is decided.
            for pno in selected:
                page = pdf[pno - 1]
                crop = page.cropbox
                raw_blocks = page.get_text("blocks", clip=crop)
                page_chars = 0
                is_sample = pno in sample_set
                page_w = max(1.0, float(crop.width)) if is_sample else 1.0
                crop_x0 = float(crop.x0) if is_sample else 0.0
                left_blocks = 0
                right_blocks = 0
                for blk in raw_blocks:
                    # blk = (x0, y0, x1, y1, text, block_no, block_type); type 0 == text
                    if len(blk) >= 7 and int(blk[6]) == 0:
                        txt = str(blk[4] or "").strip()
                        if txt:
                            est_blocks += 1
                            tlen = len(txt)
                            est_chars += tlen
                            if is_sample:
                                page_chars += tlen
                                x0, x1 = float(blk[0]) - crop_x0, float(blk[2]) - crop_x0
                                bw = x1 - x0
                                if x1 <= page_w * 0.52 and bw >= page_w * 0.12:
                                    left_blocks += 1
                                elif x0 >= page_w * 0.48 and bw >= page_w * 0.12:
                                    right_blocks += 1

                if is_sample:
                    if page_chars < 40:
                        low_text += 1
                    else:
                        if left_blocks >= 2 and right_blocks >= 2:
                            multi_col_pages += 1
                        if multi_col_pages == 0 and visual_rich_pages == 0 and page_count <= 80:
                            if len(page.get_images(full=False)) > 0:
                                visual_rich_pages += 1
                            else:
                                get_cd = getattr(page, "get_cdrawings", page.get_drawings)
                                drawing_primitives = 0
                                for d in get_cd():
                                    drawing_primitives += len(d.get("items") or ())
                                    if drawing_primitives >= 15:
                                        visual_rich_pages += 1
                                        break

            is_scanned = bool(sample_pages) and low_text * 2 >= len(sample_pages)
            if is_scanned:
                recommended_parser = "vision"
                recommended_pdf_mode: PdfRenderMode = "reflow"
                recommended_layout: LayoutVariant = "single"
                mode_reason = "scanned_pdf"
            elif multi_col_pages >= 1 and page_count <= 80:
                recommended_pdf_mode = "facsimile"
                recommended_layout = "facsimile"
                if babeldoc_available():
                    recommended_parser = "facsimile"
                mode_reason = "academic_multi_column"
            elif visual_rich_pages >= 1 and page_count <= 80:
                recommended_pdf_mode = "facsimile"
                recommended_layout = "facsimile"
                if babeldoc_available():
                    recommended_parser = "facsimile"
                mode_reason = "visual_rich_pdf"
            else:
                recommended_pdf_mode = "reflow"
                recommended_layout = "single"
                mode_reason = "long_form_book"

            est_tokens = max(0, int((est_chars / 3.5) * 2.3))
            return {
                "filename": filename,
                "format": "pdf",
                "page_count": page_count,
                "estimated_blocks": est_blocks,
                "estimated_chars": est_chars,
                "estimated_tokens": est_tokens,
                "encrypted": False,
                "recommended_parser": recommended_parser,
                "recommended_pdf_mode": recommended_pdf_mode,
                "recommended_layout": recommended_layout,
                "recommended_pdf_mode_reason": mode_reason,
                "facsimile_available": has_facsimile,
            }

    with tempfile.TemporaryDirectory(prefix="ubt_assess_") as tmp_dir:
        blobs = BlobStore(Path(tmp_dir) / "blobs")
        doc = parse_document(
            path,
            blobs,
            pdf_parser="fast",
            pages=pages,
            pdf_password=pdf_password,
        )
    translatable = [b for b in doc.blocks if b.translatable]
    est_chars = sum(len(b.source_text) for b in translatable)
    # Conservative token estimate (~1 token per 3.5 chars, x2.3 for prompt + output)
    est_tokens = max(0, int((est_chars / 3.5) * 2.3))
    sec_stats: dict[str, tuple[int, int]] = {}
    for blk in translatable:
        cnt, chars = sec_stats.get(blk.section_id, (0, 0))
        sec_stats[blk.section_id] = (cnt + 1, chars + len(blk.source_text))
    sections_payload = [
        {
            "section_id": sec.section_id,
            "title": sec.title,
            "estimated_blocks": sec_stats[sec.section_id][0],
            "estimated_chars": sec_stats[sec.section_id][1],
        }
        for sec in doc.sections
        if sec.section_id in sec_stats
    ]
    return {
        "filename": filename,
        "format": doc.source_format,
        "page_count": page_count,
        "estimated_blocks": len(translatable),
        "estimated_chars": est_chars,
        "estimated_tokens": est_tokens,
        "encrypted": encrypted,
        "recommended_parser": recommended_parser if suffix == ".pdf" else "auto",
        "recommended_pdf_mode": "reflow",
        "recommended_layout": "single",
        "recommended_pdf_mode_reason": "non_pdf_source",
        "facsimile_available": has_facsimile,
        "sections": sections_payload,
    }


@lru_cache(maxsize=64)
def _render_pdf_page_png_cached(
    resolved_path: str,
    mtime_ns: int,
    size_bytes: int,
    page_num: int,
    clamped_dpi: int,
) -> bytes:
    del mtime_ns, size_bytes
    import pymupdf

    with pymupdf.open(resolved_path) as doc:
        if page_num < 1 or page_num > len(doc):
            raise IndexError(f"Page {page_num} out of range (1..{len(doc)})")
        page = doc[page_num - 1]
        pix = page.get_pixmap(dpi=clamped_dpi, alpha=False)
        return bytes(pix.tobytes("png"))


def render_pdf_page_png(pdf_path: Path, page_num: int, *, dpi: int = 144) -> bytes:
    """Render a 1-based page from ``pdf_path`` into PNG bytes via PyMuPDF (LRU cached)."""
    resolved = Path(pdf_path).resolve()
    stat = resolved.stat()
    clamped_dpi = max(72, min(dpi, 200))
    return _render_pdf_page_png_cached(
        str(resolved),
        stat.st_mtime_ns,
        stat.st_size,
        page_num,
        clamped_dpi,
    )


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
