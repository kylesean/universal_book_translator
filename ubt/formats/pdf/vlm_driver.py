"""Multimodal VLM document page parser for UBT.

Sends a PyMuPDF-rasterized page PNG to any OpenAI-compatible multimodal OCR/VLM
endpoint (e.g. local ``xiaomi-ocr-0``, ``GLM-OCR``, ``PaddleOCR-VL``, ``olmOCR``,
or an opted-in cloud VLM) and parses its Markdown/LaTeX/OTSL transcript into
clean structured lines/blocks.
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
import threading
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

import httpx
from PIL import Image

from ubt.core.text_decode import sanitize_xml_text

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

#: Default page-to-Markdown prompt compatible with Xiaomi-OCR-0, GLM-OCR, PaddleOCR-VL, and general VLMs.
DEFAULT_VLM_PROMPT = "Convert the document to markdown."

_INLINE_PAREN_MATH_RE = re.compile(r"\\\((.+?)\\\)")
_DISPLAY_BRACKET_MATH_RE = re.compile(r"\\\[([\s\S]+?)\\\]")
_MD_WRAPPER_RE = re.compile(r"^\s*<(?:md|doc)>\s*([\s\S]*?)\s*</(?:md|doc)>\s*$", re.IGNORECASE)
_OTSL_CELL_RE = re.compile(r"<(?:fcel|ecel|lcel|ucel|xcel)>")


@dataclass(frozen=True, slots=True)
class VlmLine:
    text: str
    measured_box: tuple[float, float, float, float] | None = None
    confidence: float = 1.0
    role: str = "text"


@dataclass(frozen=True, slots=True)
class PageTranscript:
    lines: tuple[VlmLine, ...]
    engine: str
    truncated: bool = False


def _is_loopback_url(url: str) -> bool:
    host = (urlparse(url).hostname or "").strip().lower()
    return host in _LOOPBACK_HOSTS


def _unwrap_outer_code_fence(text: str) -> str:
    """Unwrap a single outer ``` fence only when it wraps the entire transcript."""
    if not text.startswith("```"):
        return text
    lines = text.splitlines()
    if len(lines) < 2 or not lines[-1].strip().startswith("```"):
        return text
    # If an intermediate closing fence appears before the last line, the page
    # contains multiple separate code blocks (e.g. code -> prose -> code), NOT
    # one outer markdown/json wrapper.
    for mid in lines[1:-1]:
        if mid.strip().startswith("```"):
            return text
    return "\n".join(lines[1:-1]).strip()


def _normalize_math_outside_code_fences(text: str) -> str:
    """Normalize ``\\(...\\)`` and ``\\[...\\]`` math delimiters without touching code fences."""
    out: list[str] = []
    prose_buf: list[str] = []
    in_fence = False
    for line in text.splitlines():
        if line.strip().startswith("```"):
            if not in_fence:
                if prose_buf:
                    out.append(_normalize_math_delimiters("\n".join(prose_buf)))
                    prose_buf = []
                in_fence = True
                out.append(line)
            else:
                in_fence = False
                out.append(line)
            continue
        if in_fence:
            out.append(line)
        else:
            prose_buf.append(line)
    if prose_buf:
        out.append(_normalize_math_delimiters("\n".join(prose_buf)))
    return "\n".join(out)


def otsl_to_gfm_table(raw: str) -> str:
    """Convert an OTSL table block (``<fcel>...<nl>``) to a clean GFM pipe table."""
    text = raw.strip()
    text = re.sub(r"</?otsl>", "", text, flags=re.IGNORECASE).strip()
    raw_rows = [r for r in re.split(r"<nl>", text, flags=re.IGNORECASE) if r.strip()]
    grid: list[list[str]] = []
    for row in raw_rows:
        parts = _OTSL_CELL_RE.split(row)
        # First element before initial cell tag is empty
        cells = [p.strip().replace("|", "\\|").replace("\n", " ") for p in parts[1:]]
        if cells:
            grid.append(cells)
    if not grid:
        return ""
    width = max(len(r) for r in grid)
    norm = [r + [""] * (width - len(r)) for r in grid]
    header = "| " + " | ".join(norm[0]) + " |"
    sep = "| " + " | ".join("---" for _ in range(width)) + " |"
    body = ["| " + " | ".join(r) + " |" for r in norm[1:]]
    return "\n".join([header, sep, *body])


def parse_vlm_structured_lines(
    content: str,
    *,
    page_size_pt: tuple[float, float] = (612.0, 792.0),
) -> list[VlmLine]:
    """Parse VLM Markdown/LaTeX/OTSL or bbox-grounded JSON into :class:`VlmLine` items."""
    text = _unwrap_outer_code_fence(sanitize_xml_text(content).strip())
    if not text:
        return []
    m_wrap = _MD_WRAPPER_RE.match(text)
    if m_wrap:
        text = m_wrap.group(1).strip()
    if text.startswith("{"):
        try:
            obj = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"VLM returned malformed JSON transcript: {exc}") from exc
        raw_items = obj.get("lines") if isinstance(obj.get("lines"), list) else obj.get("blocks")
        if not isinstance(obj, dict) or not isinstance(raw_items, list):
            raise ValueError("VLM JSON transcript missing 'lines' or 'blocks' array")
        coord_sys = str(obj.get("coord_system") or "normalized_1000").lower()
        pw, ph = page_size_pt
        out: list[VlmLine] = []
        for entry in raw_items:
            if isinstance(entry, str):
                cleaned = _normalize_math_delimiters(entry.strip())
                if cleaned:
                    out.append(VlmLine(text=cleaned))
            elif isinstance(entry, dict):
                raw_txt = _normalize_math_delimiters(str(entry.get("text") or "").strip())
                role = str(entry.get("role") or "text").strip().lower()
                box = _coerce_vlm_bbox(entry.get("bbox"), page_w=pw, page_h=ph, coord_sys=coord_sys)
                if raw_txt or (role == "figure" and box is not None):
                    try:
                        conf = float(entry.get("confidence", 1.0))
                    except (TypeError, ValueError):
                        conf = 1.0
                    out.append(
                        VlmLine(
                            text=raw_txt,
                            measured_box=box,
                            confidence=conf,
                            role=role,
                        )
                    )
        return out
    return [VlmLine(text=blk) for blk in _parse_vlm_markdown_body(text) if blk.strip()]


def _coerce_vlm_bbox(
    raw_box: Any, *, page_w: float, page_h: float, coord_sys: str
) -> tuple[float, float, float, float] | None:
    if not isinstance(raw_box, (list, tuple)) or len(raw_box) != 4:
        return None
    try:
        x0, y0, x1, y1 = (float(v) for v in raw_box)
    except (TypeError, ValueError):
        return None
    if coord_sys in {"normalized_1", "unit", "fraction"}:
        x0, y0, x1, y1 = x0 * page_w, y0 * page_h, x1 * page_w, y1 * page_h
    elif coord_sys == "normalized_1000":
        x0, y0, x1, y1 = (
            x0 / 1000.0 * page_w,
            y0 / 1000.0 * page_h,
            x1 / 1000.0 * page_w,
            y1 / 1000.0 * page_h,
        )
    elif coord_sys not in {"points", "pt", "pdf_pt"} and max(x0, y0, x1, y1) <= 1.0:
        x0, y0, x1, y1 = x0 * page_w, y0 * page_h, x1 * page_w, y1 * page_h
    if x1 <= x0 or y1 <= y0:
        return None
    return (
        max(0.0, min(page_w, x0)),
        max(0.0, min(page_h, y0)),
        max(0.0, min(page_w, x1)),
        max(0.0, min(page_h, y1)),
    )


def parse_vlm_markdown_blocks(content: str) -> list[str]:
    """Parse raw VLM Markdown/LaTeX/OTSL (or JSON ``{"lines": [...]}``) into logical blocks."""
    text = _unwrap_outer_code_fence(sanitize_xml_text(content).strip())
    if not text:
        return []
    m_wrap = _MD_WRAPPER_RE.match(text)
    if m_wrap:
        text = m_wrap.group(1).strip()

    # Support VLMs returning {"lines": [...]} JSON; fail closed on malformed JSON instead of
    # leaking broken JSON syntax into translated prose.
    if text.startswith("{"):
        try:
            obj = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"VLM returned malformed JSON transcript: {exc}") from exc
        if isinstance(obj, dict) and isinstance(obj.get("lines"), list):
            return [
                _normalize_math_delimiters(str(x).strip())
                for x in obj["lines"]
                if isinstance(x, str) and str(x).strip()
            ]
        raise ValueError("VLM JSON transcript missing 'lines' array")

    return _parse_vlm_markdown_body(text)


def _parse_vlm_markdown_body(text: str) -> list[str]:
    # Normalize LaTeX delimiters: \[...\] -> $$...$$ and \(...\) -> $...$ outside code fences
    text = _normalize_math_outside_code_fences(text)

    blocks: list[str] = []
    lines = text.splitlines()
    i = 0
    n = len(lines)

    while i < n:
        ln = lines[i].strip()
        if not ln:
            i += 1
            continue

        # Multi-line display math $$ ... $$
        if ln.startswith("$$"):
            if ln.endswith("$$") and len(ln) > 4:
                blocks.append(ln)
                i += 1
                continue
            buf = [ln]
            i += 1
            while i < n:
                cur = lines[i].strip()
                buf.append(cur)
                i += 1
                if cur.endswith("$$"):
                    break
            blocks.append("\n".join(buf))
            continue

        # OTSL table block (including merged-cell tags <lcel>/<ucel>/<xcel>)
        if "<fcel>" in ln.lower() or "<otsl>" in ln.lower():
            buf = [ln]
            i += 1
            while i < n and any(
                tag in lines[i].lower()
                for tag in ("<fcel>", "<ecel>", "<lcel>", "<ucel>", "<xcel>", "<nl>", "</otsl>")
            ):
                buf.append(lines[i].strip())
                i += 1
            gfm = otsl_to_gfm_table("\n".join(buf))
            if gfm:
                blocks.append(gfm)
            continue

        # Multi-line GFM pipe table
        if ln.startswith("|") and ln.count("|") >= 2:
            buf = [ln]
            i += 1
            while i < n and lines[i].strip().startswith("|") and lines[i].count("|") >= 2:
                buf.append(lines[i].strip())
                i += 1
            blocks.append("\n".join(buf))
            continue

        # Headings or Markdown image placeholders stand alone
        if ln.startswith("#") or ln.startswith("!["):
            blocks.append(ln)
            i += 1
            continue

        # Fenced code block
        if ln.startswith("```"):
            buf = [ln]
            i += 1
            while i < n:
                buf.append(lines[i])
                if lines[i].strip().startswith("```"):
                    i += 1
                    break
                i += 1
            blocks.append("\n".join(buf))
            continue

        # Regular paragraph / list run until blank line or block opener
        buf = [ln]
        i += 1
        while i < n:
            nxt = lines[i].strip()
            if (
                not nxt
                or nxt.startswith(("#", "![", "$$", "|", "```"))
                or "<fcel>" in nxt
                or "<otsl>" in nxt.lower()
            ):
                break
            buf.append(nxt)
            i += 1
        blocks.append(" ".join(buf))

    return blocks


def _normalize_math_delimiters(text: str) -> str:
    text = _DISPLAY_BRACKET_MATH_RE.sub(lambda m: f"\n$$\n{m.group(1).strip()}\n$$\n", text)
    text = _INLINE_PAREN_MATH_RE.sub(lambda m: f"${m.group(1).strip()}$", text)
    return text


class StructuredVlmDriver:
    """OpenAI-compatible vision driver returning clean Markdown/LaTeX/OTSL page transcripts."""

    def __init__(
        self,
        *,
        endpoint: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        prompt: str | None = None,
        allow_remote_upload: bool = False,
        timeout_s: float = 120.0,
    ) -> None:
        self.endpoint = (
            endpoint or os.environ.get("UBT_VLM_ENDPOINT") or "http://127.0.0.1:9090/v1"
        ).rstrip("/")
        self.api_key = api_key if api_key is not None else (os.environ.get("UBT_VLM_API_KEY") or "")
        self.model = model or os.environ.get("UBT_VLM_MODEL") or "xiaomi-ocr-0"
        self.prompt = prompt or os.environ.get("UBT_VLM_PROMPT") or DEFAULT_VLM_PROMPT
        self.allow_remote_upload = allow_remote_upload or (
            os.environ.get("UBT_ALLOW_PAGE_UPLOAD", "").strip().lower() in {"1", "true", "yes"}
        )
        self.timeout_s = timeout_s
        self._tls = threading.local()
        self._clients_lock = threading.Lock()
        self._clients: list[httpx.Client] = []

    def _thread_client(self) -> httpx.Client:
        client: httpx.Client | None = getattr(self._tls, "client", None)
        if client is None or client.is_closed:
            client = httpx.Client(
                timeout=self.timeout_s,
                trust_env=False,
                limits=httpx.Limits(max_connections=16, max_keepalive_connections=8),
            )
            self._tls.client = client
            with self._clients_lock:
                self._clients.append(client)
        return client

    def close(self) -> None:
        with self._clients_lock:
            clients = list(self._clients)
            self._clients.clear()
        for client in clients:
            if not client.is_closed:
                client.close()

    def recognize(
        self,
        image: Image.Image,
        page_size_pt: tuple[float, float],
        scale: float,
        rotation: int = 0,
    ) -> PageTranscript:
        del scale, rotation
        if not _is_loopback_url(self.endpoint) and not self.allow_remote_upload:
            raise PermissionError(
                f"Refusing to upload page raster to non-loopback VLM endpoint {self.endpoint!r}; "
                "set UBT_ALLOW_PAGE_UPLOAD=true to opt in."
            )

        buf = io.BytesIO()
        rgb_img = image if image.mode == "RGB" else image.convert("RGB")
        rgb_img.save(buf, format="PNG", compress_level=1)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        payload: dict[str, Any] = {
            "model": self.model,
            "temperature": 0.0,
            "max_tokens": 4096,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{b64}"},
                        },
                        {"type": "text", "text": self.prompt},
                    ],
                },
            ],
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        client = self._thread_client()
        data: dict[str, Any] | None = None
        last_exc: Exception | None = None
        for attempt in range(3):
            try:
                resp = client.post(
                    f"{self.endpoint}/chat/completions", headers=headers, json=payload
                )
                if resp.status_code in {429, 500, 502, 503, 504} and attempt < 2:
                    import time

                    time.sleep(min(8.0, 0.5 * (2**attempt)))
                    continue
                resp.raise_for_status()
                data = resp.json()
                break
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_exc = exc
                if attempt < 2:
                    import time

                    time.sleep(min(8.0, 0.5 * (2**attempt)))
                    continue
                raise
        if not isinstance(data, dict):
            raise RuntimeError(f"VLM request failed after retries: {last_exc}")

        choices = data.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise ValueError("VLM response missing valid 'choices' entry")
        choice = choices[0]
        truncated = str(choice.get("finish_reason") or "") == "length"
        msg = choice.get("message")
        raw_content = str(msg.get("content") or "").strip() if isinstance(msg, dict) else ""
        parsed_lines = parse_vlm_structured_lines(raw_content, page_size_pt=page_size_pt)
        return PageTranscript(
            lines=tuple(parsed_lines),
            engine=f"vlm:{self.model}",
            truncated=truncated,
        )


__all__ = [
    "DEFAULT_VLM_PROMPT",
    "PageTranscript",
    "StructuredVlmDriver",
    "VlmLine",
    "otsl_to_gfm_table",
    "parse_vlm_markdown_blocks",
    "parse_vlm_structured_lines",
]
