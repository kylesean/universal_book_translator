"""Compact multimodal VLM structured PDF page parser for UBT v2.

Sends a PyMuPDF-rasterized page PNG to any OpenAI-compatible multimodal endpoint
(local vLLM / llama.cpp / Ollama or opted-in cloud VLM) and returns structured
Markdown/LaTeX lines with optional grounded bounding boxes.
"""

from __future__ import annotations

import base64
import io
import json
import os
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

import httpx
from PIL import Image

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


@dataclass(frozen=True, slots=True)
class VlmLine:
    text: str
    measured_box: tuple[float, float, float, float] | None = None
    confidence: float = 1.0


@dataclass(frozen=True, slots=True)
class PageTranscript:
    lines: tuple[VlmLine, ...]
    engine: str
    truncated: bool = False


def _is_loopback_url(url: str) -> bool:
    host = (urlparse(url).hostname or "").strip().lower()
    return host in _LOOPBACK_HOSTS


class StructuredVlmDriver:
    """OpenAI-compatible vision driver returning structured Markdown/LaTeX page transcripts."""

    def __init__(
        self,
        *,
        endpoint: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        allow_remote_upload: bool = False,
        timeout_s: float = 120.0,
    ) -> None:
        self.endpoint = (
            endpoint or os.environ.get("UBT_VLM_ENDPOINT") or "http://127.0.0.1:8000/v1"
        ).rstrip("/")
        self.api_key = api_key or os.environ.get("UBT_VLM_API_KEY") or ""
        self.model = model or os.environ.get("UBT_VLM_MODEL") or "auto"
        self.allow_remote_upload = allow_remote_upload or (
            os.environ.get("UBT_ALLOW_PAGE_UPLOAD", "").strip().lower() in {"1", "true", "yes"}
        )
        self.timeout_s = timeout_s

    def recognize(
        self,
        image: Image.Image,
        page_size_pt: tuple[float, float],
        scale: float,
        rotation: int = 0,
    ) -> PageTranscript:
        del page_size_pt, scale, rotation
        if not _is_loopback_url(self.endpoint) and not self.allow_remote_upload:
            raise PermissionError(
                f"Refusing to upload page raster to non-loopback VLM endpoint {self.endpoint!r}; "
                "set UBT_ALLOW_PAGE_UPLOAD=true to opt in."
            )

        buf = io.BytesIO()
        image.convert("RGB").save(buf, format="PNG", optimize=True)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        payload: dict[str, Any] = {
            "model": self.model,
            "temperature": 0.0,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Extract this book page into clean reading-order Markdown. "
                        "Use # / ## headings, $$...$$ for display math, $...$ for inline math, "
                        "and GFM pipe tables for tables. Output ONLY valid JSON: "
                        '{"lines": ["..."]}.'
                    ),
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{b64}"},
                        }
                    ],
                },
            ],
            "response_format": {"type": "json_object"},
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        with httpx.Client(timeout=self.timeout_s, trust_env=False) as client:
            resp = client.post(f"{self.endpoint}/chat/completions", headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()

        choice = data["choices"][0]
        truncated = str(choice.get("finish_reason") or "") == "length"
        raw_content = str(choice["message"]["content"] or "").strip()
        parsed_lines = _parse_lines_payload(raw_content)
        return PageTranscript(
            lines=tuple(VlmLine(text=ln) for ln in parsed_lines if ln.strip()),
            engine=f"vlm:{self.model}",
            truncated=truncated,
        )


def _parse_lines_payload(content: str) -> list[str]:
    text = content.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 2 and lines[-1].strip().startswith("```"):
            text = "\n".join(lines[1:-1]).strip()
    try:
        obj = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"VLM returned malformed JSON transcript: {exc}") from exc
    if not isinstance(obj, dict) or not isinstance(obj.get("lines"), list):
        raise ValueError("VLM JSON transcript missing 'lines' array")
    return [str(x) for x in obj["lines"] if isinstance(x, str)]


__all__ = ["PageTranscript", "StructuredVlmDriver", "VlmLine"]
