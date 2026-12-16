"""2026-12 frontier local VLM document parsing driver (``vlm-structured``).

Replaces legacy patched-runtime OCR hacks with a unified OpenAI-compatible vision
driver tailored to compact sub-1.5B bbox-preserving document parsing VLMs served
via **vLLM** or **llama.cpp / Ollama**:

- ``ovisocr2`` (~0.8B, ~1.7 GB weights, OmniDocBench v1.6 ~96.47, spatial bbox retention)
- ``paddleocr-vl-1.6`` (~0.9B, ~1.9 GB weights, Apache 2.0, warped/curved scans & formulas)
- ``glm-ocr`` (~1.3B, ~2.7 GB weights, MIT, dense charts, tables, and formulas)
- ``lightonocr-3`` (0.8B / 4B, Apache 2.0, olmOCR-Bench leader, clean Markdown)
- ``hunyuanocr-1.5`` (~1B, DFlash speculative decoding + ``llama.cpp`` native)
- ``granite-docling`` (258M, Apache 2.0, ultra-lightweight CPU / edge layout parser)

Unlike text-only vision chat drivers, :class:`StructuredVlmOcrDriver` requests and
parses grounded bounding boxes (JSON blocks or grounded ``[x0, y0, x1, y1]`` spans),
transforms them through :class:`PageBBoxResolver` + :func:`undo_page_rotation` into
unrotated PDF point coordinates, and sets ``measured_boxes=True`` whenever grounded
geometry is verified — enabling direct VLM scan ingestion for both ``faithful`` and
``readable`` delivery contracts.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import os
import re
from dataclasses import dataclass
from typing import Any

import httpx

from ubt.adapters.pdf.coordinate_resolver import PageBBoxResolver, undo_page_rotation
from ubt.adapters.pdf.vlm.drivers.cloud_driver import _record_ocr_usage
from ubt.adapters.pdf.vlm.types import PageTranscript, VlmLine

logger = logging.getLogger(__name__)

DEFAULT_LOCAL_VLM_ENDPOINT = "http://localhost:8000/v1"


@dataclass(frozen=True)
class VlmOcrProfile:
    """Descriptor for a 2026-12 compact local document parsing VLM."""

    name: str
    default_model: str
    params_b: float
    license: str
    bbox_capable: bool
    coord_system: str  # "normalized_1000" | "pixel" | "auto"
    recommended_runtime: str
    system_prompt: str


_STRUCTURED_JSON_PROMPT = (
    "You are a precision document layout and OCR parser. "
    "Extract every readable text block, heading, formula (as LaTeX), and table cell "
    "in strict natural reading order. Return ONLY a JSON object with schema: "
    '{"coord_system": "normalized_1000", "lines": [{"text": "...", '
    '"bbox": [x0, y0, x1, y1], "role": "prose|heading|formula|table|caption|footnote", '
    '"confidence": 0.99}]}. Coordinates are [0..1000] top-left origin.'
)

_MARKDOWN_PROMPT = (
    "You are a precision document OCR parser. Transcribe the full page in strict "
    "natural reading order with clean Markdown structure and LaTeX formulas ($...$ / $$...$$). "
    "Do not add explanations or commentary."
)

#: Canonical 2026-12 local VLM document parser profiles.
VLM_OCR_PROFILES: dict[str, VlmOcrProfile] = {
    "ovisocr2": VlmOcrProfile(
        name="ovisocr2",
        default_model="AIDC-AI/OvisOCR2",
        params_b=0.8,
        license="Apache-2.0",
        bbox_capable=True,
        coord_system="normalized_1000",
        recommended_runtime="vllm",
        system_prompt=_STRUCTURED_JSON_PROMPT,
    ),
    "paddleocr-vl-1.6": VlmOcrProfile(
        name="paddleocr-vl-1.6",
        default_model="PaddlePaddle/PaddleOCR-VL-1.6",
        params_b=0.9,
        license="Apache-2.0",
        bbox_capable=True,
        coord_system="normalized_1000",
        recommended_runtime="vllm",
        system_prompt=_STRUCTURED_JSON_PROMPT,
    ),
    "glm-ocr": VlmOcrProfile(
        name="glm-ocr",
        default_model="zai-org/GLM-OCR",
        params_b=1.3,
        license="MIT",
        bbox_capable=True,
        coord_system="normalized_1000",
        recommended_runtime="vllm",
        system_prompt=_STRUCTURED_JSON_PROMPT,
    ),
    "lightonocr-3": VlmOcrProfile(
        name="lightonocr-3",
        default_model="lightonai/LightOnOCR-3-1B",
        params_b=1.0,
        license="Apache-2.0",
        bbox_capable=False,
        coord_system="normalized_1000",
        recommended_runtime="vllm",
        system_prompt=_MARKDOWN_PROMPT,
    ),
    "hunyuanocr-1.5": VlmOcrProfile(
        name="hunyuanocr-1.5",
        default_model="tencent/HunyuanOCR-1.5",
        params_b=1.0,
        license="Tencent-Hunyuan",
        bbox_capable=True,
        coord_system="normalized_1000",
        recommended_runtime="llama.cpp",
        system_prompt=_STRUCTURED_JSON_PROMPT,
    ),
    "granite-docling": VlmOcrProfile(
        name="granite-docling",
        default_model="ibm-granite/granite-docling-258M",
        params_b=0.258,
        license="Apache-2.0",
        bbox_capable=True,
        coord_system="normalized_1000",
        recommended_runtime="llama.cpp",
        system_prompt=_STRUCTURED_JSON_PROMPT,
    ),
}

_GROUNDED_BOX_RE = re.compile(
    r"(?:<\|box_start\|>\s*\(?\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\)?\s*,?\s*"
    r"\(?\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\)?\s*<\|box_end\|>"
    r"|\[\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\])"
    r"\s*(.+)"
)
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


def infer_vlm_profile(model: str | None, explicit_profile: str | None = None) -> VlmOcrProfile:
    """Resolve the best matching 2026-12 VLM OCR profile from explicit name or model slug."""
    if explicit_profile and explicit_profile.strip().lower() in VLM_OCR_PROFILES:
        return VLM_OCR_PROFILES[explicit_profile.strip().lower()]
    slug = (model or "").strip().lower()
    if "ovis" in slug:
        return VLM_OCR_PROFILES["ovisocr2"]
    if "paddle" in slug:
        return VLM_OCR_PROFILES["paddleocr-vl-1.6"]
    if "glm" in slug:
        return VLM_OCR_PROFILES["glm-ocr"]
    if "lighton" in slug:
        return VLM_OCR_PROFILES["lightonocr-3"]
    if "hunyuan" in slug:
        return VLM_OCR_PROFILES["hunyuanocr-1.5"]
    if "granite" in slug or "docling" in slug:
        return VLM_OCR_PROFILES["granite-docling"]
    return VLM_OCR_PROFILES["paddleocr-vl-1.6"]


def is_structured_vlm_model(model: str | None) -> bool:
    """True when ``model`` names one of the 2026-12 compact document-parsing VLMs."""
    slug = (model or "").strip().lower()
    return any(
        token in slug
        for token in (
            "ovisocr",
            "paddleocr-vl",
            "glm-ocr",
            "lightonocr",
            "hunyuanocr",
            "granite-docling",
        )
    )


def parse_structured_vlm_output(
    content: str,
    *,
    resolver: PageBBoxResolver,
    default_coord_system: str = "normalized_1000",
) -> tuple[list[VlmLine], bool]:
    """Parse structured JSON or grounded-box text output into :class:`VlmLine` records.

    Returns ``(lines, has_measured_boxes)``.
    """
    cleaned = _CODE_FENCE_RE.sub("", (content or "").strip()).strip()
    if not cleaned:
        return [], False

    # Path 1: Structured JSON payload ({"coord_system": ..., "lines": [...]}) or JSON array.
    if cleaned.startswith(("{", "[")):
        try:
            parsed = json.loads(cleaned)
            raw_items: list[Any]
            coord_sys = default_coord_system
            if isinstance(parsed, dict):
                coord_sys = str(parsed.get("coord_system") or default_coord_system)
                raw_items = list(parsed.get("lines") or parsed.get("blocks") or [])
            elif isinstance(parsed, list):
                raw_items = parsed
            else:
                raw_items = []

            lines: list[VlmLine] = []
            for item in raw_items:
                if not isinstance(item, dict):
                    continue
                text = str(item.get("text") or item.get("content") or "").strip()
                if not text:
                    continue
                raw_box = item.get("bbox") or item.get("box")
                measured_box: tuple[float, float, float, float] | None = None
                if isinstance(raw_box, (list, tuple)) and len(raw_box) == 4:
                    try:
                        coords = [float(c) for c in raw_box]
                        if coords[2] > coords[0] and coords[3] > coords[1]:
                            measured_box = resolver.resolve_bbox(coords, coord_system=coord_sys)
                    except (TypeError, ValueError):
                        measured_box = None
                conf = float(item.get("confidence", 1.0))
                lines.append(
                    VlmLine(
                        text=text,
                        confidence=max(0.0, min(1.0, conf)),
                        measured_box=measured_box,
                    )
                )
            if lines:
                return lines, any(ln.measured_box is not None for ln in lines)
        except json.JSONDecodeError:
            pass

    # Path 2: Grounded box tokens per line (<|box_start|>... or [x0, y0, x1, y1] text).
    grounded_lines: list[VlmLine] = []
    any_box = False
    for raw_ln in cleaned.splitlines():
        ln = raw_ln.strip()
        if not ln:
            continue
        m = _GROUNDED_BOX_RE.match(ln)
        if m:
            nums = [
                float(v)
                for v in (m.groups()[:4] if m.group(1) is not None else m.groups()[4:8])
                if v is not None
            ]
            text = (m.group(9) or "").strip()
            if text and len(nums) == 4 and nums[2] > nums[0] and nums[3] > nums[1]:
                box = resolver.resolve_bbox(nums, coord_system=default_coord_system)
                grounded_lines.append(VlmLine(text=text, confidence=1.0, measured_box=box))
                any_box = True
                continue
        grounded_lines.append(VlmLine(text=ln, confidence=1.0, measured_box=None))
    return grounded_lines, any_box


class StructuredVlmOcrDriver:
    """OpenAI-compatible vLLM / llama.cpp driver for 2026-12 compact document-parsing VLMs."""

    name = "vlm-structured"

    def __init__(
        self,
        *,
        endpoint: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        profile: str | None = None,
        timeout: float = 60.0,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.endpoint = (
            endpoint or os.environ.get("UBT_OCR_ENDPOINT") or DEFAULT_LOCAL_VLM_ENDPOINT
        ).rstrip("/")
        self.api_key = api_key or os.environ.get("UBT_OCR_API_KEY")
        self.timeout = timeout
        self.extra_headers = dict(extra_headers or {})
        self.profile = infer_vlm_profile(
            model or os.environ.get("UBT_OCR_MODEL"),
            explicit_profile=profile or os.environ.get("UBT_OCR_VLM_PROFILE"),
        )
        self.model = (
            model or os.environ.get("UBT_OCR_MODEL") or self.profile.default_model
        ).strip()
        self.measured_boxes = self.profile.bbox_capable

    def recognize(
        self,
        image: Any,
        page_size_pt: tuple[float, float],
        scale: float,
        rotation: int = 0,
        origin_pt: tuple[float, float] = (0.0, 0.0),
    ) -> PageTranscript:
        """Send rendered page PNG/JPEG to local vLLM/llama.cpp VLM and parse grounded blocks."""
        buf = io.BytesIO()
        if hasattr(image, "convert"):
            image.convert("RGB").save(buf, format="JPEG", quality=92)
        elif hasattr(image, "save"):
            image.save(buf, format="JPEG", quality=92)
        else:
            raise TypeError(f"Expected PIL Image, got {type(image)}")

        img_w = float(getattr(image, "width", page_size_pt[0] * scale))
        img_h = float(getattr(image, "height", page_size_pt[1] * scale))
        b64_str = base64.b64encode(buf.getvalue()).decode("ascii")
        data_uri = f"data:image/jpeg;base64,{b64_str}"

        headers = {"Content-Type": "application/json"}
        if self.extra_headers:
            headers.update(self.extra_headers)
        if self.api_key and "Authorization" not in headers:
            headers["Authorization"] = f"Bearer {self.api_key}"

        chat_url = (
            self.endpoint
            if self.endpoint.endswith("/chat/completions")
            else f"{self.endpoint}/chat/completions"
        )
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": self.profile.system_prompt},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                "Parse this document page into structured blocks with bounding boxes."
                                if self.profile.bbox_capable
                                else "Transcribe this document page cleanly in natural reading order."
                            ),
                        },
                        {"type": "image_url", "image_url": {"url": data_uri}},
                    ],
                },
            ],
            "temperature": 0.0,
        }

        try:
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.post(chat_url, json=payload, headers=headers)
                resp.raise_for_status()
                data = resp.json()
                _record_ocr_usage(self.model, data.get("usage"))
                choice = data["choices"][0]
                content = str(choice["message"]["content"] or "")
                finish_reason = choice.get("finish_reason")
        except Exception as exc:
            raise RuntimeError(
                f"Structured VLM OCR ({self.profile.name}) failed at {chat_url}: {exc}"
            ) from exc

        truncated = str(finish_reason or "") == "length"
        resolver = PageBBoxResolver(
            page_width=page_size_pt[0],
            page_height=page_size_pt[1],
            image_width=img_w,
            image_height=img_h,
            rotation=undo_page_rotation(rotation),
            origin_x=origin_pt[0],
            origin_y=origin_pt[1],
        )
        lines, has_boxes = parse_structured_vlm_output(
            content,
            resolver=resolver,
            default_coord_system=self.profile.coord_system,
        )
        self.measured_boxes = has_boxes
        logger.info(
            "Structured VLM OCR [%s / %s] parsed %d blocks (measured_boxes=%s)",
            self.profile.name,
            self.model,
            len(lines),
            has_boxes,
        )
        return PageTranscript(
            lines=tuple(lines),
            engine=f"vlm-structured:{self.profile.name}:{self.model}",
            measured_boxes=has_boxes,
            truncated=truncated,
        )


__all__ = [
    "DEFAULT_LOCAL_VLM_ENDPOINT",
    "StructuredVlmOcrDriver",
    "VLM_OCR_PROFILES",
    "VlmOcrProfile",
    "infer_vlm_profile",
    "is_structured_vlm_model",
    "parse_structured_vlm_output",
]
