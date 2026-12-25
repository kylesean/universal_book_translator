"""Runtime prerequisite diagnostics for CLI, REST API, and Web Console."""

from __future__ import annotations

import importlib.util
import os
import sys

from pydantic import BaseModel

from ubt import __version__
from ubt.engine.config import Settings
from ubt.engine.qe import comet_available, qe_local_available
from ubt.formats.pdf import VlmPreset, resolve_vlm_preset
from ubt.render.facsimile import babeldoc_available, babeldoc_version
from ubt.render.typst import MITEX_VERSION, mitex_available, typst_available, typst_version
from ubt.store.models import ProviderRecord


class DoctorCheckItem(BaseModel):
    name: str
    ok: bool
    detail: str


class DoctorReport(BaseModel):
    version: str
    ok: bool
    checks: list[DoctorCheckItem]


_VALID_VLM_PRESETS: frozenset[str] = frozenset(
    {"auto", "mineru2.5", "paddleocr-vl", "glm-ocr", "deepseek-ocr", "generic"}
)


def _coerce_vlm_preset(raw: str | None) -> VlmPreset:
    clean = (raw or "auto").strip().lower()
    if clean in _VALID_VLM_PRESETS:
        return clean  # type: ignore[return-value]
    return "auto"


def collect_doctor_report(
    settings: Settings,
    *,
    fast_provider: ProviderRecord | None = None,
    strong_provider: ProviderRecord | None = None,
    vision_provider: ProviderRecord | None = None,
) -> DoctorReport:
    """Inspect runtime prerequisites across PDF parsing, Typst/MiTeX, BabelDOC sandbox, QE, and 3-role models."""
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    has_pymupdf = importlib.util.find_spec("pymupdf") is not None
    has_typst = typst_available()
    t_ver = typst_version() if has_typst else None
    has_mitex = mitex_available()
    has_babeldoc = babeldoc_available()
    babeldoc_ver = babeldoc_version() if has_babeldoc else None
    has_qe_local = qe_local_available()
    has_comet = comet_available()
    if vision_provider is not None:
        vlm_ep = vision_provider.api_base
        vlm_model = vision_provider.model
        vlm_preset = resolve_vlm_preset(vlm_model, _coerce_vlm_preset(vision_provider.vlm_preset))
        vlm_source = f"provider={vision_provider.name}"
    else:
        vlm_ep = (
            settings.vlm_endpoint
            or os.environ.get("UBT_VLM_ENDPOINT")
            or "http://127.0.0.1:9090/v1"
        )
        vlm_model = settings.vlm_model or os.environ.get("UBT_VLM_MODEL") or "xiaomi-ocr-0"
        vlm_preset = resolve_vlm_preset(vlm_model, settings.vlm_preset)
        vlm_source = "env"

    eff_strong_model = (
        strong_provider.model if strong_provider is not None else settings.strong_model
    )
    has_key = (
        fast_provider.api_key_set
        if fast_provider is not None
        else bool(settings.api_key and settings.api_key.get_secret_value().strip())
    )
    active_fast_model = fast_provider.model if fast_provider is not None else settings.model

    cascade_detail = (
        f"enabled ({eff_strong_model}, qe<{settings.cascade_qe_threshold:.2f}, max={int(settings.cascade_max_fraction * 100)}%)"
        + (f" [provider={strong_provider.name}]" if strong_provider is not None else "")
        if settings.cascade_enabled and eff_strong_model
        else (
            f"manual only ({eff_strong_model}"
            + (f" [provider={strong_provider.name}]" if strong_provider is not None else "")
            + "; auto-cascade off)"
            if eff_strong_model
            else (
                "enabled (configure a Strong provider in Models & Providers or set UBT_STRONG_MODEL)"
                if settings.cascade_enabled
                else "disabled (UBT_CASCADE_ENABLED=false)"
            )
        )
    )

    checks = [
        DoctorCheckItem(name="python", ok=sys.version_info >= (3, 12), detail=py_ver),
        DoctorCheckItem(
            name="pymupdf", ok=has_pymupdf, detail="installed" if has_pymupdf else "missing"
        ),
        DoctorCheckItem(name="typst", ok=has_typst, detail=t_ver or "binary not found on PATH"),
        DoctorCheckItem(
            name="mitex",
            ok=has_mitex,
            detail=f"bundled offline (@local/mitex:{MITEX_VERSION})"
            if has_mitex
            else "offline package missing",
        ),
        DoctorCheckItem(
            name="babeldoc_facsimile",
            ok=True,
            detail=f"installed ({babeldoc_ver}, isolated subprocess sandbox ready)"
            if has_babeldoc
            else "optional extra not installed (install: uv sync --extra facsimile)",
        ),
        DoctorCheckItem(
            name="qe_engine",
            ok=True,
            detail=(
                "layer0 built-in"
                + (" + MetricX-24 (transformers/torch)" if has_qe_local else "")
                + (" + COMET/XCOMET" if has_comet else "")
                + ("" if has_qe_local else " (optional neural QE: uv sync --extra qe)")
            ),
        ),
        DoctorCheckItem(
            name="vision_vlm_parser",
            ok=True,
            detail=f"{vlm_model} (preset={vlm_preset}, {vlm_source}) @ {vlm_ep}"
            + (
                f" [fallback={settings.vlm_fallback_endpoint}]"
                if settings.vlm_fallback_endpoint
                else ""
            ),
        ),
        DoctorCheckItem(
            name="strong_model_cascade",
            ok=True,
            detail=cascade_detail,
        ),
        DoctorCheckItem(
            name="llm_api_key",
            ok=True,
            detail=f"configured ({active_fast_model})"
            + (f" [provider={fast_provider.name}]" if fast_provider is not None else "")
            if has_key or fast_provider is not None
            else "unset (configure in Web Console Providers, MCP Agent, or UBT_API_KEY)",
        ),
    ]
    return DoctorReport(
        version=__version__,
        ok=all(c.ok for c in checks),
        checks=checks,
    )


__all__ = ["DoctorCheckItem", "DoctorReport", "collect_doctor_report"]
