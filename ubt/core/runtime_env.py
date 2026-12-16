"""Centralized typed readers for process-level ``UBT_*`` runtime environment toggles.

Direct ``os.environ`` / ``os.getenv`` lookups scattered across adapters and stages
make operational defaults hard to audit and test. Keep process-level runtime
environment switches in one leaf module so both core and adapters share one
canonical owner.
"""

from __future__ import annotations

import os

_TRUTHY = frozenset({"1", "true", "yes", "on"})
_FALSY = frozenset({"0", "false", "no", "off"})


def env_bool(name: str, *, default: bool = False) -> bool:
    """Read a boolean ``UBT_*`` environment toggle with consistent parsing."""
    raw = os.environ.get(name)
    if raw is None:
        return default
    norm = raw.strip().lower()
    if norm in _TRUTHY:
        return True
    if norm in _FALSY:
        return False
    return default


def env_str(name: str, *, default: str = "") -> str:
    """Read a string ``UBT_*`` environment variable, returning ``default`` if unset/blank."""
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip()


def docling_process_isolation_enabled() -> bool:
    """Whether Docling conversions run inside an isolated spawned worker process."""
    return env_bool("UBT_DOCLING_ISOLATE_PROCESS", default=True)


def ocr_mode_from_env(default: str = "auto") -> str:
    """Fallback OCR mode when a direct caller omits explicit config."""
    return env_str("UBT_OCR_MODE", default=default)


def ocr_endpoint_from_env() -> str | None:
    """Fallback OCR endpoint when a direct caller omits explicit config."""
    val = env_str("UBT_OCR_ENDPOINT", default="")
    return val or None


def ocr_api_key_from_env() -> str | None:
    """Fallback OCR API key when a direct caller omits explicit config."""
    val = env_str("UBT_OCR_API_KEY", default="")
    return val or None


def ocr_model_from_env() -> str | None:
    """Fallback OCR model when a direct caller omits explicit config."""
    val = env_str("UBT_OCR_MODEL", default="")
    return val or None


def allow_page_upload_from_env() -> bool:
    """Fallback page-image egress policy when a direct caller omits explicit config."""
    return env_bool("UBT_ALLOW_PAGE_UPLOAD", default=False)


__all__ = [
    "allow_page_upload_from_env",
    "docling_process_isolation_enabled",
    "env_bool",
    "env_str",
    "ocr_api_key_from_env",
    "ocr_endpoint_from_env",
    "ocr_mode_from_env",
    "ocr_model_from_env",
]
