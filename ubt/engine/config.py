"""Application settings for Universal Book Translator."""

from __future__ import annotations

import re
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from ubt.formats.pdf.vlm_driver import VlmPreset
from ubt.formats.protocol import PdfParserMode

_SAFE_JOB_ID_RE = re.compile(r"^job_[0-9a-f]{12}$")


class Settings(BaseSettings):
    """Single source of truth for UBT runtime configuration."""

    model_config = SettingsConfigDict(
        env_prefix="UBT_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    data_dir: Path = Field(default_factory=lambda: Path.home() / ".ubt")
    model: str = "gpt-4o-mini"
    api_base: str = "https://api.openai.com/v1"
    api_key: SecretStr | None = None
    max_concurrency: int = Field(default=4, ge=1, le=32)
    work_unit_max_chars: int = Field(default=3500, ge=200, le=20000)
    max_repair_rounds: int = Field(default=2, ge=0, le=5)
    enable_book_memory_prescan: bool = True
    pdf_parser: PdfParserMode = "auto"
    vlm_endpoint: str | None = None
    vlm_model: str | None = None
    vlm_api_key: SecretStr | None = None
    vlm_preset: VlmPreset = "auto"
    vlm_fallback_endpoint: str | None = None
    vlm_fallback_model: str | None = None
    vlm_fallback_api_key: SecretStr | None = None
    request_timeout_s: float = Field(default=120.0, ge=5.0, le=600.0)

    # Adaptive 3-tier fast/strong LLM cascade (optional; activates when strong_model is set)
    strong_model: str | None = None
    strong_api_base: str | None = None
    strong_api_key: SecretStr | None = None
    strong_max_concurrency: int = Field(default=1, ge=1, le=32)
    cascade_enabled: bool = True
    cascade_qe_threshold: float = Field(default=0.80, ge=0.0, le=1.0)
    cascade_max_fraction: float = Field(default=0.08, ge=0.0, le=0.50)
    cascade_min_blocks: int = Field(default=5, ge=0, le=100)

    # API server security defaults (loopback-only unless explicit token is configured)
    api_host: str = "127.0.0.1"
    api_port: int = Field(default=8000, ge=1, le=65535)
    api_token: SecretStr | None = None
    allowed_dirs: str = ""
    max_upload_mb: int = Field(default=100, ge=1, le=2048)

    @property
    def db_path(self) -> Path:
        return self.data_dir / "ubt.sqlite"

    def job_dir(self, job_id: str) -> Path:
        if not _SAFE_JOB_ID_RE.fullmatch(job_id):
            raise ValueError(f"Invalid job_id format: {job_id!r}")
        return self.data_dir / "jobs" / job_id

    def blobs_dir(self, job_id: str) -> Path:
        return self.job_dir(job_id) / "blobs"

    def artifacts_dir(self, job_id: str) -> Path:
        return self.job_dir(job_id) / "artifacts"

    def parsed_allowed_dirs(self) -> list[Path]:
        if not self.allowed_dirs.strip():
            return []
        return [
            Path(p.strip()).expanduser().resolve()
            for p in self.allowed_dirs.split(",")
            if p.strip()
        ]


__all__ = ["Settings"]
