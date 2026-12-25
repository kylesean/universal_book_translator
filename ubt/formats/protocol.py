"""Unified FormatCodec protocol and shared export options for UBT v2."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Literal, Protocol, runtime_checkable

from ubt.ir import (
    FACSIMILE_LAYOUTS,
    BlobStore,
    Document,
    ExportOptions,
    LayoutVariant,
    PdfRenderMode,
    SourceFormat,
    parse_gfm_table,
)

PdfParserMode = Literal["auto", "vision", "fast", "facsimile"]
ExportFormat = Literal["pdf", "epub", "html", "markdown", "docx"]


@runtime_checkable
class FormatCodec(Protocol):
    """Single canonical codec contract for parsing and exporting a document format."""

    format_name: SourceFormat
    suffixes: frozenset[str]

    def parse(
        self,
        source_path: Path,
        blob_store: BlobStore,
        *,
        pages: set[int] | None = None,
        pdf_password: str | None = None,
    ) -> Document: ...

    def export(
        self,
        document: Document,
        translations: dict[str, str],
        blob_store: BlobStore,
        output_path: Path,
        options: ExportOptions,
    ) -> Path: ...


def compute_sha256(path: Path) -> str:
    """Stream SHA-256 hex digest of ``path``."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


__all__ = [
    "ExportFormat",
    "ExportOptions",
    "FACSIMILE_LAYOUTS",
    "FormatCodec",
    "LayoutVariant",
    "PdfParserMode",
    "PdfRenderMode",
    "compute_sha256",
    "parse_gfm_table",
]
