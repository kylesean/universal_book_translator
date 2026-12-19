"""Single canonical FormatCodec registry for UBT v2."""

from __future__ import annotations

import os
import uuid
from pathlib import Path
from typing import Any

from ubt.core.exceptions import UnsupportedDocumentFormatError
from ubt.formats.docx import DocxCodec
from ubt.formats.epub import EpubCodec
from ubt.formats.html import HtmlCodec
from ubt.formats.markdown import MarkdownCodec
from ubt.formats.pdf import PdfCodec
from ubt.formats.protocol import (
    ExportFormat,
    ExportOptions,
    FormatCodec,
    PdfParserMode,
)
from ubt.ir import BlobStore, Document

SUPPORTED_SUFFIXES: frozenset[str] = frozenset(
    {".pdf", ".epub", ".docx", ".html", ".htm", ".xhtml", ".md", ".markdown", ".txt"}
)

EXPORT_FORMAT_SUFFIX: dict[ExportFormat, str] = {
    "pdf": ".pdf",
    "epub": ".epub",
    "html": ".html",
    "markdown": ".md",
    "docx": ".docx",
}


def resolve_format(
    source_path: Path,
    *,
    pdf_parser: PdfParserMode = "auto",
    vlm_driver: Any | None = None,
) -> FormatCodec:
    """Resolve the canonical :class:`FormatCodec` for ``source_path``."""
    suffix = Path(source_path).suffix.lower()
    if suffix == ".pdf":
        return PdfCodec(parser=pdf_parser, vlm_driver=vlm_driver)
    if suffix == ".epub":
        return EpubCodec()
    if suffix == ".docx":
        return DocxCodec()
    if suffix in {".html", ".htm", ".xhtml"}:
        return HtmlCodec()
    if suffix in {".md", ".markdown", ".txt"}:
        return MarkdownCodec()
    raise UnsupportedDocumentFormatError(
        f"Unsupported document format {suffix!r} ({Path(source_path).name}). "
        f"Supported: {', '.join(sorted(SUPPORTED_SUFFIXES))}"
    )


def resolve_exporter(export_format: ExportFormat) -> FormatCodec:
    """Resolve the canonical exporter for ``export_format``."""
    if export_format == "pdf":
        return PdfCodec()
    if export_format == "epub":
        return EpubCodec()
    if export_format == "html":
        return HtmlCodec()
    if export_format == "markdown":
        return MarkdownCodec()
    if export_format == "docx":
        return DocxCodec()
    raise UnsupportedDocumentFormatError(f"Unsupported export format: {export_format!r}")


def parse_document(
    source_path: Path,
    blob_store: BlobStore,
    *,
    pdf_parser: PdfParserMode = "auto",
    pages: set[int] | None = None,
    pdf_password: str | None = None,
    vlm_driver: Any | None = None,
) -> Document:
    """Parse any supported document into the immutable UBT :class:`Document`."""
    codec = resolve_format(source_path, pdf_parser=pdf_parser, vlm_driver=vlm_driver)
    return codec.parse(source_path, blob_store, pages=pages, pdf_password=pdf_password)


def export_document(
    document: Document,
    translations: dict[str, str],
    blob_store: BlobStore,
    output_path: Path,
    *,
    export_format: ExportFormat,
    options: ExportOptions | None = None,
    source_path: Path | None = None,
) -> Path:
    """Export a translated :class:`Document` to ``export_format`` atomically."""
    out = Path(output_path).resolve()
    if source_path is not None:
        try:
            if out == Path(source_path).resolve():
                raise ValueError(f"Refusing to overwrite source document: {out}")
        except OSError:
            pass
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out.with_name(f".{out.stem}.{os.getpid()}.{uuid.uuid4().hex[:8]}{out.suffix}")
    codec = resolve_exporter(export_format)
    try:
        written = codec.export(
            document,
            translations,
            blob_store,
            tmp_out,
            options or ExportOptions(),
        )
        Path(written).replace(out)
    except Exception:
        tmp_out.unlink(missing_ok=True)
        raise
    return out


__all__ = [
    "EXPORT_FORMAT_SUFFIX",
    "SUPPORTED_SUFFIXES",
    "export_document",
    "parse_document",
    "resolve_exporter",
    "resolve_format",
]
