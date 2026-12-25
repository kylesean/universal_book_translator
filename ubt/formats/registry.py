"""Single canonical FormatCodec registry for UBT v2."""

from __future__ import annotations

import os
import shutil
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
    FACSIMILE_LAYOUTS,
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


def _is_pdf_file(path: Path) -> bool:
    """Return True if ``path`` has a ``.pdf`` suffix or starts with ``%PDF-`` magic bytes."""
    p = Path(path)
    if p.suffix.lower() == ".pdf":
        return True
    try:
        if p.is_file():
            with p.open("rb") as fh:
                return fh.read(5) == b"%PDF-"
    except OSError:
        pass
    return False


def resolve_format(
    source_path: Path,
    *,
    pdf_parser: PdfParserMode = "auto",
    vlm_driver: Any | None = None,
) -> FormatCodec:
    """Resolve the canonical :class:`FormatCodec` for ``source_path``."""
    suffix = Path(source_path).suffix.lower()
    if _is_pdf_file(source_path):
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
    effective_opts = options or ExportOptions()
    if effective_opts.layout in FACSIMILE_LAYOUTS:
        if export_format != "pdf":
            raise ValueError(
                f"Layout {effective_opts.layout!r} is only supported for PDF exports "
                f"(got {export_format!r})."
            )
        if not effective_opts.source_pdf_path:
            if source_path is not None and _is_pdf_file(source_path):
                effective_opts = effective_opts.model_copy(
                    update={"source_pdf_path": str(Path(source_path).resolve())}
                )
            else:
                raise ValueError(
                    f"Layout {effective_opts.layout!r} requires an original PDF source document."
                )
    out.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = out.parent / f".ubt_stage_{os.getpid()}_{uuid.uuid4().hex[:8]}"
    stage_dir.mkdir(parents=True, exist_ok=True)
    stage_out = stage_dir / out.name
    codec = resolve_exporter(export_format)
    try:
        written = Path(
            codec.export(
                document,
                translations,
                blob_store,
                stage_out,
                effective_opts,
            )
        )
        # Companion asset directory (e.g. Markdown `<stem>_assets/`) uses the
        # canonical output stem because `stage_out.name == out.name`.
        stage_assets = stage_dir / f"{out.stem}_assets"
        if stage_assets.is_dir():
            target_assets = out.parent / f"{out.stem}_assets"
            target_assets.mkdir(parents=True, exist_ok=True)
            for item in stage_assets.iterdir():
                item.replace(target_assets / item.name)
        written.replace(out)
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)
    return out


__all__ = [
    "EXPORT_FORMAT_SUFFIX",
    "SUPPORTED_SUFFIXES",
    "export_document",
    "parse_document",
    "resolve_exporter",
    "resolve_format",
]
