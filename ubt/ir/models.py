"""UBT v2 canonical immutable Document AST.

Replaces the dual-track v1 ``IRBlock`` (with untyped ``metadata: dict``) +
``ubt.model.ast`` split with a single frozen, discriminated-union Document AST.
"""

from __future__ import annotations

import re
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from ubt.ir.blobs import AssetRef

SourceFormat = Literal["pdf", "epub", "docx", "html", "markdown"]
PdfRenderMode = Literal["reflow", "facsimile"]
LayoutVariant = Literal[
    "single",
    "two-col",
    "bilingual",
    "facsimile",
    "facsimile-bilingual",
]
FACSIMILE_LAYOUTS: frozenset[str] = frozenset({"facsimile", "facsimile-bilingual"})
InlineSpanKind = Literal[
    "text",
    "bold",
    "italic",
    "code",
    "math",
    "link",
    "superscript",
    "footnote_ref",
]


class SourceAnchor(BaseModel):
    """Optional origin locator back to the source document (page, bbox, chapter file)."""

    model_config = ConfigDict(frozen=True)

    page: int | None = Field(default=None, ge=1)
    bbox: tuple[float, float, float, float] | None = None
    source_file: str | None = None


class InlineSpan(BaseModel):
    """Formatted inline run inside prose, headings, or captions."""

    model_config = ConfigDict(frozen=True)

    kind: InlineSpanKind = "text"
    text: str
    href: str | None = None


class ParagraphPayload(BaseModel):
    model_config = ConfigDict(frozen=True)

    kind: Literal["paragraph"] = "paragraph"
    text: str
    spans: tuple[InlineSpan, ...] = ()


class HeadingPayload(BaseModel):
    model_config = ConfigDict(frozen=True)

    kind: Literal["heading"] = "heading"
    text: str
    level: int = Field(default=1, ge=1, le=6)


class ListPayload(BaseModel):
    model_config = ConfigDict(frozen=True)

    kind: Literal["list"] = "list"
    items: tuple[str, ...]
    ordered: bool = False


class TablePayload(BaseModel):
    model_config = ConfigDict(frozen=True)

    kind: Literal["table"] = "table"
    headers: tuple[str, ...] = ()
    rows: tuple[tuple[str, ...], ...] = ()
    caption: str | None = None

    def to_markdown(self) -> str:
        """Render the table to canonical GFM pipe-table syntax."""
        all_rows: list[tuple[str, ...]] = []
        if self.headers:
            all_rows.append(self.headers)
        all_rows.extend(self.rows)
        if not all_rows:
            return ""
        col_count = max(len(r) for r in all_rows)
        if col_count == 0:
            return ""

        def _fmt(row: tuple[str, ...]) -> str:
            padded = list(row) + [""] * (col_count - len(row))
            escaped = [c.replace("|", r"\|").replace("\n", " ").strip() for c in padded]
            return "| " + " | ".join(escaped) + " |"

        lines = [_fmt(all_rows[0]), "| " + " | ".join(["---"] * col_count) + " |"]
        for row in all_rows[1:]:
            lines.append(_fmt(row))
        return "\n".join(lines)


class FormulaPayload(BaseModel):
    model_config = ConfigDict(frozen=True)

    kind: Literal["formula"] = "formula"
    latex: str
    display: bool = True
    fallback_asset: AssetRef | None = None


class CodePayload(BaseModel):
    model_config = ConfigDict(frozen=True)

    kind: Literal["code"] = "code"
    code: str
    language: str = ""


class FigurePayload(BaseModel):
    model_config = ConfigDict(frozen=True)

    kind: Literal["figure"] = "figure"
    asset: AssetRef
    caption: str | None = None


class FootnotePayload(BaseModel):
    model_config = ConfigDict(frozen=True)

    kind: Literal["footnote"] = "footnote"
    label: str
    text: str


class QuotePayload(BaseModel):
    model_config = ConfigDict(frozen=True)

    kind: Literal["quote"] = "quote"
    text: str
    attribution: str | None = None


BlockPayload = Annotated[
    ParagraphPayload
    | HeadingPayload
    | ListPayload
    | TablePayload
    | FormulaPayload
    | CodePayload
    | FigurePayload
    | FootnotePayload
    | QuotePayload,
    Field(discriminator="kind"),
]


class Block(BaseModel):
    """Single immutable semantic unit in a :class:`Document`."""

    model_config = ConfigDict(frozen=True)

    block_id: str
    section_id: str
    order: int = Field(ge=0)
    payload: BlockPayload
    translatable: bool = True
    anchor: SourceAnchor | None = None
    # Exact raw BabelDOC IL paragraph string when ingested via single-source facsimile mode
    facsimile_source: str | None = None

    @property
    def kind(self) -> str:
        return self.payload.kind

    @property
    def source_text(self) -> str:
        """Canonical plain/markdown text sent to translation & invariant gates."""
        p = self.payload
        if isinstance(p, (ParagraphPayload, HeadingPayload, QuotePayload)):
            return p.text
        if isinstance(p, FootnotePayload):
            return p.text
        if isinstance(p, ListPayload):
            return "\n".join(
                f"{i + 1}. {item}" if p.ordered else f"- {item}" for i, item in enumerate(p.items)
            )
        if isinstance(p, TablePayload):
            return p.to_markdown()
        if isinstance(p, FormulaPayload):
            return p.latex
        if isinstance(p, CodePayload):
            return p.code
        if isinstance(p, FigurePayload):
            return p.caption or ""
        return ""


class Section(BaseModel):
    """Logical chapter or section partition of a :class:`Document`."""

    model_config = ConfigDict(frozen=True)

    section_id: str
    title: str
    level: int = Field(default=1, ge=1, le=6)
    order: int = Field(ge=0)


class PageGeometry(BaseModel):
    """Physical page geometry measured from the source book (e.g. PDF trim & columns)."""

    model_config = ConfigDict(frozen=True)

    width_mm: float = Field(gt=0.0)
    height_mm: float = Field(gt=0.0)
    columns: int = Field(default=1, ge=1, le=3)


class Document(BaseModel):
    """Immutable top-level UBT v2 Document AST."""

    model_config = ConfigDict(frozen=True)

    doc_id: str
    title: str
    source_format: SourceFormat
    source_sha256: str
    source_lang: str | None = None
    sections: tuple[Section, ...] = ()
    blocks: tuple[Block, ...] = ()
    page_geometry: PageGeometry | None = None

    @property
    def translatable_blocks(self) -> tuple[Block, ...]:
        return tuple(b for b in self.blocks if b.translatable and b.source_text.strip())


class ExportOptions(BaseModel):
    """Rendering options shared across all UBT v2 export formats."""

    model_config = ConfigDict(frozen=True)

    target_lang: str = "zh"
    layout: LayoutVariant = "single"
    title_override: str | None = None
    font_family: str | None = None
    source_pdf_path: str | None = None
    pages: str | None = None
    fallback_to_reflow: bool = True


def _split_gfm_cells(row_body: str) -> tuple[str, ...]:
    """Split a GFM pipe-table row honoring escaped pipes (``\\|``) and escaped backslashes."""
    cells: list[str] = []
    buf: list[str] = []
    i = 0
    n = len(row_body)
    while i < n:
        ch = row_body[i]
        if ch == "\\" and i + 1 < n and row_body[i + 1] == "|":
            buf.append("|")
            i += 2
            continue
        if ch == "\\" and i + 1 < n and row_body[i + 1] == "\\":
            buf.append("\\\\")
            i += 2
            continue
        if ch == "|":
            cells.append("".join(buf).strip())
            buf = []
            i += 1
            continue
        buf.append(ch)
        i += 1
    cells.append("".join(buf).strip())
    return tuple(cells)


def parse_gfm_table(markdown_text: str) -> tuple[tuple[str, ...], tuple[tuple[str, ...], ...]]:
    """Parse a GFM pipe-table into ``(headers, rows)`` tuples."""
    raw_rows: list[tuple[str, ...]] = []
    for line in markdown_text.strip().splitlines():
        stripped = line.strip()
        if not stripped or not stripped.startswith("|"):
            continue
        stripped = stripped[1:]
        # Strip a trailing unescaped pipe (count preceding backslashes for parity)
        if stripped.endswith("|"):
            bs = 0
            j = len(stripped) - 2
            while j >= 0 and stripped[j] == "\\":
                bs += 1
                j -= 1
            if bs % 2 == 0:
                stripped = stripped[:-1]
        cells = _split_gfm_cells(stripped)
        if cells and all(re.fullmatch(r":?-{1,}:?", c) for c in cells):
            continue
        raw_rows.append(cells)
    if not raw_rows:
        return (), ()
    return raw_rows[0], tuple(raw_rows[1:])


__all__ = [
    "AssetRef",
    "Block",
    "BlockPayload",
    "CodePayload",
    "Document",
    "ExportOptions",
    "FACSIMILE_LAYOUTS",
    "FigurePayload",
    "FootnotePayload",
    "FormulaPayload",
    "HeadingPayload",
    "InlineSpan",
    "InlineSpanKind",
    "LayoutVariant",
    "ListPayload",
    "PageGeometry",
    "ParagraphPayload",
    "PdfRenderMode",
    "QuotePayload",
    "Section",
    "SourceAnchor",
    "SourceFormat",
    "TablePayload",
    "parse_gfm_table",
]
