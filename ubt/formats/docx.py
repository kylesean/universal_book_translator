"""DOCX FormatCodec for UBT v2."""

from __future__ import annotations

import io
import re
import zipfile
from pathlib import Path
from typing import Any

from docx import Document as DocxDocument
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table as DocxTable
from docx.text.paragraph import Paragraph as DocxParagraph

from ubt.core.text_decode import sanitize_xml_text
from ubt.core.xml_safety import assert_no_doctype
from ubt.core.zip_safety import ZipReadBudget, read_member
from ubt.formats.protocol import ExportOptions, compute_sha256, parse_gfm_table
from ubt.ir import (
    BlobStore,
    Block,
    CodePayload,
    Document,
    FigurePayload,
    FormulaPayload,
    HeadingPayload,
    ListPayload,
    ParagraphPayload,
    QuotePayload,
    Section,
    SourceAnchor,
    SourceFormat,
    TablePayload,
)


class DocxCodec:
    """Clean python-docx parser and exporter."""

    format_name: SourceFormat = "docx"
    suffixes: frozenset[str] = frozenset({".docx"})

    def parse(
        self,
        source_path: Path,
        blob_store: BlobStore,
        *,
        pages: set[int] | None = None,
        pdf_password: str | None = None,
    ) -> Document:
        del pages, pdf_password
        path = Path(source_path).resolve()
        sha = compute_sha256(path)
        doc_id = f"docx_{sha[:12]}"
        # Enforce ZIP decompression budget & XXE/DOCTYPE safety before handing to python-docx
        budget = ZipReadBudget()
        with zipfile.ZipFile(path, "r") as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                if info.filename.lower().endswith((".xml", ".rels")):
                    raw_xml = read_member(zf, info.filename, budget=budget)
                    if raw_xml is not None:
                        assert_no_doctype(raw_xml, context=f"DOCX member {info.filename!r}")
        docx_doc = DocxDocument(str(path))

        title = (docx_doc.core_properties.title or "").strip() or path.stem
        sections: list[Section] = []
        blocks: list[Block] = []
        current_section_id = "sec_0000"
        order = 0

        def _add(payload: object, *, translatable: bool = True) -> None:
            nonlocal order
            blocks.append(
                Block(
                    block_id=f"b{order:05d}",
                    section_id=current_section_id,
                    order=order,
                    payload=payload,  # type: ignore[arg-type]
                    translatable=translatable,
                    anchor=SourceAnchor(source_file=path.name),
                )
            )
            order += 1

        # Ingest embedded images in order of appearance if present.
        rel_images: dict[str, bytes] = {}
        rel_types: dict[str, str] = {}
        for rel_id, rel in docx_doc.part.rels.items():
            if "image" in getattr(rel, "reltype", ""):
                try:
                    part = rel.target_part
                    rel_images[rel_id] = bytes(part.blob)
                    rel_types[rel_id] = str(part.content_type)
                except Exception:  # unreadable relationship part is skipped
                    continue

        for child in docx_doc.element.body.iterchildren():
            if isinstance(child, CT_P):
                para = DocxParagraph(child, docx_doc)
                # Extract any embedded blip images first
                for blip in child.xpath(".//*[local-name()='blip']"):
                    embed_id = blip.get(
                        "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed"
                    )
                    if embed_id and embed_id in rel_images:
                        try:
                            ref = blob_store.put_bytes(
                                rel_images[embed_id], media_type=rel_types[embed_id]
                            )
                            _add(FigurePayload(asset=ref), translatable=False)
                        except ValueError:
                            pass

                text = para.text.strip()
                if not text:
                    continue
                style_name = (para.style.name if para.style is not None else "") or ""
                if style_name.lower().startswith("heading"):
                    level = _heading_level_from_style(style_name)
                    if level <= 2:
                        current_section_id = f"sec_{len(sections) + 1:04d}"
                        sections.append(
                            Section(
                                section_id=current_section_id,
                                title=text,
                                level=level,
                                order=len(sections),
                            )
                        )
                    _add(HeadingPayload(text=text, level=level), translatable=True)
                elif "quote" in style_name.lower():
                    _add(QuotePayload(text=text), translatable=True)
                elif "list" in style_name.lower():
                    _add(
                        ListPayload(items=(text,), ordered=("number" in style_name.lower())),
                        translatable=True,
                    )
                else:
                    _add(ParagraphPayload(text=text), translatable=True)
            elif isinstance(child, CT_Tbl):
                tbl = DocxTable(child, docx_doc)
                grid = [
                    tuple(cell.text.strip().replace("\n", " ") for cell in row.cells)
                    for row in tbl.rows
                ]
                if grid:
                    _add(
                        TablePayload(headers=grid[0], rows=tuple(grid[1:])),
                        translatable=True,
                    )

        if not sections:
            sections.append(Section(section_id="sec_0000", title=title, level=1, order=0))

        return Document(
            doc_id=doc_id,
            title=title,
            source_format="docx",
            source_sha256=sha,
            sections=tuple(sections),
            blocks=tuple(blocks),
        )

    def export(
        self,
        document: Document,
        translations: dict[str, str],
        blob_store: BlobStore,
        output_path: Path,
        options: ExportOptions,
    ) -> Path:
        bilingual = options.layout == "bilingual"
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_doc: Any = DocxDocument()
        out_doc.core_properties.title = sanitize_xml_text(options.title_override or document.title)

        for blk in document.blocks:
            p = blk.payload
            tr = translations.get(blk.block_id)
            if isinstance(p, HeadingPayload):
                text = sanitize_xml_text((tr or p.text).strip())
                out_doc.add_heading(text, level=min(p.level, 4))
                if bilingual and tr and tr.strip() != p.text.strip():
                    out_doc.add_paragraph(sanitize_xml_text(p.text.strip()))
            elif isinstance(p, (ParagraphPayload, QuotePayload)):
                text = sanitize_xml_text((tr or p.text).strip())
                if bilingual and tr and tr.strip() != p.text.strip():
                    out_doc.add_paragraph(sanitize_xml_text(p.text.strip()))
                out_doc.add_paragraph(text)
            elif isinstance(p, ListPayload):
                style = "List Number" if p.ordered else "List Bullet"
                for line in sanitize_xml_text(tr or blk.source_text).splitlines():
                    cleaned = re.sub(r"^(?:[-*+]\s+|\d+[.)]\s+)", "", line.strip()).strip()
                    if cleaned:
                        out_doc.add_paragraph(cleaned, style=style)
            elif isinstance(p, TablePayload):
                headers, rows = parse_gfm_table(tr) if tr else (p.headers, p.rows)
                all_rows = ([headers] if headers else []) + list(rows)
                if all_rows:
                    cols = max(len(r) for r in all_rows)
                    tbl = out_doc.add_table(rows=len(all_rows), cols=cols)
                    for r_idx, row in enumerate(all_rows):
                        for c_idx, cell_val in enumerate(row):
                            tbl.cell(r_idx, c_idx).text = sanitize_xml_text(cell_val)
            elif isinstance(p, (CodePayload, FormulaPayload)):
                out_doc.add_paragraph(sanitize_xml_text(blk.source_text))
            elif isinstance(p, FigurePayload):
                if blob_store.exists(p.asset) and p.asset.ext in {"png", "jpg", "gif"}:
                    out_doc.add_picture(io.BytesIO(blob_store.read_bytes(p.asset)))
                cap = sanitize_xml_text((tr or p.caption or "").strip())
                if cap:
                    out_doc.add_paragraph(cap)

        out_doc.save(str(out_path))
        return out_path


def _heading_level_from_style(style_name: str) -> int:
    for token in style_name.split():
        if token.isdigit():
            return max(1, min(6, int(token)))
    return 1


__all__ = ["DocxCodec"]
