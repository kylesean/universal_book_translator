"""Markdown / plain-text FormatCodec for UBT v2."""

from __future__ import annotations

import re
from pathlib import Path

from ubt.core.patterns import strip_babeldoc_placeholders
from ubt.core.text_decode import decode_markup
from ubt.formats.protocol import ExportOptions, compute_sha256, parse_gfm_table
from ubt.ir import (
    AssetRef,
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

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*$")
_FENCE_RE = re.compile(r"^(`{3,}|~{3,})\s*([A-Za-z0-9_+-]*)\s*$")
_IMG_RE = re.compile(r"^!\[([^\]]*)\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)\s*$")
_LIST_UL_RE = re.compile(r"^\s*[-*+]\s+(.+)$")
_LIST_OL_RE = re.compile(r"^\s*\d+[.)]\s+(.+)$")
_QUOTE_RE = re.compile(r"^\s*>\s?(.*)$")


class MarkdownCodec:
    """Lossless Markdown and plain-text parser + exporter."""

    format_name: SourceFormat = "markdown"
    suffixes: frozenset[str] = frozenset({".md", ".markdown", ".txt"})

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
        raw_bytes = path.read_bytes()
        text = decode_markup(raw_bytes)
        sha = compute_sha256(path)
        doc_id = f"md_{sha[:12]}"
        source_dir = path.parent

        sections: list[Section] = []
        blocks: list[Block] = []
        current_section_id = "sec_0000"
        title = path.stem

        lines = text.splitlines()
        i = 0
        order = 0
        sec_idx = 0

        def _add(payload: object, *, translatable: bool = True) -> None:
            nonlocal order
            if current_section_id == "sec_0000" and not sections:
                sections.append(Section(section_id="sec_0000", title=title, level=1, order=0))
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

        while i < len(lines):
            line = lines[i]
            stripped = line.strip()
            if not stripped:
                i += 1
                continue

            # Fenced code block
            fence = _FENCE_RE.match(stripped)
            if fence:
                marker = fence.group(1)
                lang = fence.group(2)
                code_lines: list[str] = []
                i += 1
                while i < len(lines) and not lines[i].strip().startswith(marker):
                    code_lines.append(lines[i])
                    i += 1
                i += 1
                _add(CodePayload(code="\n".join(code_lines), language=lang), translatable=False)
                continue

            # Display math block $$...$$
            if stripped.startswith("$$"):
                if stripped.endswith("$$") and len(stripped) > 4:
                    _add(FormulaPayload(latex=stripped, display=True), translatable=False)
                    i += 1
                    continue
                math_lines = [line]
                i += 1
                while i < len(lines):
                    math_lines.append(lines[i])
                    if lines[i].strip().endswith("$$"):
                        i += 1
                        break
                    i += 1
                _add(FormulaPayload(latex="\n".join(math_lines), display=True), translatable=False)
                continue

            # Heading
            hm = _HEADING_RE.match(stripped)
            if hm:
                level = len(hm.group(1))
                heading_text = hm.group(2).strip()
                if level == 1 and title == path.stem:
                    title = heading_text
                if level <= 2:
                    sec_idx += 1
                    current_section_id = f"sec_{sec_idx:04d}"
                    sections.append(
                        Section(
                            section_id=current_section_id,
                            title=heading_text,
                            level=level,
                            order=len(sections),
                        )
                    )
                _add(HeadingPayload(text=heading_text, level=level), translatable=True)
                i += 1
                continue

            # Standalone local image -> ingest into BlobStore
            im = _IMG_RE.match(stripped)
            if im:
                alt_text, rel_ref = im.group(1).strip(), im.group(2).strip()
                asset_ref = _try_ingest_local_image(source_dir, rel_ref, alt_text, blob_store)
                if asset_ref is not None:
                    _add(
                        FigurePayload(asset=asset_ref, caption=alt_text or None),
                        translatable=bool(alt_text),
                    )
                    i += 1
                    continue

            # GFM pipe table
            if (
                stripped.startswith("|")
                and i + 1 < len(lines)
                and lines[i + 1].strip().startswith("|")
            ):
                tbl_lines = [line]
                i += 1
                while i < len(lines) and lines[i].strip().startswith("|"):
                    tbl_lines.append(lines[i])
                    i += 1
                headers, rows = parse_gfm_table("\n".join(tbl_lines))
                if headers or rows:
                    _add(TablePayload(headers=headers, rows=rows), translatable=True)
                    continue

            # Blockquote
            if _QUOTE_RE.match(line):
                q_lines: list[str] = []
                while i < len(lines):
                    qm = _QUOTE_RE.match(lines[i])
                    if not qm:
                        break
                    q_lines.append(qm.group(1).strip())
                    i += 1
                q_text = " ".join(x for x in q_lines if x).strip()
                if q_text:
                    _add(QuotePayload(text=q_text), translatable=True)
                continue

            # List (unordered or ordered)
            ul = _LIST_UL_RE.match(line)
            ol = _LIST_OL_RE.match(line)
            if ul or ol:
                ordered = ol is not None
                pat = _LIST_OL_RE if ordered else _LIST_UL_RE
                items: list[str] = []
                while i < len(lines):
                    lm = pat.match(lines[i])
                    if not lm:
                        break
                    items.append(lm.group(1).strip())
                    i += 1
                _add(ListPayload(items=tuple(items), ordered=ordered), translatable=True)
                continue

            # Paragraph
            para_lines: list[str] = []
            while i < len(lines):
                cur = lines[i]
                cur_s = cur.strip()
                if (
                    not cur_s
                    or _HEADING_RE.match(cur_s)
                    or _FENCE_RE.match(cur_s)
                    or cur_s.startswith("$$")
                    or _IMG_RE.match(cur_s)
                    or _LIST_UL_RE.match(cur)
                    or _LIST_OL_RE.match(cur)
                    or _QUOTE_RE.match(cur)
                    or (
                        cur_s.startswith("|")
                        and i + 1 < len(lines)
                        and lines[i + 1].strip().startswith("|")
                    )
                ):
                    break
                para_lines.append(cur_s)
                i += 1
            para_text = " ".join(para_lines).strip()
            if para_text:
                _add(ParagraphPayload(text=para_text), translatable=True)

        if not sections:
            sections.append(Section(section_id="sec_0000", title=title, level=1, order=0))

        return Document(
            doc_id=doc_id,
            title=title,
            source_format="markdown",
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
        assets_dir = out_path.parent / f"{out_path.stem}_assets"

        parts: list[str] = []
        for blk in document.blocks:
            p = blk.payload
            raw_tr = translations.get(blk.block_id)
            tr = strip_babeldoc_placeholders(raw_tr) if raw_tr is not None else None
            if isinstance(p, HeadingPayload):
                prefix = "#" * p.level
                src_h = strip_babeldoc_placeholders(p.text).strip()
                if bilingual and tr and tr.strip() != src_h:
                    parts.append(f"{prefix} {tr.strip()}\n\n*{src_h}*")
                else:
                    parts.append(f"{prefix} {(tr or src_h).strip()}")
            elif isinstance(p, ParagraphPayload):
                src_p = strip_babeldoc_placeholders(p.text).strip()
                if bilingual and tr and tr.strip() != src_p:
                    parts.append(f"> {src_p}\n\n{tr.strip()}")
                else:
                    parts.append((tr or src_p).strip())
            elif isinstance(p, QuotePayload):
                src_q = strip_babeldoc_placeholders(p.text).strip()
                body = (tr or src_q).strip()
                if bilingual and tr and tr.strip() != src_q:
                    parts.append(f"> {src_q}\n>\n> {body}")
                else:
                    parts.append(f"> {body}")
            elif isinstance(p, ListPayload):
                rendered = (tr or blk.source_text).strip()
                if bilingual and tr and tr.strip() != blk.source_text.strip():
                    parts.append(f"{blk.source_text}\n\n{rendered}")
                else:
                    parts.append(rendered)
            elif isinstance(p, TablePayload):
                rendered = (tr or p.to_markdown()).strip()
                parts.append(rendered)
            elif isinstance(p, FormulaPayload):
                parts.append(p.latex.strip())
            elif isinstance(p, CodePayload):
                parts.append(f"```{p.language}\n{p.code}\n```")
            elif isinstance(p, FigurePayload):
                if blob_store.exists(p.asset):
                    assets_dir.mkdir(parents=True, exist_ok=True)
                    img_name = f"{p.asset.sha256[:16]}.{p.asset.ext}"
                    (assets_dir / img_name).write_bytes(blob_store.read_bytes(p.asset))
                    cap = (tr or p.caption or p.asset.alt or "").strip()
                    parts.append(f"![{cap}]({assets_dir.name}/{img_name})")
            else:
                text = (tr or blk.source_text).strip()
                if text:
                    parts.append(text)

        out_path.write_text("\n\n".join(parts) + "\n", encoding="utf-8")
        return out_path


def _try_ingest_local_image(
    source_dir: Path,
    ref: str,
    alt: str,
    blob_store: BlobStore,
) -> AssetRef | None:
    if ref.startswith(("http://", "https://", "data:", "/")):
        return None
    candidate = (source_dir / ref).resolve()
    try:
        candidate.relative_to(source_dir.resolve())
    except ValueError:
        return None
    if not candidate.is_file():
        return None
    try:
        from ubt.ir.blobs import MAX_BLOB_BYTES

        if candidate.stat().st_size > MAX_BLOB_BYTES:
            return None
        return blob_store.put_bytes(candidate.read_bytes(), ext=candidate.suffix, alt=alt)
    except (OSError, ValueError):
        return None


__all__ = ["MarkdownCodec"]
