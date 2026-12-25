"""HTML FormatCodec for UBT v2 (sanitized ingest + responsive reader export)."""

from __future__ import annotations

import base64
import html
import re
from collections.abc import Callable
from pathlib import Path

from bs4 import BeautifulSoup, Tag

from ubt.core.patterns import strip_babeldoc_placeholders
from ubt.core.text_decode import decode_markup, strip_xml_control_chars
from ubt.core.xml_safety import strip_doctype_declarations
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
from ubt.ir.blobs import MAX_BLOB_BYTES

_BLOCK_TAGS = (
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "p",
    "ul",
    "ol",
    "table",
    "pre",
    "blockquote",
    "figure",
    "img",
)


class HtmlCodec:
    """Clean HTML5 parser and standalone monolingual/bilingual reader exporter."""

    format_name: SourceFormat = "html"
    suffixes: frozenset[str] = frozenset({".html", ".htm", ".xhtml"})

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
        raw_html = strip_doctype_declarations(decode_markup(path.read_bytes()))
        sha = compute_sha256(path)
        doc_id = f"html_{sha[:12]}"
        soup = BeautifulSoup(raw_html, "lxml")

        title_tag = soup.find("title")
        title = title_tag.get_text(" ", strip=True) if title_tag else path.stem
        body = soup.body or soup
        for noisy in body.find_all(["script", "style", "noscript", "nav", "iframe", "object"]):
            noisy.decompose()

        sections: list[Section] = []
        blocks: list[Block] = []
        current_section_id = "sec_0000"
        order = 0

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

        visited: set[int] = set()
        for elem in body.find_all(list(_BLOCK_TAGS)):
            if not isinstance(elem, Tag) or id(elem) in visited:
                continue
            if any(id(parent) in visited for parent in elem.parents if isinstance(parent, Tag)):
                continue

            name = elem.name.lower()
            if name in {"h1", "h2", "h3", "h4", "h5", "h6"}:
                text = elem.get_text(" ", strip=True)
                if not text:
                    continue
                visited.add(id(elem))
                level = int(name[1])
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
            elif name == "pre":
                visited.add(id(elem))
                code_text = elem.get_text("\n")
                if code_text.strip():
                    _add(CodePayload(code=code_text.rstrip("\n")), translatable=False)
            elif name == "blockquote":
                visited.add(id(elem))
                text = elem.get_text(" ", strip=True)
                if text:
                    _add(QuotePayload(text=text), translatable=True)
            elif name in {"ul", "ol"}:
                visited.add(id(elem))
                items = tuple(
                    li.get_text(" ", strip=True)
                    for li in elem.find_all("li", recursive=False)
                    if li.get_text(" ", strip=True)
                )
                if items:
                    _add(ListPayload(items=items, ordered=(name == "ol")), translatable=True)
            elif name == "table":
                visited.add(id(elem))
                headers: list[str] = []
                rows: list[tuple[str, ...]] = []
                for tr in elem.find_all("tr"):
                    cells = tr.find_all(["th", "td"], recursive=False)
                    if not cells:
                        continue
                    vals = [c.get_text(" ", strip=True) for c in cells]
                    if not headers and all(c.name == "th" for c in cells):
                        headers = vals
                    else:
                        rows.append(tuple(vals))
                if headers or rows:
                    _add(TablePayload(headers=tuple(headers), rows=tuple(rows)), translatable=True)
            elif name in {"figure", "img"}:
                visited.add(id(elem))
                img_tag = elem if name == "img" else elem.find("img")
                if isinstance(img_tag, Tag):
                    src = str(img_tag.get("src") or "").strip()
                    alt = str(img_tag.get("alt") or "").strip()
                    figcap = elem.find("figcaption") if name == "figure" else None
                    caption = (
                        figcap.get_text(" ", strip=True)
                        if isinstance(figcap, Tag)
                        else (alt or None)
                    )
                    ref = _ingest_html_image(path.parent, src, alt, blob_store)
                    if ref is not None:
                        _add(FigurePayload(asset=ref, caption=caption), translatable=bool(caption))
            elif name == "p":
                visited.add(id(elem))
                text = elem.get_text(" ", strip=True)
                if text:
                    _add(ParagraphPayload(text=text), translatable=True)

        if not sections:
            sections.append(Section(section_id="sec_0000", title=title, level=1, order=0))

        return Document(
            doc_id=doc_id,
            title=title,
            source_format="html",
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
        title = options.title_override or document.title
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        body_html: list[str] = []
        for blk in document.blocks:
            body_html.append(
                _render_block_html(
                    blk, translations.get(blk.block_id), blob_store, bilingual=bilingual
                )
            )

        page_html = (
            "<!DOCTYPE html>\n"
            f'<html lang="{html.escape(options.target_lang, quote=True)}">\n'
            "<head>\n"
            '<meta charset="utf-8">\n'
            '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
            f"<title>{html.escape(title)}</title>\n"
            "<style>\n"
            "body{font-family:system-ui,-apple-system,sans-serif;line-height:1.75;max-width:48rem;"
            "margin:2rem auto;padding:0 1.25rem;color:#1a1a1a;background:#fff;}\n"
            ".bilingual{display:grid;grid-template-columns:1fr 1fr;gap:1.25rem;margin:1rem 0;"
            "padding:.75rem 1rem;border-left:3px solid #e5e7eb;}\n"
            ".src{color:#52525b;font-size:.95em;}\n"
            "pre{background:#f4f4f5;padding:1rem;overflow-x:auto;border-radius:6px;}\n"
            "table{border-collapse:collapse;width:100%;margin:1rem 0;}\n"
            "th,td{border:1px solid #d4d4d8;padding:.45rem .65rem;text-align:left;}\n"
            "th{background:#f4f4f5;}\n"
            "figure{margin:1.5rem 0;text-align:center;}figure img{max-width:100%;height:auto;}\n"
            "figcaption{font-size:.9em;color:#52525b;margin-top:.4rem;}\n"
            "@media (max-width:768px){.bilingual{grid-template-columns:1fr;}}\n"
            "</style>\n</head>\n<body>\n"
            + "\n".join(x for x in body_html if x)
            + "\n</body>\n</html>\n"
        )
        out_path.write_text(page_html, encoding="utf-8")
        return out_path


def _ingest_html_image(
    source_dir: Path, src: str, alt: str, blob_store: BlobStore
) -> AssetRef | None:
    if not src:
        return None
    if src.startswith("data:") and ";base64," in src:
        header, b64_data = src.split(";base64,", 1)
        if len(b64_data) > (MAX_BLOB_BYTES * 4 // 3) + 4:
            return None
        media = header[5:].strip().lower()
        try:
            raw = base64.b64decode(b64_data, validate=True)
            return blob_store.put_bytes(raw, media_type=media, alt=alt)
        except Exception:  # malformed or unsupported data URI is skipped safely
            return None
    if src.startswith(("http://", "https://", "/")):
        return None
    candidate = (source_dir / src).resolve()
    try:
        candidate.relative_to(source_dir.resolve())
    except ValueError:
        return None
    if not candidate.is_file():
        return None
    try:
        if candidate.stat().st_size > MAX_BLOB_BYTES:
            return None
        return blob_store.put_bytes(candidate.read_bytes(), ext=candidate.suffix, alt=alt)
    except (OSError, ValueError):
        return None


def _esc(text: str, *, quote: bool = False) -> str:
    return html.escape(strip_xml_control_chars(strip_babeldoc_placeholders(text)), quote=quote)


def _render_block_html(
    blk: Block,
    tr: str | None,
    blob_store: BlobStore,
    *,
    bilingual: bool,
    image_href_fn: Callable[[FigurePayload], str | None] | None = None,
) -> str:
    p = blk.payload
    if isinstance(p, HeadingPayload):
        tag = f"h{p.level}"
        text = (tr or p.text).strip()
        if bilingual and tr and tr.strip() != p.text.strip():
            return f'<{tag}>{_esc(text)}</{tag}><p class="src">{_esc(p.text.strip())}</p>'
        return f"<{tag}>{_esc(text)}</{tag}>"
    if isinstance(p, ParagraphPayload):
        text = (tr or p.text).strip()
        if bilingual and tr and tr.strip() != p.text.strip():
            return (
                '<div class="bilingual">'
                f'<div class="src">{_esc(p.text.strip())}</div>'
                f'<div class="trg">{_esc(text)}</div>'
                "</div>"
            )
        return f"<p>{_esc(text)}</p>"
    if isinstance(p, QuotePayload):
        text = (tr or p.text).strip()
        return f"<blockquote><p>{_esc(text)}</p></blockquote>"
    if isinstance(p, ListPayload):
        tag = "ol" if p.ordered else "ul"
        raw_items = (tr or blk.source_text).splitlines()
        cleaned = [
            re.sub(r"^(?:[-*+]\s+|\d+[.)]\s+)", "", ln.strip()).strip()
            for ln in raw_items
            if ln.strip()
        ]
        lis = "".join(f"<li>{_esc(item)}</li>" for item in cleaned if item)
        return f"<{tag}>{lis}</{tag}>"
    if isinstance(p, TablePayload):
        headers, rows = parse_gfm_table(tr) if tr else (p.headers, p.rows)
        thead = (
            "<thead><tr>" + "".join(f"<th>{_esc(c)}</th>" for c in headers) + "</tr></thead>"
            if headers
            else ""
        )
        tbody = (
            "<tbody>"
            + "".join("<tr>" + "".join(f"<td>{_esc(c)}</td>" for c in r) + "</tr>" for r in rows)
            + "</tbody>"
        )
        return f"<table>{thead}{tbody}</table>"
    if isinstance(p, CodePayload):
        return f"<pre><code>{_esc(p.code)}</code></pre>"
    if isinstance(p, FormulaPayload):
        return f'<div class="formula"><code>{_esc(p.latex)}</code></div>'
    if isinstance(p, FigurePayload):
        if not blob_store.exists(p.asset):
            return ""
        cap = (tr or p.caption or p.asset.alt or "").strip()
        cap_html = f"<figcaption>{_esc(cap)}</figcaption>" if cap else ""
        if image_href_fn is not None:
            href = image_href_fn(p)
            if not href:
                return ""
            return (
                f'<figure><img src="{_esc(href, quote=True)}" '
                f'alt="{_esc(cap, quote=True)}" />{cap_html}</figure>'
            )
        b64 = base64.b64encode(blob_store.read_bytes(p.asset)).decode("ascii")
        return (
            f'<figure><img src="data:{_esc(p.asset.media_type, quote=True)};base64,{b64}" '
            f'alt="{_esc(cap, quote=True)}" />{cap_html}</figure>'
        )
    text = (tr or blk.source_text).strip()
    return f"<p>{_esc(text)}</p>" if text else ""


__all__ = ["HtmlCodec"]
