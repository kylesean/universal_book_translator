"""EPUB 3 FormatCodec for UBT v2 (ZIP-safe ingest + EPUB 3 publication export)."""

from __future__ import annotations

import html
import posixpath
import zipfile
from pathlib import Path
from urllib.parse import unquote

from bs4 import BeautifulSoup, Tag
from defusedxml import ElementTree as SafeET

from ubt.core.text_decode import decode_markup, strip_xml_control_chars
from ubt.core.xml_safety import strip_doctype_declarations
from ubt.core.zip_safety import ZipReadBudget, read_member
from ubt.formats.html import _render_block_html
from ubt.formats.protocol import ExportOptions, compute_sha256
from ubt.ir import (
    AssetRef,
    BlobStore,
    Block,
    CodePayload,
    Document,
    FigurePayload,
    HeadingPayload,
    ListPayload,
    ParagraphPayload,
    QuotePayload,
    Section,
    SourceAnchor,
    SourceFormat,
    TablePayload,
)

_CONTAINER_NS = {"c": "urn:oasis:names:tc:opendocument:xmlns:container"}
_OPF_NS = {
    "opf": "http://www.idpf.org/2007/opf",
    "dc": "http://purl.org/dc/elements/1.1/",
}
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


class EpubCodec:
    """Safe EPUB parser and clean EPUB 3 exporter."""

    format_name: SourceFormat = "epub"
    suffixes: frozenset[str] = frozenset({".epub"})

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
        doc_id = f"epub_{sha[:12]}"

        sections: list[Section] = []
        blocks: list[Block] = []
        title = path.stem
        source_lang: str | None = None
        order = 0

        budget = ZipReadBudget()
        with zipfile.ZipFile(path, "r") as zf:
            opf_path = _find_opf_path(zf, budget)
            opf_dir = posixpath.dirname(opf_path)
            opf_bytes = read_member(zf, opf_path, budget)
            if opf_bytes is None:
                raise ValueError(f"EPUB missing or oversized OPF: {opf_path}")
            opf_root = SafeET.fromstring(opf_bytes)

            title_el = opf_root.find(".//dc:title", _OPF_NS)
            if title_el is not None and (title_el.text or "").strip():
                title = (title_el.text or "").strip()
            lang_el = opf_root.find(".//dc:language", _OPF_NS)
            if lang_el is not None and (lang_el.text or "").strip():
                source_lang = (lang_el.text or "").strip()

            manifest_items: dict[str, tuple[str, str]] = {}
            for item in opf_root.findall(".//opf:manifest/opf:item", _OPF_NS):
                item_id = item.get("id") or ""
                href = unquote((item.get("href") or "").split("#", 1)[0])
                media_type = item.get("media-type") or ""
                if item_id and href:
                    full_href = posixpath.normpath(posixpath.join(opf_dir, href))
                    manifest_items[item_id] = (full_href, media_type)

            spine_hrefs: list[str] = []
            for itemref in opf_root.findall(".//opf:spine/opf:itemref", _OPF_NS):
                idref = itemref.get("idref") or ""
                if idref in manifest_items:
                    href, media = manifest_items[idref]
                    if "html" in media or href.lower().endswith((".xhtml", ".html", ".htm")):
                        spine_hrefs.append(href)

            for sec_idx, chap_href in enumerate(spine_hrefs):
                raw = read_member(zf, chap_href, budget)
                if raw is None:
                    continue
                chap_dir = posixpath.dirname(chap_href)
                safe_chap = strip_doctype_declarations(decode_markup(raw))
                soup = BeautifulSoup(safe_chap, "lxml")
                body = soup.body or soup
                for noisy in body.find_all(["script", "style", "noscript"]):
                    noisy.decompose()

                sec_id = f"sec_{sec_idx:04d}"
                first_h = body.find(["h1", "h2", "h3"])
                sec_title = (
                    first_h.get_text(" ", strip=True)
                    if isinstance(first_h, Tag) and first_h.get_text(" ", strip=True)
                    else f"Chapter {sec_idx + 1}"
                )
                sections.append(Section(section_id=sec_id, title=sec_title, level=1, order=sec_idx))

                visited: set[int] = set()
                for elem in body.find_all(list(_BLOCK_TAGS)):
                    if not isinstance(elem, Tag) or id(elem) in visited:
                        continue
                    if any(id(p) in visited for p in elem.parents if isinstance(p, Tag)):
                        continue
                    name = elem.name.lower()

                    def _push(
                        payload: object,
                        *,
                        translatable: bool = True,
                        _sec_id: str = sec_id,
                        _chap_href: str = chap_href,
                    ) -> None:
                        nonlocal order
                        blocks.append(
                            Block(
                                block_id=f"b{order:05d}",
                                section_id=_sec_id,
                                order=order,
                                payload=payload,  # type: ignore[arg-type]
                                translatable=translatable,
                                anchor=SourceAnchor(source_file=_chap_href),
                            )
                        )
                        order += 1

                    if name in {"h1", "h2", "h3", "h4", "h5", "h6"}:
                        text = elem.get_text(" ", strip=True)
                        if text:
                            visited.add(id(elem))
                            _push(HeadingPayload(text=text, level=int(name[1])))
                    elif name == "pre":
                        visited.add(id(elem))
                        code = elem.get_text("\n").rstrip("\n")
                        if code.strip():
                            _push(CodePayload(code=code), translatable=False)
                    elif name == "blockquote":
                        visited.add(id(elem))
                        text = elem.get_text(" ", strip=True)
                        if text:
                            _push(QuotePayload(text=text))
                    elif name in {"ul", "ol"}:
                        visited.add(id(elem))
                        items = tuple(
                            li.get_text(" ", strip=True)
                            for li in elem.find_all("li", recursive=False)
                            if li.get_text(" ", strip=True)
                        )
                        if items:
                            _push(ListPayload(items=items, ordered=(name == "ol")))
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
                            _push(TablePayload(headers=tuple(headers), rows=tuple(rows)))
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
                            ref = _ingest_epub_image(zf, chap_dir, src, alt, blob_store, budget)
                            if ref is not None:
                                _push(
                                    FigurePayload(asset=ref, caption=caption),
                                    translatable=bool(caption),
                                )
                    elif name == "p":
                        visited.add(id(elem))
                        text = elem.get_text(" ", strip=True)
                        if text:
                            _push(ParagraphPayload(text=text))

        if not sections:
            sections.append(Section(section_id="sec_0000", title=title, level=1, order=0))

        return Document(
            doc_id=doc_id,
            title=title,
            source_format="epub",
            source_sha256=sha,
            source_lang=source_lang,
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

        blocks_by_sec: dict[str, list[Block]] = {}
        for blk in document.blocks:
            blocks_by_sec.setdefault(blk.section_id, []).append(blk)

        sections = list(document.sections) or [
            Section(section_id="sec_0000", title=title, level=1, order=0),
        ]
        known_sec_ids = {s.section_id for s in sections}
        orphan_secs: list[Section] = []
        for sec_id in blocks_by_sec:
            if sec_id not in known_sec_ids:
                known_sec_ids.add(sec_id)
                orphan_secs.append(
                    Section(section_id=sec_id, title=title, level=1, order=len(orphan_secs))
                )
        if orphan_secs:
            sections = orphan_secs + sections
        manifest_entries: list[str] = [
            '<item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>'
        ]
        spine_entries: list[str] = []
        nav_items: list[str] = []
        chapter_files: list[tuple[str, str]] = []

        packaged_images: dict[str, tuple[str, bytes]] = {}

        def _pack_image(fig: FigurePayload) -> str | None:
            if not blob_store.exists(fig.asset):
                return None
            fname = f"images/{fig.asset.sha256[:16]}.{fig.asset.ext}"
            if fname not in packaged_images:
                packaged_images[fname] = (fig.asset.media_type, blob_store.read_bytes(fig.asset))
            return fname

        for idx, sec in enumerate(sections):
            chap_name = f"chap_{idx:04d}.xhtml"
            chap_id = f"chap_{idx:04d}"
            sec_blocks = blocks_by_sec.get(sec.section_id, [])
            body_parts = [
                _render_block_html(
                    b,
                    translations.get(b.block_id),
                    blob_store,
                    bilingual=bilingual,
                    image_href_fn=_pack_image,
                )
                for b in sec_blocks
            ]
            safe_sec_title = html.escape(strip_xml_control_chars(sec.title))
            safe_lang = html.escape(strip_xml_control_chars(options.target_lang), quote=True)
            chap_xhtml = (
                '<?xml version="1.0" encoding="utf-8"?>\n'
                '<html xmlns="http://www.w3.org/1999/xhtml" '
                f'xml:lang="{safe_lang}">\n'
                f"<head><title>{safe_sec_title}</title></head>\n"
                "<body>\n" + "\n".join(p for p in body_parts if p) + "\n</body>\n</html>\n"
            )
            chapter_files.append((chap_name, chap_xhtml))
            manifest_entries.append(
                f'<item id="{chap_id}" href="{chap_name}" media-type="application/xhtml+xml"/>'
            )
            spine_entries.append(f'<itemref idref="{chap_id}"/>')
            nav_items.append(f'<li><a href="{chap_name}">{safe_sec_title}</a></li>')

        for img_idx, (img_href, (img_media, _)) in enumerate(packaged_images.items()):
            manifest_entries.append(
                f'<item id="img_{img_idx:04d}" href="{html.escape(strip_xml_control_chars(img_href), quote=True)}" '
                f'media-type="{html.escape(strip_xml_control_chars(img_media), quote=True)}"/>'
            )

        safe_title = html.escape(strip_xml_control_chars(title))
        safe_doc_id = html.escape(strip_xml_control_chars(document.doc_id))
        safe_lang_text = html.escape(strip_xml_control_chars(options.target_lang))
        nav_xhtml = (
            '<?xml version="1.0" encoding="utf-8"?>\n'
            '<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops">\n'
            f"<head><title>{safe_title}</title></head>\n"
            '<body><nav epub:type="toc"><h1>Table of Contents</h1><ol>\n'
            + "\n".join(nav_items)
            + "\n</ol></nav></body>\n</html>\n"
        )
        opf_xml = (
            '<?xml version="1.0" encoding="utf-8"?>\n'
            '<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="uid">\n'
            '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">\n'
            f'<dc:identifier id="uid">{safe_doc_id}</dc:identifier>\n'
            f"<dc:title>{safe_title}</dc:title>\n"
            f"<dc:language>{safe_lang_text}</dc:language>\n"
            "</metadata>\n"
            "<manifest>\n" + "\n".join(manifest_entries) + "\n</manifest>\n"
            "<spine>\n" + "\n".join(spine_entries) + "\n</spine>\n"
            "</package>\n"
        )
        container_xml = (
            '<?xml version="1.0" encoding="utf-8"?>\n'
            '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">\n'
            "<rootfiles>\n"
            '<rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>\n'
            "</rootfiles>\n</container>\n"
        )

        with zipfile.ZipFile(out_path, "w") as zf:
            zf.writestr("mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED)
            zf.writestr("META-INF/container.xml", container_xml, compress_type=zipfile.ZIP_DEFLATED)
            zf.writestr("OEBPS/content.opf", opf_xml, compress_type=zipfile.ZIP_DEFLATED)
            zf.writestr("OEBPS/nav.xhtml", nav_xhtml, compress_type=zipfile.ZIP_DEFLATED)
            for fname, content in chapter_files:
                zf.writestr(f"OEBPS/{fname}", content, compress_type=zipfile.ZIP_DEFLATED)
            for img_href, (_, img_bytes) in packaged_images.items():
                zf.writestr(f"OEBPS/{img_href}", img_bytes, compress_type=zipfile.ZIP_DEFLATED)
        return out_path


def _find_opf_path(zf: zipfile.ZipFile, budget: ZipReadBudget) -> str:
    container_bytes = read_member(zf, "META-INF/container.xml", budget)
    if container_bytes is None:
        raise ValueError("EPUB missing META-INF/container.xml")
    safe_xml = strip_doctype_declarations(decode_markup(container_bytes))
    root = SafeET.fromstring(safe_xml.encode("utf-8"))
    rf = root.find(".//c:rootfile", _CONTAINER_NS)
    if rf is None or not rf.get("full-path"):
        raise ValueError("EPUB missing rootfile in META-INF/container.xml")
    return str(rf.get("full-path"))


def _ingest_epub_image(
    zf: zipfile.ZipFile,
    chap_dir: str,
    src: str,
    alt: str,
    blob_store: BlobStore,
    budget: ZipReadBudget,
) -> AssetRef | None:
    if not src or src.startswith(("http://", "https://", "data:")):
        return None
    clean_src = unquote(src.split("#", 1)[0])
    member = posixpath.normpath(posixpath.join(chap_dir, clean_src))
    if member.startswith(".."):
        return None
    raw = read_member(zf, member, budget)
    if raw is None:
        return None
    ext = Path(member).suffix
    try:
        return blob_store.put_bytes(raw, ext=ext, alt=alt)
    except ValueError:
        return None


__all__ = ["EpubCodec"]
