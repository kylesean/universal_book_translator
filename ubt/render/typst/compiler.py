"""UBT Typst document compiler: Immutable Document AST + BlobStore -> Publication PDF.

Pure declarative publication typesetting — zero heuristic layout hacks. Every
figure resolves strictly via :class:`ubt.ir.BlobStore` and is copied into the
isolated Typst build directory before invoking the Typst binary.
"""

from __future__ import annotations

import re
import shutil
import tempfile
from pathlib import Path

from ubt.core.exceptions import DocumentParseError
from ubt.core.toc import is_toc_block, is_toc_heading
from ubt.ir import (
    BlobStore,
    CodePayload,
    Document,
    ExportOptions,
    FigurePayload,
    FootnotePayload,
    FormulaPayload,
    HeadingPayload,
    ListPayload,
    ParagraphPayload,
    QuotePayload,
    TablePayload,
)
from ubt.render.typst.markup import (
    escape_typst,
    escape_typst_string,
    extract_raw_math_spans,
    render_typst_prose,
    render_typst_table,
    typst_lang_arguments,
)
from ubt.render.typst.math_transpiler import strip_math_delimiters, typstify_math
from ubt.render.typst.mitex import (
    MITEX_IMPORT_LINE,
    clean_latex_for_mitex,
    mitex_available,
    render_mitex_expr,
)
from ubt.render.typst.typst_compile import typst_available, typst_compile
from ubt.render.typst.typst_math_probe import TypstMathProbe


def _safe_fence(content: str) -> str:
    runs = [len(m.group(0)) for m in re.finditer(r"`+", content)]
    return "`" * max(3, (max(runs) + 1) if runs else 3)


def _first_h1_block_id(document: Document) -> str | None:
    """Return the first block's ID if the document begins with a level-1 heading."""
    for blk in document.blocks:
        if isinstance(blk.payload, HeadingPayload) and blk.payload.level == 1:
            return blk.block_id
        # Stop scanning once body content appears
        if isinstance(blk.payload, (ParagraphPayload, TablePayload, FormulaPayload)):
            return None
    return None


def _font_lists_for_language(target_lang: str, custom_font: str) -> tuple[str, str, str]:
    """Build Typst font fallback tuples prioritizing the target script's regional face."""
    base = target_lang.strip().lower().replace("_", "-").split("-")[0]
    if base == "ja":
        regional = ["Noto Serif CJK JP", "Source Han Serif JP", "Noto Serif CJK SC"]
        regional_sans = ["Noto Sans CJK JP", "Noto Serif CJK JP", "Noto Sans CJK SC"]
    elif base == "ko":
        regional = ["Noto Serif CJK KR", "Source Han Serif K", "Noto Serif CJK SC"]
        regional_sans = ["Noto Sans CJK KR", "Noto Serif CJK KR", "Noto Sans CJK SC"]
    elif base == "ar":
        regional = ["Noto Naskh Arabic", "Noto Serif", "Noto Serif CJK SC"]
        regional_sans = ["Noto Naskh Arabic", "Noto Sans", "Noto Serif"]
    elif base == "he":
        regional = ["Noto Serif Hebrew", "Noto Serif", "Noto Serif CJK SC"]
        regional_sans = ["Noto Serif Hebrew", "Noto Sans", "Noto Serif"]
    elif base == "th":
        regional = ["Noto Serif Thai", "Noto Serif", "Noto Serif CJK SC"]
        regional_sans = ["Noto Serif Thai", "Noto Sans", "Noto Serif"]
    elif base in {"hi", "mr", "ne", "sa"}:
        regional = ["Noto Serif Devanagari", "Noto Serif", "Noto Serif CJK SC"]
        regional_sans = ["Noto Serif Devanagari", "Noto Sans", "Noto Serif"]
    else:
        regional = ["Noto Serif CJK SC", "Source Han Serif SC", "Noto Sans CJK SC"]
        regional_sans = ["Noto Sans CJK SC", "Source Han Sans SC", "Noto Serif"]

    body_list = [
        *([custom_font] if custom_font else []),
        "Liberation Serif",
        "Noto Serif",
        *regional,
    ]
    sans_list = ["Noto Sans", "Liberation Sans", *regional_sans]
    mono_list = ["Maple Mono NF CN", "Liberation Mono", "DejaVu Sans Mono", *regional_sans]

    def _fmt(items: list[str]) -> str:
        deduped = list(dict.fromkeys(items))
        return "(" + ", ".join(f'"{f}"' for f in deduped) + ")"

    return _fmt(body_list), _fmt(sans_list), _fmt(mono_list)


def build_typst_source(
    document: Document,
    translations: dict[str, str],
    blob_store: BlobStore,
    build_dir: Path,
    options: ExportOptions,
    *,
    math_probe: TypstMathProbe | None = None,
    use_mitex: bool | None = None,
) -> str:
    """Emit complete, publication-grade Typst source for ``document``."""
    build_dir.mkdir(parents=True, exist_ok=True)
    assets_subdir = build_dir / "blobs"
    assets_subdir.mkdir(parents=True, exist_ok=True)
    mitex_enabled = mitex_available() if use_mitex is None else (use_mitex and mitex_available())

    bilingual = options.layout == "bilingual"
    columns = 2 if options.layout == "two-col" else 1
    if document.page_geometry is not None:
        w_mm = round(document.page_geometry.width_mm, 1)
        h_mm = round(document.page_geometry.height_mm, 1)
        page_size = f"width: {w_mm}mm, height: {h_mm}mm"
    else:
        page_size = 'paper: "a4"'

    margin_x = "15mm" if columns == 2 else "24mm"
    margin_top = "22mm" if columns == 2 else "25mm"
    margin_bottom = "21mm" if columns == 2 else "23mm"
    body_pt = "9.2pt" if columns == 2 else "10.3pt"
    leading_em = "0.82em" if columns == 2 else "0.92em"
    par_spacing_em = "0.85em" if columns == 2 else "1.05em"

    lang_args = typst_lang_arguments(options.target_lang)
    safe_font = escape_typst_string(options.font_family) if options.font_family else ""
    body_fonts, sans_fonts, mono_fonts = _font_lists_for_language(options.target_lang, safe_font)

    # Determine the display title (prefer translated opening H1 to avoid duplicating raw English title)
    first_h1_id = _first_h1_block_id(document)
    title_block_consumed: str | None = None
    display_title = (options.title_override or document.title or "").strip()
    subtitle_original = ""
    if first_h1_id is not None and not options.title_override:
        first_blk = next(b for b in document.blocks if b.block_id == first_h1_id)
        tr_h1 = (translations.get(first_h1_id) or "").strip()
        src_h1 = first_blk.source_text.strip()
        display_title = tr_h1 or src_h1 or display_title
        if tr_h1 and src_h1 and tr_h1 != src_h1:
            subtitle_original = src_h1
        title_block_consumed = first_h1_id

    running_title_escaped = escape_typst(display_title[:68])

    preamble = [
        f"#let ubt_body_font = {body_fonts}",
        f"#let ubt_sans_font = {sans_fonts}",
        f"#let ubt_mono_font = {mono_fonts}",
        f"#set page("
        f"{page_size}, "
        f"margin: (x: {margin_x}, top: {margin_top}, bottom: {margin_bottom}), "
        f"columns: {columns}, "
        f"header: context {{ "
        f"if counter(page).get().first() > 1 {{ "
        f'set text(font: ubt_sans_font, size: 7.8pt, fill: rgb("#64748b")); '
        f"align(right)[{running_title_escaped}]; "
        f'v(-0.45em); line(length: 100%, stroke: 0.35pt + rgb("#e2e8f0")) '
        f"}} }}, "
        f"footer: context {{ "
        f'set text(font: ubt_sans_font, size: 8.2pt, fill: rgb("#64748b")); '
        f'align(center)[#counter(page).display("1")] '
        f"}})",
        f'#set text(font: ubt_body_font, size: {body_pt}, fill: rgb("#1c1917"), cjk-latin-spacing: auto{lang_args})',
        f"#set par(leading: {leading_em}, spacing: {par_spacing_em}, justify: true, first-line-indent: 0pt)",
        "#set heading(numbering: none)",
        "#show heading.where(level: 1): it => block(above: 1.75em, below: 0.85em, sticky: true, { "
        'set text(font: ubt_sans_font, size: 14.5pt, weight: "bold", fill: rgb("#0f172a")); '
        "it; v(-0.45em); "
        'line(length: 100%, stroke: 0.5pt + rgb("#e2e8f0")) })',
        "#show heading.where(level: 2): it => block(above: 1.35em, below: 0.6em, sticky: true, { "
        'set text(font: ubt_sans_font, size: 12.0pt, weight: "semibold", fill: rgb("#1e293b")); it })',
        "#show heading.where(level: 3): it => block(above: 1.1em, below: 0.45em, sticky: true, { "
        'set text(font: ubt_sans_font, size: 10.6pt, weight: "semibold", fill: rgb("#334155")); it })',
        "#show heading.where(level: 4): it => block(above: 0.95em, below: 0.35em, sticky: true, { "
        'set text(font: ubt_sans_font, size: 10.0pt, weight: "semibold", fill: rgb("#475569")); it })',
        "#show figure: it => block(above: 1.15em, below: 1.15em, breakable: false, it)",
        '#show figure.caption: it => block(above: 0.45em, inset: (x: 8pt))[#set text(font: ubt_sans_font, size: 8.6pt, fill: rgb("#475569")); #set par(leading: 0.72em, justify: false); #it.body]',
        "#show math.equation.where(block: true): it => block(above: 0.95em, below: 0.95em, width: 100%, it)",
        '#show raw.where(block: false): it => box(fill: rgb("#f1f5f9"), inset: (x: 3pt, y: 0pt), outset: (y: 2pt), radius: 2pt, text(font: ubt_mono_font, size: 0.88em, fill: rgb("#0f172a"), it))',
        "#show raw.where(block: true): set text(font: ubt_mono_font, size: 8.3pt)",
        "",
    ]

    body: list[str] = []
    if display_title:
        title_parts = [
            f'#text(font: ubt_sans_font, size: 17.5pt, weight: "bold", fill: rgb("#0f172a"))[{escape_typst(display_title)}]'
        ]
        if subtitle_original:
            title_parts.append(
                f'#v(0.25em)\n  #text(font: ubt_sans_font, size: 9.8pt, fill: rgb("#64748b"))[{escape_typst(subtitle_original)}]'
            )
        title_inner = "\n  ".join(title_parts)
        title_block = (
            "#block(width: 100%, below: 1.2em)[\n"
            "  #align(center)[\n"
            f"  {title_inner}\n"
            "  ]\n"
            '  #v(0.5em)\n  #line(length: 100%, stroke: 0.9pt + rgb("#cbd5e1"))\n'
            "]"
        )
        if columns == 2:
            body.append(
                f'#place(top, scope: "parent", float: true, {title_block.removeprefix("#")})'
            )
        else:
            body.append(title_block)

    # Collect all math spans across the document so we can:
    # 1. Import offline MiTeX only when the document actually contains math;
    # 2. Pre-probe EVERY math span in ONE batched Typst call (+ fallback probe for rejections).
    from ubt.ir import parse_gfm_table

    raw_math_spans: list[tuple[str, bool]] = []
    for blk in document.blocks:
        if blk.block_id == title_block_consumed:
            continue
        p = blk.payload
        tr = translations.get(blk.block_id)
        if isinstance(p, CodePayload):
            continue
        if isinstance(p, FormulaPayload):
            cleaned = clean_latex_for_mitex(strip_math_delimiters(p.latex.strip()))
            if cleaned:
                raw_math_spans.append((cleaned, True))
        elif isinstance(p, TablePayload):
            if p.caption and p.caption.strip():
                raw_math_spans.extend(extract_raw_math_spans(p.caption))
            md_tbl = (tr or p.to_markdown()).strip()
            if md_tbl:
                headers, rows = parse_gfm_table(md_tbl)
                for row in ([headers] if headers else []) + list(rows):
                    for cell in row:
                        raw_math_spans.extend(extract_raw_math_spans(cell))
        elif isinstance(p, FigurePayload):
            cap_text = (tr or p.caption or "").strip()
            if cap_text:
                raw_math_spans.extend(extract_raw_math_spans(cap_text))
        else:
            if tr:
                raw_math_spans.extend(extract_raw_math_spans(tr))
            if bilingual or not tr:
                raw_math_spans.extend(extract_raw_math_spans(blk.source_text))

    doc_uses_mitex = mitex_enabled and bool(raw_math_spans)
    if doc_uses_mitex:
        preamble.insert(0, MITEX_IMPORT_LINE)

    if math_probe is not None and raw_math_spans:
        if doc_uses_mitex:
            math_probe.check_mitex_many(raw_math_spans)
            fallback_candidates: list[str] = []
            for latex_body, is_display in raw_math_spans:
                if not math_probe.check_mitex(latex_body, display=is_display):
                    cand = typstify_math(latex_body)
                    if cand:
                        fallback_candidates.append(cand)
            if fallback_candidates:
                math_probe.check_many(fallback_candidates)
        else:
            all_candidates: list[str] = []
            for latex_body, _is_display in raw_math_spans:
                cand = typstify_math(latex_body)
                if cand:
                    all_candidates.append(cand)
            if all_candidates:
                math_probe.check_many(all_candidates)

    # When reflowing a multi-section document that originally contained a static text TOC
    # (whose page numbers become stale after reflow), replace those raw TOC blocks with
    # Typst's native `#outline(...)` carrying exact reflowed page numbers & dot leaders.
    sec_title_by_id = {s.section_id: s.title for s in document.sections}
    replace_toc_with_outline = (
        not bilingual
        and len(document.sections) >= 4
        and any(
            is_toc_block(b.source_text, section_title=sec_title_by_id.get(b.section_id, ""))
            for b in document.blocks[:40]
        )
    )
    outline_emitted = False
    outline_title = "目录" if options.target_lang.strip().lower().startswith("zh") else "Contents"

    for blk in document.blocks:
        if blk.block_id == title_block_consumed:
            continue
        p = blk.payload
        tr = translations.get(blk.block_id)
        if replace_toc_with_outline and (
            is_toc_heading(blk.source_text)
            or is_toc_block(blk.source_text, section_title=sec_title_by_id.get(blk.section_id, ""))
        ):
            if not outline_emitted:
                body.append(
                    f"#outline(title: [{escape_typst(outline_title)}], indent: auto, depth: 2)\n#v(1em)"
                )
                outline_emitted = True
            continue
        if isinstance(p, HeadingPayload):
            eqs = "=" * max(1, min(6, p.level))
            rendered = render_typst_prose(
                (tr or p.text).strip(), math_probe=math_probe, use_mitex=doc_uses_mitex
            )
            body.append(f"{eqs} {rendered}")
            if bilingual and tr and tr.strip() != p.text.strip():
                body.append(
                    f'#text(font: ubt_sans_font, size: 8.4pt, fill: rgb("#64748b"))[{escape_typst(p.text.strip())}]'
                )
        elif isinstance(p, ParagraphPayload):
            target = (tr or p.text).strip()
            if bilingual and tr and tr.strip() != p.text.strip():
                body.append(
                    '#block(inset: (left: 9pt, y: 3pt), stroke: (left: 1.8pt + rgb("#cbd5e1")))[\n'
                    f'  #text(size: 8.6pt, fill: rgb("#64748b"))[{render_typst_prose(p.text.strip(), math_probe=math_probe, use_mitex=doc_uses_mitex)}]\n'
                    "  #v(0.4em)\n"
                    f"  {render_typst_prose(target, math_probe=math_probe, use_mitex=doc_uses_mitex)}\n"
                    "]"
                )
            else:
                body.append(
                    render_typst_prose(target, math_probe=math_probe, use_mitex=doc_uses_mitex)
                )
        elif isinstance(p, QuotePayload):
            target = (tr or p.text).strip()
            attr_line = (
                f'\n  #v(0.3em)\n  #align(right)[#text(font: ubt_sans_font, size: 8.4pt, fill: rgb("#64748b"))[— {escape_typst(p.attribution.strip())}]]'
                if p.attribution and p.attribution.strip()
                else ""
            )
            body.append(
                '#block(fill: rgb("#fafaf9"), inset: (x: 11pt, y: 7pt), radius: (right: 3pt), '
                'stroke: (left: 2.2pt + rgb("#94a3b8")), width: 100%)[\n'
                f"  #emph[{render_typst_prose(target, math_probe=math_probe, use_mitex=doc_uses_mitex)}]{attr_line}\n"
                "]"
            )
        elif isinstance(p, ListPayload):
            raw = (tr or blk.source_text).strip()
            list_lines: list[str] = []
            for ln in raw.splitlines():
                cleaned = re.sub(r"^(?:[-*+]\s+|\d+[.)]\s+)", "", ln.strip()).strip()
                if not cleaned:
                    continue
                marker = "+" if p.ordered else "-"
                list_lines.append(
                    f"{marker} {render_typst_prose(cleaned, math_probe=math_probe, use_mitex=doc_uses_mitex)}"
                )
            if list_lines:
                body.append("\n".join(list_lines))
        elif isinstance(p, TablePayload):
            md_tbl = (tr or p.to_markdown()).strip()
            if md_tbl:
                tbl_markup = render_typst_table(
                    md_tbl, math_probe=math_probe, use_mitex=doc_uses_mitex
                )
                if p.caption and p.caption.strip():
                    body.append(
                        f"#block(breakable: true, width: 100%)[\n"
                        f'  #text(font: ubt_sans_font, size: 8.6pt, weight: "semibold", fill: rgb("#334155"))'
                        f"[{render_typst_prose(p.caption.strip(), math_probe=math_probe, use_mitex=doc_uses_mitex)}]\n"
                        f"  {tbl_markup}\n"
                        "]"
                    )
                else:
                    body.append(tbl_markup)
        elif isinstance(p, FormulaPayload):
            inner = clean_latex_for_mitex(strip_math_delimiters(p.latex.strip()))
            if doc_uses_mitex and inner:
                mitex_ok = (
                    math_probe.check_mitex(inner, display=True) if math_probe is not None else True
                )
                if mitex_ok:
                    body.append(render_mitex_expr(inner, display=True))
                    continue
            typst_math = typstify_math(inner)
            probe_ok = (
                math_probe.check(typst_math) if (typst_math and math_probe is not None) else True
            )
            if typst_math and probe_ok:
                body.append(f"$ {typst_math} $")
            else:
                raw_tex = p.latex.strip()
                fence = _safe_fence(raw_tex)
                body.append(
                    '#block(fill: rgb("#f8fafc"), stroke: 0.5pt + rgb("#e2e8f0"), '
                    "inset: 8pt, radius: 4pt, width: 100%)[\n"
                    f"{fence}tex\n{raw_tex}\n{fence}\n]"
                )
        elif isinstance(p, CodePayload):
            fence_lang = p.language if p.language.isidentifier() else ""
            fence = _safe_fence(p.code)
            body.append(
                '#block(fill: rgb("#f8fafc"), stroke: 0.5pt + rgb("#e2e8f0"), '
                "inset: 9pt, radius: 4pt, width: 100%)[\n"
                f"{fence}{fence_lang}\n{p.code}\n{fence}\n]"
            )
        elif isinstance(p, FigurePayload):
            if blob_store.exists(p.asset):
                src_blob = blob_store.resolve(p.asset)
                rel_name = f"{p.asset.sha256[:16]}.{p.asset.ext}"
                shutil.copy2(src_blob, assets_subdir / rel_name)
                img_frame = (
                    'box(stroke: 0.45pt + rgb("#e5e7eb"), radius: 3pt, inset: 4pt, fill: white)['
                    f'#image("blobs/{rel_name}", width: 96%)]'
                )
                cap_text = (tr or p.caption or "").strip()
                if cap_text:
                    body.append(
                        f"#figure({img_frame}, "
                        f"caption: [{render_typst_prose(cap_text, math_probe=math_probe, use_mitex=doc_uses_mitex)}])"
                    )
                else:
                    body.append(f"#figure({img_frame})")
        elif isinstance(p, FootnotePayload):
            target = (tr or p.text).strip()
            body.append(
                f'#text(font: ubt_sans_font, size: 8.3pt, fill: rgb("#64748b"))'
                f"[[{escape_typst(p.label)}] {render_typst_prose(target, math_probe=math_probe, use_mitex=doc_uses_mitex)}]"
            )

    return "\n".join(preamble) + "\n\n".join(body) + "\n"


def compile_document_to_pdf(
    document: Document,
    translations: dict[str, str],
    blob_store: BlobStore,
    output_path: Path,
    options: ExportOptions,
) -> Path:
    """Compile ``document`` + ``translations`` + ``blob_store`` into a PDF via Typst."""
    out_path = Path(output_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    probe = TypstMathProbe(target_lang=options.target_lang) if typst_available() else None
    with tempfile.TemporaryDirectory(prefix="ubt_typst_", dir=str(out_path.parent)) as tmp_dir:
        build_dir = Path(tmp_dir)
        typ_path = build_dir / "main.typ"
        staged_pdf = build_dir / "out.pdf"
        source = build_typst_source(
            document, translations, blob_store, build_dir, options, math_probe=probe
        )
        typ_path.write_text(source, encoding="utf-8")
        ok, stderr = typst_compile(
            str(typ_path),
            str(staged_pdf),
            target_lang=options.target_lang,
            root_dir=str(build_dir),
        )
        if not ok:
            raise DocumentParseError(f"Typst compilation failed for {out_path.name}: {stderr}")
        staged_pdf.replace(out_path)
    return out_path


__all__ = ["build_typst_source", "compile_document_to_pdf"]
