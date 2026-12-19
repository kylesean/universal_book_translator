"""UBT v2 Typst document compiler: Immutable Document AST + BlobStore -> PDF.

Pure, clean-slate Typst compiler that never reads arbitrary paths from disk —
every figure resolves strictly via :class:`ubt.ir.BlobStore` and is copied into
the isolated Typst build directory before invoking the Typst binary.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from ubt.core.exceptions import DocumentParseError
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
    render_typst_prose,
    render_typst_table,
    typst_lang_arguments,
)
from ubt.render.typst.math_transpiler import strip_math_delimiters, typstify_math
from ubt.render.typst.typst_compile import typst_compile


def build_typst_source(
    document: Document,
    translations: dict[str, str],
    blob_store: BlobStore,
    build_dir: Path,
    options: ExportOptions,
) -> str:
    """Emit complete, deterministic Typst source for ``document``."""
    build_dir.mkdir(parents=True, exist_ok=True)
    assets_subdir = build_dir / "blobs"
    assets_subdir.mkdir(parents=True, exist_ok=True)

    bilingual = options.layout == "bilingual"
    columns = 2 if options.layout == "two-col" else 1
    if document.page_geometry is not None:
        w_mm = round(document.page_geometry.width_mm, 1)
        h_mm = round(document.page_geometry.height_mm, 1)
        page_size = f"width: {w_mm}mm, height: {h_mm}mm"
        if options.layout == "single" and document.page_geometry.columns == 2:
            columns = 2
    else:
        page_size = 'paper: "a4"'

    margin_x = "16mm" if columns == 2 else "24mm"
    body_pt = "9.5pt" if columns == 2 else "10.5pt"
    lang_args = typst_lang_arguments(options.target_lang)
    safe_font = escape_typst_string(options.font_family) if options.font_family else ""
    font_clause = (
        f'font: ("{safe_font}", "Noto Serif CJK SC", "Noto Sans CJK SC", "Liberation Serif")'
        if safe_font
        else 'font: ("Noto Serif CJK SC", "Noto Sans CJK SC", "Source Han Serif SC", "Liberation Serif")'
    )

    preamble = [
        f'#set page({page_size}, margin: (x: {margin_x}, y: 22mm), columns: {columns}, numbering: "1")',
        f"#set text({font_clause}, size: {body_pt}{lang_args})",
        "#set par(leading: 0.72em, justify: true, first-line-indent: 0pt)",
        "#set heading(numbering: none)",
        "#show heading: it => block(above: 1.2em, below: 0.6em, sticky: true, it)",
        "#show figure: it => block(above: 0.9em, below: 0.9em, breakable: false, it)",
        "",
    ]

    title = options.title_override or document.title
    body: list[str] = []
    if title:
        body.append(
            f'#align(center)[#text(size: 16pt, weight: "bold")[{escape_typst(title)}]]\n#v(0.8em)'
        )

    for blk in document.blocks:
        p = blk.payload
        tr = translations.get(blk.block_id)
        if isinstance(p, HeadingPayload):
            eqs = "=" * max(1, min(6, p.level))
            rendered = render_typst_prose((tr or p.text).strip())
            body.append(f"{eqs} {rendered}")
            if bilingual and tr and tr.strip() != p.text.strip():
                body.append(f"#text(size: 8.5pt, fill: luma(110))[{escape_typst(p.text.strip())}]")
        elif isinstance(p, ParagraphPayload):
            target = (tr or p.text).strip()
            if bilingual and tr and tr.strip() != p.text.strip():
                body.append(
                    "#block(inset: (left: 8pt), stroke: (left: 2pt + luma(210)))[\n"
                    f"  #text(size: 8.8pt, fill: luma(100))[{render_typst_prose(p.text.strip())}]\n"
                    "  #v(0.35em)\n"
                    f"  {render_typst_prose(target)}\n"
                    "]"
                )
            else:
                body.append(render_typst_prose(target))
        elif isinstance(p, QuotePayload):
            target = (tr or p.text).strip()
            body.append(
                "#block(inset: (left: 10pt, y: 4pt), stroke: (left: 2pt + luma(160)))[\n"
                f"  #emph[{render_typst_prose(target)}]\n"
                "]"
            )
        elif isinstance(p, ListPayload):
            raw = (tr or blk.source_text).strip()
            list_lines: list[str] = []
            for ln in raw.splitlines():
                cleaned = ln.lstrip("-*+0123456789.) ").strip()
                if not cleaned:
                    continue
                marker = "+" if p.ordered else "-"
                list_lines.append(f"{marker} {render_typst_prose(cleaned)}")
            if list_lines:
                body.append("\n".join(list_lines))
        elif isinstance(p, TablePayload):
            md_tbl = (tr or p.to_markdown()).strip()
            if md_tbl:
                body.append(render_typst_table(md_tbl))
        elif isinstance(p, FormulaPayload):
            inner = strip_math_delimiters(p.latex.strip())
            typst_math = typstify_math(inner)
            if typst_math:
                body.append(f"$ {typst_math} $")
            else:
                body.append(f"```tex\n{p.latex.strip()}\n```")
        elif isinstance(p, CodePayload):
            fence_lang = p.language if p.language.isidentifier() else ""
            safe_code = p.code.replace("```", "` ` `")
            body.append(
                f"#block(fill: luma(246), inset: 8pt, radius: 3pt, width: 100%)[\n"
                f"```{fence_lang}\n{safe_code}\n```\n]"
            )
        elif isinstance(p, FigurePayload):
            if blob_store.exists(p.asset):
                src_blob = blob_store.resolve(p.asset)
                rel_name = f"{p.asset.sha256[:16]}.{p.asset.ext}"
                shutil.copy2(src_blob, assets_subdir / rel_name)
                cap_text = (tr or p.caption or "").strip()
                if cap_text:
                    body.append(
                        f'#figure(image("blobs/{rel_name}", width: 92%), '
                        f"caption: [{render_typst_prose(cap_text)}])"
                    )
                else:
                    body.append(f'#figure(image("blobs/{rel_name}", width: 92%))')
        elif isinstance(p, FootnotePayload):
            target = (tr or p.text).strip()
            body.append(
                f"#text(size: 8.5pt, fill: luma(90))[[{escape_typst(p.label)}] {render_typst_prose(target)}]"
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
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    build_dir = out_path.parent / f".{out_path.stem}_typst_build"
    typ_path = build_dir / "main.typ"

    source = build_typst_source(document, translations, blob_store, build_dir, options)
    typ_path.write_text(source, encoding="utf-8")

    ok, stderr = typst_compile(str(typ_path), str(out_path), target_lang=options.target_lang)
    if not ok:
        raise DocumentParseError(f"Typst compilation failed for {out_path.name}: {stderr}")
    return out_path


__all__ = ["build_typst_source", "compile_document_to_pdf"]
