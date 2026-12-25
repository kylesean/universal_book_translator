"""Pure Typst markup lowering helpers for UBT v2 (zero v1 IR dependencies)."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from ubt.ir import parse_gfm_table
from ubt.render.typst.math_transpiler import clean_math_fallback_text, typstify_math
from ubt.render.typst.mitex import clean_latex_for_mitex, render_mitex_expr

if TYPE_CHECKING:
    from ubt.render.typst.typst_math_probe import TypstMathProbe

_TYPST_SPECIAL_RE = re.compile(r'([\\#*_$@<>`\[\]="\/])')
_SAFE_LANG_RE = re.compile(r"^[a-z]{2,3}(?:-[a-z0-9]{2,4})?$")
_DISPLAY_MATH_RE = re.compile(r"(?<!\\)\$\$(.+?)(?<!\\)\$\$", re.DOTALL)
_INLINE_MATH_RE = re.compile(r"(?<!\\)\$([^$\n]+?)(?<!\\)\$")
_CURRENCY_TOKEN_RE = re.compile(
    r"(?<!\\)\$\s*\d[\d,]*(?:\.\d+)?(?:\s*(?:million|billion|trillion|thousand|[kKmMbB%]))?(?![A-Za-z_\\^=+\-*/])"
)
_INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")
_MD_BOLD_RE = re.compile(r"\*\*([^\n*](?:[^\n]*?[^\n*])?)\*\*")
_MD_ITALIC_RE = re.compile(r"(?<!\*)\*([^\n*\s](?:[^\n*]*?[^\n*\s])?)\*(?!\*)")
_BABELDOC_PH_RE = re.compile(r"</?b\d+>|\{v\d+\}")

_LANG_MAP: dict[str, str] = {
    "zh": ', lang: "zh", region: "CN"',
    "zh-cn": ', lang: "zh", region: "CN"',
    "zh-hans": ', lang: "zh", region: "CN"',
    "zh-tw": ', lang: "zh", region: "TW"',
    "zh-hant": ', lang: "zh", region: "TW"',
    "zh-hant-tw": ', lang: "zh", region: "TW"',
    "zh-hk": ', lang: "zh", region: "HK"',
    "zh-hant-hk": ', lang: "zh", region: "HK"',
    "zh-mo": ', lang: "zh", region: "MO"',
    "ja": ', lang: "ja"',
    "ko": ', lang: "ko"',
    "en": ', lang: "en"',
    "de": ', lang: "de"',
    "fr": ', lang: "fr"',
    "es": ', lang: "es"',
    "ru": ', lang: "ru"',
    "ar": ', lang: "ar"',
    "he": ', lang: "he"',
    "th": ', lang: "th"',
    "hi": ', lang: "hi"',
}


def escape_typst(text: str) -> str:
    """Escape Typst markup metacharacters safely."""
    return _TYPST_SPECIAL_RE.sub(r"\\\1", text)


def escape_typst_string(text: str) -> str:
    """Escape a string literal placed inside Typst double quotes ``"..."``."""
    cleaned = re.sub(r"[\x00-\x1f\x7f]", " ", text).strip()
    return cleaned.replace("\\", "\\\\").replace('"', '\\"')


def typst_lang_arguments(target_lang: str) -> str:
    """Return leading-comma Typst ``#set text(...)`` language arguments."""
    key = target_lang.strip().lower().replace("_", "-")
    if key in _LANG_MAP:
        return _LANG_MAP[key]
    base = key.split("-")[0]
    if base in _LANG_MAP:
        return _LANG_MAP[base]
    safe = base if _SAFE_LANG_RE.match(base) else "en"
    return f', lang: "{safe}"'


def _tokenize_prose(text: str) -> list[tuple[int, int, str, str]]:
    """Tokenize inline code, display ``$$...$$``, and non-currency inline ``$...$`` spans."""
    tokens: list[tuple[int, int, str, str]] = []
    reserved: list[tuple[int, int]] = []

    def _overlaps(start: int, end: int) -> bool:
        return any(not (end <= s or start >= e) for s, e in reserved)

    for m in _INLINE_CODE_RE.finditer(text):
        tokens.append((m.start(), m.end(), "code", m.group(1)))
        reserved.append((m.start(), m.end()))

    for m in _DISPLAY_MATH_RE.finditer(text):
        if _overlaps(m.start(), m.end()):
            continue
        tokens.append((m.start(), m.end(), "display_math", m.group(1)))
        reserved.append((m.start(), m.end()))

    currency_spans: list[tuple[int, int]] = [
        (m.start(), m.end())
        for m in _CURRENCY_TOKEN_RE.finditer(text)
        if not _overlaps(m.start(), m.end())
    ]

    for m in _INLINE_MATH_RE.finditer(text):
        if _overlaps(m.start(), m.end()):
            continue
        if any(s == m.start() or s == m.end() - 1 for s, _ in currency_spans):
            continue
        tokens.append((m.start(), m.end(), "math", m.group(1)))
        reserved.append((m.start(), m.end()))

    tokens.sort(key=lambda t: t[0])
    return tokens


def extract_raw_math_spans(text: str) -> list[tuple[str, bool]]:
    """Return ``(cleaned_latex, is_display)`` tuples for every math span in ``text``."""
    spans: list[tuple[str, bool]] = []
    for _start, _end, kind, body in _tokenize_prose(text):
        if kind not in {"math", "display_math"}:
            continue
        cleaned = clean_latex_for_mitex(body)
        if cleaned:
            spans.append((cleaned, kind == "display_math"))
    return spans


def _render_plain_markdown_segment(text: str) -> str:
    """Escape Typst metacharacters while preserving Markdown **bold** and *italic*."""
    out: list[str] = []
    pos = 0
    # Handle **bold** first, then *italic* on remaining plain spans
    for bm in _MD_BOLD_RE.finditer(text):
        if bm.start() > pos:
            out.append(_render_italic_segment(text[pos : bm.start()]))
        out.append(f"#strong[{escape_typst(bm.group(1))}]")
        pos = bm.end()
    if pos < len(text):
        out.append(_render_italic_segment(text[pos:]))
    return "".join(out)


def _render_italic_segment(text: str) -> str:
    out: list[str] = []
    pos = 0
    for im in _MD_ITALIC_RE.finditer(text):
        if im.start() > pos:
            out.append(escape_typst(text[pos : im.start()]))
        out.append(f"#emph[{escape_typst(im.group(1))}]")
        pos = im.end()
    if pos < len(text):
        out.append(escape_typst(text[pos:]))
    return "".join(out)


def render_typst_prose(
    text: str,
    *,
    math_probe: TypstMathProbe | None = None,
    use_mitex: bool = False,
) -> str:
    """Render prose containing inline/display math, `` `...` `` code, and Markdown emphasis."""
    if "<b" in text or "</b" in text or "{v" in text:
        text = re.sub(r" {2,}", " ", _BABELDOC_PH_RE.sub(" ", text)).strip()
    tokens = _tokenize_prose(text)

    out: list[str] = []
    pos = 0
    for start, end, kind, body in tokens:
        if start > pos:
            out.append(_render_plain_markdown_segment(text[pos:start]))
        if kind == "code":
            safe = body.replace("`", "'")
            out.append(f"`{safe}`")
        else:
            is_display = kind == "display_math"
            clean_body = clean_latex_for_mitex(body)
            if use_mitex and clean_body:
                mitex_ok = (
                    math_probe.check_mitex(clean_body, display=is_display)
                    if math_probe is not None
                    else True
                )
                if mitex_ok:
                    out.append(render_mitex_expr(clean_body, display=is_display))
                    pos = end
                    continue
            transpiled = typstify_math(clean_body or body.strip())
            ok = bool(transpiled) and (
                math_probe.check(transpiled) if (math_probe is not None and transpiled) else True
            )
            if ok and transpiled:
                out.append(f"$ {transpiled} $" if is_display else f"${transpiled}$")
            else:
                out.append(escape_typst(clean_math_fallback_text(body)))
        pos = end
    if pos < len(text):
        out.append(_render_plain_markdown_segment(text[pos:]))
    return "".join(out)


def render_typst_table(
    markdown_table: str,
    *,
    math_probe: TypstMathProbe | None = None,
    font_expr: str = "ubt_sans_font",
    use_mitex: bool = False,
) -> str:
    """Render a GFM pipe table into a publication-grade Booktabs (three-line) Typst ``#table``."""
    headers, rows = parse_gfm_table(markdown_table)
    all_rows = ([headers] if headers else []) + list(rows)
    if not all_rows:
        return ""
    cols = max(len(r) for r in all_rows)
    if cols == 0:
        return ""

    # Compute content-proportional column weights with safe minimum so headers never overlap
    min_w = 8 if cols >= 6 else 3
    col_lens = [min_w] * cols
    for row in all_rows:
        for i, cell in enumerate(row):
            col_lens[i] = max(col_lens[i], min(28, len(cell.strip())))
    col_spec = ", ".join(f"{w}fr" for w in col_lens)

    cells_markup: list[str] = ['  table.hline(stroke: 1.05pt + rgb("#1f2937")),']
    if headers:
        padded = list(headers) + [""] * (cols - len(headers))
        rendered_headers: list[str] = []
        for c in padded:
            cell_rendered = render_typst_prose(
                c, math_probe=math_probe, use_mitex=use_mitex
            ).strip()
            rendered_headers.append(f"[*{cell_rendered}*]" if cell_rendered else "[]")
        header_cells = ", ".join(rendered_headers)
        cells_markup.append(f"  table.header({header_cells}),")
        cells_markup.append('  table.hline(stroke: 0.55pt + rgb("#64748b")),')
    for row in rows:
        padded = list(row) + [""] * (cols - len(row))
        cells_markup.append(
            "  "
            + ", ".join(
                f"[{render_typst_prose(c, math_probe=math_probe, use_mitex=use_mitex)}]"
                for c in padded
            )
            + ","
        )
    cells_markup.append('  table.hline(stroke: 1.05pt + rgb("#1f2937")),')

    body = "\n".join(cells_markup)
    font_pt = 7.4 if cols >= 7 else (8.2 if cols >= 5 else 8.8)
    inset_spec = "(x: 4pt, y: 4pt)" if cols >= 7 else "(x: 6pt, y: 5pt)"
    return (
        "#block(breakable: true, above: 1.05em, below: 1.05em, width: 100%)[\n"
        f'  #set text(font: {font_expr}, size: {font_pt}pt, fill: rgb("#1f2937"))\n'
        "  #set par(leading: 0.65em, justify: false)\n"
        "  #table(\n"
        f"    columns: ({col_spec}),\n"
        f"    inset: {inset_spec},\n"
        "    stroke: none,\n"
        '    fill: (_, y) => if y == 0 { rgb("#f8fafc") } else if calc.odd(y) { rgb("#fcfcfd") } else { white },\n'
        f"{body}\n"
        "  )\n"
        "]"
    )


__all__ = [
    "escape_typst",
    "escape_typst_string",
    "extract_raw_math_spans",
    "render_typst_prose",
    "render_typst_table",
    "typst_lang_arguments",
]
