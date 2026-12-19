"""Pure Typst markup lowering helpers for UBT v2 (zero v1 IR dependencies)."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from ubt.ir import parse_gfm_table
from ubt.render.typst.math_transpiler import clean_math_fallback_text, typstify_math

if TYPE_CHECKING:
    from ubt.render.typst.typst_math_probe import TypstMathProbe

_TYPST_SPECIAL_RE = re.compile(r'([\\#*_$@<>`\[\]="\/])')
_SAFE_LANG_RE = re.compile(r"^[a-z]{2,3}(?:-[a-z0-9]{2,4})?$")
_INLINE_MATH_RE = re.compile(r"(?<!\\)\$([^$\n]+?)(?<!\\)\$")
_INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")
_MD_BOLD_RE = re.compile(r"\*\*([^\n*](?:[^\n]*?[^\n*])?)\*\*")
_MD_ITALIC_RE = re.compile(r"(?<!\*)\*([^\n*\s](?:[^\n*]*?[^\n*\s])?)\*(?!\*)")

_LANG_MAP: dict[str, str] = {
    "zh": ', lang: "zh", region: "CN"',
    "zh-cn": ', lang: "zh", region: "CN"',
    "zh-tw": ', lang: "zh", region: "TW"',
    "ja": ', lang: "ja"',
    "ko": ', lang: "ko"',
    "en": ', lang: "en"',
    "de": ', lang: "de"',
    "fr": ', lang: "fr"',
    "es": ', lang: "es"',
    "ru": ', lang: "ru"',
    "ar": ', lang: "ar"',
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


def extract_inline_math_candidates(text: str) -> list[str]:
    """Return transpiled Typst math bodies for every inline ``$...$`` span in ``text``."""
    code_spans = [(m.start(), m.end()) for m in _INLINE_CODE_RE.finditer(text)]
    candidates: list[str] = []
    for m in _INLINE_MATH_RE.finditer(text):
        if any(s <= m.start() < e for s, e in code_spans):
            continue
        transpiled = typstify_math(m.group(1).strip())
        if transpiled:
            candidates.append(transpiled)
    return candidates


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


def render_typst_prose(text: str, *, math_probe: TypstMathProbe | None = None) -> str:
    """Render prose containing inline ``$...$`` math, `` `...` `` code, and Markdown emphasis."""
    tokens: list[tuple[int, int, str, str]] = []
    for m in _INLINE_CODE_RE.finditer(text):
        tokens.append((m.start(), m.end(), "code", m.group(1)))
    for m in _INLINE_MATH_RE.finditer(text):
        if any(s <= m.start() < e for s, e, _, _ in tokens):
            continue
        tokens.append((m.start(), m.end(), "math", m.group(1)))
    tokens.sort(key=lambda t: t[0])

    out: list[str] = []
    pos = 0
    for start, end, kind, body in tokens:
        if start > pos:
            out.append(_render_plain_markdown_segment(text[pos:start]))
        if kind == "code":
            safe = body.replace("`", "'")
            out.append(f"`{safe}`")
        else:
            transpiled = typstify_math(body.strip())
            ok = bool(transpiled) and (
                math_probe.check(transpiled) if (math_probe is not None and transpiled) else True
            )
            out.append(
                f"${transpiled}$"
                if (ok and transpiled)
                else escape_typst(clean_math_fallback_text(body))
            )
        pos = end
    if pos < len(text):
        out.append(_render_plain_markdown_segment(text[pos:]))
    return "".join(out)


def render_typst_table(markdown_table: str, *, math_probe: TypstMathProbe | None = None) -> str:
    """Render a GFM pipe table into a clean publication-grade Typst ``#table``."""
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

    cells_markup: list[str] = []
    if headers:
        padded = list(headers) + [""] * (cols - len(headers))
        header_cells = ", ".join(
            f"[*{render_typst_prose(c, math_probe=math_probe)}*]" for c in padded
        )
        cells_markup.append(f"  table.header({header_cells}),")
    for row in rows:
        padded = list(row) + [""] * (cols - len(row))
        cells_markup.append(
            "  "
            + ", ".join(f"[{render_typst_prose(c, math_probe=math_probe)}]" for c in padded)
            + ","
        )

    body = "\n".join(cells_markup)
    font_pt = 7.2 if cols >= 7 else (8.0 if cols >= 5 else 9.0)
    inset_pt = "3.5pt" if cols >= 7 else "5pt"
    return (
        "#block(breakable: true, above: 0.8em, below: 0.8em)[\n"
        f"  #set text(size: {font_pt}pt)\n"
        f"  #table(columns: ({col_spec}), inset: {inset_pt}, stroke: 0.5pt + luma(190),\n"
        f"{body}\n"
        "  )\n"
        "]"
    )


__all__ = [
    "escape_typst",
    "escape_typst_string",
    "extract_inline_math_candidates",
    "render_typst_prose",
    "render_typst_table",
    "typst_lang_arguments",
]
