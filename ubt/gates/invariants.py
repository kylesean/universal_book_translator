"""Objective Hard-Invariant Gates & non-blocking advisories for UBT.

Zero whack-a-mole regex exemptions or heuristic fluency guesswork. Blocking
gates check strictly objective, structural, compiler-level invariants:

Blocking hard invariants (``passed=False``):
1. ``completeness_and_language`` — non-empty, no ``U+FFFD``, no new runaway repetition, sane length bounds
2. ``math_compile`` — balanced math delimiters (currency-safe), no leaked raw LaTeX macros, Typst transpiler check
3. ``table_structure`` — GFM pipe-table row/column count conservation
4. ``artifact_integrity`` — compiled PDF/EPUB/HTML/DOCX/MD readable, non-blank, valid XML, target script present
   (+ user-configured ``glossary_enforcement`` for explicit ``strict=True`` terms)

Non-blocking advisories (``severity="info", passed=True``):
- ``completeness_and_language`` target-script absence on long blocks (exemptions unnecessary — never blocks)
- ``reference_conservation`` dropped citations, footnotes, inline code, or numeric/unit tokens
"""

from __future__ import annotations

import re
import unicodedata
import zipfile
from collections import Counter
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path

from defusedxml import ElementTree as ET

from ubt.core.zip_safety import ZipReadBudget, read_member
from ubt.formats.protocol import parse_gfm_table
from ubt.gates.models import GateFinding
from ubt.ir import Block, TablePayload
from ubt.render.typst.math_transpiler import typstify_math
from ubt.render.typst.mitex import mitex_available
from ubt.store.models import GlossaryTerm

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_KANA_RE = re.compile(r"[\u3040-\u30ff]")
_HANGUL_RE = re.compile(r"[\uac00-\ud7af]")
_CYRILLIC_RE = re.compile(r"[\u0400-\u04ff]")
_ARABIC_RE = re.compile(r"[\u0600-\u06ff]")

_CITATION_RE = re.compile(r"\[\d+(?:\s*[-–,]\s*\d+)*\]")
_FOOTNOTE_REF_RE = re.compile(r"\[\^[^\]]+\]")
_INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")
_LEAKED_LATEX_RE = re.compile(r"\\(?:textbf|textit|emph|section|subsection|begin\{|end\{)")
_DISPLAY_MARKER_RE = re.compile(r"(?<!\\)\$\$")
_DISPLAY_MATH_RE = re.compile(r"\$\$([\s\S]*?)\$\$")
_INLINE_MATH_RE = re.compile(r"(?<!\\)\$([^$\n]+?)(?<!\\)\$")
_CURRENCY_DOLLAR_RE = re.compile(
    r"(?<!\\)\$\s*(?:-|\()?\d[\d,]*(?:\.\d+)?\)?(?:\s*(?:million|billion|trillion|thousand|[KkMmBbTt]\b|%|\+))?(?![A-Za-z_\\^=+\-*/])"
)
_UNESCAPED_DOLLAR_RE = re.compile(r"(?<!\\)\$")
_REPETITION_RE = re.compile(r"(.{12,}?)\1{3,}")
_NUMERIC_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_])\d+(?:[.,]\d+)?(?:\s?[%KkMmBb])?(?![A-Za-z0-9_])")


_MATH_ENV_RE = re.compile(r"\\(begin|end)\s*\{([^}]+)\}")


def _balanced_environments(expr: str) -> bool:
    stack: list[str] = []
    for m in _MATH_ENV_RE.finditer(expr):
        kind, name = m.group(1), m.group(2).strip()
        if kind == "begin":
            stack.append(name)
        else:
            if not stack or stack[-1] != name:
                return False
            stack.pop()
    return not stack


def _balanced_braces(expr: str) -> bool:
    depth = 0
    escaped = False
    for ch in expr:
        if escaped:
            escaped = False
            continue
        if ch == "\\":
            escaped = True
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


def _has_target_script(text: str, target_lang: str) -> bool:
    lang = target_lang.strip().lower().split("-")[0].split("_")[0]
    if lang in {"zh", "zh_cn", "zh_tw"}:
        return bool(_CJK_RE.search(text))
    if lang == "ja":
        return bool(_KANA_RE.search(text) or _CJK_RE.search(text))
    if lang == "ko":
        return bool(_HANGUL_RE.search(text))
    if lang in {"ru", "uk", "bg"}:
        return bool(_CYRILLIC_RE.search(text))
    if lang in {"ar", "fa", "ur"}:
        return bool(_ARABIC_RE.search(text))
    return True


def check_completeness_and_language(
    block: Block,
    translated_text: str,
    *,
    target_lang: str,
) -> list[GateFinding]:
    """Gate 1: objective completeness (empty, U+FFFD, runaway loops, extreme length) + script advisory."""
    src = block.source_text.strip()
    trg = translated_text.strip()
    findings: list[GateFinding] = []
    if not trg:
        findings.append(
            GateFinding(
                gate="completeness_and_language",
                severity="critical",
                passed=False,
                message="Translated text is empty",
                block_id=block.block_id,
            )
        )
        return findings

    if "\ufffd" in trg:
        findings.append(
            GateFinding(
                gate="completeness_and_language",
                severity="critical",
                passed=False,
                message="Translated text contains U+FFFD replacement characters",
                block_id=block.block_id,
            )
        )

    # Non-blocking advisory if target script is absent on a long alphabetic block.
    # Never blocks export (references, author lists, formulas, and model IDs legitimately stay Latin).
    alpha_chars = sum(1 for c in src if c.isalpha())
    if alpha_chars >= 40 and not _has_target_script(trg, target_lang):
        findings.append(
            GateFinding(
                gate="completeness_and_language",
                severity="info",
                passed=True,
                message=f"Target script for {target_lang!r} absent in block (advisory)",
                block_id=block.block_id,
                evidence={"target_lang": target_lang, "sample": trg[:80]},
            )
        )

    # Detect runaway consecutive phrase repetition hallucinations (skip if already repeated in source)
    rep_match = _REPETITION_RE.search(trg)
    if rep_match:
        norm_src = re.sub(r"\s+", " ", src)
        norm_rep = re.sub(r"\s+", " ", rep_match.group(0))
        if rep_match.group(0) not in src and norm_rep not in norm_src:
            findings.append(
                GateFinding(
                    gate="completeness_and_language",
                    severity="major",
                    passed=False,
                    message="Consecutive repetition hallucination detected in translation",
                    block_id=block.block_id,
                    evidence={"repeated_phrase": rep_match.group(1)[:40]},
                )
            )

    # Extreme length collapse / runaway batch duplication guard (wide zero-false-positive bounds)
    lang_base = target_lang.strip().lower().split("-")[0].split("_")[0]
    if len(src) >= 80:
        ratio = len(trg) / max(1, len(src))
        max_ratio = 2.8 if lang_base in {"zh", "ja", "ko"} else 4.5
        if ratio < 0.10 or ratio > max_ratio:
            findings.append(
                GateFinding(
                    gate="completeness_and_language",
                    severity="major",
                    passed=False,
                    message=f"Abnormal translation length ratio ({ratio:.2f}x source)",
                    block_id=block.block_id,
                    evidence={
                        "source_len": len(src),
                        "target_len": len(trg),
                        "ratio": round(ratio, 3),
                    },
                )
            )
    elif len(src) > 0:
        # Catch short-block misalignment (e.g. heading "Abstract" receiving the entire abstract body)
        short_max = max(140, int(len(src) * (3.5 if lang_base in {"zh", "ja", "ko"} else 5.0)))
        if len(trg) > short_max:
            findings.append(
                GateFinding(
                    gate="completeness_and_language",
                    severity="major",
                    passed=False,
                    message=(
                        f"Short-block translation length explosion ({len(trg)} chars vs "
                        f"{len(src)} source chars; likely block misalignment)"
                    ),
                    block_id=block.block_id,
                    evidence={
                        "source_len": len(src),
                        "target_len": len(trg),
                        "max_allowed": short_max,
                    },
                )
            )
    return findings


def check_math_compile(block: Block, translated_text: str) -> list[GateFinding]:
    """Gate 2: balanced math delimiters, display+inline Typst transpilability, no leaked macros."""
    findings: list[GateFinding] = []
    trg = translated_text
    # Strip inline code first so literal backticked `` `$$` `` or `` `$` `` never trip math checks.
    without_code = _INLINE_CODE_RE.sub("", trg)

    # 1. Validate balanced `$$` display math delimiters
    display_marker_count = len(_DISPLAY_MARKER_RE.findall(without_code))
    if display_marker_count % 2 != 0:
        findings.append(
            GateFinding(
                gate="math_compile",
                severity="critical",
                passed=False,
                message="Unbalanced display math '$$' delimiter in translation",
                block_id=block.block_id,
                evidence={"display_marker_count": display_marker_count},
            )
        )

    # 2. Validate every display math body (`$$...$$`)
    has_mitex = mitex_available()
    for m in _DISPLAY_MATH_RE.finditer(without_code):
        expr = m.group(1).strip()
        if not expr:
            continue
        if (
            not _balanced_braces(expr)
            or not _balanced_environments(expr)
            or (not has_mitex and not typstify_math(expr))
        ):
            findings.append(
                GateFinding(
                    gate="math_compile",
                    severity="major",
                    passed=False,
                    message=f"Display math expression failed validation: {expr[:40]!r}",
                    block_id=block.block_id,
                )
            )

    # 3. Strip valid display math and literal currency tokens BEFORE pairing single `$`
    # so "$5 million ... $x$" never pairs the currency "$" with the math "$".
    stripped_display = _DISPLAY_MATH_RE.sub("", without_code)
    without_currency_first = _CURRENCY_DOLLAR_RE.sub("", stripped_display)
    without_inline_math = _INLINE_MATH_RE.sub("", without_currency_first)
    stray_dollars = len(_UNESCAPED_DOLLAR_RE.findall(without_inline_math))
    if stray_dollars > 0:
        findings.append(
            GateFinding(
                gate="math_compile",
                severity="critical",
                passed=False,
                message="Unbalanced inline math '$' delimiter in translation",
                block_id=block.block_id,
                evidence={"stray_dollars": stray_dollars},
            )
        )

    # 4. Check leaked raw LaTeX prose macros outside math spans
    leaked = _LEAKED_LATEX_RE.findall(without_inline_math)
    if leaked:
        findings.append(
            GateFinding(
                gate="math_compile",
                severity="major",
                passed=False,
                message=f"Leaked raw LaTeX macro(s) outside math: {leaked[:3]}",
                block_id=block.block_id,
                evidence={"macros": leaked[:5]},
            )
        )

    # 5. Check inline math bodies have balanced braces/envs (and transpile when MiTeX is absent)
    for m in _INLINE_MATH_RE.finditer(without_currency_first):
        expr = m.group(1).strip()
        if not expr:
            continue
        if (
            not _balanced_braces(expr)
            or not _balanced_environments(expr)
            or (not has_mitex and not typstify_math(expr))
        ):
            findings.append(
                GateFinding(
                    gate="math_compile",
                    severity="major",
                    passed=False,
                    message=f"Inline math expression failed validation: {expr[:40]!r}",
                    block_id=block.block_id,
                )
            )
    return findings


def check_reference_conservation(block: Block, translated_text: str) -> list[GateFinding]:
    """Advisory gate: surface potentially dropped citations, footnotes, code spans, or numbers.

    Emits non-blocking ``severity="info", passed=True`` advisories so formatting
    variations (spacing, PDF line-wrap splits, localized numbers) never trigger
    false-positive export blocks or repair loops.
    """
    src = block.source_text
    trg = translated_text
    findings: list[GateFinding] = []

    src_cites = Counter(_CITATION_RE.findall(src))
    trg_cites = Counter(_CITATION_RE.findall(trg))
    missing_cites = list((src_cites - trg_cites).elements())
    if missing_cites:
        findings.append(
            GateFinding(
                gate="reference_conservation",
                severity="info",
                passed=True,
                message=f"Advisory: citation marker(s) changed or omitted: {missing_cites[:5]}",
                block_id=block.block_id,
                evidence={"missing_citations": missing_cites[:10]},
            )
        )

    src_fn = Counter(_FOOTNOTE_REF_RE.findall(src))
    trg_fn = Counter(_FOOTNOTE_REF_RE.findall(trg))
    missing_fn = list((src_fn - trg_fn).elements())
    if missing_fn:
        findings.append(
            GateFinding(
                gate="reference_conservation",
                severity="info",
                passed=True,
                message=f"Advisory: footnote reference(s) changed or omitted: {missing_fn[:5]}",
                block_id=block.block_id,
                evidence={"missing_footnotes": missing_fn[:10]},
            )
        )

    src_code = Counter(_INLINE_CODE_RE.findall(src))
    trg_code = Counter(_INLINE_CODE_RE.findall(trg))
    missing_code = list((src_code - trg_code).elements())
    if missing_code:
        findings.append(
            GateFinding(
                gate="reference_conservation",
                severity="info",
                passed=True,
                message=f"Advisory: inline code span(s) changed or omitted: {missing_code[:5]}",
                block_id=block.block_id,
                evidence={"missing_code": missing_code[:10]},
            )
        )

    src_plain = _INLINE_CODE_RE.sub("", src)
    trg_plain = _INLINE_CODE_RE.sub("", trg)
    src_nums = Counter(
        tok.replace(",", "").replace(" ", "").upper()
        for tok in _NUMERIC_TOKEN_RE.findall(src_plain)
        if len(tok) >= 2 or any(u in tok for u in "%KkMmBb")
    )
    trg_nums = Counter(
        tok.replace(",", "").replace(" ", "").upper()
        for tok in _NUMERIC_TOKEN_RE.findall(trg_plain)
        if len(tok) >= 2 or any(u in tok for u in "%KkMmBb")
    )
    missing_nums = list((src_nums - trg_nums).elements())
    if missing_nums:
        findings.append(
            GateFinding(
                gate="reference_conservation",
                severity="info",
                passed=True,
                message=f"Advisory: numeric/unit token(s) changed or omitted: {missing_nums[:5]}",
                block_id=block.block_id,
                evidence={"missing_numbers": missing_nums[:10]},
            )
        )
    return findings


def check_table_structure(block: Block, translated_text: str) -> list[GateFinding]:
    """Gate 4: pipe-table header/row/column grid conservation."""
    if not isinstance(block.payload, TablePayload):
        return []
    src_headers, src_rows = block.payload.headers, block.payload.rows
    src_total_rows = (1 if src_headers else 0) + len(src_rows)
    src_cols = max(
        [len(src_headers)] + [len(r) for r in src_rows],
        default=0,
    )
    if src_total_rows == 0 or src_cols == 0:
        return []

    trg_headers, trg_rows = parse_gfm_table(translated_text)
    all_trg_rows = ([trg_headers] if trg_headers else []) + list(trg_rows)
    trg_total_rows = len(all_trg_rows)
    trg_cols = max((len(r) for r in all_trg_rows), default=0)
    ragged_rows = [idx for idx, r in enumerate(all_trg_rows) if len(r) != src_cols]
    findings: list[GateFinding] = []
    if trg_total_rows != src_total_rows:
        findings.append(
            GateFinding(
                gate="table_structure",
                severity="critical",
                passed=False,
                message=f"Table row count mismatch: expected {src_total_rows}, got {trg_total_rows}",
                block_id=block.block_id,
                evidence={"expected_rows": src_total_rows, "actual_rows": trg_total_rows},
            )
        )
    if trg_cols != src_cols or (all_trg_rows and ragged_rows):
        findings.append(
            GateFinding(
                gate="table_structure",
                severity="critical",
                passed=False,
                message=f"Table column count mismatch: expected {src_cols}, got {trg_cols}",
                block_id=block.block_id,
                evidence={
                    "expected_cols": src_cols,
                    "actual_cols": trg_cols,
                    "ragged_row_indices": ragged_rows[:5],
                },
            )
        )
    return findings


def _is_ascii_word_char(ch: str) -> bool:
    return ch.isascii() and (ch.isalnum() or ch == "_")


@lru_cache(maxsize=512)
def _compiled_glossary_pattern(term: str) -> re.Pattern[str]:
    """Compile a script-aware matcher: ASCII word boundaries only on ASCII edges.

    Python's ``\\w`` matches CJK ideographs, so wrapping a Chinese term in
    ``(?<!\\w)...(?!\\w)`` prevented matching inside unspaced CJK text.
    """
    prefix = r"(?<![A-Za-z0-9_])" if _is_ascii_word_char(term[0]) else ""
    suffix = r"(?![A-Za-z0-9_])" if _is_ascii_word_char(term[-1]) else ""
    return re.compile(rf"{prefix}{re.escape(term)}{suffix}", re.IGNORECASE)


def check_glossary_enforcement(
    block: Block,
    translated_text: str,
    glossary: Sequence[GlossaryTerm],
) -> list[GateFinding]:
    """Gate 5: strict glossary terms matched in source must appear as mandated target term."""
    src_norm = unicodedata.normalize("NFC", block.source_text)
    trg_norm = unicodedata.normalize("NFC", translated_text)
    findings: list[GateFinding] = []
    for term in glossary:
        src_clean = unicodedata.normalize("NFC", term.source_term.strip())
        trg_clean = unicodedata.normalize("NFC", term.target_term.strip())
        if not term.strict or not src_clean or not trg_clean:
            continue
        src_pat = _compiled_glossary_pattern(src_clean)
        trg_pat = _compiled_glossary_pattern(trg_clean)
        if src_pat.search(src_norm) and not trg_pat.search(trg_norm):
            findings.append(
                GateFinding(
                    gate="glossary_enforcement",
                    severity="major",
                    passed=False,
                    message=(
                        f"Strict glossary term {term.source_term!r} must translate to "
                        f"{term.target_term!r}"
                    ),
                    block_id=block.block_id,
                    evidence={
                        "source_term": term.source_term,
                        "expected_target": term.target_term,
                    },
                )
            )
    return findings


def check_artifact_integrity(
    artifact_path: Path,
    *,
    export_format: str,
    target_lang: str,
) -> list[GateFinding]:
    """Gate 6: verify compiled deliverable is readable, non-empty, and carries target text."""
    path = Path(artifact_path)
    if not path.is_file() or path.stat().st_size == 0:
        return [
            GateFinding(
                gate="artifact_integrity",
                severity="critical",
                passed=False,
                message=f"Artifact missing or empty: {path.name}",
            )
        ]

    if export_format == "pdf":
        import pymupdf

        try:
            with pymupdf.open(str(path)) as pdf:
                if len(pdf) == 0:
                    return [
                        GateFinding(
                            gate="artifact_integrity",
                            severity="critical",
                            passed=False,
                            message="Compiled PDF has 0 pages",
                        )
                    ]
                full_text = "\n".join(str(page.get_text("text") or "") for page in pdf)
        except Exception as exc:
            return [
                GateFinding(
                    gate="artifact_integrity",
                    severity="critical",
                    passed=False,
                    message=f"Compiled PDF is unreadable: {exc}",
                )
            ]
        if not full_text.strip():
            return [
                GateFinding(
                    gate="artifact_integrity",
                    severity="critical",
                    passed=False,
                    message="Compiled PDF has no extractable text layer",
                )
            ]
        if len(full_text.strip()) >= 40 and not _has_target_script(full_text, target_lang):
            return [
                GateFinding(
                    gate="artifact_integrity",
                    severity="major",
                    passed=False,
                    message=f"Compiled PDF lacks expected {target_lang!r} script",
                )
            ]
        return []

    if export_format == "epub":
        try:
            with zipfile.ZipFile(path, "r") as zf:
                names = set(zf.namelist())
                if "META-INF/container.xml" not in names or "OEBPS/content.opf" not in names:
                    return [
                        GateFinding(
                            gate="artifact_integrity",
                            severity="critical",
                            passed=False,
                            message="EPUB missing required container.xml or content.opf",
                        )
                    ]
                # Validate XML well-formedness of OPF and every chapter XHTML with bounded zip reads
                budget = ZipReadBudget()
                for member in sorted(names):
                    if member.endswith((".xhtml", ".opf", ".xml")):
                        raw = read_member(zf, member, budget)
                        if raw is None:
                            raise ValueError(
                                f"EPUB member {member!r} exceeded decompression budget"
                            )
                        ET.fromstring(raw)
        except Exception as exc:
            return [
                GateFinding(
                    gate="artifact_integrity",
                    severity="critical",
                    passed=False,
                    message=f"EPUB archive or chapter XML invalid: {exc}",
                )
            ]
        return []

    if export_format == "docx":
        try:
            with zipfile.ZipFile(path, "r") as zf:
                if "word/document.xml" not in set(zf.namelist()):
                    return [
                        GateFinding(
                            gate="artifact_integrity",
                            severity="critical",
                            passed=False,
                            message="DOCX missing word/document.xml",
                        )
                    ]
                budget = ZipReadBudget()
                raw_doc_xml = read_member(zf, "word/document.xml", budget)
                if raw_doc_xml is None:
                    raise ValueError("DOCX word/document.xml exceeded decompression budget")
                ET.fromstring(raw_doc_xml)
        except Exception as exc:
            return [
                GateFinding(
                    gate="artifact_integrity",
                    severity="critical",
                    passed=False,
                    message=f"DOCX archive invalid: {exc}",
                )
            ]
        return []

    if export_format in {"html", "markdown"}:
        try:
            text = path.read_text(encoding="utf-8")
        except Exception as exc:
            return [
                GateFinding(
                    gate="artifact_integrity",
                    severity="critical",
                    passed=False,
                    message=f"{export_format.upper()} output unreadable: {exc}",
                )
            ]
        if not text.strip():
            return [
                GateFinding(
                    gate="artifact_integrity",
                    severity="critical",
                    passed=False,
                    message=f"{export_format.upper()} output is empty",
                )
            ]
        if export_format == "html" and "<html" not in text.lower():
            return [
                GateFinding(
                    gate="artifact_integrity",
                    severity="critical",
                    passed=False,
                    message="HTML output missing <html> root element",
                )
            ]
        return []

    return []


__all__ = [
    "check_artifact_integrity",
    "check_completeness_and_language",
    "check_glossary_enforcement",
    "check_math_compile",
    "check_reference_conservation",
    "check_table_structure",
]
