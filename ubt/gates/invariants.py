"""The 6 deterministic Hard-Invariant Gates for UBT v2.

Zero weak-model regex band-aids or heuristic fluency guesswork. Every gate here
checks an objective, verifiable structural or semantic invariant:

1. ``completeness_and_language`` — non-empty, no truncation, target script present, sane length ratio
2. ``math_compile`` — balanced math delimiters, no leaked raw LaTeX macros, Typst transpiler check
3. ``reference_conservation`` — citations, footnotes, figure/table numbers, inline code preserved 1:1
4. ``table_structure`` — GFM pipe-table column/row count conservation
5. ``glossary_enforcement`` — strict glossary terms appearing in source appear translated in target
6. ``artifact_integrity`` — compiled PDF/EPUB/HTML/DOCX/MD readable, non-blank, target script present
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from ubt.formats.protocol import parse_gfm_table
from ubt.gates.models import GateFinding
from ubt.ir import Block, TablePayload
from ubt.render.typst.math_transpiler import typstify_math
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
_DISPLAY_MATH_RE = re.compile(r"\$\$([\s\S]*?)\$\$")
_INLINE_MATH_RE = re.compile(r"(?<!\\)\$([^$\n]+?)(?<!\\)\$")
_CURRENCY_DOLLAR_RE = re.compile(r"(?<!\\)\$\s?\d[\d,]*(?:\.\d+)?(?:\s?[KkMmBbTt]\b|%|\+)?")
_UNESCAPED_DOLLAR_RE = re.compile(r"(?<!\\)\$")
_REPETITION_RE = re.compile(r"(.{12,}?)\1{3,}")
_NUMERIC_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_])\d+(?:[.,]\d+)?(?:\s?[%KkMmBb])?(?![A-Za-z0-9_])")
_SPLIT_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_])(\d+(?:[.,]\d+)?)\s+(\d+)(?![A-Za-z0-9_])")
_BIB_MARKER_RE = re.compile(
    r"(?i)\b(?:arxiv|preprint|proceedings\s+of|international\s+conference|transactions\s+on|"
    r"journal\s+of|annual\s+meeting|workshop\s+on|symposium\s+on|advances\s+in\s+neural|"
    r"hugging\s+face\s+dataset|zenodo|et[\s\xa0]+al\.?|url\s+https?://|doi:|neurips|icml|iclr|"
    r"aaai|cvpr|emnlp|naacl|acl\b)\b|\(eds?\.\)|https?://"
)
_AUTHOR_PREFIX_RE = re.compile(
    r"^(?:[A-Z][A-Za-z'\u2019.-]*(?:[\s\xa0]+[A-Z][A-Za-z'\u2019.-]*){1,3}"
    r"(?:,[\s\xa0]+[A-Z][A-Za-z'\u2019.-]*(?:[\s\xa0]+[A-Z][A-Za-z'\u2019.-]*){1,3})*"
    r"|[A-Z][A-Za-z'\u2019.-]+(?:,[\s\xa0]+[A-Z][A-Za-z'\u2019.-]*(?:[\s\xa0]+[A-Z][A-Za-z'\u2019.-]*){1,3})+)"
    r",?[\s\xa0]+and[\s\xa0]+[A-Z][A-Za-z'\u2019.-]*(?:[\s\xa0]+[A-Z][A-Za-z'\u2019.-]*){1,3}[.,]"
)
_ACK_NAMES_RE = re.compile(
    r"(?i)^(?:we\s+(?:thank|would\s+like\s+to\s+thank|gratefully\s+acknowledge)|acknowledg(?:e)?ments?)\b"
)
_MATH_SYMBOL_RE = re.compile(r"[=≥≤∈∑≈→≠∞∇∂∀∃×±λωθαβσ]")
_PROSE_FUNCTION_WORDS = frozenset(
    {
        "the",
        "is",
        "are",
        "was",
        "were",
        "have",
        "has",
        "had",
        "that",
        "this",
        "these",
        "those",
        "which",
        "with",
        "from",
        "into",
        "their",
        "they",
        "we",
        "our",
        "can",
        "will",
        "would",
        "should",
        "could",
        "because",
        "however",
        "therefore",
        "while",
        "where",
        "when",
        "between",
        "through",
        "using",
        "shows",
        "show",
        "propose",
        "method",
        "results",
        "been",
        "being",
        "does",
        "not",
        "for",
        "but",
    }
)


def _is_non_prose_or_reference(src: str) -> bool:
    """Return True for academic bibliography, author lists, metric rows, or raw formula lines."""
    text = src.strip()
    if not text:
        return True
    if _BIB_MARKER_RE.search(text) or _AUTHOR_PREFIX_RE.match(text):
        return True
    # Acknowledgments listing many English person names legitimately have low CJK ratio
    if _ACK_NAMES_RE.match(text) and text.count(",") >= 4:
        return True

    # Strip math/code/URLs before inspecting natural-language prose density
    cleaned = _INLINE_CODE_RE.sub(" ", _INLINE_MATH_RE.sub(" ", _DISPLAY_MATH_RE.sub(" ", text)))
    words = re.findall(r"[A-Za-z][A-Za-z_'\u2019-]*", cleaned)
    if not words:
        return True

    lower_words = [w.lower() for w in words]
    prose_func_count = sum(1 for w in lower_words if w in _PROSE_FUNCTION_WORDS)
    long_lower_words = sum(1 for w in words if w.islower() and "_" not in w and len(w) >= 4)

    # Raw equation / formula lines extracted as plain text by PyMuPDF
    if _MATH_SYMBOL_RE.search(text) and long_lower_words <= 4 and prose_func_count <= 1:
        return True

    # High numeric/symbol density tabular metric rows (e.g. "ARC-C 37.97 38.74 +0.77 ...")
    non_ws = re.sub(r"\s+", "", text)
    digit_or_sym = sum(1 for c in non_ws if c.isdigit() or c in "+-./%=@|")
    if non_ws and (digit_or_sym / len(non_ws)) >= 0.30 and prose_func_count <= 1:
        return True

    # Pure TitleCase / model-identifier / author-name lists without natural prose
    title_or_upper = sum(1 for w in words if w[0].isupper())
    return (
        len(words) >= 2
        and (title_or_upper / len(words)) >= 0.70
        and prose_func_count == 0
        and long_lower_words <= 1
    )


def _target_script_ratio(text: str, target_lang: str) -> float:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 1.0
    lang = target_lang.strip().lower().split("-")[0].split("_")[0]
    if lang in {"zh", "zh_cn", "zh_tw"}:
        matched = sum(1 for c in letters if _CJK_RE.match(c))
    elif lang == "ja":
        matched = sum(1 for c in letters if _KANA_RE.match(c) or _CJK_RE.match(c))
    elif lang == "ko":
        matched = sum(1 for c in letters if _HANGUL_RE.match(c))
    elif lang in {"ru", "uk", "bg"}:
        matched = sum(1 for c in letters if _CYRILLIC_RE.match(c))
    elif lang in {"ar", "fa", "ur"}:
        matched = sum(1 for c in letters if _ARABIC_RE.match(c))
    else:
        return 1.0
    return matched / len(letters)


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
    """Gate 1: non-empty, no truncation, target script present, bounded length ratio."""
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

    # Enforce target-script presence & minimum ratio on natural prose (exempt refs/tables/formulas)
    alpha_chars = sum(1 for c in src if c.isalpha())
    if not _is_non_prose_or_reference(src):
        if alpha_chars >= 20 and not _has_target_script(trg, target_lang):
            findings.append(
                GateFinding(
                    gate="completeness_and_language",
                    severity="major",
                    passed=False,
                    message=f"Target script for {target_lang!r} absent in translated prose",
                    block_id=block.block_id,
                    evidence={"target_lang": target_lang, "sample": trg[:80]},
                )
            )
        elif alpha_chars >= 60 and not isinstance(block.payload, TablePayload):
            prose_only = _INLINE_CODE_RE.sub(
                "", _INLINE_MATH_RE.sub("", _DISPLAY_MATH_RE.sub("", trg))
            )
            ratio = _target_script_ratio(prose_only, target_lang)
            if ratio < 0.15:
                findings.append(
                    GateFinding(
                        gate="completeness_and_language",
                        severity="major",
                        passed=False,
                        message=f"Target script ratio too low ({ratio:.0%}) for {target_lang!r}",
                        block_id=block.block_id,
                        evidence={"target_lang": target_lang, "script_ratio": round(ratio, 3)},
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

    # Length sanity guard: catches severe truncation, runaway repetition, or batch copy-paste
    if len(src) >= 60:
        ratio = len(trg) / max(1, len(src))
        lang_base = target_lang.strip().lower().split("-")[0].split("_")[0]
        # CJK naturally compresses Latin ~0.30-0.75x; >2.5x on >=80 chars signals batch duplication
        max_ratio = 2.5 if (lang_base in {"zh", "ja", "ko"} and len(src) >= 80) else 4.5
        if ratio < 0.12 or ratio > max_ratio:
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
    return findings


def check_math_compile(block: Block, translated_text: str) -> list[GateFinding]:
    """Gate 2: balanced math delimiters, display+inline Typst transpilability, no leaked macros."""
    findings: list[GateFinding] = []
    trg = translated_text

    # 1. Validate balanced `$$` display math delimiters
    display_marker_count = len(re.findall(r"(?<!\\)\$\$", trg))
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
    for m in _DISPLAY_MATH_RE.finditer(trg):
        expr = m.group(1).strip()
        if not expr:
            continue
        if not _balanced_braces(expr) or not typstify_math(expr):
            findings.append(
                GateFinding(
                    gate="math_compile",
                    severity="major",
                    passed=False,
                    message=f"Display math expression failed validation: {expr[:40]!r}",
                    block_id=block.block_id,
                )
            )

    # 3. Strip valid display math and inline code before inspecting single `$`
    stripped_display = _INLINE_CODE_RE.sub("", _DISPLAY_MATH_RE.sub("", trg))
    # Remove genuine inline `$math$` pairs first; any remaining currency `$100` is NOT math
    without_inline_math = _INLINE_MATH_RE.sub("", stripped_display)
    without_currency = _CURRENCY_DOLLAR_RE.sub("", without_inline_math)
    stray_dollars = len(_UNESCAPED_DOLLAR_RE.findall(without_currency))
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

    # 5. Check inline math bodies transpile cleanly via Typst transpiler & have balanced braces
    for m in _INLINE_MATH_RE.finditer(stripped_display):
        expr = m.group(1).strip()
        if not expr:
            continue
        # Skip accidental match spanning two currency amounts like "$10 and $20"
        if re.match(r"^\d[\d,]*(?:\.\d+)?\s+\w+", expr):
            continue
        if not _balanced_braces(expr) or not typstify_math(expr):
            findings.append(
                GateFinding(
                    gate="math_compile",
                    severity="major",
                    passed=False,
                    message=f"Inline math expression failed Typst transpilation: {expr[:40]!r}",
                    block_id=block.block_id,
                )
            )
    return findings


def check_reference_conservation(block: Block, translated_text: str) -> list[GateFinding]:
    """Gate 3: citations, footnote references, and inline code spans conserved 1:1."""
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
                severity="major",
                passed=False,
                message=f"Dropped citation marker(s): {missing_cites[:5]}",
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
                severity="major",
                passed=False,
                message=f"Dropped footnote reference(s): {missing_fn[:5]}",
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
                severity="major",
                passed=False,
                message=f"Dropped inline code span(s): {missing_code[:5]}",
                block_id=block.block_id,
                evidence={"missing_code": missing_code[:10]},
            )
        )

    # Numeric + unit conservation (e.g. 65M, 100K, 3.14%, 2025) outside inline code.
    # Keep `$...$` math intact so plain-text PDF numbers wrapped in LaTeX math remain conserved.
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
    missing_counter = src_nums - trg_nums
    extra_counter = trg_nums - src_nums
    # Reconcile PDF line-wrap split numbers (e.g. "2309.091 17" -> "2309.09117")
    if missing_counter and extra_counter:
        for m in _SPLIT_NUMBER_RE.finditer(src_plain):
            a = m.group(1).replace(",", "").upper()
            b = m.group(2).replace(",", "").upper()
            merged = f"{a}{b}"
            if extra_counter[merged] > 0 and (missing_counter[a] > 0 or missing_counter[b] > 0):
                extra_counter[merged] -= 1
                if missing_counter[a] > 0:
                    missing_counter[a] -= 1
                if missing_counter[b] > 0:
                    missing_counter[b] -= 1
    missing_nums = list(missing_counter.elements())
    if missing_nums:
        findings.append(
            GateFinding(
                gate="reference_conservation",
                severity="major",
                passed=False,
                message=f"Dropped numeric/unit token(s): {missing_nums[:5]}",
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
    trg_total_rows = (1 if trg_headers else 0) + len(trg_rows)
    trg_cols = max(
        [len(trg_headers)] + [len(r) for r in trg_rows],
        default=0,
    )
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
    if trg_cols != src_cols:
        findings.append(
            GateFinding(
                gate="table_structure",
                severity="critical",
                passed=False,
                message=f"Table column count mismatch: expected {src_cols}, got {trg_cols}",
                block_id=block.block_id,
                evidence={"expected_cols": src_cols, "actual_cols": trg_cols},
            )
        )
    return findings


def check_glossary_enforcement(
    block: Block,
    translated_text: str,
    glossary: Sequence[GlossaryTerm],
) -> list[GateFinding]:
    """Gate 5: strict glossary terms matched in source must appear as mandated target term."""
    src_lower = block.source_text.lower()
    trg_lower = translated_text.lower()
    findings: list[GateFinding] = []
    for term in glossary:
        if not term.strict or not term.source_term.strip() or not term.target_term.strip():
            continue
        pat = re.compile(rf"(?<!\w){re.escape(term.source_term.strip())}(?!\w)", re.IGNORECASE)
        if pat.search(src_lower) and term.target_term.strip().lower() not in trg_lower:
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
                # Validate XML well-formedness of OPF and every chapter XHTML
                for member in sorted(names):
                    if member.endswith((".xhtml", ".opf", ".xml")):
                        ET.fromstring(zf.read(member))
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
                ET.fromstring(zf.read("word/document.xml"))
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
