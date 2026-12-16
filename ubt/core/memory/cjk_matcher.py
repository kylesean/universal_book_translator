import functools
import re
from typing import Any

# ``is_cjk_char`` and the canonical CJK ranges are centralized in
# ``ubt.core.cjk_ranges``; the boundary class below is generated from the same
# tuples, so the regex and the predicate can never disagree about a block.
# ``contains_cjk`` is re-exported from there too: it was defined here as a
# second copy, and callers split between the two, so a change to either would
# have silently diverged.
from ubt.core.cjk_ranges import CJK_FULL_CLASS, contains_cjk, is_cjk_char

__all__ = [
    "contains_cjk",
    "count_term_in_text",
    "expand_morphological_variants",
    "format_terms_markdown_table",
    "lemmatize_latin_word",
    "select_terms_for_chunk",
    "term_appears_in_text",
]

try:
    import ahocorasick  # type: ignore[import-not-found]

    _HAS_AHOCORASICK = True
except ImportError:
    _HAS_AHOCORASICK = False

# Below this many glossary terms the automaton build costs more than a
# direct scan; small books take the direct-scan path (identical semantics).
_AHO_MIN_TERMS = 8

# CJK ranges (ideographs, kana, hangul) that constitute word boundaries for
# non-CJK terms, rendered from the canonical tuples in cjk_ranges.
_CJK_CHARS_REGEX = CJK_FULL_CLASS


@functools.lru_cache(maxsize=4096)
def _compile_boundary_pattern(source: str) -> re.Pattern[str]:
    """Precompile and cache Unicode-aware word boundary pattern."""
    escaped = re.escape(source)
    return re.compile(
        rf"(?<![^\W_{_CJK_CHARS_REGEX}]){escaped}(?![^\W_{_CJK_CHARS_REGEX}])", re.IGNORECASE
    )


def _cjk_has_free_boundary(source: str, text: str) -> bool:
    """True when some occurrence of a CJK term touches a non-CJK edge.

    selection guard: a 2-3 char CJK term that only ever occurs
    embedded inside longer CJK runs is likely a compound fragment, not an
    independent hit. Callers deprioritize (never drop) such matches so the
    compound guard in ``glossary_enforcer`` stays the enforcement point.
    """
    if not source or not text:
        return False
    start = 0
    while True:
        idx = text.find(source, start)
        if idx < 0:
            return False
        end = idx + len(source)
        left_free = idx == 0 or not is_cjk_char(text[idx - 1])
        right_free = end >= len(text) or not is_cjk_char(text[end])
        if left_free or right_free:
            return True
        start = idx + 1


def _aho_candidate_indices(terms: list[dict[str, Any]], lowered_text: str) -> set[int] | None:
    """Single-pass multi-pattern prefilter over source+aliases.

    Returns candidate term indices that *may* match, or None when the
    optional ``ahocorasick`` dependency is unavailable. Candidates are
    always re-verified with ``term_appears_in_text`` so semantics are
    identical with or without the library.
    """
    if not _HAS_AHOCORASICK:
        return None
    sig = tuple(
        (str(term.get("source", "")), tuple(str(a) for a in term.get("aliases", []) or [] if a))
        for term in terms
    )
    automaton = _get_compiled_automaton(sig)
    candidates: set[int] = set()
    for _end, idxs in automaton.iter(lowered_text):
        candidates.update(idxs)
    return candidates


@functools.lru_cache(maxsize=32)
def _get_compiled_automaton(term_signatures: tuple[tuple[str, tuple[str, ...]], ...]) -> Any:
    """Precompile and cache ahocorasick Automaton from term signatures."""
    # One key can belong to several terms (term A's source == term B's alias).
    # ``add_word`` replaces the value for an existing key, so a per-key index
    # list is stored and the reader unions them — otherwise every term but the
    # last sharing a key was dropped from the candidate set and, once the global
    # top-N pool is exhausted, from the glossary entirely.
    by_key: dict[str, list[int]] = {}
    for idx, (source, aliases) in enumerate(term_signatures):
        keys: set[str] = {v.lower() for v in expand_morphological_variants(source)}
        for alias in aliases:
            keys.update(v.lower() for v in expand_morphological_variants(alias))
        for key in keys:
            if key:
                by_key.setdefault(key, []).append(idx)
    automaton = ahocorasick.Automaton()
    for key, idxs in by_key.items():
        automaton.add_word(key, tuple(idxs))
    automaton.make_automaton()
    return automaton


_IRREGULAR_ACADEMIC_PLURALS: dict[str, str] = {
    "matrices": "matrix",
    "indices": "index",
    "vertices": "vertex",
    "vortices": "vortex",
    "axes": "axis",
    "analyses": "analysis",
    "hypotheses": "hypothesis",
    "theses": "thesis",
    "bases": "basis",
    "criteria": "criterion",
    "phenomena": "phenomenon",
    "spectra": "spectrum",
    "strata": "stratum",
    "data": "datum",
    "formulae": "formula",
    "radii": "radius",
    "nuclei": "nucleus",
    "stimuli": "stimulus",
    "foci": "focus",
    "loci": "locus",
    "corpora": "corpus",
    "genera": "genus",
    "appendices": "appendix",
}
_IRREGULAR_SINGULAR_TO_PLURAL: dict[str, str] = {
    v: k for k, v in _IRREGULAR_ACADEMIC_PLURALS.items()
}
_LATIN_WORD_RE = re.compile(r"^[A-Za-z][A-Za-z0-9'-]*$")


@functools.lru_cache(maxsize=4096)
def lemmatize_latin_word(word: str) -> str:
    """Fast zero-dependency morphological lemmatizer for English/academic Latin terms.

    Normalizes plurals, possessives, regular verb inflections, and common irregular
    scientific/Greek-Latin plurals (``matrices`` -> ``matrix``, ``hypotheses`` ->
    ``hypothesis``) while preserving short words (<=3 chars) verbatim to prevent
    over-stemming.
    """
    w = word.strip().lower()
    if w.endswith(("'s", "\u2019s")):
        w = w[:-2]
    if len(w) <= 3 or not w.isalpha():
        return w
    if w in _IRREGULAR_ACADEMIC_PLURALS:
        return _IRREGULAR_ACADEMIC_PLURALS[w]
    if len(w) > 5 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 5 and w.endswith("ied"):
        return w[:-3] + "y"
    if len(w) > 5 and w.endswith(("ches", "shes", "xes", "zes", "sses")):
        return w[:-2]
    if len(w) > 5 and w.endswith("ing"):
        stem = w[:-3]
        if len(stem) >= 3 and stem[-1] == stem[-2] and stem[-1] not in "lsz":
            return stem[:-1]
        return stem
    if len(w) > 4 and w.endswith("ed") and not w.endswith(("eed", "ied")):
        stem = w[:-2]
        if len(stem) >= 3 and stem[-1] == stem[-2] and stem[-1] not in "lsz":
            return stem[:-1]
        return stem
    if len(w) > 4 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
        return w[:-1]
    return w


@functools.lru_cache(maxsize=4096)
def expand_morphological_variants(term: str) -> tuple[str, ...]:
    """Generate boundary-safe morphological surface variants for a Latin/English glossary term.

    Handles head-noun plurals, possessives, hyphen/space equivalence, and common
    irregular scientific plurals so glossary recall reaches ~85-90% on inflected prose
    without substring false positives.
    """
    clean = term.strip()
    if not clean or contains_cjk(clean):
        return (clean,) if clean else ()

    variants: list[str] = [clean]
    seen = {clean.lower()}

    def _add(cand: str) -> None:
        key = cand.lower()
        if cand and key not in seen:
            seen.add(key)
            variants.append(cand)

    # Hyphen <-> space compound variants (e.g. "self-attention" <-> "self attention").
    if "-" in clean:
        _add(clean.replace("-", " "))
    elif " " in clean and clean.count(" ") <= 2:
        _add(clean.replace(" ", "-"))

    # Inflect the final token for multi-word or single-word Latin terms (>= 4 chars).
    parts = clean.split()
    head = parts[-1]
    prefix = " ".join(parts[:-1])
    if len(head) >= 4 and _LATIN_WORD_RE.match(head):
        head_lower = head.lower()
        inflections: list[str] = [f"{head}'s", f"{head}\u2019s"]
        if head_lower in _IRREGULAR_SINGULAR_TO_PLURAL:
            inflections.append(_IRREGULAR_SINGULAR_TO_PLURAL[head_lower])
        if head_lower.endswith("y") and len(head) >= 4 and head_lower[-2] not in "aeiou":
            inflections.append(head[:-1] + "ies")
            inflections.append(head[:-1] + "ied")
        elif head_lower.endswith(("s", "x", "z", "ch", "sh")):
            inflections.append(head + "es")
        else:
            inflections.append(head + "s")
        if head_lower.endswith("e"):
            inflections.append(head + "d")
            if len(head) >= 5:
                inflections.append(head[:-1] + "ing")
        else:
            inflections.append(head + "ed")
            inflections.append(head + "ing")
        for inf in inflections:
            _add(f"{prefix} {inf}".strip() if prefix else inf)

    return tuple(variants)


@functools.lru_cache(maxsize=4096)
def _compile_lemma_pattern(source: str) -> re.Pattern[str]:
    """Compile a Unicode boundary-aware regex matching ``source`` and its inflected variants."""
    variants = sorted(expand_morphological_variants(source), key=len, reverse=True)
    alt = "|".join(re.escape(v) for v in variants)
    return re.compile(
        rf"(?<![^\W_{_CJK_CHARS_REGEX}])(?:{alt})(?![^\W_{_CJK_CHARS_REGEX}])",
        re.IGNORECASE,
    )


def count_term_in_text(source: str, text: str, *, lemma_aware: bool = False) -> int:
    """Count occurrences of source in text.

    - CJK: uses substring matching; rejects single-character terms (returns 0)
      to prevent massive false-positive over-matching.
    - All other scripts (Latin, Cyrillic, Greek, accented...): uses the
      Unicode-aware boundary regex (?<!\\w)source(?!\\w) with case-insensitivity
      so 'cat' does not match 'category' and 'Attention' matches 'attention'.
    - When ``lemma_aware=True``, also matches inflected morphological variants
      (plurals, possessives, verb tenses, hyphen/space compounds).
    """
    if not source or not text:
        return 0
    if contains_cjk(source):
        if len(source) <= 1:
            return 0  # Skip single CJK characters
        return text.count(source)
    if lemma_aware:
        return len(_compile_lemma_pattern(source).findall(text))
    if source.lower() not in text.lower():
        return 0
    pattern = _compile_boundary_pattern(source)
    return len(pattern.findall(text))


def _term_matches(source: str, text: str, *, lemma_aware: bool = False) -> bool:
    """Fast early-exit check whether a term exists in text."""
    if not source or not text:
        return False
    if contains_cjk(source):
        if len(source) <= 1:
            return False
        return source in text
    if lemma_aware:
        return _compile_lemma_pattern(source).search(text) is not None
    if source.lower() not in text.lower():
        return False
    pattern = _compile_boundary_pattern(source)
    return pattern.search(text) is not None


def term_appears_in_text(term: dict[str, Any], text: str, *, lemma_aware: bool = True) -> bool:
    """Check whether term's source or any of its aliases appear in text (lemma-aware by default)."""
    source = str(term.get("source", ""))
    if _term_matches(source, text, lemma_aware=lemma_aware):
        return True
    return any(
        _term_matches(str(alias), text, lemma_aware=lemma_aware)
        for alias in term.get("aliases", [])
    )


def select_terms_for_chunk(
    terms: list[dict[str, Any]],
    chunk_text: str,
    top_n: int = 20,
    max_terms: int = 50,
) -> list[dict[str, Any]]:
    """Return terms relevant to chunk_text: union of local hits and global top-N."""
    if not terms:
        return []

    def sort_key(t: dict[str, Any]) -> tuple[int, str]:
        return (-int(t.get("frequency", 0)), str(t.get("source", "")))

    candidate_ids: set[int] | None = None
    if len(terms) >= _AHO_MIN_TERMS:
        candidate_ids = _aho_candidate_indices(terms, chunk_text.lower())
    local_terms = []
    for idx, term in enumerate(terms):
        if not term.get("source"):
            continue
        if candidate_ids is not None and idx not in candidate_ids:
            continue
        if term_appears_in_text(term, chunk_text):
            local_terms.append(term)
    clean_hits = []
    embedded_hits = []
    for term in local_terms:
        source = str(term.get("source", ""))
        if (
            contains_cjk(source)
            and 1 < len(source) <= 3
            and not _cjk_has_free_boundary(source, chunk_text)
        ):
            embedded_hits.append(term)
        else:
            clean_hits.append(term)
    clean_hits.sort(key=sort_key)
    embedded_hits.sort(key=sort_key)
    local_terms = clean_hits + embedded_hits

    local_ids = {t.get("id", t.get("source")) for t in local_terms}
    top_pool = sorted(
        (t for t in terms if t.get("id", t.get("source")) not in local_ids),
        key=sort_key,
    )
    top_terms = top_pool[: max(0, top_n)]

    if max_terms <= 0:
        return []
    if len(local_terms) >= max_terms:
        return local_terms[:max_terms]
    remaining = max_terms - len(local_terms)
    return local_terms + top_terms[:remaining]


def format_terms_markdown_table(terms: list[dict[str, Any]]) -> str:
    """Format terms as a markdown table: 原文 | 别名 | 译文 (+ 备用译法 when any).

    A fourth column appears **only** when some entry carries admitted variants —
    the case where one concept legitimately has more than one approved rendering
    (:func:`ubt.core.memory.bible.merge_bible_entries` folds those in). Emitting
    it unconditionally would change the table for every document and invalidate
    the TM context hash that is derived from these exact bytes, so the vocabulary
    only widens where the terminology actually needs it.
    """
    if not terms:
        return ""

    def _clean(val: Any) -> str:
        s = " ".join(str(val or "").split())
        return s.replace("|", "\\|")

    admitted_rows = [[v for v in t.get("inflected_variants") or [] if v] for t in terms]
    with_admitted = any(admitted_rows)

    if with_admitted:
        rows = ["| 原文 | 别名 | 译文 | 备用译法（同样合格） |", "| :--- | :--- | :--- | :--- |"]
    else:
        rows = ["| 原文 | 别名 | 译文 |", "| :--- | :--- | :--- |"]

    for t, admitted in zip(terms, admitted_rows, strict=True):
        src = _clean(t.get("source", ""))
        aliases = ", ".join(_clean(a) for a in t.get("aliases", []) if a)
        tgt = _clean(t.get("translation", t.get("target", "")))
        if with_admitted:
            alt = ", ".join(_clean(v) for v in admitted)
            rows.append(f"| {src} | {aliases} | {tgt} | {alt} |")
        else:
            rows.append(f"| {src} | {aliases} | {tgt} |")

    return "\n".join(rows)
