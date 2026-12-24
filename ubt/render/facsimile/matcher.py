"""Zero-duplication AST translation matcher for BabelDOC facsimile PDF rendering.

When UBT exports an already-translated job through BabelDOC's layout-preserving
overlay engine, BabelDOC extracts visual paragraphs from the original PDF and
asks a ``BaseTranslator`` to translate each paragraph.  Rather than calling an
LLM a second time (which would double cost and discard Book Memory, TM, MCP
agent translations, and Review Workbench edits), :class:`UbtTranslationIndex`
maps BabelDOC's paragraph text directly onto UBT's verified translations while
preserving BabelDOC's vector formula placeholders (``<b0>`` / ``{v0}``).
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from difflib import SequenceMatcher

from ubt.ir import Document

_BABELDOC_PLACEHOLDER_RE = re.compile(r"</?b\d+>|\{v\d+\}")
_BABELDOC_OPEN_FORMULA_RE = re.compile(r"<b\d+>|\{v\d+\}")
_CITATION_BRACKET_RE = re.compile(r"\[\d+(?:\s*[-–,]\s*\d+)*\]")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?。！？;；])\s*")
_DISPLAY_MATH_RE = re.compile(r"(?<!\\)\$\$(.+?)(?<!\\)\$\$", re.DOTALL)
_INLINE_MATH_RE = re.compile(r"(?<!\\)\$([^$\n]+?)(?<!\\)\$")
_CURRENCY_RE = re.compile(
    r"(?<!\\)\$\s*\d[\d,]*(?:\.\d+)?(?:\s*(?:million|billion|trillion|thousand|[kKmMbB%]))?(?![A-Za-z_\\^=+\-*/])"
)
_HYPHEN_BREAK_RE = re.compile(r"([A-Za-z])[\-\u2010\u00ad]\s+([a-z])")
_WS_RE = re.compile(r"\s+")
_ALNUM_RE = re.compile(r"[^0-9a-z\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]+")
_TOKEN_RE = re.compile(r"[0-9a-z]{3,}|[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")


def _strip_math_spans(text: str) -> str:
    """Replace LaTeX math spans with spaces so prose matching aligns with placeholder text."""
    out = _DISPLAY_MATH_RE.sub(" ", text)

    def _replace_inline(match: re.Match[str]) -> str:
        span = match.group(0)
        if _CURRENCY_RE.fullmatch(span):
            return span
        return " "

    return _INLINE_MATH_RE.sub(_replace_inline, out)


def normalize_for_match(text: str) -> str:
    """Normalize PDF text for robust matching across PyMuPDF/VLM AST and BabelDOC."""
    s = unicodedata.normalize("NFKC", text)
    s = _BABELDOC_PLACEHOLDER_RE.sub(" ", s)
    s = _strip_math_spans(s)
    s = _CITATION_BRACKET_RE.sub(" ", s)
    s = _HYPHEN_BREAK_RE.sub(r"\1\2", s)
    s = _WS_RE.sub(" ", s).strip().lower()
    return s


def alnum_key(norm_text: str) -> str:
    """Return punctuation-stripped key for resilient matching."""
    return _ALNUM_RE.sub("", norm_text)


def extract_babeldoc_placeholders(text: str) -> list[str]:
    """Return ordered BabelDOC formula/rich-text placeholders present in ``text``."""
    return _BABELDOC_OPEN_FORMULA_RE.findall(text)


def reconcile_babeldoc_placeholders(source_with_placeholders: str, translated: str) -> str:
    """Ensure every BabelDOC formula placeholder from ``source`` survives in ``translated``."""
    placeholders = extract_babeldoc_placeholders(source_with_placeholders)
    if not placeholders:
        return translated

    # If all placeholders are already intact in translated text, keep as-is.
    if all(ph in translated for ph in placeholders):
        return translated

    # Replace inline/display LaTeX math spans in UBT's translation sequentially
    # with BabelDOC's original vector formula placeholders.
    remaining = list(placeholders)
    used: set[str] = {ph for ph in placeholders if ph in translated}
    queue = [ph for ph in remaining if ph not in used]

    def _sub_display(_match: re.Match[str]) -> str:
        if queue:
            ph = queue.pop(0)
            used.add(ph)
            return f" {ph} "
        return ""

    out = _DISPLAY_MATH_RE.sub(_sub_display, translated)

    def _sub_inline(match: re.Match[str]) -> str:
        if _CURRENCY_RE.fullmatch(match.group(0)):
            return match.group(0)
        if queue:
            ph = queue.pop(0)
            used.add(ph)
            return ph
        return ""

    out = _INLINE_MATH_RE.sub(_sub_inline, out)
    out = _WS_RE.sub(" ", out).strip()

    still_missing = [ph for ph in placeholders if ph not in out]
    if still_missing:
        suffix = " ".join(still_missing)
        out = f"{out} {suffix}".strip()
    return out


@dataclass(frozen=True, slots=True)
class _IndexedEntry:
    block_id: str
    order: int
    norm_source: str
    alnum_source: str
    tokens: frozenset[str]
    translation: str


@dataclass
class MatchStats:
    """Telemetry counters recorded during a BabelDOC facsimile export pass."""

    total_queries: int = 0
    exact_hits: int = 0
    alnum_hits: int = 0
    composite_hits: int = 0
    fuzzy_hits: int = 0
    fallback_hits: int = 0
    misses: int = 0

    @property
    def matched_queries(self) -> int:
        return self.exact_hits + self.alnum_hits + self.composite_hits + self.fuzzy_hits

    @property
    def hit_rate(self) -> float:
        if self.total_queries == 0:
            return 1.0
        return self.matched_queries / self.total_queries


class UbtTranslationIndex:
    """Fast multi-stage matcher from BabelDOC paragraphs to UBT verified translations."""

    def __init__(
        self,
        document: Document,
        translations: dict[str, str],
        *,
        fallback_fn: Callable[[str], str] | None = None,
        fuzzy_threshold: float = 0.72,
    ) -> None:
        self._fallback_fn = fallback_fn
        self._fuzzy_threshold = fuzzy_threshold
        self.stats = MatchStats()

        self._entries: list[_IndexedEntry] = []
        self._exact_map: dict[str, str] = {}
        self._alnum_map: dict[str, str] = {}
        self._token_index: dict[str, list[int]] = {}

        for order, blk in enumerate(document.blocks):
            if not blk.translatable:
                continue
            trg = (translations.get(blk.block_id) or "").strip()
            if not trg:
                continue
            src = blk.source_text.strip()
            if not src:
                continue
            norm = normalize_for_match(src)
            if not norm:
                continue
            akey = alnum_key(norm)
            toks = frozenset(_TOKEN_RE.findall(norm))
            idx = len(self._entries)
            entry = _IndexedEntry(
                block_id=blk.block_id,
                order=order,
                norm_source=norm,
                alnum_source=akey,
                tokens=toks,
                translation=trg,
            )
            self._entries.append(entry)
            self._exact_map.setdefault(norm, trg)
            if len(akey) >= 4:
                self._alnum_map.setdefault(akey, trg)
            for tok in toks:
                self._token_index.setdefault(tok, []).append(idx)

    def lookup(self, text: str) -> str:
        """Resolve a BabelDOC paragraph string to its verified UBT translation."""
        self.stats.total_queries += 1
        if not text or not text.strip():
            self.stats.misses += 1
            return text

        norm = normalize_for_match(text)
        if not norm:
            self.stats.misses += 1
            return text

        # Stage 1: exact normalized match (O(1))
        hit = self._exact_map.get(norm)
        if hit is not None:
            self.stats.exact_hits += 1
            return reconcile_babeldoc_placeholders(text, hit)

        # Stage 2: punctuation/formula-tolerant alphanumeric match (O(1))
        akey = alnum_key(norm)
        if len(akey) >= 4:
            hit = self._alnum_map.get(akey)
            if hit is not None:
                self.stats.alnum_hits += 1
                return reconcile_babeldoc_placeholders(text, hit)

        # Candidate retrieval via inverted token index (fast on large books)
        q_tokens = frozenset(_TOKEN_RE.findall(norm))
        candidate_indices = self._rank_candidates(q_tokens)

        # Stage 3: composite match FIRST when BabelDOC merges 2+ UBT blocks into one box
        # (e.g. a multi-block Abstract) so fuzzy matching never drops the leading/trailing block.
        composite = self._match_composite(norm, akey, candidate_indices)
        if composite is not None:
            self.stats.composite_hits += 1
            return reconcile_babeldoc_placeholders(text, composite)

        # Stage 4: high-similarity fuzzy match with dynamic quick_ratio pruning
        fuzzy = self._match_fuzzy(norm, q_tokens, candidate_indices)
        if fuzzy is not None:
            self.stats.fuzzy_hits += 1
            return reconcile_babeldoc_placeholders(text, fuzzy)

        # Stage 4b: proportional sub-block slice when BabelDOC splits ONE UBT paragraph
        # into 2+ smaller boxes (e.g. around inline citations/italics).
        sliced = self._match_subblock_slice(norm, q_tokens, candidate_indices)
        if sliced is not None:
            self.stats.fuzzy_hits += 1
            return reconcile_babeldoc_placeholders(text, sliced)

        # Stage 5: optional live fallback or safe passthrough
        if self._fallback_fn is not None:
            try:
                fb = self._fallback_fn(text)
                if fb and fb.strip():
                    self.stats.fallback_hits += 1
                    return reconcile_babeldoc_placeholders(text, fb)
            except Exception:  # noqa: BLE001 - never crash export on fallback error
                pass

        self.stats.misses += 1
        return text

    def _rank_candidates(self, q_tokens: frozenset[str], *, limit: int = 12) -> list[int]:
        n_entries = len(self._entries)
        if not q_tokens:
            return list(range(min(limit, n_entries)))
        max_df = max(32, n_entries // 3)
        scores: dict[int, float] = {}
        # Prefer informative tokens (skip ubiquitous stopwords when rarer tokens exist)
        informative = [tok for tok in q_tokens if 0 < len(self._token_index.get(tok, ())) <= max_df]
        active_tokens = informative if informative else list(q_tokens)
        for tok in active_tokens:
            posting = self._token_index.get(tok)
            if not posting:
                continue
            weight = 1.0 / (1.0 + 0.1 * len(posting))
            for idx in posting:
                scores[idx] = scores.get(idx, 0.0) + weight
        if not scores:
            return []
        ranked = sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))
        return [idx for idx, _ in ranked[:limit]]

    def _match_composite(
        self, norm_query: str, alnum_query: str, candidate_indices: list[int]
    ) -> str | None:
        q_len = len(norm_query)
        if q_len < 24 or len(candidate_indices) < 2:
            return None
        matched_parts: list[tuple[int, int, _IndexedEntry]] = []
        for idx in candidate_indices:
            ent = self._entries[idx]
            e_len = len(ent.norm_source)
            if e_len < 8 or e_len >= q_len:
                continue
            pos = norm_query.find(ent.norm_source)
            if pos >= 0:
                matched_parts.append((pos, pos + e_len, ent))
        if len(matched_parts) < 2:
            return None

        # Greedily select non-overlapping spans in reading order
        matched_parts.sort(key=lambda item: (item[0], -(item[1] - item[0])))
        chosen: list[_IndexedEntry] = []
        covered = 0
        cursor = 0
        for start, end, ent in matched_parts:
            if start < cursor:
                continue
            chosen.append(ent)
            covered += end - start
            cursor = end
        if len(chosen) < 2:
            return None
        coverage = covered / max(1, q_len)
        if coverage < 0.65 and (
            not alnum_query or sum(len(e.alnum_source) for e in chosen) / len(alnum_query) < 0.65
        ):
            return None
        return " ".join(ent.translation for ent in chosen)

    def _match_fuzzy(
        self, norm_query: str, q_tokens: frozenset[str], candidate_indices: list[int]
    ) -> str | None:
        q_len = len(norm_query)
        if q_len < 8:
            return None
        # Stricter guard on short headings/titles so broken font fragments never overwrite a full title
        min_len_ratio = 0.72 if q_len < 60 else 0.55
        min_ratio = 0.80 if q_len < 60 else self._fuzzy_threshold
        best_ratio = 0.0
        best_translation: str | None = None
        cutoff = min_ratio
        q_tok_len = len(q_tokens)
        sm = SequenceMatcher(None, norm_query, "")
        for idx in candidate_indices:
            ent = self._entries[idx]
            e_len = len(ent.norm_source)
            if e_len == 0:
                continue
            len_ratio = (q_len / e_len) if q_len < e_len else (e_len / q_len)
            if len_ratio < min_len_ratio:
                continue
            if q_tok_len >= 4 and ent.tokens:
                shared = len(q_tokens & ent.tokens)
                if shared / max(q_tok_len, len(ent.tokens)) < 0.35:
                    continue
            sm.set_seq2(ent.norm_source)
            if sm.real_quick_ratio() < cutoff or sm.quick_ratio() < cutoff:
                continue
            ratio = sm.ratio()
            if ratio > best_ratio:
                best_ratio = ratio
                best_translation = ent.translation
                if best_ratio > cutoff:
                    cutoff = best_ratio
                if best_ratio >= 0.96:
                    break
        if best_ratio >= min_ratio and best_translation is not None:
            return best_translation
        return None

    def _match_subblock_slice(
        self, norm_query: str, q_tokens: frozenset[str], candidate_indices: list[int]
    ) -> str | None:
        """Align a BabelDOC sub-paragraph split against a larger containing UBT block."""
        q_len = len(norm_query)
        if q_len < 40 or len(q_tokens) < 5:
            return None
        for idx in candidate_indices:
            ent = self._entries[idx]
            e_len = len(ent.norm_source)
            if e_len <= q_len:
                continue
            # Require high containment of query tokens inside the larger UBT block
            shared = len(q_tokens & ent.tokens)
            if shared / len(q_tokens) < 0.78:
                continue
            pos = ent.norm_source.find(norm_query)
            if pos >= 0:
                start_frac = pos / e_len
                end_frac = (pos + q_len) / e_len
            else:
                # Approximate start/end using first and last matching 24-char anchors
                head = norm_query[: min(24, q_len)]
                tail = norm_query[max(0, q_len - 24) :]
                p_start = ent.norm_source.find(head)
                p_end = ent.norm_source.find(tail)
                if p_start < 0 and p_end < 0:
                    continue
                if p_start >= 0 and p_end >= p_start:
                    start_frac = p_start / e_len
                    end_frac = min(1.0, (p_end + len(tail)) / e_len)
                elif p_start >= 0:
                    start_frac = p_start / e_len
                    end_frac = min(1.0, (p_start + q_len) / e_len)
                else:
                    end_frac = min(1.0, (p_end + len(tail)) / e_len)
                    start_frac = max(0.0, end_frac - q_len / e_len)
            return _slice_translation_proportionally(ent.translation, start_frac, end_frac)
        return None


def _slice_translation_proportionally(translated: str, start_frac: float, end_frac: float) -> str:
    """Slice ``translated`` cleanly along sentence boundaries matching ``[start_frac, end_frac]``."""
    text = translated.strip()
    if not text or (start_frac <= 0.05 and end_frac >= 0.95):
        return text
    sentences = [s for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
    if len(sentences) >= 2:
        total_chars = sum(len(s) for s in sentences)
        picked: list[str] = []
        acc = 0
        for sent in sentences:
            mid_frac = (acc + len(sent) * 0.5) / max(1, total_chars)
            acc += len(sent)
            if start_frac - 0.03 <= mid_frac <= end_frac + 0.03:
                picked.append(sent)
        if picked:
            return " ".join(picked).strip()
    # Character fallback for single long sentence without internal punctuation
    n = len(text)
    s_idx = max(0, min(n - 1, int(n * start_frac)))
    e_idx = max(s_idx + 1, min(n, int(n * end_frac)))
    return text[s_idx:e_idx].strip()


__all__ = [
    "MatchStats",
    "UbtTranslationIndex",
    "alnum_key",
    "extract_babeldoc_placeholders",
    "normalize_for_match",
    "reconcile_babeldoc_placeholders",
]
