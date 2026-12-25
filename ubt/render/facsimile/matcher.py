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
from typing import Any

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
_LEADING_BULLET_RE = re.compile(r"^\s*[•●▪▫◦‣⁃\-*]\s*")
_LEADING_PH_RE = re.compile(r"^\s*(<b\d+>|\{v\d+\})\s*")
_CURLY_PH_RE = re.compile(r"^\{v\d+\}$")
_COMPOUND_HYPHEN_RE = re.compile(r"([a-z])-([a-z])")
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
    s = re.sub(r"([A-Za-z])[\-\u2010\u00ad]\s+([a-z])", r"\1\2", s)
    s = _WS_RE.sub(" ", s).strip().lower()
    return s


def alnum_key(norm_text: str) -> str:
    """Return punctuation-stripped key for resilient matching."""
    return _ALNUM_RE.sub("", norm_text)


def extract_babeldoc_placeholders(text: str) -> list[str]:
    """Return ordered BabelDOC formula/rich-text placeholders present in ``text``."""
    return _BABELDOC_OPEN_FORMULA_RE.findall(text)


def strip_babeldoc_placeholders(text: str) -> str:
    """Strip opaque BabelDOC placeholders (``<bN>`` / ``{vN}``) for non-facsimile renderers."""
    if "<b" not in text and "</b" not in text and "{v" not in text:
        return text
    cleaned = _BABELDOC_PLACEHOLDER_RE.sub(" ", text)
    return _WS_RE.sub(" ", cleaned).strip()


def reconcile_babeldoc_placeholders(source_with_placeholders: str, translated: str) -> str:
    """Preserve BabelDOC vector formula placeholders without appending stray inline glyphs at tail."""
    placeholders = extract_babeldoc_placeholders(source_with_placeholders)
    if not placeholders:
        return translated

    # If all placeholders are already intact in translated text, keep as-is.
    if all(ph in translated for ph in placeholders):
        return translated

    used: set[str] = {ph for ph in placeholders if ph in translated}
    out = translated.strip()

    # If the source starts with a leading marker placeholder (e.g. `<b1>The Switch...` bullet),
    # restore it at the start (replacing any plain-text bullet) rather than dumping it at the end.
    leading_m = _LEADING_PH_RE.match(source_with_placeholders)
    if leading_m:
        lead_ph = leading_m.group(1)
        if lead_ph not in used:
            if _LEADING_BULLET_RE.match(out):
                out = _LEADING_BULLET_RE.sub(f"{lead_ph} ", out, count=1)
                used.add(lead_ph)
            elif lead_ph.startswith("{v"):
                out = f"{lead_ph} {out}"
                used.add(lead_ph)

    # Replace inline/display LaTeX math spans in UBT's translation sequentially
    # with BabelDOC's original vector formula placeholders.
    queue = [ph for ph in placeholders if ph not in used]

    def _sub_display(_match: re.Match[str]) -> str:
        if queue:
            ph = queue.pop(0)
            used.add(ph)
            return f" {ph} "
        return ""

    out = _DISPLAY_MATH_RE.sub(_sub_display, out)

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

    # Only append explicit `{vN}` vector formula placeholders that could not be placed in-line.
    # Never dump unmatched `<bN>` rich-text/symbol spans (bullets, `+`, citations, inline vars)
    # onto the tail of translated prose, where UBT already carries the plain-text equivalents.
    still_missing_formulas = [ph for ph in placeholders if ph not in out and _CURLY_PH_RE.match(ph)]
    if still_missing_formulas:
        suffix = " ".join(still_missing_formulas)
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
    canonical_exact_hits: int = 0
    exact_hits: int = 0
    alnum_hits: int = 0
    composite_hits: int = 0
    fuzzy_hits: int = 0
    fallback_hits: int = 0
    misses: int = 0

    @property
    def matched_queries(self) -> int:
        return (
            self.canonical_exact_hits
            + self.exact_hits
            + self.alnum_hits
            + self.composite_hits
            + self.fuzzy_hits
        )

    @property
    def hit_rate(self) -> float:
        if self.total_queries == 0:
            return 1.0
        return self.matched_queries / self.total_queries

    def to_dict(self) -> dict[str, int | float]:
        return {
            "total_queries": self.total_queries,
            "canonical_exact_hits": self.canonical_exact_hits,
            "exact_hits": self.exact_hits,
            "alnum_hits": self.alnum_hits,
            "composite_hits": self.composite_hits,
            "fuzzy_hits": self.fuzzy_hits,
            "fallback_hits": self.fallback_hits,
            "misses": self.misses,
            "hit_rate": round(self.hit_rate, 4),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MatchStats:
        return cls(
            total_queries=int(data.get("total_queries", 0)),
            canonical_exact_hits=int(data.get("canonical_exact_hits", 0)),
            exact_hits=int(data.get("exact_hits", 0)),
            alnum_hits=int(data.get("alnum_hits", 0)),
            composite_hits=int(data.get("composite_hits", 0)),
            fuzzy_hits=int(data.get("fuzzy_hits", 0)),
            fallback_hits=int(data.get("fallback_hits", 0)),
            misses=int(data.get("misses", 0)),
        )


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
        # Stage 0: 1:1 byte-exact map for single-source BabelDOC IL ingested jobs
        self._raw_exact_map: dict[str, str] = {}
        self._exact_map: dict[str, str] = {}
        self._alnum_map: dict[str, str] = {}
        self._token_index: dict[str, list[int]] = {}
        # Tracks sentence cursor when BabelDOC queries sequential splits of one stitched UBT block
        self._slice_cursors: dict[int, int] = {}

        for order, blk in enumerate(document.blocks):
            if not blk.translatable:
                continue
            trg = (translations.get(blk.block_id) or "").strip()
            if not trg:
                continue
            if blk.facsimile_source:
                self._raw_exact_map.setdefault(blk.facsimile_source, trg)
            src = blk.source_text.strip()
            if not src:
                continue
            norm = normalize_for_match(src)
            if not norm:
                continue
            akey = alnum_key(norm)
            toks = frozenset(_TOKEN_RE.findall(_COMPOUND_HYPHEN_RE.sub(r"\1\2", norm))) | frozenset(
                _TOKEN_RE.findall(norm)
            )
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

        # Stage 0: 1:1 canonical BabelDOC IL byte-exact match (O(1), zero split-brain)
        raw_hit = self._raw_exact_map.get(text)
        if raw_hit is not None:
            self.stats.canonical_exact_hits += 1
            # BabelDOC's single-paragraph typesetter strips bare `\n` without adding spacing
            # (which would glue `5\n2.2` into `52.2`); convert `\n` to visible separator.
            safe_hit = (
                "  ·  ".join(ln.strip() for ln in raw_hit.splitlines() if ln.strip())
                if "\n" in raw_hit
                else raw_hit
            )
            return reconcile_babeldoc_placeholders(text, safe_hit)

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
        q_tokens = frozenset(_TOKEN_RE.findall(_COMPOUND_HYPHEN_RE.sub(r"\1\2", norm))) | frozenset(
            _TOKEN_RE.findall(norm)
        )
        has_placeholders = bool(_BABELDOC_OPEN_FORMULA_RE.search(text))
        candidate_indices = self._rank_candidates(q_tokens)

        # Stage 3: composite match FIRST when BabelDOC merges 2+ UBT blocks into one box
        # (e.g. a multi-block Abstract or formula-interrupted paragraph) so fuzzy matching
        # never drops the leading/trailing block.
        composite = self._match_composite(norm, akey, q_tokens, candidate_indices)
        if composite is not None:
            self.stats.composite_hits += 1
            return reconcile_babeldoc_placeholders(text, composite)

        # Stage 4: high-similarity fuzzy match with dynamic quick_ratio pruning
        fuzzy = self._match_fuzzy(
            norm, q_tokens, candidate_indices, has_placeholders=has_placeholders
        )
        if fuzzy is not None:
            self.stats.fuzzy_hits += 1
            return reconcile_babeldoc_placeholders(text, fuzzy)

        # Stage 4b: proportional sub-block slice when BabelDOC splits ONE UBT paragraph
        # into 2+ smaller boxes (e.g. across page breaks or around inline citations/italics).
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
        self,
        norm_query: str,
        alnum_query: str,
        q_tokens: frozenset[str],
        candidate_indices: list[int],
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
        if len(matched_parts) >= 2:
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
            if len(chosen) >= 2:
                coverage = covered / max(1, q_len)
                if coverage >= 0.65 or (
                    alnum_query
                    and sum(len(e.alnum_source) for e in chosen) / len(alnum_query) >= 0.65
                ):
                    return " ".join(ent.translation for ent in chosen)

        # Token-containment composite fallback: handles paragraphs containing inline math `<bN>`
        # or hyphenation differences (`Mixture-of-Experts` vs `Mixtureof-Experts`) where strict
        # substring `.find()` fails across 2+ consecutive UBT blocks.
        if len(q_tokens) >= 10:
            contained: list[_IndexedEntry] = []
            for idx in candidate_indices:
                ent = self._entries[idx]
                if len(ent.tokens) < 4 or len(ent.norm_source) >= q_len * 1.15:
                    continue
                shared = len(q_tokens & ent.tokens)
                if shared / len(ent.tokens) >= 0.68:
                    contained.append(ent)
            if len(contained) >= 2:
                contained.sort(key=lambda e: e.order)
                # Keep contiguous or near-contiguous reading-order run (gap <= 3 blocks)
                best_run: list[_IndexedEntry] = []
                cur_run: list[_IndexedEntry] = [contained[0]]
                for ent in contained[1:]:
                    if ent.order - cur_run[-1].order <= 3:
                        cur_run.append(ent)
                    else:
                        if len(cur_run) > len(best_run):
                            best_run = cur_run
                        cur_run = [ent]
                if len(cur_run) > len(best_run):
                    best_run = cur_run
                if len(best_run) >= 2:
                    # Drop near-duplicate entries (e.g. a figure caption appearing in two blocks)
                    dedup_run: list[_IndexedEntry] = []
                    union_tokens: set[str] = set()
                    total_e_len = 0
                    for ent in best_run:
                        if ent.tokens and len(ent.tokens - union_tokens) / len(ent.tokens) < 0.35:
                            continue
                        dedup_run.append(ent)
                        union_tokens.update(ent.tokens)
                        total_e_len += len(ent.norm_source)
                    if len(dedup_run) >= 2:
                        tok_cov = len(q_tokens & union_tokens) / len(q_tokens)
                        if tok_cov >= 0.65 and 0.45 * q_len <= total_e_len <= 1.9 * q_len:
                            return " ".join(ent.translation for ent in dedup_run)
        return None

    def _match_fuzzy(
        self,
        norm_query: str,
        q_tokens: frozenset[str],
        candidate_indices: list[int],
        *,
        has_placeholders: bool = False,
    ) -> str | None:
        q_len = len(norm_query)
        if q_len < 8:
            return None
        # Stricter guard on short headings/titles so broken font fragments never overwrite a full title
        if q_len < 60:
            min_len_ratio = 0.72
            min_ratio = 0.80
        elif has_placeholders:
            # Inline `<bN>` math spans can shrink `norm_query` slightly relative to raw-math PyMuPDF text,
            # while still requiring high coverage of `ent.tokens` so sub-paragraph splits fall through
            # to `_match_subblock_slice`.
            min_len_ratio = 0.58
            min_ratio = max(0.68, self._fuzzy_threshold - 0.04)
        else:
            min_len_ratio = 0.55
            min_ratio = self._fuzzy_threshold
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
            shared = len(q_tokens & ent.tokens) if (q_tok_len >= 4 and ent.tokens) else 0
            if q_tok_len >= 4 and ent.tokens:
                # If query is clearly a sub-span of a much larger multi-sentence block, defer to subblock slicer
                if e_len > q_len * 1.35 and (shared / len(ent.tokens)) < 0.72:
                    continue
                if shared / max(q_tok_len, len(ent.tokens)) < 0.35:
                    continue
                # High prose token overlap on math-heavy paragraphs where raw symbols perturb SequenceMatcher
                if (
                    has_placeholders
                    and q_tok_len >= 8
                    and shared / q_tok_len >= 0.80
                    and shared / len(ent.tokens) >= 0.75
                ):
                    score = 0.5 * (shared / q_tok_len + shared / len(ent.tokens))
                    if score > best_ratio:
                        best_ratio = score
                        best_translation = ent.translation
                        if best_ratio > cutoff:
                            cutoff = best_ratio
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
            # Never slice short headings/titles onto partial font spans
            if e_len < 100 or e_len <= q_len:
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
            min_sent = self._slice_cursors.get(idx, 0) if start_frac > 0.08 else 0
            sliced_text, next_cursor = _slice_translation_proportionally(
                ent.translation, start_frac, end_frac, min_sentence_idx=min_sent
            )
            if next_cursor > min_sent:
                self._slice_cursors[idx] = next_cursor
            return sliced_text
        return None


def _slice_translation_proportionally(
    translated: str,
    start_frac: float,
    end_frac: float,
    *,
    min_sentence_idx: int = 0,
) -> tuple[str, int]:
    """Slice ``translated`` cleanly along non-overlapping sentence boundaries."""
    text = translated.strip()
    if not text or (start_frac <= 0.05 and end_frac >= 0.95):
        return text, 0
    sentences = [s for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
    if len(sentences) >= 2:
        total_chars = sum(len(s) for s in sentences)
        picked: list[str] = []
        last_picked_idx = min_sentence_idx
        acc = 0
        for s_idx, sent in enumerate(sentences):
            mid_frac = (acc + len(sent) * 0.5) / max(1, total_chars)
            acc += len(sent)
            if s_idx < min_sentence_idx:
                continue
            # Strict half-open `[start_frac, end_frac)` (inclusive on end only at 1.0)
            in_range = (
                (start_frac <= mid_frac <= 1.0)
                if end_frac >= 0.98
                else (start_frac <= mid_frac < end_frac)
            )
            if in_range:
                picked.append(sent)
                last_picked_idx = s_idx + 1
        if picked:
            return " ".join(picked).strip(), last_picked_idx
        # If strict interval missed because of sentence granularity, take nearest unconsumed sentence
        if min_sentence_idx < len(sentences):
            return sentences[min_sentence_idx].strip(), min_sentence_idx + 1
    # Character fallback for single long sentence without internal punctuation
    n = len(text)
    s_idx = max(0, min(n - 1, int(n * start_frac)))
    e_idx = max(s_idx + 1, min(n, int(n * end_frac)))
    return text[s_idx:e_idx].strip(), min_sentence_idx


__all__ = [
    "MatchStats",
    "UbtTranslationIndex",
    "alnum_key",
    "extract_babeldoc_placeholders",
    "normalize_for_match",
    "reconcile_babeldoc_placeholders",
    "strip_babeldoc_placeholders",
]
