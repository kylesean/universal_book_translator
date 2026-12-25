"""Tiered Machine Translation Quality Estimation (QE) & Decision Engine.

Three-layer architecture balancing zero-bloat UX with publishing-grade accuracy:

- **Layer 0 (Built-in, zero extra dependencies, millisecond-fast)**:
  :func:`score_block_heuristic` combines open hard-invariant gate findings,
  untranslated source-language leakage detection, Book Memory / Glossary entity
  drift, number/citation conservation, script-calibrated length ratios, and
  repetition loops to emit a ``[0, 1]`` quality score + character-level
  :class:`QeErrorSpan` highlights.
- **Layer 1 (Optional local neural QE, ``uv sync --extra qe``)**:
  - **MetricX-24-Hybrid** (Apache-2.0, default commercial-safe neural QE,
    ``google/metricx-24-hybrid-large-v2p6``) via ``transformers``.
  - **COMETKiwi / XCOMET-XL** (BYO-Weights downloaded at runtime by user via
    ``unbabel-comet``; XCOMET-XL emits native word-level error spans).
- **Layer 2 (Cloud Top-K LLM MQM Critique & Revise)**:
  For users without a local GPU — or to combine with Layer 0/1 in ``hybrid``
  mode — runs structured MQM critique on only the riskiest Top-K blocks and
  produces actionable error spans + revised translations on demand.
"""

from __future__ import annotations

import importlib.util
import logging
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from ubt.core.text_decode import sanitize_xml_text
from ubt.store.models import (
    BlockRecord,
    EntityEntry,
    GateResultRecord,
    GlossaryTerm,
    QeBackendKind,
    QeErrorSpan,
    QeRiskLevel,
    QeScoreRecord,
    QeSpanSeverity,
)

logger = logging.getLogger(__name__)

DEFAULT_METRICX_MODEL = "google/metricx-24-hybrid-large-v2p6"
DEFAULT_COMETKIWI_MODEL = "Unbabel/wmt22-cometkiwi-da"
DEFAULT_XCOMET_MODEL = "Unbabel/XCOMET-XL"

QE_LOCAL_INSTALL_HINT = (
    "Local neural QE extra is not installed. Install with: uv sync --extra qe "
    "(or pip install 'universal-book-translator[qe]')."
)
COMET_INSTALL_HINT = (
    "unbabel-comet is not installed. For BYO-Weights COMETKiwi/XCOMET-XL, "
    "install unbabel-comet in your environment and accept the model's HuggingFace license."
)

_CJK_LANGS = frozenset({"zh", "ja", "ko"})
_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")
_LATIN_RUN_RE = re.compile(r"(?:[A-Za-z][A-Za-z0-9'\-]*)(?:\s+[A-Za-z][A-Za-z0-9'\-]*){4,}")
_CODE_OR_MATH_RE = re.compile(r"```[\s\S]*?```|`[^`\n]+`|\$\$[\s\S]*?\$\$|\$[^$\n]+\$|https?://\S+")
_NUMBER_RE = re.compile(r"\b\d+(?:[.,]\d+)?%?\b")
_CITATION_RE = re.compile(r"\[\d+(?:\s*[-–,]\s*\d+)*\]")
_NON_PUNCT_RE = re.compile(r"[^\s\-_=.*#]{2}")
_VALID_SEVERITIES: frozenset[str] = frozenset({"minor", "major", "critical"})


def _find_repetition_loop(text: str) -> tuple[int, int] | None:
    """Strict O(N) detector for 5-48 char phrases repeated 3+ consecutive times."""
    n = len(text)
    if n < 15:
        return None
    last_pos: dict[str, int] = {}
    for i in range(n - 4):
        key = text[i : i + 5]
        prev = last_pos.get(key)
        last_pos[key] = i
        if prev is None:
            continue
        period = i - prev
        if period < 5 or period > 48:
            continue
        unit = text[prev:i]
        unit_stripped = unit.strip()
        if len(unit_stripped) < 5 or not _NON_PUNCT_RE.search(unit_stripped):
            continue
        # Count consecutive repetitions (allowing optional whitespace between repeats)
        reps = 1
        cur = i
        u_len = len(unit_stripped)
        while cur < n:
            while cur < n and text[cur].isspace():
                cur += 1
            if text.startswith(unit_stripped, cur):
                reps += 1
                cur += u_len
            else:
                break
        if reps >= 3:
            return prev, cur
    return None


def classify_risk_level(score: float) -> QeRiskLevel:
    """Map a normalized ``[0.0, 1.0]`` quality score to a discrete risk tier."""
    if score < 0.55:
        return "critical"
    if score < 0.72:
        return "high"
    if score < 0.86:
        return "medium"
    return "low"


def qe_local_available() -> bool:
    """Return True when local ``transformers`` + ``torch`` neural QE stack is installed."""
    return (
        importlib.util.find_spec("transformers") is not None
        and importlib.util.find_spec("torch") is not None
    )


def comet_available() -> bool:
    """Return True when ``unbabel-comet`` (``comet``) is installed for BYO COMET/XCOMET."""
    return importlib.util.find_spec("comet") is not None


def _mask_protected_ranges(text: str) -> list[tuple[int, int]]:
    return [(m.start(), m.end()) for m in _CODE_OR_MATH_RE.finditer(text)]


def _overlaps_any(start: int, end: int, ranges: Sequence[tuple[int, int]]) -> bool:
    return any(not (end <= s or start >= e) for s, e in ranges)


def locate_span_in_text(
    text: str,
    snippet: str,
    *,
    used_ranges: Sequence[tuple[int, int]] = (),
) -> tuple[int, int] | None:
    """Find ``snippet`` inside ``text`` returning ``(start, end)`` without overlapping prior spans."""
    needle = snippet.strip()
    if not needle or not text:
        return None
    search_from = 0
    while search_from < len(text):
        pos = text.find(needle, search_from)
        if pos < 0:
            break
        end = pos + len(needle)
        if not _overlaps_any(pos, end, used_ranges):
            return pos, end
        search_from = pos + 1
    low_text = text.lower()
    low_needle = needle.lower()
    search_from = 0
    while search_from < len(low_text):
        pos = low_text.find(low_needle, search_from)
        if pos < 0:
            break
        end = pos + len(needle)
        if not _overlaps_any(pos, end, used_ranges):
            return pos, end
        search_from = pos + 1
    return None


def _expected_length_bounds(source: str, target_lang: str) -> tuple[float, float]:
    """Return conservative ``(min_ratio, max_ratio)`` bounds for length sanity checks."""
    base_lang = target_lang.strip().lower().split("-")[0]
    src_cjk = len(_CJK_CHAR_RE.findall(source))
    src_is_cjk = src_cjk >= max(6, len(source) * 0.25)
    trg_is_cjk = base_lang in _CJK_LANGS
    if not src_is_cjk and trg_is_cjk:
        return (0.16, 1.35)
    if src_is_cjk and not trg_is_cjk:
        return (0.9, 5.5)
    return (0.35, 2.6)


@dataclass(frozen=True, slots=True)
class QeScoringContext:
    """Pre-compiled job-level glossary & entity lookup state reused across all blocks."""

    mapped_sources: frozenset[str]
    term_map: dict[str, tuple[str, str, str, bool]]  # lower_src -> (src, trg, lower_trg, strict)
    term_pattern: re.Pattern[str] | None


def build_qe_scoring_context(
    glossary: Sequence[GlossaryTerm] = (),
    entities: Sequence[EntityEntry] = (),
) -> QeScoringContext:
    """Compile glossary + Book Memory entities once per job for O(1) C-level block scans."""
    mapped_sources: set[str] = set()
    term_map: dict[str, tuple[str, str, str, bool]] = {}
    for g in glossary:
        s = g.source_term.strip()
        if not s:
            continue
        k = s.lower()
        mapped_sources.add(k)
        t = g.target_term.strip()
        if t and len(s) >= 2 and k not in term_map:
            term_map[k] = (s, t, t.lower(), bool(g.strict))
    for ent in entities:
        s = ent.source.strip()
        if not s:
            continue
        k = s.lower()
        mapped_sources.add(k)
        t = ent.target.strip()
        if t and len(s) >= 2 and k not in term_map:
            term_map[k] = (s, t, t.lower(), bool(ent.locked))

    term_pattern: re.Pattern[str] | None = None
    if term_map:
        ordered_keys = sorted(term_map.keys(), key=len, reverse=True)
        term_pattern = re.compile("|".join(re.escape(k) for k in ordered_keys))
    return QeScoringContext(
        mapped_sources=frozenset(mapped_sources),
        term_map=term_map,
        term_pattern=term_pattern,
    )


def score_block_heuristic(
    *,
    job_id: str,
    block: BlockRecord,
    target_lang: str,
    gate_issues: Sequence[GateResultRecord] = (),
    glossary: Sequence[GlossaryTerm] = (),
    entities: Sequence[EntityEntry] = (),
    context: QeScoringContext | None = None,
) -> QeScoreRecord:
    """Compute a fast, deterministic Layer 0 QE score and character-level error spans."""
    src = block.source_text.strip()
    trg = (block.translated_text or "").strip()
    if not trg:
        return QeScoreRecord(
            job_id=job_id,
            block_id=block.block_id,
            revision=block.revision,
            score=0.0,
            risk_score=1.0,
            risk_level="critical",
            backend="heuristic",
            model_name="layer0-signals",
            summary="Missing translation",
            error_spans=(),
        )

    ctx = context or build_qe_scoring_context(glossary, entities)
    penalty = 0.0
    notes: list[str] = []
    spans: list[QeErrorSpan] = []
    used_ranges: list[tuple[int, int]] = []
    protected = _mask_protected_ranges(trg)

    # 1. Hard-invariant gate findings & non-blocking info advisories
    crit_gates = [g for g in gate_issues if not g.passed and g.severity == "critical"]
    major_gates = [g for g in gate_issues if not g.passed and g.severity == "major"]
    # Info advisories are emitted with severity="info" and passed=True (non-blocking).
    info_gates = [g for g in gate_issues if g.severity == "info"]
    if crit_gates:
        penalty += min(0.6, 0.35 * len(crit_gates))
        notes.append(f"{len(crit_gates)} critical gate failure(s)")
    if major_gates:
        penalty += min(0.4, 0.18 * len(major_gates))
        notes.append(f"{len(major_gates)} major gate issue(s)")
    if info_gates:
        penalty += min(0.12, 0.05 * len(info_gates))

    # 2. Untranslated Latin runs in CJK target text (with exact span highlighting)
    base_lang = target_lang.strip().lower().split("-")[0]
    mapped_sources = ctx.mapped_sources
    if base_lang in _CJK_LANGS and len(src) >= 25:
        for m in _LATIN_RUN_RE.finditer(trg):
            s, e = m.start(), m.end()
            if _overlaps_any(s, e, protected) or _overlaps_any(s, e, used_ranges):
                continue
            frag = m.group(0).strip()
            if frag.lower() in mapped_sources:
                continue
            word_count = len(frag.split())
            sev: QeSpanSeverity = "critical" if word_count >= 12 else "major"
            penalty += 0.22 if sev == "critical" else 0.14
            spans.append(
                QeErrorSpan(
                    start=s,
                    end=e,
                    text=frag,
                    category="untranslate",
                    severity=sev,
                    note=f"Untranslated source phrase ({word_count} words)",
                )
            )
            used_ranges.append((s, e))
            if len(spans) >= 4:
                break

    # 3. Terminology & Book Memory entity drift (single compiled C-level regex scan)
    term_drifts = 0
    if ctx.term_pattern is not None:
        src_lower = src.lower()
        trg_lower = trg.lower()
        seen_keys: set[str] = set()
        for tm in ctx.term_pattern.finditer(src_lower):
            key = tm.group(0)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            s_term, t_term, t_lower, is_strict = ctx.term_map[key]
            if t_lower in trg_lower:
                continue
            term_drifts += 1
            penalty += 0.16 if is_strict else 0.08
            loc = locate_span_in_text(trg, s_term, used_ranges=used_ranges)
            if loc is not None:
                spans.append(
                    QeErrorSpan(
                        start=loc[0],
                        end=loc[1],
                        text=trg[loc[0] : loc[1]],
                        category="terminology",
                        severity="major" if is_strict else "minor",
                        note=f"Expected canonical term '{t_term}' for '{s_term}'",
                    )
                )
                used_ranges.append(loc)
            if term_drifts >= 3:
                break
    if term_drifts:
        notes.append(f"{term_drifts} terminology drift(s)")

    # 4. Number & citation conservation
    src_nums = set(_NUMBER_RE.findall(src))
    trg_nums = set(_NUMBER_RE.findall(trg))
    missing_nums = [n for n in src_nums if len(n) >= 2 and n not in trg_nums]
    if missing_nums:
        penalty += min(0.18, 0.08 * len(missing_nums))
        notes.append(f"Missing number(s): {', '.join(sorted(missing_nums)[:3])}")

    src_cites = set(_CITATION_RE.findall(src))
    trg_cites = set(_CITATION_RE.findall(trg))
    missing_cites = sorted(src_cites - trg_cites)
    if missing_cites:
        penalty += min(0.18, 0.09 * len(missing_cites))
        notes.append(f"Missing citation(s): {', '.join(missing_cites[:3])}")

    # 5. Script-calibrated length compression / over-expansion
    if len(src) >= 40:
        min_r, max_r = _expected_length_bounds(src, target_lang)
        ratio = len(trg) / max(1, len(src))
        if ratio < min_r:
            penalty += 0.22
            notes.append(f"Possible omission (length ratio {ratio:.2f} < {min_r:.2f})")
        elif ratio > max_r:
            penalty += 0.16
            notes.append(
                f"Possible hallucinated expansion (length ratio {ratio:.2f} > {max_r:.2f})"
            )

    # 6. Degenerate repetition loops inside translation (strict O(N), zero regex backtracking)
    rep_span = _find_repetition_loop(trg)
    if rep_span is not None:
        s, e = rep_span
        if not _overlaps_any(s, e, protected) and not _overlaps_any(s, e, used_ranges):
            penalty += 0.25
            spans.append(
                QeErrorSpan(
                    start=s,
                    end=e,
                    text=trg[s:e][:80],
                    category="fluency",
                    severity="major",
                    note="Repeated phrase loop detected",
                )
            )
            used_ranges.append((s, e))
            notes.append("Repetition loop detected")

    score = round(max(0.0, min(1.0, 1.0 - penalty)), 4)
    risk_score = round(1.0 - score, 4)
    risk_level = classify_risk_level(score)
    summary = "; ".join(dict.fromkeys(notes)) if notes else "Clean translation signals"
    return QeScoreRecord(
        job_id=job_id,
        block_id=block.block_id,
        revision=block.revision,
        score=score,
        risk_score=risk_score,
        risk_level=risk_level,
        backend="heuristic",
        model_name="layer0-signals",
        summary=summary,
        error_spans=tuple(spans[:8]),
    )


def score_blocks_metricx(
    *,
    job_id: str,
    blocks: Sequence[BlockRecord],
    model_name: str = DEFAULT_METRICX_MODEL,
    batch_size: int = 8,
    _predictor: Callable[[list[tuple[str, str]]], list[float]] | None = None,
) -> list[QeScoreRecord]:
    """Run local Apache-2.0 MetricX-24-Hybrid reference-free QE over translated blocks.

    MetricX-24 outputs an error score in ``[0, 25]`` (lower is better), which is
    linearly normalized to ``score = clamp(1.0 - raw / 25.0, 0.0, 1.0)``.
    """
    translated = [b for b in blocks if b.translatable and (b.translated_text or "").strip()]
    if not translated:
        return []
    pairs = [(b.source_text.strip(), (b.translated_text or "").strip()) for b in translated]

    if _predictor is not None:
        raw_errors = _predictor(pairs)
    else:
        if not qe_local_available():
            raise RuntimeError(QE_LOCAL_INSTALL_HINT)
        raw_errors = _run_metricx_inference(pairs, model_name=model_name, batch_size=batch_size)

    out: list[QeScoreRecord] = []
    for blk, raw_err in zip(translated, raw_errors, strict=False):
        clamped_err = max(0.0, min(25.0, float(raw_err)))
        score = round(1.0 - clamped_err / 25.0, 4)
        risk = round(1.0 - score, 4)
        level = classify_risk_level(score)
        out.append(
            QeScoreRecord(
                job_id=job_id,
                block_id=blk.block_id,
                revision=blk.revision,
                score=score,
                risk_score=risk,
                risk_level=level,
                backend="metricx",
                model_name=model_name,
                summary=f"MetricX-24 QE score {score:.2f} (error {clamped_err:.2f}/25)",
                error_spans=(),
            )
        )
    return out


def _run_metricx_inference(
    pairs: list[tuple[str, str]],
    *,
    model_name: str,
    batch_size: int,
) -> list[float]:
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(device)
    model.eval()

    inputs = [f"source: {src} candidate: {mt}" for src, mt in pairs]
    scores: list[float] = []
    # MetricX-24 predicts scalar error score from the first decoder step logit of <extra_id_0> (250089)
    extra_id_0 = tokenizer.convert_tokens_to_ids("<extra_id_0>")
    if not isinstance(extra_id_0, int) or extra_id_0 < 0:
        extra_id_0 = 250089

    with torch.no_grad():
        for i in range(0, len(inputs), max(1, batch_size)):
            batch_texts = inputs[i : i + max(1, batch_size)]
            enc = tokenizer(
                batch_texts,
                max_length=1536,
                truncation=True,
                padding=True,
                return_tensors="pt",
            ).to(device)
            decoder_input_ids = torch.full(
                (len(batch_texts), 1),
                model.config.decoder_start_token_id or 0,
                dtype=torch.long,
                device=device,
            )
            logits = model(**enc, decoder_input_ids=decoder_input_ids).logits
            batch_preds = logits[:, 0, extra_id_0].detach().cpu().tolist()
            scores.extend(float(v) for v in batch_preds)
    return scores


def score_blocks_comet(
    *,
    job_id: str,
    blocks: Sequence[BlockRecord],
    backend: QeBackendKind = "cometkiwi",
    model_name: str | None = None,
    batch_size: int = 8,
    _predictor: Callable[[list[dict[str, str]]], tuple[list[float], list[list[dict[str, Any]]]]]
    | None = None,
) -> list[QeScoreRecord]:
    """Run BYO-Weights COMETKiwi or XCOMET-XL QE (user-downloaded via ``unbabel-comet``)."""
    translated = [b for b in blocks if b.translatable and (b.translated_text or "").strip()]
    if not translated:
        return []
    chosen_model = model_name or (
        DEFAULT_XCOMET_MODEL if backend == "xcomet" else DEFAULT_COMETKIWI_MODEL
    )
    payload = [
        {"src": b.source_text.strip(), "mt": (b.translated_text or "").strip()} for b in translated
    ]

    if _predictor is not None:
        raw_scores, raw_spans_list = _predictor(payload)
    else:
        if not comet_available():
            raise RuntimeError(COMET_INSTALL_HINT)
        raw_scores, raw_spans_list = _run_comet_inference(
            payload, model_name=chosen_model, batch_size=batch_size
        )

    out: list[QeScoreRecord] = []
    for idx, blk in enumerate(translated):
        score = round(max(0.0, min(1.0, float(raw_scores[idx]))), 4)
        risk = round(1.0 - score, 4)
        level = classify_risk_level(score)
        trg = (blk.translated_text or "").strip()
        spans: list[QeErrorSpan] = []
        raw_spans = raw_spans_list[idx] if idx < len(raw_spans_list) else []
        for sp in raw_spans:
            if not isinstance(sp, dict):
                continue
            st = max(0, min(len(trg), int(sp.get("start", 0))))
            en = max(st, min(len(trg), int(sp.get("end", st))))
            if en <= st:
                continue
            sev_raw = str(sp.get("severity") or "major").lower()
            sev: QeSpanSeverity = (
                sev_raw  # type: ignore[assignment]
                if sev_raw in _VALID_SEVERITIES
                else "major"
            )
            spans.append(
                QeErrorSpan(
                    start=st,
                    end=en,
                    text=str(sp.get("text") or trg[st:en]),
                    category=str(sp.get("category") or "mistranslation"),
                    severity=sev,
                    note=str(sp.get("note") or f"{backend} error span ({sev})"),
                )
            )
        out.append(
            QeScoreRecord(
                job_id=job_id,
                block_id=blk.block_id,
                revision=blk.revision,
                score=score,
                risk_score=risk,
                risk_level=level,
                backend=backend,
                model_name=chosen_model,
                summary=f"{backend} QE score {score:.2f}"
                + (f" ({len(spans)} span(s))" if spans else ""),
                error_spans=tuple(spans[:8]),
            )
        )
    return out


def _run_comet_inference(
    payload: list[dict[str, str]],
    *,
    model_name: str,
    batch_size: int,
) -> tuple[list[float], list[list[dict[str, Any]]]]:
    import torch
    from comet import download_model, load_from_checkpoint

    ckpt = download_model(model_name)
    model = load_from_checkpoint(ckpt)
    gpus = 1 if torch.cuda.is_available() else 0
    output = model.predict(payload, batch_size=max(1, batch_size), gpus=gpus)
    scores = [float(s) for s in getattr(output, "scores", [])]
    metadata = getattr(output, "metadata", None)
    error_spans = getattr(metadata, "error_spans", None) if metadata is not None else None
    spans_list: list[list[dict[str, Any]]] = (
        list(error_spans) if isinstance(error_spans, list) else [[] for _ in payload]
    )
    return scores, spans_list


def parse_llm_critique_result(
    *,
    job_id: str,
    block: BlockRecord,
    raw: dict[str, Any],
    model_name: str = "llm-critique",
    backend: QeBackendKind = "llm_critique",
) -> tuple[QeScoreRecord, str]:
    """Defensively parse structured LLM MQM critique JSON into ``(QeScoreRecord, revised_text)``."""
    trg = block.translated_text or ""
    raw_score = raw.get("score")
    try:
        score = round(max(0.0, min(1.0, float(raw_score))), 4)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        score = 0.75
    summary = sanitize_xml_text(str(raw.get("summary") or "")).strip() or "LLM MQM critique"
    revised = sanitize_xml_text(str(raw.get("revised_translation") or "")).strip() or trg

    spans: list[QeErrorSpan] = []
    used_ranges: list[tuple[int, int]] = []
    raw_spans = raw.get("error_spans")
    if isinstance(raw_spans, list):
        for item in raw_spans[:8]:
            if not isinstance(item, dict):
                continue
            snippet = sanitize_xml_text(str(item.get("text") or "")).strip()
            if not snippet:
                continue
            loc = locate_span_in_text(trg, snippet, used_ranges=used_ranges)
            if loc is None:
                continue
            sev_raw = str(item.get("severity") or "major").strip().lower()
            sev: QeSpanSeverity = (
                sev_raw  # type: ignore[assignment]
                if sev_raw in _VALID_SEVERITIES
                else "major"
            )
            cat = sanitize_xml_text(str(item.get("category") or "mistranslation")).strip().lower()
            note = sanitize_xml_text(str(item.get("note") or "")).strip()
            spans.append(
                QeErrorSpan(
                    start=loc[0],
                    end=loc[1],
                    text=trg[loc[0] : loc[1]],
                    category=cat or "mistranslation",
                    severity=sev,
                    note=note,
                )
            )
            used_ranges.append(loc)

    rec = QeScoreRecord(
        job_id=job_id,
        block_id=block.block_id,
        revision=block.revision,
        score=score,
        risk_score=round(1.0 - score, 4),
        risk_level=classify_risk_level(score),
        backend=backend,
        model_name=model_name,
        summary=summary,
        error_spans=tuple(spans),
    )
    return rec, revised


__all__ = [
    "COMET_INSTALL_HINT",
    "DEFAULT_COMETKIWI_MODEL",
    "DEFAULT_METRICX_MODEL",
    "DEFAULT_XCOMET_MODEL",
    "QE_LOCAL_INSTALL_HINT",
    "QeScoringContext",
    "build_qe_scoring_context",
    "classify_risk_level",
    "comet_available",
    "locate_span_in_text",
    "parse_llm_critique_result",
    "qe_local_available",
    "score_block_heuristic",
    "score_blocks_comet",
    "score_blocks_metricx",
]
