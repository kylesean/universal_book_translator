"""Decision-powered boundary layout disambiguation and polysemous glossary resolution.

Replaces brittle ad-hoc heuristics on uncertain edge cases with batched single-pass
calibrated decisions over shared page/chapter context.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from ubt.core.decision.models import (
    CalibratedGate,
    ChoiceQuestion,
    DecisionContext,
    DecisionQuestion,
    GateVerdict,
    NoulQuestion,
)
from ubt.core.decision.providers import DecisionProvider

SEMANTIC_BLOCK_ROLES: tuple[str, ...] = (
    "prose",
    "heading",
    "code",
    "formula",
    "footnote",
    "header_footer",
    "bibliography",
    "table",
)


@dataclass(frozen=True)
class BoundaryCandidate:
    """Ambiguous PDF layout block needing semantic role or cross-page merge verification."""

    block_id: str
    text: str
    prev_text: str = ""
    check_merge_with_prev: bool = False


@dataclass(frozen=True)
class BoundaryResolution:
    """Calibrated disambiguation verdict for one ambiguous layout block."""

    block_id: str
    semantic_role: str
    role_confidence: float
    merge_with_prev: bool = False
    merge_confidence: float = 0.0
    role_verdict: GateVerdict = GateVerdict.PASS


@dataclass(frozen=True)
class PolysemousTermCandidate:
    """Ambiguous glossary term with multiple domain-dependent candidate renderings."""

    term_id: str
    source_term: str
    candidate_targets: tuple[str, ...]
    context_snippet: str


@dataclass(frozen=True)
class TermDisambiguationResult:
    """Selected rendering for a polysemous term in chapter/block context."""

    term_id: str
    source_term: str
    selected_target: str | None
    confidence: float
    verdict: GateVerdict


async def resolve_boundary_blocks(
    provider: DecisionProvider,
    candidates: Sequence[BoundaryCandidate],
    *,
    page_context: str = "",
    gate: CalibratedGate | None = None,
) -> list[BoundaryResolution]:
    """Batch-classify ambiguous layout blocks in one shared-context decision pass."""
    if not candidates:
        return []
    active_gate = gate or CalibratedGate(high_threshold=0.80, low_threshold=0.45)

    blocks_section = "\n\n".join(
        f"[{c.block_id}]\n"
        + (f"PREV_BLOCK: {c.prev_text[:400]}\n" if c.prev_text else "")
        + f"TEXT: {c.text[:800]}"
        for c in candidates
    )
    ctx_text = (f"{page_context}\n\n" if page_context else "") + blocks_section

    questions: dict[str, DecisionQuestion] = {}
    for c in candidates:
        questions[f"role:{c.block_id}"] = ChoiceQuestion(
            instructions=f"Classify the true document role of block [{c.block_id}].",
            choices=SEMANTIC_BLOCK_ROLES,
            choice_descriptions={
                "prose": "Running body paragraph or dialogue",
                "heading": "Chapter, section, or subsection title",
                "code": "Source code, terminal command, or pseudocode listing",
                "formula": "Standalone mathematical equation or proof display",
                "footnote": "Footnote or endnote commentary",
                "header_footer": "Running page header, footer, or page number",
                "bibliography": "Reference list entry or citation bibliography",
                "table": "Tabular grid content",
            },
        )
        if c.check_merge_with_prev and c.prev_text:
            questions[f"merge:{c.block_id}"] = NoulQuestion(
                instructions=(
                    f"Is block [{c.block_id}] a direct mid-sentence or mid-paragraph "
                    "continuation of its PREV_BLOCK across a column/page break?"
                ),
            )

    resp = await provider.decide_batch(DecisionContext(text=ctx_text), questions)
    out: list[BoundaryResolution] = []
    for c in candidates:
        role_ans = resp.answers[f"role:{c.block_id}"]
        merge_ans = resp.answers.get(f"merge:{c.block_id}")
        merge_p = float(merge_ans.noul) if merge_ans and merge_ans.noul is not None else 0.0
        out.append(
            BoundaryResolution(
                block_id=c.block_id,
                semantic_role=role_ans.choice or "prose",
                role_confidence=role_ans.confidence,
                merge_with_prev=merge_p >= active_gate.high_threshold,
                merge_confidence=merge_p,
                role_verdict=active_gate.evaluate(role_ans.confidence),
            )
        )
    return out


async def disambiguate_polysemous_terms(
    provider: DecisionProvider,
    candidates: Sequence[PolysemousTermCandidate],
    *,
    chapter_context: str = "",
    gate: CalibratedGate | None = None,
) -> list[TermDisambiguationResult]:
    """Resolve polysemous glossary entries in one batched shared-context decision call."""
    if not candidates:
        return []
    active_gate = gate or CalibratedGate(high_threshold=0.75, low_threshold=0.45)

    snippets = "\n\n".join(
        f"[{c.term_id}] TERM={c.source_term!r}\nEXCERPT: {c.context_snippet[:500]}"
        for c in candidates
    )
    ctx_text = (
        f"CHAPTER CONTEXT:\n{chapter_context[:2000]}\n\n" if chapter_context else ""
    ) + snippets

    questions: dict[str, DecisionQuestion] = {}
    for c in candidates:
        choices = (*c.candidate_targets, "__free_translate__")
        questions[c.term_id] = ChoiceQuestion(
            instructions=(
                f"In excerpt [{c.term_id}], which target rendering best matches the sense of "
                f"{c.source_term!r}? Choose '__free_translate__' if none of the domain senses apply."
            ),
            choices=choices,
        )

    resp = await provider.decide_batch(DecisionContext(text=ctx_text), questions)
    results: list[TermDisambiguationResult] = []
    for c in candidates:
        ans = resp.answers[c.term_id]
        chosen = ans.choice
        verdict = active_gate.evaluate(ans.confidence)
        selected = None if chosen in (None, "__free_translate__") else chosen
        if verdict == GateVerdict.REJECT:
            selected = None
        results.append(
            TermDisambiguationResult(
                term_id=c.term_id,
                source_term=c.source_term,
                selected_target=selected,
                confidence=ans.confidence,
                verdict=verdict,
            )
        )
    return results


__all__ = [
    "BoundaryCandidate",
    "BoundaryResolution",
    "PolysemousTermCandidate",
    "SEMANTIC_BLOCK_ROLES",
    "TermDisambiguationResult",
    "disambiguate_polysemous_terms",
    "resolve_boundary_blocks",
]
