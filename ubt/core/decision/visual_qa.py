"""Multimodal post-render Visual QA gate powered by Decision Models.

Evaluates rendered output PDF pages (PNG bytes) in a single batched decision pass
without generative text output, detecting visual typography failures that geometric
bounding-box arithmetic misses:

- text/line overlapping
- formula collision or clipping
- truncated / clipped edge content
- broken table borders / cell spillover
- untranslated prose blocks left on page
- unreadable tiny shrunken font
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field

from ubt.core.decision.models import (
    CalibratedGate,
    DecisionContext,
    DecisionQuestion,
    GateVerdict,
    MediaAttachment,
    NoulQuestion,
    ScoreQuestion,
)
from ubt.core.decision.providers import DecisionProvider

VISUAL_DEFECT_SPEC: tuple[tuple[str, str], ...] = (
    (
        "text_overlap",
        "Are any text lines visibly overlapping each other or colliding with rules/borders?",
    ),
    (
        "formula_collision",
        "Is any inline or display mathematical formula colliding with prose or visibly clipped?",
    ),
    (
        "content_clipped",
        "Is any text, heading, footnote, or figure caption cut off at the page margin or crop edge?",
    ),
    (
        "table_broken",
        "Is any table layout visibly broken, overflowing its column width, or spilling over text?",
    ),
    (
        "untranslated_prose",
        "Does the page still contain a full prose paragraph left untranslated in the source language?",
    ),
    (
        "unreadable_font",
        "Has any body paragraph been shrunk to an uncomfortably tiny or illegible font size?",
    ),
)

_PUBLISHABILITY_LEGEND: tuple[str, ...] = (
    "unusable_severe_defects",
    "poor_major_visual_flaws",
    "acceptable_minor_flaws",
    "publication_ready_clean",
)


class PageVisualQAResult(BaseModel):
    """Calibrated visual audit outcome for a single rendered PDF page."""

    model_config = ConfigDict(frozen=True)

    page_no: int = Field(ge=1)
    publishability_score: float = Field(ge=0.0, le=1.0)
    confidence: float = Field(ge=0.0, le=1.0)
    defect_probabilities: dict[str, float] = Field(default_factory=dict)
    flagged_defects: tuple[str, ...] = ()
    verdict: GateVerdict = GateVerdict.PASS


@dataclass(frozen=True)
class PageImageInput:
    """One rendered page ready for multimodal visual QA."""

    page_no: int
    png_bytes: bytes
    source_png_bytes: bytes | None = None
    target_lang: str = "zh"


async def evaluate_rendered_page(
    provider: DecisionProvider,
    page: PageImageInput,
    *,
    gate: CalibratedGate | None = None,
    defect_threshold: float = 0.65,
) -> PageVisualQAResult:
    """Evaluate one rendered PDF page image via a single batched multimodal decision call."""
    active_gate = gate or CalibratedGate(high_threshold=0.80, low_threshold=0.45)
    attachments: list[MediaAttachment] = []
    if page.source_png_bytes:
        attachments.append(
            MediaAttachment.from_bytes(
                page.source_png_bytes,
                mime_type="image/png",
                label=f"source_page_{page.page_no}",
            )
        )
    attachments.append(
        MediaAttachment.from_bytes(
            page.png_bytes,
            mime_type="image/png",
            label=f"translated_page_{page.page_no}",
        )
    )
    ctx = DecisionContext(
        text=(
            f"Visual typesetting audit for rendered translated PDF page {page.page_no} "
            f"(target language: {page.target_lang}). Inspect the translated page image carefully."
        ),
        attachments=tuple(attachments),
        metadata={"page_no": page.page_no, "target_lang": page.target_lang},
    )
    questions: dict[str, DecisionQuestion] = {
        key: NoulQuestion(instructions=instr) for key, instr in VISUAL_DEFECT_SPEC
    }
    questions["publishability"] = ScoreQuestion(
        instructions="Rate overall visual publication quality of this translated page.",
        legend=_PUBLISHABILITY_LEGEND,
    )

    resp = await provider.decide_batch(ctx, questions)
    defect_probs: dict[str, float] = {}
    detected_defects: list[str] = []
    for key, _ in VISUAL_DEFECT_SPEC:
        ans = resp.answers.get(key)
        p = float(ans.noul) if ans is not None and ans.noul is not None else 0.0
        defect_probs[key] = round(p, 4)
        if p >= defect_threshold:
            detected_defects.append(key)

    pub_ans = resp.answers.get("publishability")
    pub_score = (
        float(pub_ans.normalized_score)
        if pub_ans is not None and pub_ans.normalized_score is not None
        else 0.5
    )
    confidence = float(pub_ans.confidence) if pub_ans is not None else 0.5

    # Combine publishability gate with high-confidence defect detections.
    verdict = active_gate.evaluate(pub_score)
    if detected_defects:
        max_defect_p = max(defect_probs[k] for k in detected_defects)
        if max_defect_p >= 0.85:
            verdict = GateVerdict.REJECT
        elif verdict == GateVerdict.PASS:
            verdict = GateVerdict.UNCERTAIN

    return PageVisualQAResult(
        page_no=page.page_no,
        publishability_score=round(pub_score, 4),
        confidence=round(confidence, 4),
        defect_probabilities=defect_probs,
        flagged_defects=tuple(detected_defects),
        verdict=verdict,
    )


async def evaluate_rendered_pages(
    provider: DecisionProvider,
    pages: Sequence[PageImageInput],
    *,
    gate: CalibratedGate | None = None,
    defect_threshold: float = 0.65,
) -> list[PageVisualQAResult]:
    """Audit multiple rendered pages concurrently using the provider's semaphore."""
    if not pages:
        return []
    return list(
        await asyncio.gather(
            *[
                evaluate_rendered_page(
                    provider,
                    page,
                    gate=gate,
                    defect_threshold=defect_threshold,
                )
                for page in pages
            ]
        )
    )


__all__ = [
    "PageImageInput",
    "PageVisualQAResult",
    "VISUAL_DEFECT_SPEC",
    "evaluate_rendered_page",
    "evaluate_rendered_pages",
]
