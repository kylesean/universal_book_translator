"""Typed request/response models and three-way calibrated gating for Decision Models.

Implements the December 2026 zero-output-token Decision Model primitives shared by:

- **Google Gemini Decisions API** (``POST /v1beta/decisions``, ``gemini-decision-2``)
- **SystemOne protocol** (``POST /v1/systemone`` — OpenDecider, Kev/Lev, BIGAI GS1,
  Inola Decider Open, Saina Helm, Jev)
- **Brier logprob calibration** (transforming any local OpenAI-compatible LLM into a
  position-debiased calibrated decision classifier via single-token logprobs)

Every decision returns calibrated probability distributions and statistical confidence,
driving deterministic three-way gates (``PASS`` / ``UNCERTAIN`` / ``REJECT``) without
fragile generative JSON parsing.
"""

from __future__ import annotations

import base64
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class GateVerdict(StrEnum):
    """Three-way calibrated decision outcome."""

    PASS = "pass"
    UNCERTAIN = "uncertain"
    REJECT = "reject"


class CalibratedGate(BaseModel):
    """Probability thresholds for three-way calibrated decision gating.

    - ``p >= high_threshold`` -> :attr:`GateVerdict.PASS` (auto-approve / execute)
    - ``p <= low_threshold``  -> :attr:`GateVerdict.REJECT` (auto-reject / repair)
    - ``low_threshold < p < high_threshold`` -> :attr:`GateVerdict.UNCERTAIN`
      (escalate to generative reasoning or queue for human review)
    """

    model_config = ConfigDict(frozen=True)

    high_threshold: float = Field(default=0.88, ge=0.0, le=1.0)
    low_threshold: float = Field(default=0.45, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_bounds(self) -> CalibratedGate:
        if self.low_threshold > self.high_threshold:
            raise ValueError(
                f"low_threshold ({self.low_threshold}) must be <= high_threshold ({self.high_threshold})"
            )
        return self

    def evaluate(self, probability: float) -> GateVerdict:
        """Classify a calibrated probability into PASS, UNCERTAIN, or REJECT."""
        p = max(0.0, min(1.0, float(probability)))
        if p >= self.high_threshold:
            return GateVerdict.PASS
        if p <= self.low_threshold:
            return GateVerdict.REJECT
        return GateVerdict.UNCERTAIN


class MediaAttachment(BaseModel):
    """Binary multimodal attachment (page PNG/JPEG or PDF slice) for shared context."""

    model_config = ConfigDict(frozen=True)

    mime_type: str = Field(min_length=1)
    data_b64: str = Field(min_length=1)
    label: str = ""

    @classmethod
    def from_bytes(cls, data: bytes, *, mime_type: str, label: str = "") -> MediaAttachment:
        return cls(
            mime_type=mime_type,
            data_b64=base64.b64encode(data).decode("ascii"),
            label=label,
        )


class DecisionContext(BaseModel):
    """Shared input context evaluated once across a batch of typed questions.

    Packing a whole page or chapter into one ``DecisionContext`` amortizes prefill
    across up to 1,000 parallel questions with zero output tokens.
    """

    model_config = ConfigDict(frozen=True)

    text: str = ""
    attachments: tuple[MediaAttachment, ...] = ()
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def is_multimodal(self) -> bool:
        return bool(self.attachments)

    def to_gemini_input(self) -> str | list[dict[str, Any]]:
        """Serialize context for Gemini Decisions API ``input`` field."""
        if not self.attachments:
            return self.text
        parts: list[dict[str, Any]] = []
        if self.text:
            parts.append({"text": self.text})
        for att in self.attachments:
            if att.label:
                parts.append({"text": f"[Attachment: {att.label}]"})
            parts.append(
                {
                    "inline_data": {
                        "mime_type": att.mime_type,
                        "data": att.data_b64,
                    }
                }
            )
        return parts

    def to_systemone_state(self) -> str | dict[str, Any]:
        """Serialize context for SystemOne ``/v1/systemone`` ``state`` field."""
        if not self.attachments and not self.metadata:
            return self.text
        state: dict[str, Any] = {}
        if self.text:
            state["text"] = self.text
        if self.attachments:
            state["media"] = [
                {
                    "mime_type": att.mime_type,
                    "data_uri": f"data:{att.mime_type};base64,{att.data_b64}",
                    "label": att.label,
                }
                for att in self.attachments
            ]
        if self.metadata:
            state["metadata"] = self.metadata
        return state


class NoulQuestion(BaseModel):
    """Binary yes/no decision primitive returning calibrated P(true) in [0, 1]."""

    model_config = ConfigDict(frozen=True)

    type: Literal["noul"] = "noul"
    instructions: str = Field(min_length=1)
    true_criteria: str | None = None
    false_criteria: str | None = None


class ChoiceQuestion(BaseModel):
    """Discrete single-select decision primitive (up to 255 options)."""

    model_config = ConfigDict(frozen=True)

    type: Literal["choice"] = "choice"
    instructions: str = Field(min_length=1)
    choices: tuple[str, ...] = Field(min_length=2, max_length=255)
    choice_descriptions: dict[str, str] = Field(default_factory=dict)


class ScoreQuestion(BaseModel):
    """Ordered rubric scale primitive returning probability-weighted expected score."""

    model_config = ConfigDict(frozen=True)

    type: Literal["score"] = "score"
    instructions: str = Field(min_length=1)
    legend: tuple[str, ...] = Field(min_length=2, max_length=11)


DecisionQuestion = NoulQuestion | ChoiceQuestion | ScoreQuestion


class DecisionAnswer(BaseModel):
    """Unified calibrated answer for any decision question primitive."""

    model_config = ConfigDict(frozen=True)

    question_id: str
    type: Literal["noul", "choice", "score"]
    confidence: float = Field(ge=0.0, le=1.0)
    noul: float | None = Field(default=None, ge=0.0, le=1.0)
    choice: str | None = None
    score: float | None = None
    normalized_score: float | None = Field(default=None, ge=0.0, le=1.0)
    probabilities: dict[str, float] = Field(default_factory=dict)
    legend: tuple[str, ...] = ()

    @property
    def bool_value(self) -> bool:
        """Boolean verdict for a ``noul`` answer (threshold 0.5)."""
        return (self.noul or 0.0) >= 0.5


class DecisionBatchResponse(BaseModel):
    """Batched decision response with guaranteed zero output tokens."""

    model_config = ConfigDict(frozen=True)

    model: str
    backend: str
    answers: dict[str, DecisionAnswer]
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    latency_ms: float = 0.0


__all__ = [
    "CalibratedGate",
    "ChoiceQuestion",
    "DecisionAnswer",
    "DecisionBatchResponse",
    "DecisionContext",
    "DecisionQuestion",
    "GateVerdict",
    "MediaAttachment",
    "NoulQuestion",
    "ScoreQuestion",
]
