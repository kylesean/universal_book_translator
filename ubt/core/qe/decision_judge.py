"""Zero-output-token Decision Model QE runner built on :mod:`ubt.core.decision`.

Replaces generative JSON-emitting LLM-as-Judge calls with shared-context batched
multi-dimensional MQM evaluation via:

- **Google Gemini Decisions API** (``gemini_decision``, ``gemini-decision-2``)
- **SystemOne open-weight servers** (``systemone`` — OpenDecider, Kev/Lev, BIGAI GS1,
  Inola Decider Open, Saina Helm)
- **Brier logprob calibration** (``brier_logprob`` — any local vLLM/llama.cpp/Ollama LLM)

One shared-context forward pass scores an entire batch (up to 64–200 blocks at once)
across accuracy/adequacy, omission, and terminology fidelity, returning calibrated
scores in ``[0.0, 1.0]``, per-block statistical ``confidence``, and three-way
calibrated verdicts (``PASS`` / ``UNCERTAIN`` / ``REJECT``).
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from ubt.core.decision.models import (
    CalibratedGate,
    DecisionContext,
    DecisionQuestion,
    GateVerdict,
    NoulQuestion,
    ScoreQuestion,
)
from ubt.core.decision.providers import (
    DEFAULT_BRIER_BASE_URL,
    DEFAULT_GEMINI_DECISION_BASE_URL,
    DEFAULT_GEMINI_DECISION_MODEL,
    DEFAULT_SYSTEMONE_BASE_URL,
    DEFAULT_SYSTEMONE_MODEL,
    DecisionBackendName,
    DecisionHttpPostFn,
    DecisionProvider,
    create_decision_provider,
)
from ubt.core.qe.base import BaseQERunner

logger = logging.getLogger(__name__)

DecisionBackend = DecisionBackendName

#: Ordered MQM quality rubric mapped linearly onto [0.0, 1.0].
_MQM_QUALITY_LEGEND: tuple[str, ...] = (
    "critical_corruption_or_untranslated",
    "major_mistranslation_or_omission",
    "minor_style_or_fluency_issue",
    "accurate_faithful_fluent",
)


class DecisionQERunner(BaseQERunner):
    """Batched shared-context calibrated QE judge powered by a :class:`DecisionProvider`.

    Packs an entire batch of ``(source, translation)`` pairs into ONE shared context
    so prefill is paid once while up to hundreds of structured MQM questions evaluate
    in parallel with zero output tokens.
    """

    def __init__(
        self,
        *,
        backend: DecisionBackend = "gemini_decision",
        api_key: str = "",
        model: str | None = None,
        base_url: str | None = None,
        source_lang: str = "en",
        target_lang: str = "zh",
        batch_size: int = 32,
        timeout_s: float = 30.0,
        max_concurrency: int = 4,
        high_threshold: float = 0.85,
        low_threshold: float = 0.50,
        provider: DecisionProvider | None = None,
        post_fn: DecisionHttpPostFn | None = None,
        on_call: Callable[[], None] | None = None,
    ) -> None:
        self._backend: DecisionBackend = backend
        self._api_key = api_key
        default_model = {
            "gemini_decision": DEFAULT_GEMINI_DECISION_MODEL,
            "systemone": DEFAULT_SYSTEMONE_MODEL,
            "brier_logprob": "",
        }[backend]
        default_url = {
            "gemini_decision": DEFAULT_GEMINI_DECISION_BASE_URL,
            "systemone": DEFAULT_SYSTEMONE_BASE_URL,
            "brier_logprob": DEFAULT_BRIER_BASE_URL,
        }[backend]
        self._model = model or default_model
        self._base_url = (base_url or default_url).rstrip("/")
        self._source_lang = source_lang
        self._target_lang = target_lang
        self._batch_size = max(1, batch_size)
        self._timeout_s = timeout_s
        self._max_concurrency = max(1, max_concurrency)
        self._gate = CalibratedGate(high_threshold=high_threshold, low_threshold=low_threshold)
        self._post_fn = post_fn
        self._on_call = on_call
        self._provider: DecisionProvider = provider or create_decision_provider(
            backend=backend,
            api_key=api_key,
            model=self._model,
            base_url=self._base_url,
            timeout_s=timeout_s,
            max_concurrency=max_concurrency,
            post_fn=post_fn,
        )
        self.calls_made: int = 0
        #: Calibrated per-pair statistical confidence from the most recent ``score_pairs`` call.
        self.last_confidences: list[float] = []
        #: Calibrated per-pair three-way gate verdicts from the most recent ``score_pairs`` call.
        self.last_verdicts: list[GateVerdict] = []
        #: Per-pair structured risk tags (``omission``, ``terminology_violation``) detected.
        self.last_risk_tags: list[tuple[str, ...]] = []

    def with_languages(self, source_lang: str, target_lang: str) -> DecisionQERunner:
        if source_lang == self._source_lang and target_lang == self._target_lang:
            return self
        return DecisionQERunner(
            backend=self._backend,
            api_key=self._api_key,
            model=self._model,
            base_url=self._base_url,
            source_lang=source_lang,
            target_lang=target_lang,
            batch_size=self._batch_size,
            timeout_s=self._timeout_s,
            max_concurrency=self._max_concurrency,
            high_threshold=self._gate.high_threshold,
            low_threshold=self._gate.low_threshold,
            provider=self._provider,
            post_fn=self._post_fn,
            on_call=self._on_call,
        )

    def is_calibrated(self) -> bool:
        """Decision models emit calibrated probabilities suitable for ranking and gating."""
        return True

    def score_source(self) -> str:
        return f"decision_judge:{self._backend}"

    async def aclose(self) -> None:
        await self._provider.aclose()

    def _build_batch_context_and_questions(
        self,
        batch: list[dict[str, str]],
    ) -> tuple[DecisionContext, dict[str, DecisionQuestion]]:
        lines: list[str] = [
            f"Translation Quality Audit ({self._source_lang} -> {self._target_lang}).",
            "Each item contains SOURCE and TRANSLATION.",
        ]
        questions: dict[str, DecisionQuestion] = {}
        for idx, pair in enumerate(batch):
            src = pair.get("src", "")
            mt = pair.get("mt", "")
            lines.append(f"\n[ITEM_{idx}]\nSOURCE: {src}\nTRANSLATION: {mt}")
            questions[f"q:{idx}:quality"] = ScoreQuestion(
                instructions=(
                    f"Rate overall MQM translation quality of [ITEM_{idx}] "
                    f"({self._source_lang}->{self._target_lang}) for accuracy, completeness, and fluency."
                ),
                legend=_MQM_QUALITY_LEGEND,
            )
            questions[f"q:{idx}:omission"] = NoulQuestion(
                instructions=(
                    f"Does [ITEM_{idx}] omit a meaningful clause, modifier, or factual detail "
                    "present in SOURCE?"
                ),
            )
            questions[f"q:{idx}:term_error"] = NoulQuestion(
                instructions=(
                    f"Does [ITEM_{idx}] contain a clear mistranslation or domain terminology error?"
                ),
            )
        return DecisionContext(text="\n".join(lines)), questions

    async def _score_batch(
        self, batch: list[dict[str, str]]
    ) -> list[tuple[float, float, GateVerdict, tuple[str, ...]]]:
        self.calls_made += 1
        if self._on_call is not None:
            self._on_call()
        ctx, questions = self._build_batch_context_and_questions(batch)
        try:
            resp = await self._provider.decide_batch(ctx, questions)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "DecisionQERunner (%s) batch scoring failed (%s); returning neutral 0.5",
                self._backend,
                exc,
            )
            return [(0.5, 0.0, GateVerdict.UNCERTAIN, ()) for _ in batch]

        results: list[tuple[float, float, GateVerdict, tuple[str, ...]]] = []
        for idx in range(len(batch)):
            q_ans = resp.answers.get(f"q:{idx}:quality")
            o_ans = resp.answers.get(f"q:{idx}:omission")
            t_ans = resp.answers.get(f"q:{idx}:term_error")

            base_score = (
                float(q_ans.normalized_score)
                if q_ans is not None and q_ans.normalized_score is not None
                else 0.5
            )
            conf = float(q_ans.confidence) if q_ans is not None else 0.5
            p_omit = float(o_ans.noul) if o_ans is not None and o_ans.noul is not None else 0.0
            p_term = float(t_ans.noul) if t_ans is not None and t_ans.noul is not None else 0.0

            risk_tags: list[str] = []
            # Calibrated penalty when omission or terminology errors are probable.
            adjusted = base_score
            if p_omit >= 0.65:
                risk_tags.append("decision:omission")
                adjusted -= 0.25 * p_omit
            if p_term >= 0.65:
                risk_tags.append("decision:terminology_error")
                adjusted -= 0.20 * p_term
            final_score = max(0.0, min(1.0, round(adjusted, 4)))
            verdict = self._gate.evaluate(final_score)
            if risk_tags and verdict == GateVerdict.PASS:
                verdict = GateVerdict.UNCERTAIN
            results.append((final_score, round(conf, 4), verdict, tuple(risk_tags)))
        return results

    async def score_pairs(self, pairs: list[dict[str, str]]) -> list[float]:
        if not pairs:
            self.last_confidences = []
            self.last_verdicts = []
            self.last_risk_tags = []
            return []
        batches = [pairs[i : i + self._batch_size] for i in range(0, len(pairs), self._batch_size)]
        all_rows: list[tuple[float, float, GateVerdict, tuple[str, ...]]] = []
        for batch in batches:
            all_rows.extend(await self._score_batch(batch))

        self.last_confidences = [row[1] for row in all_rows]
        self.last_verdicts = [row[2] for row in all_rows]
        self.last_risk_tags = [row[3] for row in all_rows]
        return [row[0] for row in all_rows]


def summarize_decision_risk_distribution(
    verdicts: list[GateVerdict],
) -> dict[str, Any]:
    """Summarize three-way calibrated verdicts for quality reports and telemetry."""
    counts = {v.value: 0 for v in GateVerdict}
    for v in verdicts:
        counts[v.value] += 1
    total = len(verdicts)
    return {
        "total": total,
        "counts": counts,
        "auto_pass_rate": round(counts["pass"] / total, 4) if total else 0.0,
        "uncertain_rate": round(counts["uncertain"] / total, 4) if total else 0.0,
        "reject_rate": round(counts["reject"] / total, 4) if total else 0.0,
    }


__all__ = [
    "DEFAULT_BRIER_BASE_URL",
    "DEFAULT_GEMINI_DECISION_BASE_URL",
    "DEFAULT_GEMINI_DECISION_MODEL",
    "DEFAULT_SYSTEMONE_BASE_URL",
    "DEFAULT_SYSTEMONE_MODEL",
    "DecisionBackend",
    "DecisionQERunner",
    "summarize_decision_risk_distribution",
]
