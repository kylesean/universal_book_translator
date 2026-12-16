"""Unit tests for v2 DecisionQERunner (Gemini Decision 2 / SystemOne / Brier Logprob)."""

from __future__ import annotations

from typing import Any

import pytest

from ubt.core.decision.models import GateVerdict
from ubt.core.qe.decision_judge import (
    DEFAULT_GEMINI_DECISION_MODEL,
    DecisionQERunner,
    summarize_decision_risk_distribution,
)
from ubt.core.qe.heuristic import HeuristicQERunner
from ubt.core.qe.llm_judge import TieredQERunner

pytestmark = pytest.mark.fast


@pytest.mark.asyncio
async def test_gemini_decision_2_wire_contract_and_mqm_scoring() -> None:
    captured: list[tuple[str, dict[str, str], dict[str, Any]]] = []

    async def fake_post(
        url: str, headers: dict[str, str], payload: dict[str, Any]
    ) -> dict[str, Any]:
        captured.append((url, headers, payload))
        return {
            "answers": {
                "q:0:quality": {
                    "type": "score",
                    "score": 2.91,
                    "confidence": 0.94,
                    "probabilities": {"0": 0.0, "1": 0.02, "2": 0.05, "3": 0.93},
                },
                "q:0:omission": {"type": "noul", "noul": 0.04, "confidence": 0.96},
                "q:0:term_error": {"type": "noul", "noul": 0.05, "confidence": 0.95},
                "q:1:quality": {
                    "type": "score",
                    "score": 1.2,
                    "confidence": 0.88,
                    "probabilities": {"0": 0.1, "1": 0.65, "2": 0.2, "3": 0.05},
                },
                "q:1:omission": {"type": "noul", "noul": 0.85, "confidence": 0.85},
                "q:1:term_error": {"type": "noul", "noul": 0.72, "confidence": 0.72},
            },
            "usage": {"total_tokens": 312, "total_input_tokens": 312, "total_output_tokens": 0},
        }

    runner = DecisionQERunner(
        backend="gemini_decision",
        api_key="test-key",
        post_fn=fake_post,
    )
    scores = await runner.score_pairs(
        [
            {"src": "Hello world.", "mt": "你好，世界。"},
            {"src": "Entropy increases in isolated systems.", "mt": "熵增。"},
        ]
    )

    assert len(captured) == 1
    url, headers, payload = captured[0]
    assert url.endswith("/v1beta/decisions")
    assert headers["x-goog-api-key"] == "test-key"
    assert payload["model"] == DEFAULT_GEMINI_DECISION_MODEL == "gemini-decision-2"
    assert "input" in payload
    assert "q:0:quality" in payload["questions"]
    assert payload["questions"]["q:0:quality"]["type"] == "score"
    assert payload["questions"]["q:0:omission"]["type"] == "noul"

    assert runner.is_calibrated() is True
    assert runner.score_source() == "decision_judge:gemini_decision"
    assert scores[0] > 0.90
    assert scores[1] < 0.25
    assert runner.last_confidences == [0.94, 0.88]
    assert runner.last_verdicts == [GateVerdict.PASS, GateVerdict.REJECT]
    assert runner.last_risk_tags[0] == ()
    assert "decision:omission" in runner.last_risk_tags[1]
    assert "decision:terminology_error" in runner.last_risk_tags[1]

    summary = summarize_decision_risk_distribution(runner.last_verdicts)
    assert summary["total"] == 2
    assert summary["auto_pass_rate"] == 0.5
    assert summary["reject_rate"] == 0.5


@pytest.mark.asyncio
async def test_systemone_backend_and_tiered_integration() -> None:
    captured: list[tuple[str, dict[str, str], dict[str, Any]]] = []

    async def fake_post(
        url: str, headers: dict[str, str], payload: dict[str, Any]
    ) -> dict[str, Any]:
        captured.append((url, headers, payload))
        return {
            "id": "sysone_test_1",
            "model": payload["model"],
            "answers": {
                "q:0:quality": {"type": "score", "score": 2.7, "confidence": 0.91},
                "q:0:omission": {"type": "noul", "noul": 0.1},
                "q:0:term_error": {"type": "noul", "noul": 0.1},
            },
        }

    decision_judge = DecisionQERunner(
        backend="systemone",
        api_key="sysone-secret",
        model="opendecider-small",
        base_url="http://localhost:8080/v1",
        post_fn=fake_post,
    )
    tiered = TieredQERunner(
        heuristic=HeuristicQERunner(),
        judge=decision_judge,
        pass_sample=1.0,
    )
    scores = await tiered.score_pairs([{"src": "Gradient descent.", "mt": "梯度下降。"}])

    assert len(captured) == 1
    url, headers, payload = captured[0]
    assert url == "http://localhost:8080/v1/systemone"
    assert headers["Authorization"] == "Bearer sysone-secret"
    assert "state" in payload
    assert payload["questions"]["q:0:quality"]["type"] == "score"
    assert isinstance(payload["questions"]["q:0:quality"]["criteria"], list)
    assert scores[0] == pytest.approx(0.9, abs=0.01)


@pytest.mark.asyncio
async def test_decision_runner_degrades_gracefully_on_http_error() -> None:
    async def failing_post(
        url: str, headers: dict[str, str], payload: dict[str, Any]
    ) -> dict[str, Any]:
        raise RuntimeError("network timeout")

    runner = DecisionQERunner(backend="gemini_decision", post_fn=failing_post)
    scores = await runner.score_pairs([{"src": "A", "mt": "甲"}, {"src": "B", "mt": "乙"}])
    assert scores == [0.5, 0.5]
    assert runner.last_verdicts == [GateVerdict.UNCERTAIN, GateVerdict.UNCERTAIN]
    assert runner.last_confidences == [0.0, 0.0]
