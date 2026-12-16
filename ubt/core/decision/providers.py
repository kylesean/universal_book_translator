"""Decision Model providers: Gemini Decision 2, SystemOne (OpenDecider/Kev/GS1), and Brier Logprob.

Provides a first-class, zero-output-token decision plane parallel to the generative
``ModelRouter``:

1. :class:`GeminiDecisionProvider` — Google Gemini Decisions API
   (``POST {base_url}/decisions``, default ``gemini-decision-2``, 262k multimodal
   context, up to 1,000 batched questions per single-pass prefill).
2. :class:`SystemOneDecisionProvider` — Self-hosted / open-weight SystemOne API
   (``POST {base_url}/systemone`` — OpenDecider, Kev & Lev, BIGAI GS1, Inola Decider
   Open, Saina Helm, TypeSafe Jev).
3. :class:`BrierLogprobDecisionProvider` — Turns any local or hosted OpenAI-compatible
   chat/completion LLM (vLLM, llama.cpp, Ollama) into a calibrated decision classifier
   using ``max_tokens=1`` + ``logprobs=True`` with cyclic option rotation to cancel
   position bias (the ``brier`` calibration principle).
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
from collections.abc import Awaitable, Callable, Mapping
from typing import Any, Literal, Protocol, runtime_checkable

import httpx

from ubt.core.decision.models import (
    ChoiceQuestion,
    DecisionAnswer,
    DecisionBatchResponse,
    DecisionContext,
    DecisionQuestion,
    NoulQuestion,
    ScoreQuestion,
)

logger = logging.getLogger(__name__)

DecisionBackendName = Literal["gemini_decision", "systemone", "brier_logprob"]

DEFAULT_GEMINI_DECISION_MODEL = "gemini-decision-2"
DEFAULT_GEMINI_DECISION_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_SYSTEMONE_MODEL = "opendecider-small"
DEFAULT_SYSTEMONE_BASE_URL = "http://localhost:8080/v1"
DEFAULT_BRIER_BASE_URL = "http://localhost:8000/v1"

#: Gemini Decisions API maximum questions per single-pass request.
GEMINI_DECISION_MAX_QUESTIONS = 1000
#: Default batch size for SystemOne servers.
SYSTEMONE_MAX_QUESTIONS = 256

#: Injectable async HTTP transport for offline deterministic tests:
#: ``(url, headers, payload) -> parsed_json_dict``.
DecisionHttpPostFn = Callable[[str, dict[str, str], dict[str, Any]], Awaitable[dict[str, Any]]]


@runtime_checkable
class DecisionProvider(Protocol):
    """First-class calibrated decision model provider (single-pass, 0 output tokens)."""

    backend: str
    model: str
    supports_multimodal: bool

    async def decide_batch(
        self,
        context: DecisionContext | str,
        questions: Mapping[str, DecisionQuestion],
    ) -> DecisionBatchResponse: ...

    async def decide_bool(
        self,
        context: DecisionContext | str,
        instructions: str,
        *,
        true_criteria: str | None = None,
        false_criteria: str | None = None,
    ) -> DecisionAnswer: ...

    async def decide_choice(
        self,
        context: DecisionContext | str,
        instructions: str,
        choices: tuple[str, ...] | list[str],
        *,
        descriptions: dict[str, str] | None = None,
    ) -> DecisionAnswer: ...

    async def decide_score(
        self,
        context: DecisionContext | str,
        instructions: str,
        legend: tuple[str, ...] | list[str],
    ) -> DecisionAnswer: ...

    async def aclose(self) -> None: ...


def _coerce_context(context: DecisionContext | str) -> DecisionContext:
    return context if isinstance(context, DecisionContext) else DecisionContext(text=context)


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _parse_answer(
    qid: str,
    question: DecisionQuestion,
    raw: dict[str, Any],
) -> DecisionAnswer:
    """Normalize a Gemini Decisions or SystemOne answer payload into :class:`DecisionAnswer`."""
    raw_probs = raw.get("probabilities")
    probs: dict[str, float] = {}
    if isinstance(raw_probs, dict):
        for k, v in raw_probs.items():
            try:
                probs[str(k)] = _clamp01(float(v))
            except (TypeError, ValueError):
                continue

    if isinstance(question, NoulQuestion):
        p_yes = _clamp01(float(raw.get("noul", probs.get("true", probs.get("yes", 0.5)))))
        raw_conf = raw.get("confidence")
        conf = (
            _clamp01(float(raw_conf))
            if isinstance(raw_conf, (int, float))
            else max(p_yes, 1.0 - p_yes)
        )
        return DecisionAnswer(
            question_id=qid,
            type="noul",
            noul=p_yes,
            confidence=conf,
            probabilities=probs or {"true": p_yes, "false": round(1.0 - p_yes, 6)},
        )

    if isinstance(question, ChoiceQuestion):
        selected = raw.get("choice")
        if selected is None and probs:
            selected = max(probs.items(), key=lambda kv: kv[1])[0]
        selected_str = str(selected) if selected is not None else question.choices[0]
        raw_conf = raw.get("confidence")
        if isinstance(raw_conf, (int, float)):
            conf = _clamp01(float(raw_conf))
        elif selected_str in probs:
            conf = probs[selected_str]
        else:
            conf = 0.5
        return DecisionAnswer(
            question_id=qid,
            type="choice",
            choice=selected_str,
            confidence=conf,
            probabilities=probs,
        )

    # ScoreQuestion
    max_level = max(1, len(question.legend) - 1)
    raw_score = raw.get("score")
    if isinstance(raw_score, (int, float)):
        score_val = float(raw_score)
    elif probs:
        total_p = 0.0
        weighted = 0.0
        for idx in range(len(question.legend)):
            p = probs.get(str(idx), probs.get(question.legend[idx], 0.0))
            if p > 0.0:
                total_p += p
                weighted += p * idx
        score_val = (weighted / total_p) if total_p > 0.0 else (max_level / 2.0)
    else:
        score_val = max_level / 2.0

    norm_score = _clamp01(score_val / max_level)
    raw_conf = raw.get("confidence")
    if isinstance(raw_conf, (int, float)):
        conf = _clamp01(float(raw_conf))
    elif probs:
        conf = _clamp01(max(probs.values()))
    else:
        conf = 0.5
    return DecisionAnswer(
        question_id=qid,
        type="score",
        score=score_val,
        normalized_score=norm_score,
        confidence=conf,
        probabilities=probs,
        legend=question.legend,
    )


def _record_decision_usage(model: str, input_tokens: int) -> None:
    """Attribute decision-model input tokens (with 0 output tokens) to the run's billing sink."""
    try:
        from ubt.core.router.provider import record_external_usage

        if input_tokens > 0:
            record_external_usage(model, prompt_tokens=input_tokens, completion_tokens=0)
    except Exception:  # noqa: BLE001 - accounting never crashes decision inference
        pass


class _BaseDecisionProvider:
    """Shared convenience methods and HTTP client lifecycle for decision providers."""

    backend: str
    model: str
    supports_multimodal: bool

    def __init__(
        self,
        *,
        timeout_s: float = 30.0,
        max_concurrency: int = 8,
        post_fn: DecisionHttpPostFn | None = None,
    ) -> None:
        self._timeout_s = timeout_s
        self._sem = asyncio.Semaphore(max(1, max_concurrency))
        self._post_fn = post_fn
        self._client: httpx.AsyncClient | None = None
        self.calls_made: int = 0

    async def _post_json(
        self,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        self.calls_made += 1
        if self._post_fn is not None:
            return await self._post_fn(url, headers, payload)
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self._timeout_s)
        resp = await self._client.post(url, headers=headers, json=payload)
        resp.raise_for_status()
        data = resp.json()
        return data if isinstance(data, dict) else {}

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def decide_batch(
        self,
        context: DecisionContext | str,
        questions: Mapping[str, DecisionQuestion],
    ) -> DecisionBatchResponse:
        raise NotImplementedError

    async def decide_bool(
        self,
        context: DecisionContext | str,
        instructions: str,
        *,
        true_criteria: str | None = None,
        false_criteria: str | None = None,
    ) -> DecisionAnswer:
        resp = await self.decide_batch(
            context,
            {
                "q": NoulQuestion(
                    instructions=instructions,
                    true_criteria=true_criteria,
                    false_criteria=false_criteria,
                )
            },
        )
        return resp.answers["q"]

    async def decide_choice(
        self,
        context: DecisionContext | str,
        instructions: str,
        choices: tuple[str, ...] | list[str],
        *,
        descriptions: dict[str, str] | None = None,
    ) -> DecisionAnswer:
        resp = await self.decide_batch(
            context,
            {
                "q": ChoiceQuestion(
                    instructions=instructions,
                    choices=tuple(choices),
                    choice_descriptions=descriptions or {},
                )
            },
        )
        return resp.answers["q"]

    async def decide_score(
        self,
        context: DecisionContext | str,
        instructions: str,
        legend: tuple[str, ...] | list[str],
    ) -> DecisionAnswer:
        resp = await self.decide_batch(
            context,
            {"q": ScoreQuestion(instructions=instructions, legend=tuple(legend))},
        )
        return resp.answers["q"]


class GeminiDecisionProvider(_BaseDecisionProvider):
    """Google Gemini Decisions API provider (``POST /v1beta/decisions``, ``gemini-decision-2``).

    Evaluates up to 1,000 typed questions against a shared multimodal context in a
    single forward pass with zero output tokens. Automatically chunks batches larger
    than 1,000 questions concurrently.
    """

    backend = "gemini_decision"
    supports_multimodal = True

    def __init__(
        self,
        *,
        api_key: str = "",
        model: str = DEFAULT_GEMINI_DECISION_MODEL,
        base_url: str = DEFAULT_GEMINI_DECISION_BASE_URL,
        timeout_s: float = 30.0,
        max_concurrency: int = 8,
        post_fn: DecisionHttpPostFn | None = None,
    ) -> None:
        super().__init__(timeout_s=timeout_s, max_concurrency=max_concurrency, post_fn=post_fn)
        self._api_key = api_key
        self.model = model or DEFAULT_GEMINI_DECISION_MODEL
        self._base_url = (base_url or DEFAULT_GEMINI_DECISION_BASE_URL).rstrip("/")

    def _serialize_question(self, question: DecisionQuestion) -> dict[str, Any]:
        if isinstance(question, NoulQuestion):
            instr = question.instructions
            if question.true_criteria or question.false_criteria:
                parts = [instr]
                if question.true_criteria:
                    parts.append(f"Yes when: {question.true_criteria}")
                if question.false_criteria:
                    parts.append(f"No when: {question.false_criteria}")
                instr = " ".join(parts)
            return {"type": "noul", "instructions": instr}
        if isinstance(question, ChoiceQuestion):
            instr = question.instructions
            if question.choice_descriptions:
                desc = "; ".join(
                    f"{k}: {question.choice_descriptions[k]}"
                    for k in question.choices
                    if k in question.choice_descriptions
                )
                if desc:
                    instr = f"{instr} ({desc})"
            return {
                "type": "choice",
                "instructions": instr,
                "choices": list(question.choices),
            }
        # ScoreQuestion
        return {
            "type": "score",
            "instructions": question.instructions,
            "legend": {str(i): label for i, label in enumerate(question.legend)},
        }

    async def _run_chunk(
        self,
        ctx: DecisionContext,
        chunk: dict[str, DecisionQuestion],
    ) -> tuple[dict[str, DecisionAnswer], int]:
        url = (
            self._base_url
            if self._base_url.endswith("/decisions")
            else f"{self._base_url}/decisions"
        )
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self._api_key,
        }
        payload: dict[str, Any] = {
            "model": self.model,
            "input": ctx.to_gemini_input(),
            "questions": {k: self._serialize_question(q) for k, q in chunk.items()},
        }
        async with self._sem:
            data = await self._post_json(url, headers, payload)
        raw_answers = data.get("answers")
        answers_map = raw_answers if isinstance(raw_answers, dict) else {}
        parsed: dict[str, DecisionAnswer] = {}
        for qid, q in chunk.items():
            raw = answers_map.get(qid)
            parsed[qid] = _parse_answer(qid, q, raw if isinstance(raw, dict) else {})
        raw_usage = data.get("usage")
        usage = raw_usage if isinstance(raw_usage, dict) else {}
        input_tokens = int(usage.get("total_input_tokens") or usage.get("total_tokens") or 0)
        return parsed, input_tokens

    async def decide_batch(
        self,
        context: DecisionContext | str,
        questions: Mapping[str, DecisionQuestion],
    ) -> DecisionBatchResponse:
        if not questions:
            return DecisionBatchResponse(model=self.model, backend=self.backend, answers={})
        ctx = _coerce_context(context)
        items = list(questions.items())
        chunks = [
            dict(items[i : i + GEMINI_DECISION_MAX_QUESTIONS])
            for i in range(0, len(items), GEMINI_DECISION_MAX_QUESTIONS)
        ]
        t0 = time.monotonic()
        results = await asyncio.gather(*[self._run_chunk(ctx, c) for c in chunks])
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        merged: dict[str, DecisionAnswer] = {}
        total_in = 0
        for ans_map, in_tok in results:
            merged.update(ans_map)
            total_in += in_tok
        _record_decision_usage(self.model, total_in)
        return DecisionBatchResponse(
            model=self.model,
            backend=self.backend,
            answers=merged,
            total_input_tokens=total_in,
            total_output_tokens=0,
            latency_ms=elapsed_ms,
        )


class SystemOneDecisionProvider(_BaseDecisionProvider):
    """Open-weight / self-hosted SystemOne decision provider (``POST /v1/systemone``).

    Speaks the canonical ``/v1/systemone`` contract supported by **OpenDecider**,
    **Kev & Lev**, **BIGAI GS1**, **Inola Decider Open**, **Saina Helm**, and
    **TypeSafe Jev**.
    """

    backend = "systemone"
    supports_multimodal = True

    def __init__(
        self,
        *,
        api_key: str = "",
        model: str = DEFAULT_SYSTEMONE_MODEL,
        base_url: str = DEFAULT_SYSTEMONE_BASE_URL,
        timeout_s: float = 30.0,
        max_concurrency: int = 8,
        post_fn: DecisionHttpPostFn | None = None,
    ) -> None:
        super().__init__(timeout_s=timeout_s, max_concurrency=max_concurrency, post_fn=post_fn)
        self._api_key = api_key
        self.model = model or DEFAULT_SYSTEMONE_MODEL
        self._base_url = (base_url or DEFAULT_SYSTEMONE_BASE_URL).rstrip("/")

    def _serialize_question(self, question: DecisionQuestion) -> dict[str, Any]:
        if isinstance(question, NoulQuestion):
            q_dict: dict[str, Any] = {"type": "noul", "instructions": question.instructions}
            if question.true_criteria or question.false_criteria:
                q_dict["criteria"] = {
                    "true": question.true_criteria or "Statement holds true",
                    "false": question.false_criteria or "Statement does not hold",
                }
            return q_dict
        if isinstance(question, ChoiceQuestion):
            criteria: dict[str, str | None] = {
                c: question.choice_descriptions.get(c) for c in question.choices
            }
            return {
                "type": "choice",
                "instructions": question.instructions,
                "criteria": criteria,
            }
        # ScoreQuestion
        return {
            "type": "score",
            "instructions": question.instructions,
            "criteria": list(question.legend),
        }

    async def _run_chunk(
        self,
        ctx: DecisionContext,
        chunk: dict[str, DecisionQuestion],
    ) -> tuple[dict[str, DecisionAnswer], int]:
        url = (
            self._base_url
            if self._base_url.endswith("/systemone")
            else f"{self._base_url}/systemone"
        )
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        payload: dict[str, Any] = {
            "model": self.model,
            "state": ctx.to_systemone_state(),
            "questions": {k: self._serialize_question(q) for k, q in chunk.items()},
        }
        async with self._sem:
            data = await self._post_json(url, headers, payload)
        raw_answers = data.get("answers")
        answers_map = raw_answers if isinstance(raw_answers, dict) else {}
        parsed: dict[str, DecisionAnswer] = {}
        for qid, q in chunk.items():
            raw = answers_map.get(qid)
            parsed[qid] = _parse_answer(qid, q, raw if isinstance(raw, dict) else {})
        raw_usage = data.get("usage")
        usage = raw_usage if isinstance(raw_usage, dict) else {}
        input_tokens = int(usage.get("prompt_tokens") or usage.get("total_input_tokens") or 0)
        return parsed, input_tokens

    async def decide_batch(
        self,
        context: DecisionContext | str,
        questions: Mapping[str, DecisionQuestion],
    ) -> DecisionBatchResponse:
        if not questions:
            return DecisionBatchResponse(model=self.model, backend=self.backend, answers={})
        ctx = _coerce_context(context)
        items = list(questions.items())
        chunks = [
            dict(items[i : i + SYSTEMONE_MAX_QUESTIONS])
            for i in range(0, len(items), SYSTEMONE_MAX_QUESTIONS)
        ]
        t0 = time.monotonic()
        results = await asyncio.gather(*[self._run_chunk(ctx, c) for c in chunks])
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        merged: dict[str, DecisionAnswer] = {}
        total_in = 0
        for ans_map, in_tok in results:
            merged.update(ans_map)
            total_in += in_tok
        _record_decision_usage(self.model, total_in)
        return DecisionBatchResponse(
            model=self.model,
            backend=self.backend,
            answers=merged,
            total_input_tokens=total_in,
            total_output_tokens=0,
            latency_ms=elapsed_ms,
        )


def _softmax_logprobs(label_logprobs: dict[str, float]) -> dict[str, float]:
    """Numerically stable softmax over option log-probabilities."""
    if not label_logprobs:
        return {}
    max_lp = max(label_logprobs.values())
    exps = {k: math.exp(v - max_lp) for k, v in label_logprobs.items()}
    total = sum(exps.values())
    if total <= 0.0:
        uniform = 1.0 / len(label_logprobs)
        return dict.fromkeys(label_logprobs, uniform)
    return {k: v / total for k, v in exps.items()}


class BrierLogprobDecisionProvider(_BaseDecisionProvider):
    """Calibrated decision provider over ANY OpenAI-compatible LLM via single-token logprobs.

    Inspired by the ``brier`` calibration methodology: rather than parsing free-form
    JSON, sends ``max_tokens=1, temperature=0.0, logprobs=True, top_logprobs=20`` to
    ``{base_url}/chat/completions`` and reads calibrated probabilities directly from
    next-token logprobs. Supports cyclic option rotation (``rotations=2``) to cancel
    position bias in local Qwen/Llama/Gemma models.
    """

    backend = "brier_logprob"
    supports_multimodal = True

    def __init__(
        self,
        *,
        api_key: str = "",
        model: str = "",
        base_url: str = DEFAULT_BRIER_BASE_URL,
        rotations: int = 2,
        timeout_s: float = 30.0,
        max_concurrency: int = 8,
        post_fn: DecisionHttpPostFn | None = None,
    ) -> None:
        super().__init__(timeout_s=timeout_s, max_concurrency=max_concurrency, post_fn=post_fn)
        self._api_key = api_key
        self.model = model
        self._base_url = (base_url or DEFAULT_BRIER_BASE_URL).rstrip("/")
        self._rotations = max(1, min(4, rotations))

    def _option_specs(self, question: DecisionQuestion) -> list[tuple[str, str]]:
        """Return ``[(canonical_key, display_text), ...]`` for one question."""
        if isinstance(question, NoulQuestion):
            return [
                ("true", question.true_criteria or "Yes / True"),
                ("false", question.false_criteria or "No / False"),
            ]
        if isinstance(question, ChoiceQuestion):
            return [
                (
                    c,
                    f"{c}: {question.choice_descriptions[c]}"
                    if c in question.choice_descriptions
                    else c,
                )
                for c in question.choices
            ]
        return [(str(i), f"{i} = {lbl}") for i, lbl in enumerate(question.legend)]

    def _build_user_content(
        self,
        ctx: DecisionContext,
        question: DecisionQuestion,
        rotated_options: list[tuple[str, str]],
    ) -> str | list[dict[str, Any]]:
        letters = [chr(ord("A") + i) for i in range(len(rotated_options))]
        opt_lines = "\n".join(
            f"{letter}. {desc}" for letter, (_, desc) in zip(letters, rotated_options, strict=True)
        )
        prompt_text = (
            f"CONTEXT:\n{ctx.text}\n\n"
            f"QUESTION: {question.instructions}\n"
            f"OPTIONS:\n{opt_lines}\n\n"
            f"Respond with ONLY the single letter ({', '.join(letters)})."
        )
        if not ctx.attachments:
            return prompt_text
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt_text}]
        for att in ctx.attachments:
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{att.mime_type};base64,{att.data_b64}"},
                }
            )
        return content

    def _extract_letter_probs(
        self,
        data: dict[str, Any],
        letters: list[str],
    ) -> dict[str, float]:
        """Extract normalized probabilities for option letters from OpenAI chat logprobs."""
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            return {lt: 1.0 / len(letters) for lt in letters}
        first = choices[0] if isinstance(choices[0], dict) else {}
        lp_root = first.get("logprobs")
        content_lps = lp_root.get("content") if isinstance(lp_root, dict) else None
        top_lps: list[dict[str, Any]] = []
        if isinstance(content_lps, list) and content_lps and isinstance(content_lps[0], dict):
            raw_top = content_lps[0].get("top_logprobs")
            if isinstance(raw_top, list):
                top_lps = [t for t in raw_top if isinstance(t, dict)]

        letter_set = set(letters)
        found_lps: dict[str, float] = {}
        for entry in top_lps:
            tok = str(entry.get("token", "")).strip().upper()
            if tok in letter_set and tok not in found_lps:
                lp = entry.get("logprob")
                if isinstance(lp, (int, float)):
                    found_lps[tok] = float(lp)

        if found_lps:
            floor_lp = min(found_lps.values()) - 6.0
            full_lps = {lt: found_lps.get(lt, floor_lp) for lt in letters}
            return _softmax_logprobs(full_lps)

        # Fallback when server omits top_logprobs: read chosen single token.
        raw_msg = first.get("message")
        msg = raw_msg if isinstance(raw_msg, dict) else {}
        chosen = str(msg.get("content", "")).strip().upper()[:1]
        if chosen in letter_set:
            low = 0.05 / max(1, len(letters) - 1)
            return {lt: (0.95 if lt == chosen else low) for lt in letters}
        return {lt: 1.0 / len(letters) for lt in letters}

    async def _evaluate_one(
        self,
        ctx: DecisionContext,
        qid: str,
        question: DecisionQuestion,
    ) -> tuple[DecisionAnswer, int]:
        options = self._option_specs(question)
        n = len(options)
        rot_count = min(self._rotations, n)
        url = (
            self._base_url
            if self._base_url.endswith("/chat/completions")
            else f"{self._base_url}/chat/completions"
        )
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        accum: dict[str, float] = {k: 0.0 for k, _ in options}
        total_in = 0
        for rot in range(rot_count):
            shift = (rot * max(1, n // rot_count)) % n
            rotated = options[shift:] + options[:shift]
            letters = [chr(ord("A") + i) for i in range(n)]
            payload: dict[str, Any] = {
                "model": self.model,
                "messages": [
                    {
                        "role": "system",
                        "content": "You are a calibrated decision classifier. Output only one option letter.",
                    },
                    {
                        "role": "user",
                        "content": self._build_user_content(ctx, question, rotated),
                    },
                ],
                "max_tokens": 1,
                "temperature": 0.0,
                "logprobs": True,
                "top_logprobs": min(20, max(5, n + 4)),
            }
            async with self._sem:
                data = await self._post_json(url, headers, payload)
            raw_usage = data.get("usage")
            usage = raw_usage if isinstance(raw_usage, dict) else {}
            total_in += int(usage.get("prompt_tokens") or 0)
            letter_probs = self._extract_letter_probs(data, letters)
            for lt, (canon_key, _) in zip(letters, rotated, strict=True):
                accum[canon_key] += letter_probs.get(lt, 0.0)

        avg_probs = {k: v / rot_count for k, v in accum.items()}
        if isinstance(question, NoulQuestion):
            p_yes = _clamp01(avg_probs.get("true", 0.5))
            return (
                DecisionAnswer(
                    question_id=qid,
                    type="noul",
                    noul=p_yes,
                    confidence=max(p_yes, 1.0 - p_yes),
                    probabilities=avg_probs,
                ),
                total_in,
            )
        if isinstance(question, ChoiceQuestion):
            best_choice, best_p = max(avg_probs.items(), key=lambda kv: kv[1])
            return (
                DecisionAnswer(
                    question_id=qid,
                    type="choice",
                    choice=best_choice,
                    confidence=_clamp01(best_p),
                    probabilities=avg_probs,
                ),
                total_in,
            )
        max_level = max(1, len(question.legend) - 1)
        expected = sum(float(k) * p for k, p in avg_probs.items())
        return (
            DecisionAnswer(
                question_id=qid,
                type="score",
                score=expected,
                normalized_score=_clamp01(expected / max_level),
                confidence=_clamp01(max(avg_probs.values())),
                probabilities=avg_probs,
                legend=question.legend,
            ),
            total_in,
        )

    async def decide_batch(
        self,
        context: DecisionContext | str,
        questions: Mapping[str, DecisionQuestion],
    ) -> DecisionBatchResponse:
        if not questions:
            return DecisionBatchResponse(model=self.model, backend=self.backend, answers={})
        ctx = _coerce_context(context)
        t0 = time.monotonic()
        pairs = await asyncio.gather(
            *[self._evaluate_one(ctx, qid, q) for qid, q in questions.items()]
        )
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        answers = {ans.question_id: ans for ans, _ in pairs}
        total_in = sum(tok for _, tok in pairs)
        _record_decision_usage(self.model, total_in)
        return DecisionBatchResponse(
            model=self.model,
            backend=self.backend,
            answers=answers,
            total_input_tokens=total_in,
            total_output_tokens=0,
            latency_ms=elapsed_ms,
        )


def create_decision_provider(
    *,
    backend: DecisionBackendName,
    api_key: str = "",
    model: str | None = None,
    base_url: str | None = None,
    timeout_s: float = 30.0,
    max_concurrency: int = 8,
    post_fn: DecisionHttpPostFn | None = None,
) -> DecisionProvider:
    """Instantiate the configured Decision Model provider."""
    if backend == "gemini_decision":
        return GeminiDecisionProvider(
            api_key=api_key,
            model=model or DEFAULT_GEMINI_DECISION_MODEL,
            base_url=base_url or DEFAULT_GEMINI_DECISION_BASE_URL,
            timeout_s=timeout_s,
            max_concurrency=max_concurrency,
            post_fn=post_fn,
        )
    if backend == "systemone":
        return SystemOneDecisionProvider(
            api_key=api_key,
            model=model or DEFAULT_SYSTEMONE_MODEL,
            base_url=base_url or DEFAULT_SYSTEMONE_BASE_URL,
            timeout_s=timeout_s,
            max_concurrency=max_concurrency,
            post_fn=post_fn,
        )
    if backend == "brier_logprob":
        return BrierLogprobDecisionProvider(
            api_key=api_key,
            model=model or "",
            base_url=base_url or DEFAULT_BRIER_BASE_URL,
            timeout_s=timeout_s,
            max_concurrency=max_concurrency,
            post_fn=post_fn,
        )
    raise ValueError(f"Unsupported decision backend: {backend!r}")


__all__ = [
    "BrierLogprobDecisionProvider",
    "DEFAULT_BRIER_BASE_URL",
    "DEFAULT_GEMINI_DECISION_BASE_URL",
    "DEFAULT_GEMINI_DECISION_MODEL",
    "DEFAULT_SYSTEMONE_BASE_URL",
    "DEFAULT_SYSTEMONE_MODEL",
    "DecisionBackendName",
    "DecisionHttpPostFn",
    "DecisionProvider",
    "GEMINI_DECISION_MAX_QUESTIONS",
    "GeminiDecisionProvider",
    "SYSTEMONE_MAX_QUESTIONS",
    "SystemOneDecisionProvider",
    "create_decision_provider",
]
