"""Structured-Outputs LLM client with Prefix Prompt Caching for UBT v2.

Eliminates legacy regex chunk-delimiter encoding/decoding. Every translation
batch uses strict JSON Schema mapping ``block_id -> translated_text`` with a
stable cacheable system prompt prefix (book brief + style profile + glossary).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import re
import threading
import time
from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple, Protocol

import httpx
from pydantic import BaseModel, ConfigDict

from ubt.core.text_decode import sanitize_xml_text
from ubt.core.toc import format_toc_multiline
from ubt.store.models import BookMemoryRecord, GlossaryTerm

_RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*\n(.*?)\n```", re.DOTALL | re.IGNORECASE)


def _sanitize_source_for_llm(text: str) -> str:
    """Collapse pathological TOC dot/underscore leaders and restore ``\\n`` between merged TOC entries."""
    return format_toc_multiline(text)


class BlockTranslationItem(BaseModel):
    model_config = ConfigDict(frozen=True)

    block_id: str
    text: str


class StructuredTranslationBatch(BaseModel):
    model_config = ConfigDict(frozen=True)

    translations: list[BlockTranslationItem]


_TRANSLATION_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "translations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "block_id": {"type": "string"},
                    "text": {"type": "string"},
                },
                "required": ["block_id", "text"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["translations"],
    "additionalProperties": False,
}


_BOOK_MEMORY_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "book_summary": {"type": "string"},
        "style_guide": {"type": "string"},
        "chapters": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "section_id": {"type": "string"},
                    "summary": {"type": "string"},
                    "key_terms": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["section_id", "summary", "key_terms"],
                "additionalProperties": False,
            },
        },
        "entities": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "source": {"type": "string"},
                    "target": {"type": "string"},
                    "category": {
                        "type": "string",
                        "enum": ["term", "person", "place", "org", "concept", "symbol"],
                    },
                    "notes": {"type": "string"},
                },
                "required": ["source", "target", "category", "notes"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["book_summary", "style_guide", "chapters", "entities"],
    "additionalProperties": False,
}

_QE_CRITIQUE_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "score": {"type": "number"},
        "summary": {"type": "string"},
        "error_spans": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "category": {
                        "type": "string",
                        "enum": [
                            "omission",
                            "mistranslation",
                            "hallucination",
                            "terminology",
                            "untranslate",
                            "fluency",
                        ],
                    },
                    "severity": {"type": "string", "enum": ["minor", "major", "critical"]},
                    "note": {"type": "string"},
                },
                "required": ["text", "category", "severity", "note"],
                "additionalProperties": False,
            },
        },
        "revised_translation": {"type": "string"},
    },
    "required": ["score", "summary", "error_spans", "revised_translation"],
    "additionalProperties": False,
}


def build_cacheable_system_prefix(
    *,
    title: str,
    target_lang: str,
    profile: str,
    glossary: Sequence[GlossaryTerm],
    book_memory: BookMemoryRecord | None = None,
) -> str:
    """Build a deterministic, stable system prompt prefix optimized for Prompt Caching."""
    lines = [
        f"You are an expert book translator translating into {target_lang}.",
        f"Book title: {title}",
        f"Style profile: {profile}",
        "Rules:",
        "1. Preserve every inline math expression ($...$), display math ($$...$$), inline code (`...`), citation ([1]), and footnote reference ([^1]) verbatim.",
        "2. Preserve Markdown pipe-table row and column counts exactly.",
        '3. Return ONLY valid JSON matching the schema {"translations": [{"block_id": "...", "text": "..."}]}.',
        "4. Translate ONLY items in `blocks` 1-to-1 by exact `block_id` — NEVER translate `preceding_context` (read-only reference) and NEVER shift or copy another block's text into a different `block_id`.",
        "5. Escape backslashes properly inside JSON strings (e.g. `\\\\text{...}`, `\\\\omega`, `\\\\beta`).",
        "6. If a source block contains opaque layout placeholders like `<b1>`, `<b2>`, or `{v0}`, preserve every placeholder token verbatim in its grammatically natural position in the translation.",
        "7. Preserve explicit line breaks (`\\n`) in multi-line Table of Contents blocks 1-to-1 (one entry per line; never merge entries onto a single line).",
    ]
    if book_memory is not None:
        if book_memory.book_summary.strip():
            lines.append(f"Book brief: {book_memory.book_summary.strip()}")
        if book_memory.style_guide.strip():
            lines.append(f"Style guide: {book_memory.style_guide.strip()}")
    glossary_keys: set[str] = set()
    if glossary:
        lines.append("Mandatory glossary (always use exact target term when source term appears):")
        for term in sorted(glossary, key=lambda t: (t.source_term.lower(), t.source_term)):
            glossary_keys.add(term.source_term.strip().lower())
            tag = "STRICT" if term.strict else "PREFER"
            lines.append(f"- [{tag}] {term.source_term} -> {term.target_term}")
    if book_memory is not None and book_memory.entities:
        ledger_entries = [
            e
            for e in sorted(
                book_memory.entities,
                key=lambda item: (-int(item.locked), item.source.lower(), item.source),
            )
            if e.source.strip()
            and e.target.strip()
            and e.source.strip().lower() not in glossary_keys
        ][:60]
        if ledger_entries:
            lines.append(
                "Shared book entity & terminology ledger (use consistently across all chapters):"
            )
            for ent in ledger_entries:
                note_suffix = f" ({ent.notes.strip()})" if ent.notes.strip() else ""
                lines.append(f"- [{ent.category}] {ent.source} -> {ent.target}{note_suffix}")
    return "\n".join(lines)


class LlmClient(Protocol):
    """Protocol for structured batch translation backends."""

    async def translate_batch(
        self,
        *,
        system_prefix: str,
        blocks: Sequence[tuple[str, str]],
        context_before: Sequence[str] = (),
        repair_feedback: dict[str, list[str]] | None = None,
    ) -> dict[str, str]: ...


class BookMemoryAnalyzer(Protocol):
    """Optional protocol for pre-translation whole-book memory extraction."""

    async def analyze_book_memory(
        self,
        *,
        target_lang: str,
        profile: str,
        digest: dict[str, Any],
    ) -> dict[str, Any]: ...


class QeCritiqueClient(Protocol):
    """Optional protocol for MQM translation quality critique & targeted revision."""

    async def critique_and_revise_block(
        self,
        *,
        source_text: str,
        translated_text: str,
        target_lang: str,
        profile: str,
        book_summary: str = "",
        style_guide: str = "",
        glossary_hints: Sequence[str] = (),
        known_issues: Sequence[str] = (),
    ) -> dict[str, Any]: ...


class MockLlmClient:
    """Deterministic zero-network mock LLM for dry-runs and unit tests."""

    def __init__(self, target_lang: str = "zh") -> None:
        self._target_lang = target_lang

    async def translate_batch(
        self,
        *,
        system_prefix: str,
        blocks: Sequence[tuple[str, str]],
        context_before: Sequence[str] = (),
        repair_feedback: dict[str, list[str]] | None = None,
    ) -> dict[str, str]:
        del system_prefix, context_before, repair_feedback
        prefix = (
            "译文：" if self._target_lang.lower().startswith("zh") else f"[{self._target_lang}] "
        )
        out: dict[str, str] = {}
        for bid, text in blocks:
            if text.lstrip().startswith("|"):
                out[bid] = text
            else:
                out[bid] = f"{prefix}{text}"
        return out

    async def analyze_book_memory(
        self,
        *,
        target_lang: str,
        profile: str,
        digest: dict[str, Any],
    ) -> dict[str, Any]:
        title = str(digest.get("title") or "Untitled")
        raw_sections = digest.get("sections") or []
        raw_candidates = digest.get("candidate_terms") or []
        is_zh = target_lang.lower().startswith("zh")
        chapters: list[dict[str, Any]] = []
        for sec in raw_sections:
            if not isinstance(sec, dict):
                continue
            sid = str(sec.get("section_id") or "")
            stitle = str(sec.get("title") or sid)
            terms = [str(t) for t in (sec.get("key_terms") or []) if str(t).strip()][:5]
            chapters.append(
                {
                    "section_id": sid,
                    "summary": (
                        f"章节《{stitle}》概述核心概念与论证。"
                        if is_zh
                        else f"Section '{stitle}' develops its core concepts and arguments."
                    ),
                    "key_terms": terms,
                }
            )
        entities: list[dict[str, Any]] = []
        for cand in raw_candidates[:20]:
            term = str(cand).strip()
            if not term:
                continue
            entities.append(
                {
                    "source": term,
                    "target": f"术语[{term}]" if is_zh else term,
                    "category": "symbol" if term.isupper() else "term",
                    "notes": "mock pre-scan",
                }
            )
        return {
            "book_summary": (
                f"《{title}》全书摘要（{len(chapters)} 个章节，风格：{profile}）。"
                if is_zh
                else f"Summary of '{title}' ({len(chapters)} sections, profile: {profile})."
            ),
            "style_guide": (
                f"保持{profile}领域术语统一，公式与代码原样保留。"
                if is_zh
                else f"Keep {profile} terminology consistent; preserve math and code verbatim."
            ),
            "chapters": chapters,
            "entities": entities,
        }

    async def critique_and_revise_block(
        self,
        *,
        source_text: str,
        translated_text: str,
        target_lang: str,
        profile: str,
        book_summary: str = "",
        style_guide: str = "",
        glossary_hints: Sequence[str] = (),
        known_issues: Sequence[str] = (),
    ) -> dict[str, Any]:
        del profile, book_summary, style_guide, glossary_hints
        is_zh = target_lang.lower().startswith("zh")
        spans: list[dict[str, Any]] = []
        base_score = 0.92
        if known_issues:
            base_score = 0.68
            snippet = translated_text.strip()[:24]
            if snippet:
                spans.append(
                    {
                        "text": snippet,
                        "category": "mistranslation",
                        "severity": "major",
                        "note": known_issues[0][:120],
                    }
                )
        revised = (
            translated_text.strip()
            if translated_text.strip()
            else (f"译文：{source_text}" if is_zh else f"[{target_lang}] {source_text}")
        )
        return {
            "score": base_score,
            "summary": (
                f"演练模式 MQM 评审（{len(known_issues)} 项已知告警）。"
                if is_zh
                else f"Dry-run MQM critique ({len(known_issues)} known issue(s))."
            ),
            "error_spans": spans,
            "revised_translation": revised,
        }


class LlmUsageDelta(NamedTuple):
    """Drained real LLM token & prompt-cache usage delta since the last flush."""

    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int
    llm_requests: int
    elapsed_ms: int


def _extract_usage(data: Mapping[str, Any] | dict[str, Any]) -> tuple[int, int, int]:
    """Extract ``(prompt_tokens, completion_tokens, cached_tokens)`` across OpenAI/DeepSeek/llama.cpp."""
    usage = data.get("usage")
    prompt_tokens = 0
    completion_tokens = 0
    cached_tokens = 0
    if isinstance(usage, dict):
        prompt_tokens = max(0, int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0))
        completion_tokens = max(
            0, int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
        )
        details = usage.get("prompt_tokens_details")
        if isinstance(details, dict) and details.get("cached_tokens") is not None:
            cached_tokens = max(0, int(details.get("cached_tokens") or 0))
        elif usage.get("cache_read_input_tokens") is not None:
            cached_tokens = max(0, int(usage.get("cache_read_input_tokens") or 0))
        elif usage.get("prompt_cache_hit_tokens") is not None:
            cached_tokens = max(0, int(usage.get("prompt_cache_hit_tokens") or 0))
    if cached_tokens == 0:
        timings = data.get("timings")
        if isinstance(timings, dict) and timings.get("cache_n") is not None:
            cached_tokens = max(0, int(timings.get("cache_n") or 0))
    if prompt_tokens > 0 and cached_tokens > prompt_tokens:
        cached_tokens = prompt_tokens
    return prompt_tokens, completion_tokens, cached_tokens


class OpenAICompatibleClient:
    """Async OpenAI-compatible structured-outputs client with connection pooling & fallback."""

    def __init__(
        self,
        *,
        model: str,
        api_base: str = "https://api.openai.com/v1",
        api_key: str = "",
        timeout_s: float = 120.0,
    ) -> None:
        self._model = model
        self._api_base = api_base.rstrip("/")
        self._api_key = api_key
        self._timeout_s = timeout_s
        self._client: httpx.AsyncClient | None = None
        self._client_loop: asyncio.AbstractEventLoop | None = None
        self._usage_lock = threading.Lock()
        self._prompt_tokens = 0
        self._completion_tokens = 0
        self._cached_tokens = 0
        self._llm_requests = 0
        self._elapsed_ms = 0

    def drain_usage(self) -> LlmUsageDelta:
        """Atomically read and reset accumulated real LLM usage counters."""
        with self._usage_lock:
            delta = LlmUsageDelta(
                prompt_tokens=self._prompt_tokens,
                completion_tokens=self._completion_tokens,
                cached_tokens=self._cached_tokens,
                llm_requests=self._llm_requests,
                elapsed_ms=self._elapsed_ms,
            )
            self._prompt_tokens = 0
            self._completion_tokens = 0
            self._cached_tokens = 0
            self._llm_requests = 0
            self._elapsed_ms = 0
            return delta

    def _get_client(self) -> httpx.AsyncClient:
        loop = asyncio.get_running_loop()
        if (
            self._client is None
            or self._client.is_closed
            or (self._client_loop is not None and self._client_loop is not loop)
        ):
            self._client = httpx.AsyncClient(
                timeout=self._timeout_s,
                trust_env=False,
                limits=httpx.Limits(max_connections=32, max_keepalive_connections=16),
            )
            self._client_loop = loop
        return self._client

    async def aclose(self) -> None:
        """Close the pooled HTTP client cleanly."""
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
        self._client = None
        self._client_loop = None

    async def __aenter__(self) -> OpenAICompatibleClient:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    async def _post_structured_json(
        self,
        *,
        system_content: str,
        user_payload: dict[str, Any],
        schema_name: str,
        schema: dict[str, Any],
        temperature: float = 0.2,
        max_tokens: int | None = None,
    ) -> str:
        body: dict[str, Any] = {
            "model": self._model,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system_content},
                {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": schema_name,
                    "strict": True,
                    "schema": schema,
                },
            },
        }
        if max_tokens is not None and max_tokens > 0:
            body["max_tokens"] = int(max_tokens)
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        client = self._get_client()
        t0 = time.monotonic()
        last_exc: Exception | None = None
        data: dict[str, Any] | None = None
        for attempt in range(4):
            try:
                resp = await client.post(
                    f"{self._api_base}/chat/completions", headers=headers, json=body
                )
                if resp.status_code == 400 and "response_format" in body:
                    if body["response_format"].get("type") == "json_schema":
                        body["response_format"] = {"type": "json_object"}
                        resp = await client.post(
                            f"{self._api_base}/chat/completions", headers=headers, json=body
                        )
                    if (
                        resp.status_code == 400
                        and body["response_format"].get("type") == "json_object"
                    ):
                        body.pop("response_format", None)
                        resp = await client.post(
                            f"{self._api_base}/chat/completions", headers=headers, json=body
                        )
                if resp.status_code in _RETRYABLE_STATUS_CODES and attempt < 3:
                    retry_after = resp.headers.get("retry-after", "").strip()
                    delay = min(8.0, 0.5 * (2**attempt))
                    if retry_after:
                        with contextlib.suppress(ValueError):
                            delay = max(0.0, float(retry_after))
                    await asyncio.sleep(min(delay, 30.0))
                    continue
                resp.raise_for_status()
                data = resp.json()
                break
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_exc = exc
                if attempt < 3:
                    await asyncio.sleep(min(8.0, 0.5 * (2**attempt)))
                    continue
                raise
        if data is None:
            raise RuntimeError(f"LLM request failed after retries: {last_exc}")

        elapsed_ms = max(1, int((time.monotonic() - t0) * 1000))
        p_tok, c_tok, cache_tok = _extract_usage(data)
        with self._usage_lock:
            self._prompt_tokens += p_tok
            self._completion_tokens += c_tok
            self._cached_tokens += cache_tok
            self._llm_requests += 1
            self._elapsed_ms += elapsed_ms

        choices = data.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise RuntimeError("LLM response missing valid 'choices' entry")
        choice = choices[0]
        finish_reason = str(choice.get("finish_reason") or "")
        if finish_reason == "length":
            raise RuntimeError("LLM response truncated (finish_reason='length')")
        if finish_reason == "content_filter":
            raise RuntimeError("LLM response blocked by content filter")
        msg = choice.get("message")
        raw_content = msg.get("content") if isinstance(msg, dict) else None
        if not isinstance(raw_content, str) or not raw_content.strip():
            raise RuntimeError("LLM response returned empty message content")
        content = raw_content.strip()
        if content.startswith("```"):
            lines = content.splitlines()
            if len(lines) >= 2 and lines[-1].strip().startswith("```"):
                content = "\n".join(lines[1:-1]).strip()
        elif not content.startswith("{"):
            fence_match = _FENCED_JSON_RE.search(content)
            if fence_match:
                content = fence_match.group(1).strip()
        return content

    async def translate_batch(
        self,
        *,
        system_prefix: str,
        blocks: Sequence[tuple[str, str]],
        context_before: Sequence[str] = (),
        repair_feedback: dict[str, list[str]] | None = None,
    ) -> dict[str, str]:
        sanitized_blocks = [(bid, _sanitize_source_for_llm(src)) for bid, src in blocks]
        user_payload: dict[str, Any] = {
            "blocks": [{"block_id": bid, "source": src} for bid, src in sanitized_blocks],
        }
        if context_before:
            user_payload["preceding_context"] = list(context_before)
        if repair_feedback:
            user_payload["repair_errors_to_fix"] = repair_feedback

        total_src_chars = sum(len(src) for _, src in sanitized_blocks)
        dynamic_max_tokens = min(
            8192, max(1024, int(total_src_chars * 1.8) + 256 + len(sanitized_blocks) * 48)
        )
        content = await self._post_structured_json(
            system_content=system_prefix,
            user_payload=user_payload,
            schema_name="ubt_translations",
            schema=_TRANSLATION_JSON_SCHEMA,
            temperature=0.2,
            max_tokens=dynamic_max_tokens,
        )
        parsed = StructuredTranslationBatch.model_validate_json(content)
        return {item.block_id: sanitize_xml_text(item.text) for item in parsed.translations}

    async def analyze_book_memory(
        self,
        *,
        target_lang: str,
        profile: str,
        digest: dict[str, Any],
    ) -> dict[str, Any]:
        """Run a single pre-translation whole-book scan producing summaries and entity ledger."""
        system_prompt = (
            f"You are a senior book translation editor preparing a pre-translation brief for {target_lang}.\n"
            f"Style profile: {profile}\n"
            "Given a structural digest of the book (title, chapter excerpts, and recurring term candidates), "
            "produce:\n"
            "1. `book_summary`: concise 2-4 sentence overview of the book's domain, thesis/plot, and audience in the target language.\n"
            "2. `style_guide`: concise register, tone, and formatting conventions for consistent translation.\n"
            "3. `chapters`: one entry per `section_id` from the digest with a 1-2 sentence summary in the target language and up to 5 key_terms.\n"
            "4. `entities`: up to 40 key domain terms, characters, places, organizations, or concepts with canonical `target` translations in the target language, `category`, and brief disambiguation `notes`.\n"
            "Return ONLY valid JSON matching the required schema."
        )
        content = await self._post_structured_json(
            system_content=system_prompt,
            user_payload=digest,
            schema_name="ubt_book_memory",
            schema=_BOOK_MEMORY_JSON_SCHEMA,
            temperature=0.1,
            max_tokens=4096,
        )
        parsed = json.loads(content)
        if not isinstance(parsed, dict):
            raise RuntimeError("Book memory response was not a JSON object")
        return parsed

    async def critique_and_revise_block(
        self,
        *,
        source_text: str,
        translated_text: str,
        target_lang: str,
        profile: str,
        book_summary: str = "",
        style_guide: str = "",
        glossary_hints: Sequence[str] = (),
        known_issues: Sequence[str] = (),
    ) -> dict[str, Any]:
        """Run MQM-style semantic critique + error-span localization + editorial revision."""
        system_prompt = (
            f"You are a senior publishing-house MQM translation quality reviewer for {target_lang}.\n"
            f"Style profile: {profile}\n"
            "Evaluate the candidate translation against the source text and return ONLY valid JSON:\n"
            "1. `score`: quality score in [0.0, 1.0] (1.0 = publication-perfect, <0.72 = high risk).\n"
            "2. `summary`: 1-2 concise sentences summarizing key semantic/terminology findings in the target language.\n"
            "3. `error_spans`: exact verbatim substrings from `translated_text` that contain defects "
            "(omission, mistranslation, hallucination, terminology, untranslate, fluency) with severity & brief note.\n"
            "4. `revised_translation`: improved publication-grade translation preserving all math (`$...$`), "
            "opaque layout placeholders (`<b1>`, `<b2>`, `{v0}`), explicit `\\n` line breaks in TOC blocks, "
            "inline code, numbers, citations, and domain terminology verbatim (e.g. keep ML terms like `Token` as `Token`/词元, never 令牌; keep method names like `Switch` accurate)."
        )
        sanitized_src = _sanitize_source_for_llm(source_text)
        payload: dict[str, Any] = {
            "source_text": sanitized_src,
            "translated_text": translated_text,
        }
        if book_summary.strip():
            payload["book_summary"] = book_summary.strip()
        if style_guide.strip():
            payload["style_guide"] = style_guide.strip()
        if glossary_hints:
            payload["mandatory_terms"] = list(glossary_hints)[:25]
        if known_issues:
            payload["detected_issues"] = list(known_issues)[:10]

        # Generous 4096-token floor so reasoning/thinking strong models (e.g. bonsai25-27b,
        # deepseek-reasoner) have ample room for internal CoT + structured JSON output.
        max_tok = min(8192, max(4096, int(len(sanitized_src) * 2.5) + 2048))
        content = await self._post_structured_json(
            system_content=system_prompt,
            user_payload=payload,
            schema_name="ubt_qe_critique",
            schema=_QE_CRITIQUE_JSON_SCHEMA,
            temperature=0.1,
            max_tokens=max_tok,
        )
        parsed = json.loads(content)
        if not isinstance(parsed, dict):
            raise RuntimeError("QE critique response was not a JSON object")
        return parsed


__all__ = [
    "BlockTranslationItem",
    "BookMemoryAnalyzer",
    "LlmClient",
    "MockLlmClient",
    "OpenAICompatibleClient",
    "QeCritiqueClient",
    "StructuredTranslationBatch",
    "build_cacheable_system_prefix",
]
