"""Structured-Outputs LLM client with Prefix Prompt Caching for UBT v2.

Eliminates legacy regex chunk-delimiter encoding/decoding. Every translation
batch uses strict JSON Schema mapping ``block_id -> translated_text`` with a
stable cacheable system prompt prefix (book brief + style profile + glossary).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
from collections.abc import Sequence
from typing import Any, Protocol

import httpx
from pydantic import BaseModel, ConfigDict

from ubt.core.text_decode import sanitize_xml_text
from ubt.store.models import GlossaryTerm

_RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})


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


def build_cacheable_system_prefix(
    *,
    title: str,
    target_lang: str,
    profile: str,
    glossary: Sequence[GlossaryTerm],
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
    ]
    if glossary:
        lines.append("Mandatory glossary (always use exact target term when source term appears):")
        for term in sorted(glossary, key=lambda t: (t.source_term.lower(), t.source_term)):
            tag = "STRICT" if term.strict else "PREFER"
            lines.append(f"- [{tag}] {term.source_term} -> {term.target_term}")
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

    async def translate_batch(
        self,
        *,
        system_prefix: str,
        blocks: Sequence[tuple[str, str]],
        context_before: Sequence[str] = (),
        repair_feedback: dict[str, list[str]] | None = None,
    ) -> dict[str, str]:
        user_payload: dict[str, Any] = {
            "blocks": [{"block_id": bid, "source": src} for bid, src in blocks],
        }
        if context_before:
            user_payload["preceding_context"] = list(context_before)
        if repair_feedback:
            user_payload["repair_errors_to_fix"] = repair_feedback

        body: dict[str, Any] = {
            "model": self._model,
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": system_prefix},
                {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "ubt_translations",
                    "strict": True,
                    "schema": _TRANSLATION_JSON_SCHEMA,
                },
            },
        }
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        client = self._get_client()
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
        parsed = StructuredTranslationBatch.model_validate_json(content)
        return {item.block_id: sanitize_xml_text(item.text) for item in parsed.translations}


__all__ = [
    "BlockTranslationItem",
    "LlmClient",
    "MockLlmClient",
    "OpenAICompatibleClient",
    "StructuredTranslationBatch",
    "build_cacheable_system_prefix",
]
