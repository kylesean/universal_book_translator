"""Regression tests for production issues uncovered during 13-PDF gemma4-e4b live validation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from ubt.engine.llm import OpenAICompatibleClient, _sanitize_source_for_llm
from ubt.engine.session import _is_safe_for_tm
from ubt.formats.pdf import PdfCodec
from ubt.formats.registry import resolve_format
from ubt.gates.invariants import check_completeness_and_language
from ubt.ir import Block, HeadingPayload


def test_sanitize_source_for_llm_collapses_toc_dot_leaders() -> None:
    raw = "A.1 Setup . . . . . . . . . . . . . . . . . . . . 21"
    cleaned = _sanitize_source_for_llm(raw)
    assert cleaned == "A.1 Setup  ... 21" or "..." in cleaned
    assert len(cleaned) < len(raw)
    # Normal prose with ellipsis stays intact
    normal = "We test models... and measure latency."
    assert _sanitize_source_for_llm(normal) == normal


@pytest.mark.asyncio
async def test_translate_batch_sets_bounded_max_tokens_and_sanitizes_dots(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    async def fake_post(
        self: OpenAICompatibleClient,
        *,
        system_content: str,
        user_payload: dict[str, Any],
        schema_name: str,
        schema: dict[str, Any],
        temperature: float = 0.2,
        max_tokens: int | None = None,
    ) -> str:
        del self, system_content, schema_name, schema, temperature
        captured["payload"] = user_payload
        captured["max_tokens"] = max_tokens
        return '{"translations":[{"block_id":"b0","text":"A.1 设置 ... 21"}]}'

    monkeypatch.setattr(OpenAICompatibleClient, "_post_structured_json", fake_post)
    client = OpenAICompatibleClient(
        api_base="http://127.0.0.1:9090/v1",
        model="gemma4-e4b",
        api_key="test",
    )
    res = await client.translate_batch(
        system_prefix="sys",
        blocks=[("b0", "A.1 Setup . . . . . . . . . . . . . . . 21")],
    )
    assert res == {"b0": "A.1 设置 ... 21"}
    assert captured["max_tokens"] is not None
    assert 1024 <= captured["max_tokens"] <= 8192
    assert ". . . . . ." not in captured["payload"]["blocks"][0]["source"]


def test_short_block_length_explosion_gate_and_tm_guard() -> None:
    blk = Block(
        block_id="b00006",
        kind="heading",
        order=0,
        source_text="Abstract",
        section_id="s0",
        payload=HeadingPayload(level=2, text="Abstract"),
    )
    # Normal short translation passes both gate and TM guard
    ok_findings = check_completeness_and_language(blk, "摘要", target_lang="zh")
    assert not [f for f in ok_findings if not f.passed]
    assert _is_safe_for_tm("Abstract", "摘要", "zh")

    # Misaligned 450-char paragraph mapped onto "Abstract" fails gate and is blocked from TM
    bloated = "准确的文档布局分析由于异构文档布局元素之间复杂的耦合" * 18
    bad_findings = check_completeness_and_language(blk, bloated, target_lang="zh")
    assert any(not f.passed and "explosion" in f.message for f in bad_findings)
    assert not _is_safe_for_tm("Abstract", bloated, "zh")


def test_resolve_format_sniffs_extensionless_pdf(tmp_path: Path) -> None:
    pdf_no_ext = tmp_path / "2506.08872"
    pdf_no_ext.write_bytes(b"%PDF-1.4\n%fake\n")
    codec = resolve_format(pdf_no_ext)
    assert isinstance(codec, PdfCodec)
