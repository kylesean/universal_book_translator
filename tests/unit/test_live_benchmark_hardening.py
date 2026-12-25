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

pytestmark = pytest.mark.fast


def test_sanitize_source_for_llm_collapses_toc_dot_leaders() -> None:
    raw = "A.1 Setup . . . . . . . . . . . . . . . . . . . . 21"
    cleaned = _sanitize_source_for_llm(raw)
    assert "..." in cleaned
    assert ". . . . ." not in cleaned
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


def test_babeldoc_matcher_placeholder_tail_composite_and_cursor() -> None:
    from ubt.ir import Document, ParagraphPayload, Section
    from ubt.render.facsimile.matcher import (
        UbtTranslationIndex,
        reconcile_babeldoc_placeholders,
    )

    # Leading `<b1>` bullet is placed at start, and unmatched inline `<b2>` is NOT dumped at tail
    rec = reconcile_babeldoc_placeholders(
        "<b1>Scaling properties with 7x<b2>pre-training speedups.",
        "• 扩展特性实现 7 倍以上预训练加速。",
    )
    assert rec.startswith("<b1> ")
    assert not rec.endswith("<b1>")
    assert "<b2>" not in rec

    # Formula-interrupted composite paragraph (2 UBT blocks merged by BabelDOC) + hyphen diff
    doc = Document(
        doc_id="pdf_moe",
        source_format="pdf",
        source_sha256="c" * 64,
        source_lang="en",
        title="Switch",
        sections=(Section(section_id="sec_0000", title="Method", level=1, order=0),),
        blocks=(
            Block(
                block_id="b1",
                section_id="sec_0000",
                order=0,
                payload=ParagraphPayload(
                    text=(
                        "Mixture of Expert Routing. Shazeer et al. (2017) proposed a natural language "
                        "Mixtureof-Experts (MoE) layer which takes as an input a token representation x "
                        "and routes this to top-k experts."
                    )
                ),
            ),
            Block(
                block_id="b2",
                section_id="sec_0000",
                order=1,
                payload=ParagraphPayload(
                    text=(
                        "The router variable Wr produces logits h(x) which are normalized via a softmax "
                        "distribution over the available N experts at that layer."
                    )
                ),
            ),
            Block(
                block_id="b3",
                section_id="sec_0000",
                order=2,
                payload=ParagraphPayload(
                    text=(
                        "First sentence introduces the sparse model clearly. "
                        "Second sentence explains distillation into small dense models. "
                        "Third sentence summarizes our core contributions below."
                    )
                ),
            ),
        ),
    )
    tmap = {
        "b1": "专家混合路由提出了一种自然语言专家混合层并路由至前 k 个专家。",
        "b2": "路由器变量生成对数几率并通过 softmax 分布进行归一化。",
        "b3": "第一句清晰介绍稀疏模型。第二句解释向小型密集模型的蒸馏。第三句总结核心贡献。",
    }
    idx = UbtTranslationIndex(doc, tmap)
    merged = idx.lookup(
        "Mixture of Expert Routing. Shazeer et al. (2017) proposed a natural language "
        "Mixture-of-Experts (MoE) layer which takes as an input a token representation<b1>"
        "and routes this to top-<b2>experts. The router variable <b3>produces logits <b4>"
        "which are normalized via a softmax distribution over the available <b5>experts at that layer."
    )
    assert "专家混合路由" in merged
    assert "路由器变量" in merged
    assert "<b5>" not in merged

    # Cross-page sequential sub-block slices must never duplicate the boundary sentence
    p1 = idx.lookup(
        "First sentence introduces the sparse model clearly. Second sentence explains distillation"
    )
    p2 = idx.lookup(
        "into small dense models. Third sentence summarizes our core contributions below."
    )
    assert "第一句" in p1
    assert "第三句" in p2
    assert not ("第二句" in p1 and "第二句" in p2)


def test_book_memory_digest_cap_roman_footer_and_dense_clustering() -> None:
    import time

    import pymupdf

    from ubt.engine.book_memory import _select_digest_sections
    from ubt.formats.pdf.codec import _is_running_header_or_footer
    from ubt.formats.pdf.figure_cropper import _cluster_primitives
    from ubt.ir import Document, ParagraphPayload, Section

    sections = tuple(
        Section(section_id=f"sec_{i:04d}", title=f"Sec {i}", level=1 if i % 10 == 0 else 2, order=i)
        for i in range(150)
    )
    doc = Document(
        doc_id="big",
        source_format="pdf",
        source_sha256="d" * 64,
        title="Big Book",
        sections=sections,
        blocks=(
            Block(
                block_id="b0",
                section_id="sec_0000",
                order=0,
                payload=ParagraphPayload(text="Intro"),
            ),
        ),
    )
    picked = _select_digest_sections(doc)
    assert len(picked) <= 24
    assert len(picked) == 15  # preferred the 15 top-level chapters

    assert _is_running_header_or_footer(
        "ii", (290.0, 790.0, 305.0, 805.0), crop_y0=0.0, page_h=842.0
    )
    assert not _is_running_header_or_footer(
        "ii", (72.0, 400.0, 90.0, 415.0), crop_y0=0.0, page_h=842.0
    )

    prims = [
        (pymupdf.Rect(100 + (i % 50), 100 + (i // 50), 102 + (i % 50), 102 + (i // 50)), 1)
        for i in range(2500)
    ]
    t0 = time.perf_counter()
    clusters = _cluster_primitives(prims, pad=16.0)
    assert len(clusters) == 1
    assert time.perf_counter() - t0 < 0.25
