"""Milestone A tests: TOC multiline restoration, type-aware WorkUnit packing, 3-tier LLM cascade, and Typst #outline."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from ubt.core.toc import format_toc_multiline, is_toc_block
from ubt.engine.cascade import select_cascade_candidates
from ubt.engine.config import Settings
from ubt.engine.llm import MockLlmClient
from ubt.engine.planner import classify_block_bucket, plan_work_units
from ubt.engine.session import TranslationEngine
from ubt.ir import (
    BlobStore,
    Block,
    Document,
    ExportOptions,
    HeadingPayload,
    ParagraphPayload,
    Section,
    TablePayload,
)
from ubt.render.typst.compiler import build_typst_source
from ubt.store.models import BlockRecord, QeScoreRecord

pytestmark = pytest.mark.fast


def test_toc_detection_and_multiline_restoration() -> None:
    sub_toc = (
        "2.1 Simplifying Sparse Routing . . . . . . . . . . 5 "
        "2.2 Efficient Sparse Routing . . . . . . . . . . 6 "
        "2.3 Putting It All Together: The Switch Transformer . . . . . . . . 8"
    )
    assert is_toc_block(sub_toc)
    formatted = format_toc_multiline(sub_toc)
    lines = formatted.splitlines()
    assert len(lines) == 3
    assert lines[0].startswith("2.1 Simplifying Sparse Routing") and lines[0].endswith("5")
    assert lines[1].startswith("2.2 Efficient Sparse Routing") and lines[1].endswith("6")
    assert lines[2].startswith("2.3 Putting It All Together") and lines[2].endswith("8")

    app_toc = (
        "A Switch for Attention 27 "
        "B Preventing Token Dropping with No-Token-Left-Behind 29 "
        "C Encouraging Exploration Across Experts 29"
    )
    assert is_toc_block(app_toc)
    app_lines = format_toc_multiline(app_toc).splitlines()
    assert len(app_lines) == 3
    assert app_lines[0] == "A Switch for Attention 27"
    assert app_lines[1].startswith("B Preventing Token Dropping")
    assert app_lines[2].startswith("C Encouraging Exploration")

    prose = "In Section 2.1 we saw 5 experts outperform 2 baselines in 2026."
    assert not is_toc_block(prose)
    assert format_toc_multiline(prose) == prose


def test_type_aware_work_unit_planner_separates_buckets_and_caps_stragglers() -> None:
    blocks = [
        Block(
            block_id="b0",
            section_id="s0",
            order=0,
            payload=ParagraphPayload(text="2.1 Routing . . . . . . 5 2.2 Scaling . . . . . . 6"),
        ),
        Block(
            block_id="b1",
            section_id="s0",
            order=1,
            payload=ParagraphPayload(text="Normal opening prose paragraph."),
        ),
        Block(
            block_id="b2",
            section_id="s0",
            order=2,
            payload=TablePayload(
                headers=("Model Architecture", "Parameters", "Speedup", "Perplexity"),
                rows=tuple(
                    (
                        f"Switch-Transformer-Variant-{i}",
                        f"{2**i}B",
                        f"{i + 1}.5x",
                        f"{12.3 - i * 0.2:.1f}",
                    )
                    for i in range(6)
                ),
            ),
        ),
        *[
            Block(
                block_id=f"p{i}",
                section_id="s1",
                order=3 + i,
                payload=ParagraphPayload(text=f"Short prose sentence number {i}."),
            )
            for i in range(25)
        ],
    ]
    assert classify_block_bucket(blocks[0]) == "toc"
    assert classify_block_bucket(blocks[1]) == "prose"
    assert classify_block_bucket(blocks[2]) == "table"

    units = plan_work_units("job_test", blocks, max_chars=5000)
    # s0 must split into 3 isolated buckets: [b0], [b1], [b2]
    assert units[0].block_ids == ("b0",)
    assert units[1].block_ids == ("b1",)
    assert units[2].block_ids == ("b2",)
    # s1 has 25 short prose blocks -> capped at 18 blocks/unit so 2 balanced units (18 + 7)
    assert len(units[3].block_ids) == 18
    assert len(units[4].block_ids) == 7


def test_select_cascade_candidates_priority_and_budget() -> None:
    ts = "2026-12-25T00:00:00+00:00"
    blocks = [
        BlockRecord(
            job_id="j1",
            block_id="b_hd",
            seq=0,
            section_id="s0",
            block_type="heading",
            translatable=True,
            source_text="3 Scaling Properties",
            translated_text="3 可扩展性特性",
            status="verified",
            updated_at=ts,
        ),
        BlockRecord(
            job_id="j1",
            block_id="b_fail",
            seq=1,
            section_id="s0",
            block_type="paragraph",
            translatable=True,
            source_text="Broken math $x + y$ block.",
            translated_text="Broken math $x + y",
            status="needs_review",
            updated_at=ts,
        ),
        BlockRecord(
            job_id="j1",
            block_id="b_low_qe",
            seq=2,
            section_id="s0",
            block_type="paragraph",
            translatable=True,
            source_text="Sparse routing saves 7x compute over dense models.",
            translated_text="Sparse routing saves compute.",
            status="verified",
            updated_at=ts,
        ),
        BlockRecord(
            job_id="j1",
            block_id="b_good",
            seq=3,
            section_id="s0",
            block_type="paragraph",
            translatable=True,
            source_text="Everything is accurate and fluent.",
            translated_text="一切准确且流畅。",
            status="verified",
            updated_at=ts,
        ),
    ]
    qe_map = {
        "b_hd": QeScoreRecord(job_id="j1", block_id="b_hd", score=0.95, risk_score=0.05),
        "b_fail": QeScoreRecord(job_id="j1", block_id="b_fail", score=0.40, risk_score=0.60),
        "b_low_qe": QeScoreRecord(job_id="j1", block_id="b_low_qe", score=0.58, risk_score=0.42),
        "b_good": QeScoreRecord(job_id="j1", block_id="b_good", score=0.98, risk_score=0.02),
    }
    picked = select_cascade_candidates(blocks, qe_map, qe_threshold=0.80, min_blocks=3)
    ids = [b.block_id for b, _ in picked]
    assert ids[0] == "b_fail"  # needs_review always first
    assert "b_hd" in ids
    assert "b_low_qe" in ids
    assert "b_good" not in ids


@pytest.mark.asyncio
async def test_engine_3tier_cascade_polishes_and_guards_against_regressions(tmp_path: Path) -> None:
    md_path = tmp_path / "book.md"
    md_path.write_text(
        "# Switch Transformers\n\n"
        "## 3 Scaling Properties\n\n"
        "Preventing Token Dropping improves stability by 7x.\n",
        encoding="utf-8",
    )
    eng = TranslationEngine(Settings(data_dir=tmp_path / "data"))
    try:
        summary = eng.create_job(md_path, target_lang="zh", profile="academic")
        jid = summary.job.job_id

        class FakeStrongClient:
            def __init__(self) -> None:
                self.calls: list[str] = []

            async def translate_batch(
                self,
                *,
                system_prefix: str,
                blocks: Sequence[tuple[str, str]],
                context_before: Sequence[str] = (),
                repair_feedback: dict[str, list[str]] | None = None,
            ) -> dict[str, str]:
                del system_prefix, context_before, repair_feedback
                return {bid: f"精修：{txt}" for bid, txt in blocks}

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
                del (
                    translated_text,
                    target_lang,
                    profile,
                    book_summary,
                    style_guide,
                    glossary_hints,
                    known_issues,
                )
                self.calls.append(source_text)
                if "Scaling Properties" in source_text:
                    return {
                        "score": 0.96,
                        "summary": "Refined heading",
                        "error_spans": [],
                        "revised_translation": "3 扩展特性",
                    }
                # Return a deliberately broken math regression on Switch Transformers -> must be rejected!
                if "Switch Transformers" in source_text:
                    return {
                        "score": 0.50,
                        "summary": "bad",
                        "error_spans": [],
                        "revised_translation": "Switch $unclosed",
                    }
                return {
                    "score": 0.98,
                    "summary": "ok",
                    "error_spans": [],
                    "revised_translation": "防止 Token 丢弃可将稳定性提升 7 倍。",
                }

        strong = FakeStrongClient()
        res = await eng.run_llm_worker(
            jid,
            llm_client=MockLlmClient("zh"),
            concurrency=2,
            prescan_memory=False,
            strong_client=strong,
            strong_concurrency=1,
            strong_model_name="bonsai25-27b",
            enable_cascade=True,
        )
        assert res.verified_blocks == res.translatable_blocks
        assert len(strong.calls) >= 2

        blks = {b.source_text: b.translated_text for b in eng.store.list_blocks(jid)}
        assert blks["3 Scaling Properties"] == "3 扩展特性"
        # Broken `$unclosed` regression must NOT overwrite the verified block!
        assert blks["Switch Transformers"] != "Switch $unclosed"

        events = eng.store.list_events(jid)
        assert any(e.kind == "cascade_escalated" for e in events)
    finally:
        eng.close()


def test_typst_compiler_replaces_stale_toc_with_native_outline(tmp_path: Path) -> None:
    sections = tuple(
        Section(section_id=f"s{i}", title=f"Section {i}", level=1, order=i) for i in range(4)
    )
    doc = Document(
        doc_id="pdf_toc",
        source_format="pdf",
        source_sha256="a" * 64,
        title="Test Paper",
        sections=sections,
        blocks=(
            Block(
                block_id="b0",
                section_id="s0",
                order=0,
                payload=HeadingPayload(level=2, text="Contents"),
            ),
            Block(
                block_id="b1",
                section_id="s0",
                order=1,
                payload=ParagraphPayload(
                    text="1.1 Intro . . . . . . . . 3 1.2 Method . . . . . . . . 5"
                ),
            ),
            Block(
                block_id="b2",
                section_id="s1",
                order=2,
                payload=HeadingPayload(level=1, text="1 Intro"),
            ),
            Block(
                block_id="b3", section_id="s1", order=3, payload=ParagraphPayload(text="Body text.")
            ),
        ),
    )
    typ = build_typst_source(
        doc,
        {"b0": "目录", "b1": "1.1 引言 ... 3\n1.2 方法 ... 5", "b2": "1 引言", "b3": "正文内容。"},
        BlobStore(tmp_path / "blobs"),
        tmp_path / "build",
        ExportOptions(target_lang="zh", layout="single"),
        use_mitex=False,
    )
    assert "#outline(title: [目录]" in typ
    assert "1.1 引言 ... 3" not in typ
    assert "= 1 引言" in typ
