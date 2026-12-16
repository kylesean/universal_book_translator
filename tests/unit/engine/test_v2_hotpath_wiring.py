"""Integration tests for v2 hot-path wiring:
- draft.py sqlite-vec lookup_hybrid + decision routing + polysemous glossary disambiguation
- HarfBuzz measured advance/height overflow feedforward into overflow_compactor
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from ubt.codecs.protocol import OverflowItem, TranslationUnit, UnitRole
from ubt.core.decision import GeminiDecisionProvider
from ubt.core.engine.overflow_compactor import (
    build_compaction_prompt,
    compact_overflowing_units,
    estimate_visual_width_em,
)
from ubt.core.engine.stages.draft import disambiguate_batch_glossary
from ubt.core.ir.models import BlockType, FlowID, IRBlock, make_element

pytestmark = pytest.mark.fast


@pytest.mark.asyncio
async def test_disambiguate_batch_glossary_pins_domain_sense() -> None:
    async def fake_post(
        url: str, headers: dict[str, str], payload: dict[str, Any]
    ) -> dict[str, Any]:
        return {
            "answers": {
                "term_0": {"type": "choice", "choice": "场", "confidence": 0.93},
            }
        }

    provider = GeminiDecisionProvider(api_key="k", post_fn=fake_post)
    blocks = [
        IRBlock(
            element=make_element(
                id="b1",
                spine_index=0,
                block_type=BlockType.NARRATIVE,
                flow_id=FlowID.MAIN_STORY,
                source_text="The electromagnetic field carries momentum through vacuum.",
            )
        )
    ]
    glossary = [
        {"source": "field", "translation": "场 / 字段 / 领域", "aliases": []},
        {"source": "vacuum", "translation": "真空", "aliases": []},
    ]
    resolved = await disambiguate_batch_glossary(blocks, glossary, provider)
    assert resolved[0]["translation"] == "场"
    assert resolved[1]["translation"] == "真空"
    # Original glossary list was not mutated in place.
    assert glossary[0]["translation"] == "场 / 字段 / 领域"


@pytest.mark.asyncio
async def test_harfbuzz_overflow_feedforward_and_visual_width_check() -> None:
    ov = OverflowItem(
        unit_id="u1",
        page_no=3,
        overflow_ratio=1.35,
        target_char_budget=14,
        applied_font_scale=0.72,
        clipped=True,
        measured_height_pt=42.5,
        available_height_pt=31.0,
        measured_advance_pt=540.0,
        available_advance_pt=400.0,
    )
    sys_p, usr_p = build_compaction_prompt(
        source_marked="A long technical sentence with <f1/> inline math.",
        current_target="这是一个非常非常长的包含 <f1/> 行内数学公式的技术句子翻译。",
        overflow=ov,
        target_lang="zh",
    )
    assert "HarfBuzz shaped advance: 540.0pt vs 400.0pt" in usr_p
    assert "Measured paragraph height: 42.5pt vs 31.0pt" in usr_p
    assert "font already scaled to 72%" in usr_p
    assert "Required visual-width reduction" in usr_p
    assert "verbatim" in sys_p

    # Visual width check: 5 CJK chars (5.0 em) > 8 ASCII letters (~4.16 em) despite fewer chars!
    assert estimate_visual_width_em("这是五个字") > estimate_visual_width_em("abcd efgh")

    units = {
        "u1": TranslationUnit(
            unit_id="u1",
            chapter_id="c1",
            role=UnitRole.PARAGRAPH,
            source_marked="Long source <f1/> text.",
            source_plain="Long source text.",
        )
    }
    translations = {"u1": "这是一个非常非常长的包含 <f1/> 行内公式的句子。"}

    async def fake_complete(_sys: str, _usr: str) -> str:
        return "含 <f1/> 公式的长句。"

    summary = await compact_overflowing_units(
        overflows=[ov],
        units_by_id=units,
        translations=translations,
        complete_fn=fake_complete,
        target_lang="zh",
    )
    assert summary.accepted == 1
    assert summary.compacted["u1"] == "含 <f1/> 公式的长句。"


@pytest.mark.asyncio
async def test_draft_processor_uses_hybrid_tm_and_decision_routing(tmp_path: Path) -> None:
    import asyncio

    from ubt.core.engine.ledger import SQLiteJobLedger
    from ubt.core.engine.ledger_flusher import CheckpointBatchFlusher
    from ubt.core.engine.stages.draft import DraftPolicy, DraftRuntime, _DraftProcessor
    from ubt.core.ir.models import BookManifest, ChapterIR, ChapterMeta
    from ubt.core.memory.hierarchical_memory import HierarchicalMemoryManager
    from ubt.core.memory.tm import PROVENANCE_HUMAN_PE, TMPendingEntry, TranslationMemory
    from ubt.core.qe.fast_pass import FastPassFilter
    from ubt.core.router.dynamic_scheduler import DynamicParetoScheduler, DynamicRoutingPolicy

    tm = TranslationMemory(tmp_path / "tm.sqlite", enable_semantic=True)
    tm.writeback(
        [
            TMPendingEntry(
                src_lang="en",
                tgt_lang="zh",
                source_text="The transformer neural network uses multi-head self-attention mechanisms.",
                target_text="Transformer 神经网络采用多头自注意力机制。",
                provenance=PROVENANCE_HUMAN_PE,
            )
        ]
    )

    ledger = SQLiteJobLedger(tmp_path / "job.sqlite")
    try:
        manifest = BookManifest(
            doc_id="doc_draft",
            title="Draft Test",
            source_path="book.md",
            chapters=[ChapterMeta(chapter_id="c1", title="C1", spine_index=0)],
        )
        block = IRBlock(
            element=make_element(
                id="b1",
                spine_index=0,
                block_type=BlockType.NARRATIVE,
                flow_id=FlowID.MAIN_STORY,
                source_text="Transformer neural networks employ multi-head self-attention layers.",
            )
        )
        ledger.init_job_from_manifest("job_draft", manifest)
        ledger.append_chapter(
            "job_draft",
            ChapterIR(
                doc_id="doc_draft", chapter_id="c1", title="C1", spine_index=0, blocks=[block]
            ),
        )

        async def fake_decision_post(
            url: str, headers: dict[str, str], payload: dict[str, Any]
        ) -> dict[str, Any]:
            return {
                "answers": {
                    "b1": {"type": "choice", "choice": "extreme", "confidence": 0.94},
                }
            }

        called_models: list[str | None] = []
        seen_few_shot: list[str] = []

        class _FakeRouter:
            draft_model = "deepseek-chat"
            repair_model = "gemini-3-pro"
            max_retries = 0

            def build_draft_prompt(self, **kwargs: Any) -> tuple[str, str]:
                return "sys", str(kwargs.get("source_text", ""))

            async def draft(self, **kwargs: Any) -> str:
                called_models.append(kwargs.get("model"))
                seen_few_shot.append(str(kwargs.get("few_shot_reference", "")))
                return "Transformer 神经网络采用多头自注意力层。"

        from ubt.segment.placeholders import default_placeholder_engine
        from ubt.translate.engine import TranslationEngine

        flusher = CheckpointBatchFlusher(ledger=ledger, flush_interval=0.05, max_batch_size=10)
        scheduler = DynamicParetoScheduler(
            policy=DynamicRoutingPolicy.PARETO,
            budget_model="qwen-flash",
            standard_model="deepseek-chat",
            flagship_model="gemini-3-pro",
        )
        processor = _DraftProcessor(
            runtime=DraftRuntime(
                ledger=ledger,
                actual_job_id="job_draft",
                router=_FakeRouter(),  # type: ignore[arg-type]
                engine=TranslationEngine(placeholders=default_placeholder_engine()),
                memory_mgr=HierarchicalMemoryManager(),
                concurrency_sem=asyncio.Semaphore(2),
                tm=tm,
                active_fast_pass=FastPassFilter(source_lang="en", target_lang="zh"),
                counters={"drafted": 0, "tm_exact_hits": 0},
                flusher=flusher,
                decision_provider=GeminiDecisionProvider(api_key="k", post_fn=fake_decision_post),
            ),
            policy=DraftPolicy(
                glossary_dicts=[],
                abbreviation_entries=[],
                global_glossary_table="",
                source_lang="en",
                target_lang="zh",
                profile_name="technical",
                domain=None,
                tm_fuzzy_threshold=0.85,
                tm_context="",
                draft_max_retries=0,
                draft_retry_base_delay=0.0,
                rolling_enabled=False,
                macro_chunk_size=1,
                dynamic_routing_enabled=True,
                dynamic_scheduler=scheduler,
                tm_semantic_enabled=True,
                decision_enabled=True,
                decision_routing_enabled=True,
            ),
        )
        await processor.run_draft_batch([block], [block])
        await flusher.close()

        # Routed to flagship model by Decision Model AND persisted route_tier='extreme' in ledger v2000!
        assert called_models == ["gemini-3-pro"]
        stored = ledger.get_block("b1", job_id="job_draft")
        assert stored is not None
        assert stored.route_tier == "extreme"
        # Hybrid sqlite-vec TM retrieved the semantically similar human_pe exemplar!
        assert seen_few_shot and "多头自注意力机制" in seen_few_shot[0]
    finally:
        ledger.close()
        tm.close()
