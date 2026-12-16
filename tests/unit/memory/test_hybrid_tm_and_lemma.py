"""Unit tests for sqlite-vec Hybrid Semantic TM, Lemma-Aware Glossary, and Ledger v2000 uncertainty queue."""

from __future__ import annotations

from pathlib import Path

import pytest

from ubt.core.engine.ledger import SQLiteJobLedger
from ubt.core.engine.ledger_base import SCHEMA_VERSION
from ubt.core.ir.models import (
    BlockStatus,
    BlockType,
    BookManifest,
    ChapterIR,
    ChapterMeta,
    FlowID,
    IRBlock,
    make_element,
)
from ubt.core.memory.cjk_matcher import (
    count_term_in_text,
    expand_morphological_variants,
    lemmatize_latin_word,
    select_terms_for_chunk,
    term_appears_in_text,
)
from ubt.core.memory.tm import (
    PROVENANCE_HUMAN_PE,
    PROVENANCE_MACHINE,
    TMPendingEntry,
    TranslationMemory,
)

pytestmark = pytest.mark.fast


def test_sqlite_vec_hybrid_semantic_tm_and_eviction(tmp_path: Path) -> None:
    tm = TranslationMemory(tmp_path / "tm.sqlite", enable_semantic=True)
    try:
        assert tm._vec_ok is True
        tm.writeback(
            [
                TMPendingEntry(
                    src_lang="en",
                    tgt_lang="zh",
                    source_text="The transformer neural network uses multi-head self-attention mechanisms.",
                    target_text="Transformer 神经网络采用多头自注意力机制。",
                    provenance=PROVENANCE_HUMAN_PE,
                ),
                TMPendingEntry(
                    src_lang="en",
                    tgt_lang="zh",
                    source_text="The transformer neural network does not use multi-head self-attention mechanisms.",
                    target_text="Transformer 神经网络不采用多头自注意力机制。",
                    provenance=PROVENANCE_MACHINE,
                ),
                TMPendingEntry(
                    src_lang="en",
                    tgt_lang="zh",
                    source_text="Boil two liters of salted water before adding pasta.",
                    target_text="加入意面前先烧开两升盐水。",
                    provenance=PROVENANCE_MACHINE,
                ),
            ]
        )

        # Semantic KNN should match the paraphrased positive sentence and reject the negated one!
        sem_hits = tm.lookup_semantic(
            "en",
            "zh",
            "Transformer neural networks employ multi-head self-attention layers.",
            min_similarity=0.35,
            top_k=3,
        )
        assert len(sem_hits) >= 1
        assert sem_hits[0].provenance == PROVENANCE_HUMAN_PE
        assert "不采用" not in sem_hits[0].target_text

        hybrid_hits = tm.lookup_hybrid(
            "en",
            "zh",
            "Transformer neural networks employ multi-head self-attention layers.",
            semantic_threshold=0.35,
            top_k=2,
        )
        assert len(hybrid_hits) >= 1
        assert hybrid_hits[0].target_text == "Transformer 神经网络采用多头自注意力机制。"

        # Evicting all entries must also clean tm_vec so no stale vectors remain.
        all_ids = [e.id for e in tm.scan()]
        removed = tm.evict_ids(all_ids)
        assert removed == 3
        assert (
            tm.lookup_semantic(
                "en",
                "zh",
                "Transformer neural networks employ multi-head self-attention layers.",
                min_similarity=0.1,
            )
            == []
        )
    finally:
        tm.close()


def test_lemma_aware_glossary_matching_preserves_boundaries() -> None:
    assert lemmatize_latin_word("matrices") == "matrix"
    assert lemmatize_latin_word("hypotheses") == "hypothesis"
    assert lemmatize_latin_word("tensors") == "tensor"
    assert lemmatize_latin_word("stopped") == "stop"
    assert lemmatize_latin_word("cat") == "cat"

    variants = expand_morphological_variants("self-attention")
    assert "self attention" in variants
    assert "self-attentions" in variants

    # Boundary safety: short word 'cat' never matches 'category'.
    assert count_term_in_text("cat", "category catalog", lemma_aware=True) == 0
    # Inflected plural + possessive match with lemma_aware=True.
    assert (
        count_term_in_text("tensor", "These tensors and the tensor's rank.", lemma_aware=True) == 2
    )
    assert count_term_in_text("matrix", "Invert both matrices quickly.", lemma_aware=True) == 1

    term = {"source": "matrix", "translation": "矩阵", "aliases": []}
    assert term_appears_in_text(term, "Sparse matrices accelerate training.") is True

    selected = select_terms_for_chunk(
        [
            {"source": "matrix", "translation": "矩阵", "frequency": 1},
            {"source": "self-attention", "translation": "自注意力", "frequency": 1},
            {"source": "unrelated", "translation": "无关", "frequency": 1},
        ],
        "Sparse matrices and self attention blocks.",
        top_n=0,
        max_terms=10,
    )
    selected_sources = {t["source"] for t in selected}
    assert selected_sources == {"matrix", "self-attention"}


def test_ledger_v2000_decision_confidence_and_uncertainty_sort(tmp_path: Path) -> None:
    assert SCHEMA_VERSION == 2000
    ledger = SQLiteJobLedger(tmp_path / "job.sqlite")
    try:
        manifest = BookManifest(
            doc_id="doc_v2",
            title="Frontier Book",
            source_path="book.pdf",
            chapters=[ChapterMeta(chapter_id="c1", title="Ch 1", spine_index=1)],
        )
        blocks = [
            IRBlock(
                element=make_element(
                    id="b1",
                    spine_index=0,
                    block_type=BlockType.NARRATIVE,
                    flow_id=FlowID.MAIN_STORY,
                    source_text="High confidence block.",
                ),
                target_text="高置信度段落。",
                status=BlockStatus.MTQE_PASSED,
                mtqe_score=0.95,
                mtqe_score_source="decision_judge:gemini_decision",
                decision_confidence=0.97,
                route_tier="trivial",
            ),
            IRBlock(
                element=make_element(
                    id="b2",
                    spine_index=1,
                    block_type=BlockType.NARRATIVE,
                    flow_id=FlowID.MAIN_STORY,
                    source_text="Uncertain literary block.",
                ),
                target_text="不确定文学段落。",
                status=BlockStatus.NEEDS_HUMAN,
                mtqe_score=0.62,
                mtqe_score_source="decision_judge:gemini_decision",
                decision_confidence=0.51,
                route_tier="extreme",
            ),
            IRBlock(
                element=make_element(
                    id="b3",
                    spine_index=2,
                    block_type=BlockType.NARRATIVE,
                    flow_id=FlowID.MAIN_STORY,
                    source_text="Medium confidence block.",
                ),
                target_text="中等置信度段落。",
                status=BlockStatus.MTQE_PASSED,
                mtqe_score=0.81,
                mtqe_score_source="decision_judge:gemini_decision",
                decision_confidence=0.74,
                route_tier="complex",
            ),
        ]
        ledger.init_job_from_manifest("job_v2", manifest)
        ledger.append_chapter(
            "job_v2",
            ChapterIR(doc_id="doc_v2", chapter_id="c1", title="Ch 1", spine_index=1, blocks=blocks),
        )

        total, by_uncertainty = ledger.query_segments_paged("job_v2", sort="uncertainty")
        assert total == 3
        assert [b.id for b in by_uncertainty] == ["b2", "b3", "b1"]
        assert by_uncertainty[0].decision_confidence == pytest.approx(0.51)
        assert by_uncertainty[0].route_tier == "extreme"

        _, by_spine = ledger.query_segments_paged("job_v2", sort="spine")
        assert [b.id for b in by_spine] == ["b1", "b2", "b3"]
    finally:
        ledger.close()
