"""Unit tests for the v2 calibrated Decision Model plane (ubt.core.decision)."""

from __future__ import annotations

import math
from typing import Any

import pytest

from ubt.core.decision import (
    BoundaryCandidate,
    BrierLogprobDecisionProvider,
    CalibratedGate,
    ChoiceQuestion,
    DecisionContext,
    GateVerdict,
    GeminiDecisionProvider,
    MediaAttachment,
    NoulQuestion,
    PageImageInput,
    PolysemousTermCandidate,
    ScoreQuestion,
    SystemOneDecisionProvider,
    create_decision_provider,
    disambiguate_polysemous_terms,
    evaluate_rendered_pages,
    resolve_boundary_blocks,
)
from ubt.core.router.dynamic_scheduler import (
    ComplexityTier,
    DynamicParetoScheduler,
    DynamicRoutingPolicy,
)

pytestmark = pytest.mark.fast


def test_calibrated_gate_three_way_verdicts() -> None:
    gate = CalibratedGate(high_threshold=0.85, low_threshold=0.40)
    assert gate.evaluate(0.92) == GateVerdict.PASS
    assert gate.evaluate(0.65) == GateVerdict.UNCERTAIN
    assert gate.evaluate(0.25) == GateVerdict.REJECT
    with pytest.raises(ValueError, match="low_threshold"):
        CalibratedGate(high_threshold=0.4, low_threshold=0.8)


@pytest.mark.asyncio
async def test_gemini_decision_provider_multimodal_and_chunking() -> None:
    calls: list[dict[str, Any]] = []

    async def fake_post(
        url: str, headers: dict[str, str], payload: dict[str, Any]
    ) -> dict[str, Any]:
        calls.append(payload)
        answers = {}
        for qid, qdef in payload["questions"].items():
            if qdef["type"] == "noul":
                answers[qid] = {"type": "noul", "noul": 0.92, "confidence": 0.92}
            elif qdef["type"] == "choice":
                c0 = qdef["choices"][0]
                answers[qid] = {
                    "type": "choice",
                    "choice": c0,
                    "confidence": 0.89,
                    "probabilities": {c0: 0.89},
                }
            else:
                answers[qid] = {"type": "score", "score": 2.5, "confidence": 0.84}
        return {
            "answers": answers,
            "usage": {"total_input_tokens": 500, "total_output_tokens": 0},
        }

    provider = GeminiDecisionProvider(api_key="k", post_fn=fake_post)
    ctx = DecisionContext(
        text="Inspect page",
        attachments=(
            MediaAttachment.from_bytes(b"\x89PNG\r\n", mime_type="image/png", label="p1"),
        ),
    )
    resp = await provider.decide_batch(
        ctx,
        {
            "ok": NoulQuestion(instructions="Is it clean?"),
            "tier": ChoiceQuestion(instructions="Pick tier", choices=("low", "high")),
            "grade": ScoreQuestion(instructions="Grade", legend=("bad", "ok", "great", "perfect")),
        },
    )
    assert len(calls) == 1
    assert isinstance(calls[0]["input"], list)
    assert any("inline_data" in part for part in calls[0]["input"])
    assert resp.total_output_tokens == 0
    assert resp.total_input_tokens == 500
    assert resp.answers["ok"].bool_value is True
    assert resp.answers["tier"].choice == "low"
    assert resp.answers["grade"].normalized_score == pytest.approx(2.5 / 3.0)


@pytest.mark.asyncio
async def test_brier_logprob_provider_position_debiasing() -> None:
    # Simulate a model that always assigns 0.85 probability to "true" regardless of slot letter.
    async def fake_post(
        url: str, headers: dict[str, str], payload: dict[str, Any]
    ) -> dict[str, Any]:
        user_text = payload["messages"][1]["content"]
        # Determine which letter corresponds to "Yes / True".
        yes_letter = "A" if "A. Yes / True" in user_text else "B"
        no_letter = "B" if yes_letter == "A" else "A"
        return {
            "choices": [
                {
                    "message": {"content": yes_letter},
                    "logprobs": {
                        "content": [
                            {
                                "token": yes_letter,
                                "logprob": math.log(0.85),
                                "top_logprobs": [
                                    {"token": yes_letter, "logprob": math.log(0.85)},
                                    {"token": no_letter, "logprob": math.log(0.15)},
                                ],
                            }
                        ]
                    },
                }
            ],
            "usage": {"prompt_tokens": 42},
        }

    provider = BrierLogprobDecisionProvider(
        model="qwen3-8b-instruct",
        base_url="http://localhost:8000/v1",
        rotations=2,
        post_fn=fake_post,
    )
    ans = await provider.decide_bool("All tests passed.", "Did the build succeed?")
    assert provider.calls_made == 2  # 2 cyclic rotations
    assert ans.noul == pytest.approx(0.85, abs=0.01)
    assert ans.bool_value is True


@pytest.mark.asyncio
async def test_multimodal_visual_qa_flags_overlapping_page() -> None:
    async def fake_post(
        url: str, headers: dict[str, str], payload: dict[str, Any]
    ) -> dict[str, Any]:
        is_bad = payload["state"]["metadata"]["page_no"] == 2
        if is_bad:
            return {
                "answers": {
                    "text_overlap": {"type": "noul", "noul": 0.91},
                    "formula_collision": {"type": "noul", "noul": 0.12},
                    "content_clipped": {"type": "noul", "noul": 0.08},
                    "table_broken": {"type": "noul", "noul": 0.05},
                    "untranslated_prose": {"type": "noul", "noul": 0.03},
                    "unreadable_font": {"type": "noul", "noul": 0.10},
                    "publishability": {"type": "score", "score": 0.9, "confidence": 0.89},
                }
            }
        return {
            "answers": {
                "text_overlap": {"type": "noul", "noul": 0.02},
                "formula_collision": {"type": "noul", "noul": 0.01},
                "content_clipped": {"type": "noul", "noul": 0.01},
                "table_broken": {"type": "noul", "noul": 0.01},
                "untranslated_prose": {"type": "noul", "noul": 0.01},
                "unreadable_font": {"type": "noul", "noul": 0.02},
                "publishability": {"type": "score", "score": 2.9, "confidence": 0.95},
            }
        }

    provider = SystemOneDecisionProvider(model="inola-decider-open", post_fn=fake_post)
    results = await evaluate_rendered_pages(
        provider,
        [
            PageImageInput(page_no=1, png_bytes=b"png1"),
            PageImageInput(page_no=2, png_bytes=b"png2"),
        ],
    )
    assert results[0].verdict == GateVerdict.PASS
    assert results[0].flagged_defects == ()
    assert results[1].verdict == GateVerdict.REJECT
    assert "text_overlap" in results[1].flagged_defects


@pytest.mark.asyncio
async def test_boundary_triage_and_polysemous_glossary_disambiguation() -> None:
    async def fake_post(
        url: str, headers: dict[str, str], payload: dict[str, Any]
    ) -> dict[str, Any]:
        answers: dict[str, Any] = {}
        for qid, _qdef in payload["questions"].items():
            if qid == "role:b1":
                answers[qid] = {"type": "choice", "choice": "code", "confidence": 0.93}
            elif qid == "merge:b1":
                answers[qid] = {"type": "noul", "noul": 0.10}
            elif qid == "role:b2":
                answers[qid] = {"type": "choice", "choice": "prose", "confidence": 0.89}
            elif qid == "merge:b2":
                answers[qid] = {"type": "noul", "noul": 0.92}
            elif qid == "t1":
                answers[qid] = {"type": "choice", "choice": "场", "confidence": 0.91}
            elif qid == "t2":
                answers[qid] = {"type": "choice", "choice": "字段", "confidence": 0.88}
        return {"answers": answers}

    provider = create_decision_provider(backend="systemone", post_fn=fake_post)
    boundary = await resolve_boundary_blocks(
        provider,
        [
            BoundaryCandidate(
                block_id="b1",
                text="def forward(x): return x @ W",
                prev_text="Listing 1:",
                check_merge_with_prev=True,
            ),
            BoundaryCandidate(
                block_id="b2",
                text="continues the proof directly from the previous page.",
                prev_text="Therefore the theorem",
                check_merge_with_prev=True,
            ),
        ],
    )
    assert boundary[0].semantic_role == "code"
    assert boundary[0].merge_with_prev is False
    assert boundary[1].semantic_role == "prose"
    assert boundary[1].merge_with_prev is True

    terms = await disambiguate_polysemous_terms(
        provider,
        [
            PolysemousTermCandidate(
                term_id="t1",
                source_term="field",
                candidate_targets=("场", "字段", "领域"),
                context_snippet="The electromagnetic field propagates in vacuum.",
            ),
            PolysemousTermCandidate(
                term_id="t2",
                source_term="field",
                candidate_targets=("场", "字段", "领域"),
                context_snippet="Each JSON record carries a required timestamp field.",
            ),
        ],
    )
    assert terms[0].selected_target == "场"
    assert terms[1].selected_target == "字段"


@pytest.mark.asyncio
async def test_dynamic_pareto_scheduler_with_decision_provider() -> None:
    async def fake_post(
        url: str, headers: dict[str, str], payload: dict[str, Any]
    ) -> dict[str, Any]:
        return {
            "answers": {
                "blk_1": {"type": "choice", "choice": "trivial", "confidence": 0.95},
                "blk_2": {"type": "choice", "choice": "extreme", "confidence": 0.92},
            }
        }

    provider = GeminiDecisionProvider(api_key="k", post_fn=fake_post)
    scheduler = DynamicParetoScheduler(
        policy=DynamicRoutingPolicy.PARETO,
        budget_model="qwen-flash",
        standard_model="deepseek-chat",
        flagship_model="gemini-3-pro",
    )
    assignments = await scheduler.resolve_blocks_with_decision(
        [
            {"id": "blk_1", "block_type": "heading", "source_text": "Chapter 1"},
            {
                "id": "blk_2",
                "block_type": "narrative",
                "source_text": "A deeply ironic literary metaphor weaving three historical allusions.",
            },
        ],
        provider,
    )
    assert assignments[0].assigned_model == "qwen-flash"
    assert assignments[0].tier == ComplexityTier.TRIVIAL
    assert assignments[1].assigned_model == "gemini-3-pro"
    assert assignments[1].tier == ComplexityTier.EXTREME
    assert assignments[1].is_escalated is True


@pytest.mark.asyncio
async def test_ingest_boundary_disambiguation_marks_header_footer_skip() -> None:
    from ubt.core.engine.stages.ingest import apply_decision_boundary_disambiguation
    from ubt.core.ir.models import BlockStatus, BlockType, FlowID, IRBlock, make_element
    from ubt.model.ast import Confidence

    async def fake_post(
        url: str, headers: dict[str, str], payload: dict[str, Any]
    ) -> dict[str, Any]:
        return {
            "answers": {
                "role:b_hdr": {"type": "choice", "choice": "header_footer", "confidence": 0.94},
                "role:b_body": {"type": "choice", "choice": "prose", "confidence": 0.91},
                "merge:b_body": {"type": "noul", "noul": 0.1},
            }
        }

    provider = GeminiDecisionProvider(api_key="k", post_fn=fake_post)
    blocks = [
        IRBlock(
            element=make_element(
                id="b_hdr",
                spine_index=0,
                block_type=BlockType.NARRATIVE,
                flow_id=FlowID.MAIN_STORY,
                source_text="Chapter 4  RUNNING HEADER  42",
                confidence=Confidence.INFERRED,
            )
        ),
        IRBlock(
            element=make_element(
                id="b_body",
                spine_index=1,
                block_type=BlockType.NARRATIVE,
                flow_id=FlowID.MAIN_STORY,
                source_text="This is a normal short sentence.",
                confidence=Confidence.INFERRED,
            )
        ),
    ]
    applied = await apply_decision_boundary_disambiguation(blocks, provider)
    assert applied == 1
    assert blocks[0].skip_translate is True
    assert blocks[0].policy_reason == "decision_boundary:header_footer"
    assert blocks[0].status == BlockStatus.MTQE_PASSED
    assert blocks[0].decision_confidence == pytest.approx(0.94)
    assert blocks[1].skip_translate is False
    assert blocks[1].decision_confidence == pytest.approx(0.91)


@pytest.mark.asyncio
async def test_export_visual_qa_pass_audits_rendered_pdf(tmp_path: Any) -> None:
    from pathlib import Path
    from types import SimpleNamespace

    import pikepdf

    from ubt.core.config import UBTConfig
    from ubt.core.engine.ledger import SQLiteJobLedger
    from ubt.core.engine.stages.export_gates import run_decision_visual_qa_pass
    from ubt.core.ir.models import BookManifest, ChapterMeta

    pdf_path = Path(tmp_path) / "out.pdf"
    with pikepdf.new() as pdf:
        pdf.add_blank_page(page_size=(595, 842))
        pdf.save(pdf_path)

    ledger = SQLiteJobLedger(Path(tmp_path) / "job.sqlite")
    try:
        manifest = BookManifest(
            doc_id="doc_vqa",
            title="VQA",
            source_path=str(pdf_path),
            chapters=[ChapterMeta(chapter_id="c1", title="C1", spine_index=1)],
        )
        ledger.init_job_from_manifest("job_vqa", manifest)

        async def fake_post(
            url: str, headers: dict[str, str], payload: dict[str, Any]
        ) -> dict[str, Any]:
            return {
                "answers": {
                    "text_overlap": {"type": "noul", "noul": 0.02},
                    "formula_collision": {"type": "noul", "noul": 0.01},
                    "content_clipped": {"type": "noul", "noul": 0.01},
                    "table_broken": {"type": "noul", "noul": 0.01},
                    "untranslated_prose": {"type": "noul", "noul": 0.01},
                    "unreadable_font": {"type": "noul", "noul": 0.01},
                    "publishability": {"type": "score", "score": 2.9, "confidence": 0.96},
                }
            }

        provider = GeminiDecisionProvider(api_key="k", post_fn=fake_post)
        ctx = SimpleNamespace(
            config=UBTConfig(decision_enabled=True, decision_visual_qa_enabled=True),
            ledger=ledger,
            job_id="job_vqa",
            target_lang="zh",
        )
        out_path, summary = await run_decision_visual_qa_pass(ctx, provider, pdf_path)  # type: ignore[arg-type]
        assert out_path == pdf_path
        assert summary is not None
        assert summary["pages_audited"] == 1
        assert summary["rejected_pages"] == []
        assert summary["heal_attempted"] is False
        stored = ledger.get_job_metadata_value("job_vqa", "decision_visual_qa")
        assert isinstance(stored, dict) and stored["pages_audited"] == 1
    finally:
        ledger.close()


@pytest.mark.asyncio
async def test_export_visual_qa_closed_loop_auto_heal_recovers_rejected_page(tmp_path: Any) -> None:
    from pathlib import Path
    from types import SimpleNamespace

    import pikepdf

    from ubt.core.config import UBTConfig
    from ubt.core.engine.ledger import SQLiteJobLedger
    from ubt.core.engine.stages.export_gates import run_decision_visual_qa_pass
    from ubt.core.ir.models import BookManifest, ChapterMeta

    pdf_path = Path(tmp_path) / "out.pdf"
    healed_path = Path(tmp_path) / "out_healed.pdf"
    for p in (pdf_path, healed_path):
        with pikepdf.new() as pdf:
            pdf.add_blank_page(page_size=(595, 842))
            pdf.save(p)

    ledger = SQLiteJobLedger(Path(tmp_path) / "job.sqlite")
    try:
        manifest = BookManifest(
            doc_id="doc_vqa_heal",
            title="VQA Heal",
            source_path=str(pdf_path),
            chapters=[ChapterMeta(chapter_id="c1", title="C1", spine_index=1)],
        )
        ledger.init_job_from_manifest("job_vqa_heal", manifest)

        call_num = 0

        async def fake_post(
            url: str, headers: dict[str, str], payload: dict[str, Any]
        ) -> dict[str, Any]:
            nonlocal call_num
            call_num += 1
            if call_num == 1:
                return {
                    "answers": {
                        "text_overlap": {"type": "noul", "noul": 0.92},
                        "formula_collision": {"type": "noul", "noul": 0.05},
                        "content_clipped": {"type": "noul", "noul": 0.05},
                        "table_broken": {"type": "noul", "noul": 0.02},
                        "untranslated_prose": {"type": "noul", "noul": 0.01},
                        "unreadable_font": {"type": "noul", "noul": 0.02},
                        "publishability": {"type": "score", "score": 0.8, "confidence": 0.90},
                    }
                }
            return {
                "answers": {
                    "text_overlap": {"type": "noul", "noul": 0.04},
                    "formula_collision": {"type": "noul", "noul": 0.02},
                    "content_clipped": {"type": "noul", "noul": 0.02},
                    "table_broken": {"type": "noul", "noul": 0.01},
                    "untranslated_prose": {"type": "noul", "noul": 0.01},
                    "unreadable_font": {"type": "noul", "noul": 0.02},
                    "publishability": {"type": "score", "score": 2.9, "confidence": 0.96},
                }
            }

        heal_calls: list[tuple[list[int], dict[int, list[str]]]] = []

        async def fake_heal(pages: list[int], defects: dict[int, list[str]]) -> Path:
            heal_calls.append((pages, defects))
            return healed_path

        provider = GeminiDecisionProvider(api_key="k", post_fn=fake_post)
        ctx = SimpleNamespace(
            config=UBTConfig(decision_enabled=True, decision_visual_qa_enabled=True),
            ledger=ledger,
            job_id="job_vqa_heal",
            target_lang="zh",
        )
        final_path, summary = await run_decision_visual_qa_pass(
            ctx,  # type: ignore[arg-type]
            provider,
            pdf_path,
            heal_fn=fake_heal,
        )
        assert final_path == healed_path
        assert len(heal_calls) == 1
        assert heal_calls[0][0] == [1]
        assert "text_overlap" in heal_calls[0][1][1]
        assert summary is not None
        assert summary["heal_attempted"] is True
        assert summary["before_rejected_pages"] == [1]
        assert summary["rejected_pages"] == []
        assert summary["healed_pages"] == [1]
    finally:
        ledger.close()
