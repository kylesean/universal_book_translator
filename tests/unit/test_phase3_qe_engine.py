"""Phase 3 tests: Tiered QE Decision Engine, SQLite risk sorting, LLM Critique/Refine, API & MCP."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from ubt.api.app import collect_doctor_report, create_app
from ubt.engine.config import Settings
from ubt.engine.llm import MockLlmClient
from ubt.engine.qe import (
    classify_risk_level,
    locate_span_in_text,
    parse_llm_critique_result,
    score_block_heuristic,
    score_blocks_comet,
    score_blocks_metricx,
)
from ubt.engine.session import TranslationEngine
from ubt.mcp.server import ubt_qe_review
from ubt.store.models import BlockRecord, EntityEntry, GateResultRecord, GlossaryTerm

pytestmark = pytest.mark.fast


def _mk_block(
    block_id: str,
    source_text: str,
    translated_text: str | None,
    *,
    job_id: str = "job_0123456789ab",
    seq: int = 0,
) -> BlockRecord:
    return BlockRecord(
        job_id=job_id,
        block_id=block_id,
        seq=seq,
        section_id="sec_0000",
        block_type="paragraph",
        translatable=True,
        source_text=source_text,
        translated_text=translated_text,
        status="verified" if translated_text else "pending",
        revision=1,
        updated_at="2026-12-25T00:00:00Z",
    )


def test_layer0_heuristic_qe_detects_untranslate_terminology_numbers_and_repetition() -> None:
    # 1. Clean block -> high score, low risk, zero error spans
    clean = _mk_block(
        "blk_clean",
        "Transformer architectures reached 95.4% accuracy in [12] using Quantum Graph Networks.",
        "变换器架构在文献 [12] 中使用量子图网络达到了 95.4% 的准确率。",
    )
    glossary = [
        GlossaryTerm(
            id=1,
            scope="global",
            source_term="Quantum Graph Networks",
            target_term="量子图网络",
            strict=True,
        )
    ]
    clean_qe = score_block_heuristic(
        job_id=clean.job_id,
        block=clean,
        target_lang="zh",
        glossary=glossary,
    )
    assert clean_qe.score >= 0.95
    assert clean_qe.risk_level == "low"
    assert clean_qe.error_spans == ()

    # 2. Untranslated English run + terminology drift + missing number & citation + repetition
    bad = _mk_block(
        "blk_bad",
        "In 2026 [42], Quantum Graph Networks improved distributed consensus significantly.",
        "这里提到了 Quantum Graph Networks，但后面突然 this entire long clause remained untranslated in English 并且重复短语测试重复短语测试重复短语测试。",
    )
    bad_qe = score_block_heuristic(
        job_id=bad.job_id,
        block=bad,
        target_lang="zh",
        glossary=glossary,
        entities=[
            EntityEntry(
                source="Quantum Graph Networks",
                target="量子图网络",
                category="term",
                locked=True,
            )
        ],
        gate_issues=[
            GateResultRecord(
                job_id=bad.job_id,
                block_id=bad.block_id,
                gate="glossary_enforcement",
                severity="major",
                passed=False,
                message="Missing strict glossary term",
            )
        ],
    )
    assert bad_qe.score < 0.45
    assert bad_qe.risk_level == "critical"
    cats = {sp.category for sp in bad_qe.error_spans}
    assert "untranslate" in cats
    assert "terminology" in cats
    assert "fluency" in cats
    for sp in bad_qe.error_spans:
        assert 0 <= sp.start < sp.end <= len(bad.translated_text or "")
        assert (bad.translated_text or "")[sp.start : sp.end].startswith(sp.text[:8])

    # 3. Missing translation -> 0.0 critical
    empty = _mk_block("blk_empty", "Hello world", "")
    empty_qe = score_block_heuristic(job_id=empty.job_id, block=empty, target_lang="zh")
    assert empty_qe.score == 0.0
    assert empty_qe.risk_level == "critical"
    assert classify_risk_level(0.9) == "low"
    assert classify_risk_level(0.75) == "medium"
    assert classify_risk_level(0.6) == "high"
    assert classify_risk_level(0.4) == "critical"
    assert locate_span_in_text("alpha beta alpha", "alpha", used_ranges=[(0, 5)]) == (11, 16)


def test_layer1_metricx_and_comet_scorers_and_llm_critique_parser(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    b1 = _mk_block("b1", "Deep learning scales well.", "深度学习扩展性良好。")
    b2 = _mk_block("b2", "Energy is conserved.", "能量完全消失了。")

    # MetricX-24 [0, 25] error score mapping
    mx = score_blocks_metricx(
        job_id="job_0123456789ab",
        blocks=[b1, b2],
        _predictor=lambda pairs: [1.5, 14.0] if len(pairs) == 2 else [],
    )
    assert len(mx) == 2
    assert mx[0].score == pytest.approx(1.0 - 1.5 / 25.0, abs=1e-4)
    assert mx[0].risk_level == "low"
    assert mx[1].score == pytest.approx(1.0 - 14.0 / 25.0, abs=1e-4)
    assert mx[1].risk_level == "critical"
    assert mx[1].backend == "metricx"

    # Missing local extra raises clear install hint
    monkeypatch.setattr("ubt.engine.qe.qe_local_available", lambda: False)
    with pytest.raises(RuntimeError, match="uv sync --extra qe"):
        score_blocks_metricx(job_id="job_0123456789ab", blocks=[b1])

    # XCOMET-XL native span mapping
    xc = score_blocks_comet(
        job_id="job_0123456789ab",
        blocks=[b1, b2],
        backend="xcomet",
        _predictor=lambda rows: (
            [0.96, 0.52],
            [
                [],
                [{"start": 2, "end": 6, "severity": "critical", "category": "mistranslation"}],
            ],
        ),
    )
    assert xc[0].risk_level == "low"
    assert xc[1].risk_level == "critical"
    assert len(xc[1].error_spans) == 1
    assert xc[1].error_spans[0].text == "完全消失"

    # LLM MQM critique parser locates snippets accurately & tolerates malformed fields
    rec, revised = parse_llm_critique_result(
        job_id="job_0123456789ab",
        block=b2,
        raw={
            "score": 0.42,
            "summary": "含义与原文相反。",
            "error_spans": [
                {
                    "text": "完全消失",
                    "category": "mistranslation",
                    "severity": "critical",
                    "note": "conserved 应译为守恒",
                },
                {"text": "不存在的片段", "category": "omission", "severity": "minor", "note": ""},
            ],
            "revised_translation": "能量是守恒的。",
        },
    )
    assert rec.score == 0.42
    assert rec.risk_level == "critical"
    assert len(rec.error_spans) == 1
    assert rec.error_spans[0].start == 2
    assert rec.error_spans[0].end == 6
    assert revised == "能量是守恒的。"


@pytest.mark.asyncio
async def test_engine_store_api_and_mcp_qe_risk_ranking_and_refine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    md_path = tmp_path / "book.md"
    md_path.write_text(
        "# Distributed Systems\n\n"
        "Consensus algorithms guarantee fault tolerance across 100 cluster nodes [1].\n\n"
        "Quantum Graph Networks accelerate molecular discovery in 2026.\n",
        encoding="utf-8",
    )

    settings = Settings(data_dir=tmp_path / "data", allowed_dirs=str(tmp_path))
    engine = TranslationEngine(settings)
    try:
        summary = engine.create_job(md_path, target_lang="zh")
        jid = summary.job.job_id
        # Run mock LLM worker -> automatically runs Layer 0 QE at completion
        await engine.run_llm_worker(jid, llm_client=MockLlmClient("zh"))

        blocks_seq = engine.store.list_blocks(jid, sort_by="seq")
        assert len(blocks_seq) >= 3
        # Make one block clearly high-risk via manual edit with untranslated English leakage
        target_blk = blocks_seq[-1]
        edit_res = engine.edit_block(
            jid,
            target_blk.block_id,
            "这里故意留下 this long untranslated English sentence inside Chinese text 导致风险飙升。",
        )
        assert edit_res.block.qe_score is not None
        assert edit_res.block.qe_score < 0.86
        assert len(edit_res.block.qe_error_spans) >= 1

        # Risk-descending sort puts the corrupted block at index 0
        blocks_risk = engine.store.list_blocks(jid, sort_by="risk")
        assert blocks_risk[0].block_id == target_blk.block_id

        # Hybrid LLM Top-K critique upgrades top-risk block(s)
        hybrid_summary = await engine.score_job_qe(
            jid,
            backend="hybrid",
            llm_client=MockLlmClient("zh"),
            critique_top_k=1,
        )
        assert hybrid_summary.scored_blocks >= 3

        # Refine single block (preview first, then apply)
        preview = await engine.refine_block(
            jid, target_blk.block_id, llm_client=MockLlmClient("zh"), apply=False
        )
        assert preview.applied is False
        assert preview.revised_translation

        applied = await engine.refine_block(
            jid, target_blk.block_id, llm_client=MockLlmClient("zh"), apply=True
        )
        assert applied.applied is True
        assert applied.block is not None
    finally:
        engine.close()

    # Doctor check includes qe_engine
    report = collect_doctor_report(settings)
    qe_chk = next((c for c in report.checks if c.name == "qe_engine"), None)
    assert qe_chk is not None
    assert qe_chk.ok is True
    assert "layer0" in qe_chk.detail

    # REST API endpoints: /blocks?sort_by=risk, /qe, /qe/scores, /qe/score, /blocks/{id}/refine
    app = create_app(settings)
    with TestClient(app) as client:
        info = client.get("/api/system/info")
        assert info.status_code == 200
        assert "qe_local_available" in info.json()

        r_qe = client.get(f"/api/jobs/{jid}/qe")
        assert r_qe.status_code == 200
        assert r_qe.json()["scored_blocks"] >= 3

        r_scores = client.get(f"/api/jobs/{jid}/qe/scores?limit=5")
        assert r_scores.status_code == 200
        assert len(r_scores.json()) >= 3

        r_blks = client.get(f"/api/jobs/{jid}/blocks?sort_by=risk")
        assert r_blks.status_code == 200
        blks_json = r_blks.json()
        assert blks_json[0]["qe_score"] is not None

        r_score_post = client.post(
            f"/api/jobs/{jid}/qe/score",
            json={"backend": "hybrid", "critique_top_k": 2, "dry_run": True},
        )
        assert r_score_post.status_code == 200
        assert r_score_post.json()["scored_blocks"] >= 3

        r_ref = client.post(
            f"/api/jobs/{jid}/blocks/{target_blk.block_id}/refine",
            json={"dry_run": True, "apply": False},
        )
        assert r_ref.status_code == 200
        assert r_ref.json()["block_id"] == target_blk.block_id

    # MCP ubt_qe_review tool
    monkeypatch.setenv("UBT_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("UBT_ALLOWED_DIRS", str(tmp_path))
    mcp_summary = await ubt_qe_review(jid, action="summary")
    assert mcp_summary["scored_blocks"] >= 3
    mcp_top = await ubt_qe_review(jid, action="top_risk", limit=3)
    assert len(mcp_top["scores"]) >= 1
    mcp_scored = await ubt_qe_review(jid, action="score", backend="auto")
    assert mcp_scored["scored_blocks"] >= 3
    mcp_ref = await ubt_qe_review(
        jid, action="refine", block_id=target_blk.block_id, dry_run=True, apply=False
    )
    assert mcp_ref["block_id"] == target_blk.block_id
