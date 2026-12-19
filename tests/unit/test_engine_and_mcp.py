"""Phase 4 tests: unified WorkUnit TranslationEngine, repair loop, TM prefill, and MCP v2."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from pathlib import Path

import pytest

from ubt.engine import MockLlmClient, Settings, TranslationEngine
from ubt.mcp.server import (
    ubt_claim_work,
    ubt_create_job,
    ubt_edit_block,
    ubt_glossary,
    ubt_job_status,
    ubt_list_issues,
    ubt_list_jobs,
    ubt_submit_work,
    ubt_verify_and_export,
)

pytestmark = pytest.mark.fast


def _write_sample_book(tmp_path: Path) -> Path:
    p = tmp_path / "book.md"
    p.write_text(
        "# Attention Mechanisms\n\n"
        "Transformer relies on Self-attention with formula $Q K^T$ and citation [1].\n\n"
        "| Layer | Dim |\n"
        "| --- | --- |\n"
        "| Encoder | 512 |\n",
        encoding="utf-8",
    )
    return p


def test_builtin_llm_worker_repairs_gate_failures_and_prefills_tm(tmp_path: Path) -> None:
    src = _write_sample_book(tmp_path)
    settings = Settings(data_dir=tmp_path / "data")
    eng = TranslationEngine(settings)
    try:
        eng.store.upsert_glossary_term(
            source_term="Self-attention", target_term="自注意力", strict=True
        )
        summary = eng.create_job(src, target_lang="zh")
        job_id = summary.job.job_id
        assert summary.total_work_units >= 1

        # Flaky LLM: first pass drops citation [1] and misses glossary term; repair pass fixes both!
        class _RepairingLlm:
            def __init__(self) -> None:
                self.calls = 0

            async def translate_batch(
                self,
                *,
                system_prefix: str,
                blocks: Sequence[tuple[str, str]],
                context_before: Sequence[str] = (),
                repair_feedback: dict[str, list[str]] | None = None,
            ) -> dict[str, str]:
                del system_prefix, context_before
                self.calls += 1
                out: dict[str, str] = {}
                for bid, text in blocks:
                    if repair_feedback and bid in repair_feedback:
                        out[bid] = "Transformer 依赖自注意力机制，使用公式 $Q K^T$，见 [1]。"
                    elif "Self-attention" in text:
                        out[bid] = (
                            "Transformer 依赖注意力机制与公式 $Q K^T$。"  # Missing 自注意力 and [1]
                        )
                    elif text.startswith("|"):
                        out[bid] = "| 层 | 维度 |\n| --- | --- |\n| 编码器 | 512 |"
                    else:
                        out[bid] = f"中文：{text}"
                return out

        llm = _RepairingLlm()
        done = asyncio.run(
            eng.run_llm_worker(job_id, llm_client=llm, concurrency=1, max_repair_rounds=2)
        )
        assert llm.calls == 2
        assert done.open_critical_issues == 0
        assert done.open_major_issues == 0
        assert done.verified_blocks == done.translatable_blocks

        exp = eng.verify_and_export(job_id, export_format="html", layout="bilingual")
        assert exp.job_gate.passed is True
        assert Path(exp.artifact.path).exists()
        assert eng.store.get_job(job_id).status == "completed"  # type: ignore[union-attr]

        # Second job on same source should prefill 100% from TM -> 0 work units needed!
        summary2 = eng.create_job(src, target_lang="zh")
        assert summary2.total_work_units == 0
        assert summary2.verified_blocks == summary2.translatable_blocks
    finally:
        eng.close()


def test_mcp_10_tool_agent_workflow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("UBT_DATA_DIR", str(tmp_path / "mcp_data"))
    monkeypatch.setenv("UBT_ALLOWED_DIRS", str(tmp_path))
    src = _write_sample_book(tmp_path)

    # 1. Glossary upsert
    g_res = ubt_glossary(action="upsert", source_term="Self-attention", target_term="自注意力")
    assert g_res["term"]["target_term"] == "自注意力"

    # 2. Create job & list
    created = ubt_create_job(str(src), target_lang="zh")
    job_id = created["job"]["job_id"]
    assert any(j["job_id"] == job_id for j in ubt_list_jobs()["jobs"])

    # 3. Agent claims work & submits deliberately flawed block
    claimed = ubt_claim_work(job_id, worker_id="claude-agent", limit=2)
    assert len(claimed["packages"]) == 1
    pkg = claimed["packages"][0]
    wu_id = pkg["work_unit_id"]
    token = pkg["claim_token"]

    bad_sub = {b["block_id"]: "坏译文缺少术语和引用" for b in pkg["blocks"]}
    sub_res = ubt_submit_work(job_id, wu_id, token, bad_sub)
    assert len(sub_res["failed_blocks"]) >= 1
    assert len(ubt_list_issues(job_id)["issues"]) >= 1

    # 4. Agent fixes failing blocks via ubt_edit_block
    for b in pkg["blocks"]:
        src_t = b["source_text"]
        if "Self-attention" in src_t:
            good = "Transformer 依赖自注意力机制与公式 $Q K^T$，见 [1]。"
        elif src_t.startswith("|"):
            good = "| 层 | 维度 |\n| --- | --- |\n| 编码器 | 512 |"
        else:
            good = f"中文：{src_t}"
        edit_res = ubt_edit_block(job_id, b["block_id"], good)
        assert edit_res["gate_report"]["passed"] is True

    assert ubt_list_issues(job_id)["issues"] == []
    status = ubt_job_status(job_id)
    assert status["verified_blocks"] == status["translatable_blocks"]

    # 5. Verify & export
    exp = ubt_verify_and_export(job_id, export_format="markdown", layout="bilingual")
    assert exp["job_gate"]["passed"] is True
    assert Path(exp["artifact"]["path"]).exists()


def test_mock_llm_client_completes_job(tmp_path: Path) -> None:
    src = tmp_path / "simple.md"
    src.write_text("# Hello\n\nSimple clean paragraph for mock run.\n", encoding="utf-8")
    eng = TranslationEngine(Settings(data_dir=tmp_path / "mdata"))
    try:
        s = eng.create_job(src, target_lang="zh")
        done = asyncio.run(eng.run_llm_worker(s.job.job_id, llm_client=MockLlmClient("zh")))
        assert done.verified_blocks == 2
    finally:
        eng.close()


def test_single_block_fallback_rescues_dropped_block_and_reverify_job(tmp_path: Path) -> None:
    """When a batch call drops one block, isolated single-block fallback rescues it."""
    src = tmp_path / "multi.md"
    src.write_text(
        "# Title\n\nFirst paragraph with details.\n\nSecond paragraph with more details.\n",
        encoding="utf-8",
    )

    class _DroppingBatchLlm:
        async def translate_batch(
            self,
            *,
            system_prefix: str,
            blocks: list[tuple[str, str]],
            context_before: list[str] = (),  # type: ignore[assignment]
            repair_feedback: dict[str, list[str]] | None = None,
        ) -> dict[str, str]:
            del system_prefix, context_before, repair_feedback
            # Drop the last block whenever given >1 block (simulates batch ID-shift drop)
            subset = blocks[:-1] if len(blocks) > 1 else blocks
            return {bid: f"译文：{text}" for bid, text in subset}

    eng = TranslationEngine(Settings(data_dir=tmp_path / "rescue_data"))
    try:
        summary = eng.create_job(src, target_lang="zh")
        done = asyncio.run(
            eng.run_llm_worker(
                summary.job.job_id,
                llm_client=_DroppingBatchLlm(),
                max_repair_rounds=1,
            )
        )
        assert done.pending_blocks == 0
        assert done.verified_blocks == done.translatable_blocks

        reverified = eng.reverify_job(summary.job.job_id)
        assert reverified.verified_blocks == reverified.translatable_blocks
        assert reverified.open_critical_issues == 0

        # Manually introduce a needs_review block (dropped year) and confirm repair_flagged fixes it
        blocks = eng.store.list_blocks(summary.job.job_id)
        target_blk = blocks[-1]
        eng.edit_block(
            summary.job.job_id, target_blk.block_id, "Untranslated English sentence here."
        )
        before = eng.store.get_job_summary(summary.job.job_id)
        assert before is not None and before.needs_review_blocks == 1

        repaired = asyncio.run(
            eng.run_llm_worker(
                summary.job.job_id,
                llm_client=_DroppingBatchLlm(),
                repair_flagged=True,
            )
        )
        assert repaired.needs_review_blocks == 0
        assert repaired.verified_blocks == repaired.translatable_blocks
        assert repaired.job.status == "verifying"
    finally:
        eng.close()
