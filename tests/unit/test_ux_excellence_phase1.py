"""Unit tests for Phase 1 UX Excellence: crash self-healing, pause/resume, and real LLM telemetry."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from ubt.api.app import create_app
from ubt.engine import MockLlmClient, OpenAICompatibleClient, Settings, TranslationEngine
from ubt.engine.llm import _extract_usage

pytestmark = pytest.mark.fast


def _make_book(tmp_path: Path) -> Path:
    src = tmp_path / "book.md"
    src.write_text(
        "# Chapter One\n\n"
        "Alpha paragraph explaining deterministic compilers.\n\n"
        "Beta paragraph explaining verifiable pipelines.\n\n"
        "# Chapter Two\n\n"
        "Gamma paragraph about structured translations.\n",
        encoding="utf-8",
    )
    return src


def test_crash_self_healing_recovers_running_jobs_and_claimed_leases(tmp_path: Path) -> None:
    """Simulated crash mid-run leaves status=running + claimed work_unit; startup recovers cleanly."""
    data_dir = tmp_path / "ubt"
    src = _make_book(tmp_path)
    cfg = Settings(data_dir=data_dir)
    eng = TranslationEngine(cfg)
    try:
        summary = eng.create_job(src, target_lang="zh")
        job_id = summary.job.job_id

        # Claim 1 unit (simulates active worker mid-flight) -> status becomes 'running'
        claimed = eng.claim_work(job_id, worker_id="crashed-worker", limit=1)
        assert len(claimed) == 1
        assert eng.store.get_job(job_id).status == "running"  # type: ignore[union-attr]
        assert any(w.status == "claimed" for w in eng.store.list_work_units(job_id))
    finally:
        eng.close()

    # Booting the FastAPI app lifespan must automatically recover running jobs into paused
    app = create_app(cfg)
    with TestClient(app) as client:
        r = client.get(f"/api/jobs/{job_id}")
        assert r.status_code == 200
        body = r.json()
        assert body["job"]["status"] == "paused"

        # Active claimed work unit must be released back to pending
        eng2 = app.state.engine
        units = eng2.store.list_work_units(job_id)
        assert all(w.status == "pending" for w in units)

        # Resuming via /run?dry_run=true completes cleanly
        r_run = client.post(f"/api/jobs/{job_id}/run?dry_run=true")
        assert r_run.status_code == 200
        assert r_run.json()["status"] == "running"


def test_pause_endpoint_and_resume_preserves_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """POST /pause sets status=paused, releases leases, blocks stray claims, and allows resume."""
    data_dir = tmp_path / "ubt"
    src = _make_book(tmp_path)
    monkeypatch.setenv("UBT_ALLOWED_DIRS", str(tmp_path))
    cfg = Settings(data_dir=data_dir)
    app = create_app(cfg)

    with TestClient(app) as client:
        r_create = client.post(
            "/api/jobs",
            json={"source_path": str(src), "target_lang": "zh", "run_llm": False},
        )
        assert r_create.status_code == 201
        job_id = r_create.json()["job"]["job_id"]

        eng: TranslationEngine = app.state.engine
        claimed = eng.claim_work(job_id, worker_id="w1", limit=1)
        assert len(claimed) == 1

        r_pause = client.post(f"/api/jobs/{job_id}/pause")
        assert r_pause.status_code == 200
        assert r_pause.json() == {"job_id": job_id, "status": "paused"}

        # Stray worker claim while paused must return empty without flipping back to running
        assert eng.claim_work(job_id, worker_id="stray", limit=1) == []
        assert eng.store.get_job(job_id).status == "paused"  # type: ignore[union-attr]

        # Calling run_llm_worker while paused respects paused state; explicit resume runs cleanly
        eng.store.set_job_status(job_id, "running", detail="Resumed")
        done = asyncio.run(eng.run_llm_worker(job_id, llm_client=MockLlmClient("zh")))
        assert done.job.status == "verifying"
        assert done.verified_blocks == done.translatable_blocks
        assert done.remaining_src_chars == 0


def test_usage_extraction_and_real_telemetry_accumulation(tmp_path: Path) -> None:
    """OpenAICompatibleClient captures OpenAI/Anthropic/llama.cpp usage and flushes to job_usage."""
    # OpenAI prompt_tokens_details.cached_tokens
    assert _extract_usage(
        {
            "usage": {
                "prompt_tokens": 1200,
                "completion_tokens": 350,
                "prompt_tokens_details": {"cached_tokens": 900},
            }
        }
    ) == (1200, 350, 900)

    # llama.cpp timings.cache_n fallback
    assert _extract_usage(
        {
            "usage": {"prompt_tokens": 800, "completion_tokens": 200},
            "timings": {"cache_n": 640},
        }
    ) == (800, 200, 640)

    # End-to-end mocked HTTP transport verifying drain_usage() -> JobSummary.usage + work_completed preview
    async def _run_e2e() -> tuple[Any, list[Any]]:
        def _handler(request: httpx.Request) -> httpx.Response:
            payload = json.loads(request.content.decode("utf-8"))
            user_msg = json.loads(payload["messages"][1]["content"])
            blocks = user_msg.get("blocks", [])
            translations = [
                {"block_id": b["block_id"], "text": f"译文：{b['source']}"} for b in blocks
            ]
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "content": json.dumps(
                                    {"translations": translations}, ensure_ascii=False
                                )
                            },
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 1000,
                        "completion_tokens": 250,
                        "prompt_tokens_details": {"cached_tokens": 750},
                    },
                },
            )

        transport = httpx.MockTransport(_handler)
        client = OpenAICompatibleClient(model="gemma4-e4b", api_base="http://mock.local/v1")
        client._client = httpx.AsyncClient(transport=transport)
        client._client_loop = asyncio.get_running_loop()

        eng = TranslationEngine(
            Settings(data_dir=tmp_path / "ubt_tel", enable_book_memory_prescan=False)
        )
        try:
            src = _make_book(tmp_path)
            summary = eng.create_job(src, target_lang="zh")
            assert summary.remaining_src_chars > 0
            final = await eng.run_llm_worker(
                summary.job.job_id,
                llm_client=client,
                concurrency=1,
                prescan_memory=False,
                enable_cascade=False,
            )
            events = eng.store.list_events(summary.job.job_id)
            return final, events
        finally:
            await client.aclose()
            eng.close()

    final, events = asyncio.run(_run_e2e())
    assert final.usage.llm_requests >= 1
    assert final.usage.prompt_tokens >= 1000
    assert final.usage.completion_tokens >= 250
    assert final.usage.cached_tokens >= 750
    assert final.usage.translated_src_chars > 0
    assert final.usage.elapsed_ms >= 1
    assert final.remaining_src_chars == 0

    completed_events = [ev for ev in events if ev.kind == "work_completed"]
    assert completed_events
    preview = completed_events[0].payload.get("preview")
    assert isinstance(preview, dict)
    assert preview.get("block_id")
    assert preview.get("source_excerpt")
    assert "译文：" in preview.get("translated_excerpt", "")
