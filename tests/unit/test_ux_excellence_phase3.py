"""Unit tests for Phase 3 UX Excellence: chapter-scoped trial translation & zero-friction SPA serving."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from ubt.api import app as app_mod
from ubt.api.app import _resolve_console_static_dir, create_app
from ubt.api.helpers import assess_document_file
from ubt.engine import MockLlmClient, Settings, TranslationEngine

pytestmark = pytest.mark.fast


def _make_four_chapter_book(tmp_path: Path) -> Path:
    src = tmp_path / "four_chapters.md"
    src.write_text(
        "# Chapter One\n\n"
        "Alpha compilers convert source books into structured AST blocks.\n\n"
        "# Chapter Two\n\n"
        "Beta memory preserves character names across chapters.\n\n"
        "# Chapter Three\n\n"
        "Gamma gates enforce strict glossary and anchor invariants.\n\n"
        "# Chapter Four\n\n"
        "Delta exporters render publication quality PDFs.\n",
        encoding="utf-8",
    )
    return src


def test_assess_returns_sections_for_structured_non_pdf_book(tmp_path: Path) -> None:
    """assess_document_file exposes chapter breakdown for multi-section Markdown/EPUB/DOCX/HTML."""
    src = _make_four_chapter_book(tmp_path)
    res = assess_document_file(src, filename=src.name)
    assert res["format"] == "markdown"
    sections = res["sections"]
    assert len(sections) == 4
    assert [s["title"] for s in sections] == [
        "Chapter One",
        "Chapter Two",
        "Chapter Three",
        "Chapter Four",
    ]
    assert all(s["estimated_blocks"] >= 2 and s["estimated_chars"] > 10 for s in sections)


def test_chapter_scoped_trial_and_zero_rework_expand_scope(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """trial_sections translates ONLY the first N chapters; expand-scope schedules the rest with 0 rework."""
    src = _make_four_chapter_book(tmp_path)
    monkeypatch.setenv("UBT_ALLOWED_DIRS", str(tmp_path))
    cfg = Settings(data_dir=tmp_path / "ubt_trial")
    app = create_app(cfg)

    with TestClient(app) as client:
        r_create = client.post(
            "/api/jobs",
            json={
                "source_path": str(src),
                "target_lang": "zh",
                "trial_sections": 2,
                "run_llm": False,
            },
        )
        assert r_create.status_code == 201, r_create.text
        body = r_create.json()
        job_id = body["job"]["job_id"]
        assert body["job"]["config"]["trial_scope"] is True
        assert len(body["job"]["config"]["selected_section_ids"]) == 2
        assert body["job"]["config"]["remaining_section_count"] == 2

        eng: TranslationEngine = app.state.engine
        selected_secs = set(body["job"]["config"]["selected_section_ids"])

        # Run worker: MUST translate only chapters 1 & 2 and NOT leak rescue pass into chapters 3 & 4
        done_trial = asyncio.run(eng.run_llm_worker(job_id, llm_client=MockLlmClient("zh")))
        assert done_trial.job.status == "verifying"

        blocks_after_trial = eng.store.list_blocks(job_id)
        trial_revisions: dict[str, int] = {}
        for blk in blocks_after_trial:
            if not blk.translatable:
                continue
            if blk.section_id in selected_secs:
                assert blk.status == "verified"
                assert blk.translated_text
                trial_revisions[blk.block_id] = blk.revision
            else:
                assert blk.status == "pending"
                assert blk.translated_text is None

        # Expand scope via REST (execute=False so we inspect cleanly before running MockLlmClient)
        r_exp = client.post(f"/api/jobs/{job_id}/expand-scope", json={"execute": False})
        assert r_exp.status_code == 200, r_exp.text
        exp = r_exp.json()
        assert len(exp["added_sections"]) == 2
        assert exp["scheduled_blocks"] >= 4
        assert exp["scheduled_work_units"] >= 1
        assert exp["remaining_section_count"] == 0

        # Finish remaining chapters and verify chapters 1 & 2 had ZERO rework (revisions unchanged)
        done_full = asyncio.run(eng.run_llm_worker(job_id, llm_client=MockLlmClient("zh")))
        assert done_full.verified_blocks == done_full.translatable_blocks
        assert done_full.job.config["trial_scope"] is False

        for blk in eng.store.list_blocks(job_id):
            if blk.block_id in trial_revisions:
                assert blk.revision == trial_revisions[blk.block_id]


def test_zero_friction_console_resolution_and_unbuilt_onboarding_page(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Serves auto-resolved web/dist in source checkouts and friendly onboarding HTML when unbuilt."""
    # In this source checkout, web/dist was built by Vite so auto-resolution finds index.html
    resolved = _resolve_console_static_dir()
    assert resolved is not None
    assert (resolved / "index.html").is_file()

    # When neither ubt/api/static nor web/dist is present, `/` returns 200 branded onboarding HTML
    monkeypatch.setattr(app_mod, "_resolve_console_static_dir", lambda: None)
    app = create_app(Settings(data_dir=tmp_path / "ubt_spa"))
    with TestClient(app) as client:
        r_root = client.get("/")
        assert r_root.status_code == 200
        assert "text/html" in r_root.headers.get("content-type", "")
        assert "bun run build" in r_root.text
        assert r_root.headers.get("x-content-type-options") == "nosniff"
