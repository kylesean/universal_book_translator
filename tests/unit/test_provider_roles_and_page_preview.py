"""Three-role Fast/Strong/Vision provider hub, facsimile page attribution, and live page PDF preview tests."""

from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path
from typing import Any

import pymupdf
import pytest
from fastapi.testclient import TestClient

from ubt.api.app import create_app
from ubt.engine import MockLlmClient, Settings, TranslationEngine
from ubt.formats.pdf import codec as pdf_codec_mod
from ubt.store.sqlite import SqliteJobStore

pytestmark = pytest.mark.fast


def _make_multipage_pdf(tmp_path: Path) -> Path:
    pdf_path = tmp_path / "multipage.pdf"
    doc = pymupdf.open()
    for page_num, body in [
        (1, "1. Introduction\nAlpha compilers transform structured documents cleanly."),
        (2, "2. Architecture\nBeta typography aligns equations across columns."),
        (3, "3. Evaluation\nGamma benchmarks confirm high fidelity translation."),
    ]:
        pg = doc.new_page()
        pg.insert_text((72, 90), f"Page {page_num} Header", fontsize=10)
        pg.insert_text((72, 130), body, fontsize=12)
    doc.save(pdf_path)
    doc.close()
    return pdf_path


def test_three_role_providers_crud_and_legacy_db_column_upgrade(tmp_path: Path) -> None:
    """Per-role default scoping across fast/strong/vision + safe local DB column upgrade."""
    db_path = tmp_path / "legacy.sqlite"
    # Simulate an older local ~/.ubt/ubt.sqlite without role/vlm_preset columns
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE providers (
            name TEXT PRIMARY KEY,
            api_base TEXT NOT NULL,
            model TEXT NOT NULL,
            api_key TEXT NOT NULL DEFAULT '',
            timeout_s REAL NOT NULL DEFAULT 120.0,
            max_concurrency INTEGER NOT NULL DEFAULT 4,
            is_default INTEGER NOT NULL DEFAULT 0,
            updated_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        INSERT INTO providers(name, api_base, model, api_key, is_default, updated_at)
        VALUES ('local-fast', 'http://127.0.0.1:9090/v1', 'gemma4-e4b', 'k1', 1, '2026-01-01T00:00:00Z')
        """
    )
    conn.commit()
    conn.close()

    store = SqliteJobStore(db_path)
    try:
        fast = store.get_default_provider(role="fast")
        assert fast is not None
        assert fast.name == "local-fast"
        assert fast.role == "fast"

        # Adding strong & vision providers must NOT clear fast default
        s1 = store.upsert_provider(
            name="local-strong",
            api_base="http://127.0.0.1:9090/v1",
            model="bonsai25-27b",
            role="strong",
            api_key="k2",
        )
        v1 = store.upsert_provider(
            name="local-vision",
            api_base="http://127.0.0.1:9090/v1",
            model="xiaomi-ocr-0",
            role="vision",
            vlm_preset="deepseek-ocr",
            api_key="k3",
        )
        assert s1.is_default is True and s1.role == "strong"
        assert v1.is_default is True and v1.role == "vision" and v1.vlm_preset == "deepseek-ocr"

        assert store.get_default_provider(role="fast").name == "local-fast"  # type: ignore[union-attr]
        assert store.get_default_provider(role="strong").name == "local-strong"  # type: ignore[union-attr]
        assert store.get_default_provider(role="vision").name == "local-vision"  # type: ignore[union-attr]

        # Switching strong default does not touch fast or vision
        store.upsert_provider(
            name="cloud-strong",
            api_base="https://api.openai.com/v1",
            model="gpt-4.1",
            role="strong",
            is_default=True,
        )
        assert store.get_default_provider(role="strong").name == "cloud-strong"  # type: ignore[union-attr]
        assert store.get_default_provider(role="fast").name == "local-fast"  # type: ignore[union-attr]
        assert store.get_default_provider(role="vision").name == "local-vision"  # type: ignore[union-attr]
    finally:
        store.close()


def test_engine_and_api_resolve_strong_and_vision_providers_from_db(tmp_path: Path) -> None:
    """Engine, /system/info, and /system/doctor resolve DB strong & vision providers without env vars."""
    cfg = Settings(
        data_dir=tmp_path / "ubt",
        strong_model=None,
        vlm_endpoint="",
        vlm_model="",
    )
    app = create_app(cfg)
    with TestClient(app) as client:
        r1 = client.put(
            "/api/providers/gemma-fast",
            json={
                "api_base": "http://127.0.0.1:9090/v1",
                "model": "gemma4-e4b",
                "role": "fast",
                "is_default": True,
            },
        )
        assert r1.status_code == 200
        r2 = client.put(
            "/api/providers/bonsai-strong",
            json={
                "api_base": "http://127.0.0.1:9090/v1",
                "model": "bonsai25-27b",
                "role": "strong",
                "is_default": True,
            },
        )
        assert r2.status_code == 200
        r3 = client.put(
            "/api/providers/xiaomi-ocr",
            json={
                "api_base": "http://127.0.0.1:9090/v1",
                "model": "xiaomi-ocr-0",
                "role": "vision",
                "vlm_preset": "deepseek-ocr",
                "is_default": True,
            },
        )
        assert r3.status_code == 200

        info = client.get("/api/system/info").json()
        assert info["model"] == "gemma4-e4b"
        assert info["strong_model"] == "bonsai25-27b"
        assert info["strong_provider"] == "bonsai-strong"
        assert info["vision_model"] == "xiaomi-ocr-0"
        assert info["vision_provider"] == "xiaomi-ocr"

        doc_checks = {
            c["name"]: c["detail"] for c in client.get("/api/system/doctor").json()["checks"]
        }
        assert "bonsai25-27b" in doc_checks["strong_model_cascade"]
        assert "xiaomi-ocr-0" in doc_checks["vision_vlm_parser"]

        eng: TranslationEngine = app.state.engine
        strong_res = eng.resolve_strong_llm_client(target_lang="zh")
        assert strong_res is not None
        assert strong_res[2] == "bonsai25-27b"

        vis_cfg = eng.resolve_vision_config()
        assert vis_cfg == ("http://127.0.0.1:9090/v1", "xiaomi-ocr-0", None, "deepseek-ocr")


def test_facsimile_page_attribution_and_single_page_live_pdf_preview(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_parse_facsimile attributes exact 1-indexed pages and /pages/{n}/preview-pdf streams a valid PDF."""
    pdf_path = _make_multipage_pdf(tmp_path)
    monkeypatch.setenv("UBT_ALLOWED_DIRS", str(tmp_path))

    # Stub BabelDOC canonical IL extraction with paragraphs spanning pages 1, 2, and 3
    fake_paragraphs = [
        "1. Introduction",
        "Alpha compilers transform structured documents cleanly.",
        "2. Architecture",
        "Beta typography aligns equations across columns {v0}.",
        "3. Evaluation",
        "Gamma benchmarks confirm high fidelity translation.",
    ]
    monkeypatch.setattr(
        pdf_codec_mod,
        "extract_babeldoc_paragraphs",
        lambda *_a, **_k: fake_paragraphs,
    )

    cfg = Settings(data_dir=tmp_path / "ubt_fac")
    app = create_app(cfg)
    with TestClient(app) as client:
        r_create = client.post(
            "/api/jobs",
            json={
                "source_path": str(pdf_path),
                "target_lang": "zh",
                "pdf_parser": "facsimile",
                "pdf_render_mode": "reflow",
                "run_llm": False,
            },
        )
        assert r_create.status_code == 201, r_create.text
        job_id = r_create.json()["job"]["job_id"]

        r_blocks = client.get(f"/api/jobs/{job_id}/blocks")
        assert r_blocks.status_code == 200
        blocks: list[dict[str, Any]] = r_blocks.json()
        page_by_text = {b["source_text"]: b["page"] for b in blocks}
        assert page_by_text["Alpha compilers transform structured documents cleanly."] == 1
        assert page_by_text["Beta typography aligns equations across columns {v0}."] == 2
        assert page_by_text["Gamma benchmarks confirm high fidelity translation."] == 3

        # Translate with MockLlmClient then test single-page live PDF preview on page 2
        eng: TranslationEngine = app.state.engine
        asyncio.run(eng.run_llm_worker(job_id, llm_client=MockLlmClient("zh")))

        r_prev = client.get(
            f"/api/jobs/{job_id}/pages/2/preview-pdf",
            headers={"Accept-Encoding": "gzip"},
        )
        assert r_prev.status_code == 200, r_prev.text
        assert r_prev.headers["content-type"].startswith("application/pdf")
        assert "content-encoding" not in r_prev.headers
        assert "frame-ancestors 'self'" in r_prev.headers.get("content-security-policy", "")
        assert r_prev.content.startswith(b"%PDF-")
