"""Unit tests for restored console features: Providers, Preflight, Page Preview, Glossary/TM I/O."""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest
from fastapi.testclient import TestClient

from ubt.api.app import create_app
from ubt.engine import Settings

pytestmark = pytest.mark.fast


def _make_sample_pdf(path: Path) -> Path:
    doc = pymupdf.open()
    for i in range(1, 4):
        page = doc.new_page(width=595, height=842)
        page.insert_text((72, 90), f"Chapter {i}: Demo Heading", fontsize=16)
        page.insert_text(
            (72, 130), f"This is body prose on page {i} of the sample book.", fontsize=11
        )
    doc.save(path)
    doc.close()
    return path


def test_provider_crud_key_masking_and_system_info(tmp_path: Path) -> None:
    app = create_app(Settings(data_dir=tmp_path / "data"))
    with TestClient(app) as client:
        # Invalid URL rejected
        bad = client.put(
            "/api/providers/bad",
            json={"api_base": "file:///etc/passwd", "model": "x"},
        )
        assert bad.status_code == 400

        # Create first provider -> auto-marked default, raw key never leaked
        r1 = client.put(
            "/api/providers/deepseek",
            json={
                "api_base": "https://api.deepseek.com/v1",
                "model": "deepseek-chat",
                "api_key": "sk-1234567890abcdef",
                "max_concurrency": 6,
            },
        )
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["is_default"] is True
        assert d1["api_key_set"] is True
        assert "api_key" not in d1
        assert d1["api_key_hint"] == "sk-1...cdef"

        # Editing with blank api_key preserves existing key
        r1_edit = client.put(
            "/api/providers/deepseek",
            json={
                "api_base": "https://api.deepseek.com/v1",
                "model": "deepseek-reasoner",
                "api_key": None,
                "max_concurrency": 8,
            },
        )
        assert r1_edit.status_code == 200
        assert r1_edit.json()["api_key_set"] is True
        assert r1_edit.json()["model"] == "deepseek-reasoner"

        # /api/system/info reflects default DB provider
        info = client.get("/api/system/info").json()
        assert info["model"] == "deepseek-reasoner"
        assert info["api_base"] == "https://api.deepseek.com/v1"
        assert info["api_key_configured"] is True

        # Add second provider and switch default
        r2 = client.put(
            "/api/providers/openai",
            json={
                "api_base": "https://api.openai.com/v1",
                "model": "gpt-4o-mini",
                "api_key": "sk-openai9999",
            },
        )
        assert r2.status_code == 200
        assert r2.json()["is_default"] is False
        sw = client.post("/api/providers/openai/default")
        assert sw.status_code == 200
        assert sw.json()["is_default"] is True
        assert client.get("/api/system/info").json()["model"] == "gpt-4o-mini"

        # Delete default promotes remaining provider
        assert client.delete("/api/providers/openai").status_code == 200
        remaining = client.get("/api/providers").json()
        assert len(remaining) == 1
        assert remaining[0]["name"] == "deepseek"
        assert remaining[0]["is_default"] is True


def test_preflight_assess_page_range_glossary_upload_and_pdf_page_preview(tmp_path: Path) -> None:
    pdf_path = _make_sample_pdf(tmp_path / "book.pdf")
    app = create_app(Settings(data_dir=tmp_path / "data"))
    with TestClient(app) as client:
        # Preflight assess on pages 1-2
        assess = client.post(
            "/api/jobs/assess",
            files={"file": ("book.pdf", pdf_path.read_bytes(), "application/pdf")},
            data={"pages": "1-2"},
        )
        assert assess.status_code == 200
        aj = assess.json()
        assert aj["format"] == "pdf"
        assert aj["page_count"] == 3
        assert aj["estimated_blocks"] >= 2
        assert aj["estimated_tokens"] > 0

        # Upload PDF with pages="1" and per-book CSV glossary
        csv_glossary = (
            b"source_term,target_term,strict,notes\nDemo,\xe7\xa4\xba\xe4\xbe\x8b,true,test\n"
        )
        up = client.post(
            "/api/jobs/upload",
            files=[
                ("file", ("book.pdf", pdf_path.read_bytes(), "application/pdf")),
                ("glossary_file", ("book.csv", csv_glossary, "text/csv")),
            ],
            data={"target_lang": "zh", "pages": "1", "run_llm": "false"},
        )
        assert up.status_code == 201
        job_id = up.json()["job"]["job_id"]

        # Blocks include 1-based page number for PDF source preview
        blocks = client.get(f"/api/jobs/{job_id}/blocks").json()
        assert blocks
        assert all(b["page"] == 1 for b in blocks)

        # Render page 1 PNG
        img = client.get(f"/api/jobs/{job_id}/pages/1/image")
        assert img.status_code == 200
        assert img.headers["content-type"] == "image/png"
        assert img.headers["x-content-type-options"] == "nosniff"
        assert img.content.startswith(b"\x89PNG")

        # Out-of-range page returns 404
        assert client.get(f"/api/jobs/{job_id}/pages/99/image").status_code == 404

        # Per-job glossary term was ingested
        terms = client.get(f"/api/glossaries?scope={job_id}").json()
        assert any(t["source_term"] == "Demo" and t["target_term"] == "示例" for t in terms)


def test_glossary_and_tm_import_export_and_bulk_evict(tmp_path: Path) -> None:
    app = create_app(Settings(data_dir=tmp_path / "data"))
    with TestClient(app) as client:
        # Import Glossary JSON + Export
        g_json = b'[{"source_term":"Attention","target_term":"\xe6\xb3\xa8\xe6\x84\x8f\xe5\x8a\x9b","strict":true}]'
        imp_g = client.post(
            "/api/glossaries/import",
            files={"file": ("g.json", g_json, "application/json")},
            data={"scope": "global"},
        )
        assert imp_g.status_code == 200
        assert imp_g.json()["imported"] == 1

        exp_g = client.get("/api/glossaries/export")
        assert exp_g.status_code == 200
        assert "注意力" in exp_g.text

        # Import TMX (including DOCTYPE that must be stripped safely!)
        tmx = (
            '<?xml version="1.0" encoding="utf-8"?>'
            '<!DOCTYPE tmx [ <!ENTITY x "evil"> ]>'
            '<tmx version="1.4"><body>'
            '<tu><tuv xml:lang="en"><seg>Hello world</seg></tuv>'
            '<tuv xml:lang="zh"><seg>你好世界</seg></tuv></tu>'
            '<tu><tuv xml:lang="en"><seg>Second sentence</seg></tuv>'
            '<tuv xml:lang="zh"><seg>第二句话</seg></tuv></tu>'
            "</body></tmx>"
        ).encode()
        imp_tm = client.post(
            "/api/tm/import",
            files={"file": ("sample.tmx", tmx, "application/xml")},
        )
        assert imp_tm.status_code == 200
        assert imp_tm.json()["imported"] == 2

        exp_tm = client.get("/api/tm/export")
        assert exp_tm.status_code == 200
        assert "你好世界" in exp_tm.text

        # Bulk evict matching query
        evict = client.post("/api/tm/evict", json={"query": "Hello"})
        assert evict.status_code == 200
        assert evict.json()["deleted"] == 1
        remaining_tm = client.get("/api/tm").json()
        assert len(remaining_tm) == 1
        assert remaining_tm[0]["source_text"] == "Second sentence"
