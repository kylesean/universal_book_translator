"""Coverage for REST API, CLI, MCP parity, cascade endpoints, fallback reporting, and fonts."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pymupdf
import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from ubt.api.app import create_app
from ubt.cli.main import app as cli_app
from ubt.engine import MockLlmClient, Settings, TranslationEngine
from ubt.mcp import server as mcp_server
from ubt.render.typst.fonts import BUNDLED_FONTS, bundled_script_coverage, can_isolate

pytestmark = pytest.mark.fast


def _make_sample_md(tmp_path: Path) -> Path:
    src = tmp_path / "parity.md"
    src.write_text(
        "# Introduction\n\n"
        "Switch Transformer routes every Token dynamically with sparse expert routing.\n\n"
        "## Experiments\n\n"
        "Switch Transformer improves training speed while preserving Token accuracy.\n",
        encoding="utf-8",
    )
    return src


def test_rest_api_parity_cascade_cancel_glossary_candidates_and_tm_delete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise previously untested REST routes: /info cascade, /cascade, /cancel, /glossary-candidates, /tm/{id}, /run."""
    data_dir = tmp_path / "ubt"
    src = _make_sample_md(tmp_path)
    monkeypatch.setenv("UBT_DATA_DIR", str(data_dir))
    monkeypatch.setenv("UBT_ALLOWED_DIRS", str(tmp_path))

    cfg = Settings(
        data_dir=data_dir,
        strong_model="bonsai25-27b",
        cascade_enabled=True,
        cascade_qe_threshold=0.90,
        cascade_max_fraction=0.20,
    )
    app = create_app(cfg)
    with TestClient(app) as client:
        # 1. System info exposes strong-model cascade metadata
        r_info = client.get("/api/system/info")
        assert r_info.status_code == 200
        info = r_info.json()
        assert info["strong_model"] == "bonsai25-27b"
        assert info["cascade_enabled"] is True
        assert info["cascade_qe_threshold"] == pytest.approx(0.90)

        # 2. Create job + inspect mined glossary candidates
        r_create = client.post(
            "/api/jobs",
            json={"source_path": str(src), "target_lang": "zh", "run_llm": False},
        )
        assert r_create.status_code == 201, r_create.text
        job_id = r_create.json()["job"]["job_id"]

        r_cands = client.get(f"/api/jobs/{job_id}/glossary-candidates")
        assert r_cands.status_code == 200
        terms = [c["term"] for c in r_cands.json()]
        assert any("Switch Transformer" in t for t in terms)

        # 3. Run job dry_run, then cancel cleanly
        r_run = client.post(f"/api/jobs/{job_id}/run?dry_run=true")
        assert r_run.status_code == 200
        assert r_run.json()["status"] == "running"

        r_cancel = client.post(f"/api/jobs/{job_id}/cancel")
        assert r_cancel.status_code == 200
        assert r_cancel.json()["status"] == "cancelled"

        # 4. Cascade polish endpoint (dry_run=true)
        r_casc = client.post(f"/api/jobs/{job_id}/cascade", json={"dry_run": True})
        assert r_casc.status_code == 200
        assert r_casc.json()["enabled"] is True

        # 5. TM delete endpoint
        r_tm_list = client.get("/api/tm")
        assert r_tm_list.status_code == 200
        r_del_missing = client.delete("/api/tm/999999")
        assert r_del_missing.status_code == 404

        # 6. Issues & artifacts return 404 on non-existent job
        assert client.get("/api/jobs/job_000000000000/issues").status_code == 404
        assert client.get("/api/jobs/job_000000000000/artifacts").status_code == 404


def test_export_reports_fallback_used_when_facsimile_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When BabelDOC facsimile fails and fallback_to_reflow=True, ExportResult surfaces fallback_used=True."""
    pdf_path = tmp_path / "paper.pdf"
    pdoc = pymupdf.open()
    pg = pdoc.new_page()
    pg.insert_text((72, 100), "1. Introduction", fontsize=14)
    pg.insert_text((72, 140), "A short paragraph about compilers.", fontsize=11)
    pdoc.save(pdf_path)
    pdoc.close()

    eng = TranslationEngine(Settings(data_dir=tmp_path / "ubt"))
    try:
        summary = eng.create_job(pdf_path, target_lang="zh", pdf_parser="fast")
        job_id = summary.job.job_id
        asyncio.run(eng.run_llm_worker(job_id, llm_client=MockLlmClient("zh")))

        def _boom(*_a: Any, **_k: Any) -> Any:
            raise RuntimeError("Simulated BabelDOC sandbox crash")

        monkeypatch.setattr("ubt.formats.pdf.codec.compile_facsimile_pdf", _boom)
        res = eng.verify_and_export(
            job_id,
            export_format="pdf",
            layout="facsimile",
            allow_issues=True,
            fallback_to_reflow=True,
        )
        assert res.fallback_used is True
        assert "Simulated BabelDOC sandbox crash" in res.fallback_reason
        assert res.artifact.layout_variant == "single"
        assert Path(res.artifact.path).is_file()
    finally:
        eng.close()


def test_cli_qe_glossary_delete_doctor_and_mcp_recompile_execute(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise CLI ubt qe, ubt glossary delete, ubt doctor --json, and MCP ubt_recompile_stale(execute)."""
    data_dir = tmp_path / "ubt"
    src = _make_sample_md(tmp_path)
    monkeypatch.setenv("UBT_DATA_DIR", str(data_dir))
    monkeypatch.setenv("UBT_ALLOWED_DIRS", str(tmp_path))

    runner = CliRunner()

    # 1. Doctor JSON includes strong_model_cascade check
    r_doc = runner.invoke(cli_app, ["doctor", "--json"])
    assert r_doc.exit_code == 0, r_doc.output
    doc_payload = json.loads(r_doc.output)
    names = {c["name"] for c in doc_payload["checks"]}
    assert "strong_model_cascade" in names
    assert "babeldoc_facsimile" in names

    # 2. Glossary upsert + delete via CLI
    r_up = runner.invoke(cli_app, ["glossary", "upsert", "Token", "词元"])
    assert r_up.exit_code == 0, r_up.output
    r_del = runner.invoke(cli_app, ["glossary", "delete", "1"])
    assert r_del.exit_code == 0, r_del.output

    # 3. Create job, translate, run CLI `ubt qe --json`, then MCP recompile execute
    eng = TranslationEngine(Settings(data_dir=data_dir))
    try:
        summary = eng.create_job(src, target_lang="zh")
        job_id = summary.job.job_id
        asyncio.run(eng.run_llm_worker(job_id, llm_client=MockLlmClient("zh")))
        eng.store.upsert_glossary_term(
            scope=job_id, source_term="Token", target_term="词元", strict=False
        )
    finally:
        eng.close()

    r_qe = runner.invoke(cli_app, ["qe", job_id, "--backend", "heuristic", "--json"])
    assert r_qe.exit_code == 0, r_qe.output
    qe_data = json.loads(r_qe.output)
    assert qe_data["summary"]["scored_blocks"] == summary.translatable_blocks

    exec_res = asyncio.run(mcp_server.ubt_recompile_stale(job_id, action="execute", dry_run=True))
    assert exec_res["applied"] is True
    assert exec_res["summary"]["verified_blocks"] == summary.translatable_blocks


def test_typst_fonts_metadata_and_script_coverage() -> None:
    """Verify bundled font definitions and script coverage lookup."""
    assert len(BUNDLED_FONTS) >= 4
    cov = bundled_script_coverage()
    assert "latin" in cov
    assert "cjk" in cov and "hans" in cov
    assert isinstance(can_isolate("zh"), bool)
    assert can_isolate("xx-unknown") is False
