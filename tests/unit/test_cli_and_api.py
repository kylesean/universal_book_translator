"""Phase 5 tests: UBT v2 8-command CLI, /api/v2 REST+SSE endpoints, and security defaults."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr
from typer.testing import CliRunner

from ubt.api.app import assert_safe_bind, create_app
from ubt.cli.main import app as cli_app
from ubt.engine import Settings

pytestmark = pytest.mark.fast

runner = CliRunner()


def test_security_default_refuses_non_loopback_without_token() -> None:
    assert_safe_bind("127.0.0.1", None)
    assert_safe_bind("localhost", None)
    assert_safe_bind("0.0.0.0", "strong-secret-token")
    with pytest.raises(RuntimeError, match="UBT_API_TOKEN"):
        assert_safe_bind("0.0.0.0", None)


def test_api_auth_middleware_and_full_workflow(tmp_path: Path) -> None:
    settings = Settings(
        data_dir=tmp_path / "api_data",
        api_token=SecretStr("super-secret"),
        allowed_dirs=str(tmp_path),
    )
    app = create_app(settings)
    headers = {"Authorization": "Bearer super-secret"}

    with TestClient(app) as client:
        # Health stays public; other endpoints require token
        assert client.get("/api/system/health").status_code == 200
        assert client.get("/api/jobs").status_code == 401
        assert client.get("/api/jobs", headers=headers).status_code == 200
        assert client.get("/api/system/doctor", headers=headers).status_code == 200

        # Glossary CRUD
        g_resp = client.post(
            "/api/glossaries",
            headers=headers,
            json={"source_term": "Attention", "target_term": "注意力", "strict": True},
        )
        assert g_resp.status_code == 201
        term_id = g_resp.json()["id"]
        assert len(client.get("/api/glossaries", headers=headers).json()) == 1

        # Upload book & run unified work claim/submit/edit/export
        upload = client.post(
            "/api/jobs/upload",
            headers=headers,
            files={"file": ("book.md", b"# Intro\n\nAttention scales cleanly.\n", "text/markdown")},
            data={"target_lang": "zh", "run_llm": "false"},
        )
        assert upload.status_code == 201
        job_id = upload.json()["job"]["job_id"]

        # Claim work via /api/v2
        claimed = client.post(
            f"/api/jobs/{job_id}/work/claim",
            headers=headers,
            json={"worker_id": "test-worker", "limit": 2},
        )
        assert claimed.status_code == 200
        pkg = claimed.json()["packages"][0]

        translations = {
            b["block_id"]: ("引言" if "Intro" in b["source_text"] else "注意力机制优雅扩展。")
            for b in pkg["blocks"]
        }
        submitted = client.post(
            f"/api/jobs/{job_id}/work/submit",
            headers=headers,
            json={
                "work_unit_id": pkg["work_unit_id"],
                "claim_token": pkg["claim_token"],
                "translations": translations,
            },
        )
        assert submitted.status_code == 200
        assert submitted.json()["failed_blocks"] == {}

        # Edit block & check blocks/issues/events SSE
        first_bid = pkg["blocks"][0]["block_id"]
        edited = client.patch(
            f"/api/jobs/{job_id}/blocks/{first_bid}",
            headers=headers,
            json={"translated_text": "第一章 引言"},
        )
        assert edited.status_code == 200
        assert edited.json()["gate_report"]["passed"] is True
        assert client.get(f"/api/jobs/{job_id}/issues", headers=headers).json() == []

        sse = client.get(f"/api/jobs/{job_id}/events", headers=headers)
        assert sse.status_code == 200
        assert "event: job_created" in sse.text

        # Export & download artifact
        exp = client.post(
            f"/api/jobs/{job_id}/export",
            headers=headers,
            json={"export_format": "html", "layout": "bilingual"},
        )
        assert exp.status_code == 200
        art_id = exp.json()["artifact"]["artifact_id"]
        dl = client.get(f"/api/jobs/{job_id}/artifacts/{art_id}", headers=headers)
        assert dl.status_code == 200
        assert "注意力机制优雅扩展" in dl.text

        # Cleanup
        assert client.delete(f"/api/glossaries/{term_id}", headers=headers).status_code == 200
        assert client.delete(f"/api/jobs/{job_id}", headers=headers).status_code == 200


def test_cli_8_commands_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("UBT_DATA_DIR", str(tmp_path / "cli_data"))
    src = tmp_path / "demo.md"
    src.write_text(
        "# Chapter One\n\nBooks are compiled into clean deliverables.\n", encoding="utf-8"
    )
    out_html = tmp_path / "demo_zh.html"

    # 1. config init & show
    assert runner.invoke(cli_app, ["config", "init"]).exit_code == 0
    cfg_res = runner.invoke(cli_app, ["config", "show"])
    assert cfg_res.exit_code == 0
    assert "data_dir" in json.loads(cfg_res.output)

    # 2. doctor
    doc_res = runner.invoke(cli_app, ["doctor", "--json"])
    assert doc_res.exit_code == 0
    assert json.loads(doc_res.output)["version"] == "2.0.0"

    # 3. glossary upsert & list
    assert runner.invoke(cli_app, ["glossary", "upsert", "Books", "书籍"]).exit_code == 0
    assert "书籍" in runner.invoke(cli_app, ["glossary", "list"]).output

    # 4. translate --dry-run
    tr_res = runner.invoke(
        cli_app,
        [
            "translate",
            str(src),
            "--to",
            "zh",
            "--format",
            "html",
            "--layout",
            "bilingual",
            "--dry-run",
            "--allow-issues",
            "-o",
            str(out_html),
        ],
    )
    assert tr_res.exit_code == 0, tr_res.output
    assert out_html.is_file()

    # 5. status --json & re-export to markdown
    st_res = runner.invoke(cli_app, ["status", "--json"])
    assert st_res.exit_code == 0
    jobs = json.loads(st_res.output)
    assert len(jobs) == 1
    job_id = jobs[0]["job_id"]

    out_md = tmp_path / "demo_zh.md"
    exp_res = runner.invoke(
        cli_app, ["export", job_id, "--format", "markdown", "--allow-issues", "-o", str(out_md)]
    )
    assert exp_res.exit_code == 0, exp_res.output
    assert out_md.is_file()

    # 6. serve refuses non-loopback without auth token
    bad_serve = runner.invoke(cli_app, ["serve", "--host", "0.0.0.0"])
    assert bad_serve.exit_code == 1
