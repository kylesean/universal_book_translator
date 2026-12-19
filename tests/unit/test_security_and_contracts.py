"""Batch 1 regression tests covering W1–W7 and A1–A5 security & contract invariants."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from ubt.api.app import create_app
from ubt.engine import Settings, TranslationEngine
from ubt.ir import BlobStore, Document, ExportOptions, ParagraphPayload, Section
from ubt.mcp.server import _validate_source_path
from ubt.render.typst.compiler import build_typst_source
from ubt.render.typst.markup import escape_typst_string, typst_lang_arguments
from ubt.store.sqlite import SqliteJobStore

pytestmark = pytest.mark.fast


def test_a1_a2_lease_checked_before_mutation_and_unclaimed_rejected(tmp_path: Path) -> None:
    src = tmp_path / "book.md"
    src.write_text("# Title\n\nHello world from a test book.\n", encoding="utf-8")
    eng = TranslationEngine(Settings(data_dir=tmp_path / "data"))
    try:
        summary = eng.create_job(src, target_lang="zh")
        job_id = summary.job.job_id
        units = eng.store.list_work_units(job_id)
        assert len(units) == 1
        wu = units[0]
        bid = wu.block_ids[0]

        # A2: submitting to an UNCLAIMED (pending, claim_token_hash IS NULL) unit must fail
        with pytest.raises(PermissionError, match="not actively claimed"):
            eng.submit_work(
                job_id,
                work_unit_id=wu.work_unit_id,
                claim_token="forged-token",
                translations={bid: "非法篡改译文"},
            )
        # Ensure zero mutation happened
        blk = eng.store.list_blocks(job_id)[0]
        assert blk.translated_text is None
        assert eng.store.list_tm_entries() == []

        # Claim properly, then try submitting with WRONG token -> A1: zero mutation before reject
        pkgs = eng.claim_work(job_id, worker_id="w1", limit=1, lease_seconds=60)
        assert len(pkgs) == 1
        with pytest.raises(PermissionError, match="Invalid claim token"):
            eng.submit_work(
                job_id,
                work_unit_id=pkgs[0].work_unit_id,
                claim_token="wrong-token",
                translations={bid: "未授权写入"},
            )
        blk_after = eng.store.list_blocks(job_id)[0]
        assert blk_after.translated_text is None
        assert eng.store.list_tm_entries() == []

        # Expired lease must also be rejected
        store: SqliteJobStore = eng.store
        with store._lock, store._conn:
            store._conn.execute(
                "UPDATE work_units SET lease_expires_at = '2000-01-01T00:00:00+00:00' WHERE work_unit_id = ?",
                (pkgs[0].work_unit_id,),
            )
        with pytest.raises(PermissionError, match="Lease expired"):
            eng.submit_work(
                job_id,
                work_unit_id=pkgs[0].work_unit_id,
                claim_token=pkgs[0].claim_token,
                translations={bid: "过期租约写入"},
            )
    finally:
        eng.close()


def test_a3_typst_injection_escaped_in_font_and_lang(tmp_path: Path) -> None:
    sec = Section(section_id="s0", title="Demo", level=1, order=0)
    from ubt.ir import Block

    blk = Block(
        block_id="b0",
        section_id="s0",
        order=0,
        payload=ParagraphPayload(text="Hello"),
    )
    doc = Document(
        doc_id="d1",
        source_path=str(tmp_path / "a.md"),
        source_sha256="0" * 64,
        source_format="markdown",
        title="Demo",
        sections=(sec,),
        blocks=(blk,),
    )
    blobs = BlobStore(tmp_path / "blobs")
    evil_font = 'Noto"); #read("/etc/passwd") // "'
    evil_lang = 'zh"); #read("/etc/passwd")'
    typ_src = build_typst_source(
        doc,
        {"b0": "你好"},
        blobs,
        tmp_path / "build",
        ExportOptions(target_lang=evil_lang, font_family=evil_font),
    )
    assert '#read("/etc/passwd")' not in typ_src.replace('\\"', "")
    assert 'lang: "en"' in typst_lang_arguments(evil_lang)
    assert '\\"' in escape_typst_string(evil_font)


def test_w1_w2_w4_w5_w7_a4_a5_api_security_hardening(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    settings = Settings(
        data_dir=data_dir,
        api_token=SecretStr("root-super-secret"),
    )
    app = create_app(settings)
    outside_file = tmp_path / "outside.md"
    outside_file.write_text("# Secret\n\nOutside data dir.\n", encoding="utf-8")

    with TestClient(app) as client:
        # A5: TrustedHost rejects forged Host header (DNS Rebinding)
        bad_host = client.get("/api/system/health", headers={"Host": "evil.example"})
        assert bad_host.status_code == 400

        # W5: Unauthenticated /api/system/info hides sensitive fields
        unauth_info = client.get("/api/system/info")
        assert unauth_info.status_code == 200
        info_json = unauth_info.json()
        assert info_json["auth_enabled"] is True
        assert info_json["data_dir"] is None
        assert info_json["api_base"] is None
        assert info_json["model"] is None

        # A5: Cross-origin state-changing request rejected with 403
        csrf = client.post(
            "/api/auth/session",
            json={"token": "root-super-secret"},
            headers={"Origin": "https://evil.example"},
        )
        assert csrf.status_code == 403

        # W2: Valid login issues random session ID cookie (NOT plaintext root token)
        login = client.post("/api/auth/session", json={"token": "root-super-secret"})
        assert login.status_code == 200
        sid_cookie = login.cookies.get("ubt_session")
        assert sid_cookie is not None
        assert sid_cookie != "root-super-secret"
        assert len(sid_cookie) >= 32

        # Authenticated /api/system/info exposes full config
        auth_info = client.get("/api/system/info").json()
        assert auth_info["data_dir"] == str(data_dir)
        assert auth_info["model"] is not None

        # W7: Negative TM limit rejected with 422
        assert client.get("/api/tm?limit=-1").status_code == 422

        # A4: POST /api/jobs rejects path outside data_dir by default
        outside_resp = client.post(
            "/api/jobs",
            json={"source_path": str(outside_file), "target_lang": "zh"},
        )
        assert outside_resp.status_code == 403

        # Upload & export HTML to verify W1 CSP: sandbox + nosniff and W4 SSE stream_end
        up = client.post(
            "/api/jobs/upload",
            files={"file": ("demo.md", b"# Hello\n\nBody text.\n", "text/markdown")},
            data={"target_lang": "zh", "run_llm": "false"},
        )
        assert up.status_code == 201
        job_id = up.json()["job"]["job_id"]

        exp_html = client.post(
            f"/api/jobs/{job_id}/export",
            json={"export_format": "html", "layout": "single", "allow_issues": True},
        )
        assert exp_html.status_code == 200
        art_id = exp_html.json()["artifact"]["artifact_id"]

        inline_html = client.get(f"/api/jobs/{job_id}/artifacts/{art_id}?inline=1")
        assert inline_html.status_code == 200
        assert inline_html.headers["x-content-type-options"] == "nosniff"
        assert inline_html.headers["content-security-policy"] == "sandbox"

        # W4: SSE emits stream_end for non-running job (prevents 3s reconnect storm)
        sse = client.get(f"/api/jobs/{job_id}/events")
        assert sse.status_code == 200
        assert "event: stream_end" in sse.text

        # W2: DELETE /api/auth/session revokes session server-side; replaying old cookie fails
        client.delete("/api/auth/session")
        replay = client.get("/api/jobs", cookies={"ubt_session": sid_cookie})
        assert replay.status_code == 401

        # W2: Rate limiting after 10 bad login attempts -> 429
        for _ in range(10):
            r = client.post("/api/auth/session", json={"token": "wrong-token"})
            assert r.status_code == 401
        throttled = client.post("/api/auth/session", json={"token": "wrong-token"})
        assert throttled.status_code == 429


def test_a4_mcp_blocks_files_outside_default_roots(tmp_path: Path) -> None:
    outside = Path("/etc/hosts")
    if not outside.is_file():
        pytest.skip("/etc/hosts not present")
    settings = Settings(data_dir=tmp_path / "data")
    with pytest.raises(Exception, match="outside allowed directories"):
        _validate_source_path(str(outside), settings)
