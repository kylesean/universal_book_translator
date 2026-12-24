"""Regression tests for all calibrated audit fixes across Store, Formats, Render, Gates, Engine, API, and MCP."""

from __future__ import annotations

import io
import warnings
import zipfile
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from ubt.api.app import create_app
from ubt.api.helpers import parse_glossary_import, validate_provider_url
from ubt.core.env import subprocess_env
from ubt.core.exceptions import DocumentParseError
from ubt.core.pages import parse_pages_spec
from ubt.core.text_decode import sanitize_xml_text
from ubt.core.zip_safety import ZipReadBudget, read_member
from ubt.engine import Settings, TranslationEngine
from ubt.formats import ExportOptions, export_document
from ubt.formats.docx import DocxCodec
from ubt.formats.epub import EpubCodec
from ubt.formats.html import HtmlCodec
from ubt.formats.markdown import MarkdownCodec
from ubt.formats.pdf.codec import PdfCodec, _sort_pdf_blocks_reading_order
from ubt.formats.pdf.vlm_driver import (
    _coerce_vlm_bbox,
    otsl_to_gfm_table,
    parse_vlm_markdown_blocks,
    parse_vlm_structured_lines,
)
from ubt.gates.invariants import (
    check_glossary_enforcement,
    check_math_compile,
    check_table_structure,
)
from ubt.gates.models import GateFinding
from ubt.ir import (
    AssetRef,
    BlobStore,
    Block,
    Document,
    FigurePayload,
    ParagraphPayload,
    Section,
    TablePayload,
    parse_gfm_table,
)
from ubt.mcp.server import _validate_source_path
from ubt.render.typst.compiler import build_typst_source
from ubt.render.typst.markup import render_typst_prose, typst_lang_arguments
from ubt.render.typst.math_ast_transpiler import transpile_latex_ast
from ubt.render.typst.math_transpiler import typstify_math
from ubt.render.typst.typst_math_probe import TypstMathProbe
from ubt.store.models import GlossaryTerm
from ubt.store.sqlite import SqliteJobStore

pytestmark = pytest.mark.fast


def test_tm_like_wildcard_escaping_and_bulk_evict(tmp_path: Path) -> None:
    store = SqliteJobStore(tmp_path / "ubt.sqlite")
    try:
        store.put_tm_entry(
            source_lang="en", target_lang="zh", source_text="Discount 100% off", target_text="全免"
        )
        store.put_tm_entry(
            source_lang="en",
            target_lang="zh",
            source_text="Normal sentence",
            target_text="普通句子",
        )
        store.put_tm_entry(
            source_lang="en",
            target_lang="zh",
            source_text="foo_bar token",
            target_text="下划线词条",
        )

        # Literal "%" matches only the 100% entry, never every row
        pct_rows = store.list_tm_entries(query="%")
        assert len(pct_rows) == 1
        assert "100%" in pct_rows[0].source_text

        # Evicting literal "%" must NOT wipe unrelated entries
        evicted = store.bulk_evict_tm(query="%")
        assert evicted == 1
        remaining = store.list_tm_entries()
        assert len(remaining) == 2

        # Literal "_" matches only foo_bar, not any single character
        us_rows = store.list_tm_entries(query="_")
        assert len(us_rows) == 1
        assert "foo_bar" in us_rows[0].source_text
    finally:
        store.close()


def test_provider_api_base_change_clears_stored_key_and_blocks_metadata_ssrf(
    tmp_path: Path,
) -> None:
    store = SqliteJobStore(tmp_path / "ubt.sqlite")
    try:
        store.upsert_provider(
            name="p1",
            api_base="https://api.example.com/v1",
            model="m1",
            api_key="sk-secret-1234",
        )
        # Same api_base preserves key
        same = store.upsert_provider(
            name="p1",
            api_base="https://api.example.com/v1",
            model="m2",
            api_key=None,
        )
        assert same.api_key_set is True

        # Changing api_base without supplying a new key MUST clear stored secret
        moved = store.upsert_provider(
            name="p1",
            api_base="https://evil.example.org/v1",
            model="m2",
            api_key=None,
        )
        assert moved.api_key_set is False
        secret = store.get_provider("p1")
        assert secret is not None and secret.api_key == ""
    finally:
        store.close()

    with pytest.raises(ValueError, match="blocked"):
        validate_provider_url("http://169.254.169.254/latest/meta-data")
    with pytest.raises(ValueError, match="blocked"):
        validate_provider_url("http://metadata.google.internal/computeMetadata/v1")
    # Local Ollama/vLLM endpoints remain allowed
    assert validate_provider_url("http://127.0.0.1:11434/v1/") == "http://127.0.0.1:11434/v1"


def test_claim_work_blocks_terminal_jobs_and_edit_optimistic_lock(tmp_path: Path) -> None:
    src = tmp_path / "book.md"
    src.write_text("# Ch1\n\nHello world paragraph.\n", encoding="utf-8")
    eng = TranslationEngine(Settings(data_dir=tmp_path / "data"))
    try:
        summary = eng.create_job(src, target_lang="zh")
        jid = summary.job.job_id

        # Optimistic lock protects manual edits from stale revision overwrite
        blocks = eng.store.list_blocks(jid)
        target_blk = next(b for b in blocks if b.translatable)
        manual = eng.edit_block(jid, target_blk.block_id, "人工精准译文。")
        assert manual.block.revision == target_blk.revision + 1

        stale = eng.edit_block(
            jid,
            target_blk.block_id,
            "旧自动修复覆盖译文。",
            expected_revision=target_blk.revision,
        )
        assert stale.block.translated_text == "人工精准译文。"
        assert stale.block.revision == manual.block.revision

        # reverify_job must not bump revision on unchanged text
        eng.reverify_job(jid)
        after_reverify = eng.store.get_block(jid, target_blk.block_id)
        assert after_reverify is not None
        assert after_reverify.revision == manual.block.revision

        # Cancelled jobs cannot have work units claimed
        eng.store.set_job_status(jid, "cancelled")
        assert eng.claim_work(jid, worker_id="w1") == []
    finally:
        eng.close()


def test_pre_heading_sec_0000_preserved_in_epub_and_markdown_assets_clean(tmp_path: Path) -> None:
    md_src = tmp_path / "book.md"
    img_src = tmp_path / "fig.png"
    # Minimal valid 1x1 PNG
    img_src.write_bytes(
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00"
        b"\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0\x00\x00\x03\x01\x01\x00\x18\xdd\x8d\xb0"
        b"\x00\x00\x00\x00IEND\xaeB`\x82"
    )
    md_src.write_text(
        "Pre-heading abstract text.\n\n![Demo](fig.png)\n\n# Chapter 1\n\nBody paragraph.\n",
        encoding="utf-8",
    )
    blobs = BlobStore(tmp_path / "blobs")
    doc = MarkdownCodec().parse(md_src, blobs)
    assert any(s.section_id == "sec_0000" for s in doc.sections)

    # EPUB export must keep pre-heading content
    epub_out = tmp_path / "out.epub"
    EpubCodec().export(doc, {}, blobs, epub_out, ExportOptions(target_lang="en"))
    with zipfile.ZipFile(epub_out, "r") as zf:
        all_xhtml = "\n".join(
            zf.read(n).decode("utf-8") for n in zf.namelist() if n.endswith(".xhtml")
        )
    assert "Pre-heading abstract text." in all_xhtml
    assert "Body paragraph." in all_xhtml

    # Atomic Markdown export via export_document must emit canonical `<stem>_assets/...`
    md_out = tmp_path / "published.md"
    export_document(doc, {}, blobs, md_out, export_format="markdown")
    md_text = md_out.read_text(encoding="utf-8")
    assert "(published_assets/" in md_text
    assert ".ubt_stage_" not in md_text
    assert (tmp_path / "published_assets").is_dir()
    assert not list(tmp_path.glob(".ubt_stage_*"))


def test_zip_budget_charges_aborts_and_docx_fails_closed(tmp_path: Path) -> None:
    zpath = tmp_path / "oversized.docx"
    with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("word/document.xml", b"<w:document>" + b"A" * 2048 + b"</w:document>")

    # Simulate a forged central-directory header claiming 10 bytes while stream yields 512 bytes
    class _ForgedInfo:
        file_size = 10

    class _ForgedZip:
        def getinfo(self, _name: str) -> _ForgedInfo:
            return _ForgedInfo()

        def open(self, _info: object, _mode: str = "r") -> io.BytesIO:
            return io.BytesIO(b"A" * 512)

    budget = ZipReadBudget(max_member_bytes=256, max_total_bytes=1024)
    res2 = read_member(_ForgedZip(), "word/document.xml", budget=budget)  # type: ignore[arg-type]
    assert res2 is None
    assert budget.spent == 257

    # Duplicate ZIP entries must fail closed in DocxCodec.parse
    dup_docx = tmp_path / "dup.docx"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with zipfile.ZipFile(dup_docx, "w") as zf:
            zf.writestr("word/document.xml", "<w:document/>")
            zf.writestr("word/document.xml", "<w:document/>")
    with pytest.raises(DocumentParseError, match="Duplicate ZIP entry"):
        DocxCodec().parse(dup_docx, BlobStore(tmp_path / "blobs"))

    # Over-budget DOCX fails closed instead of silently skipping DOCTYPE checks
    with (
        patch("ubt.formats.docx.read_member", return_value=None),
        pytest.raises(DocumentParseError, match="exceeded decompression safety budget"),
    ):
        DocxCodec().parse(zpath, BlobStore(tmp_path / "blobs2"))


def test_blobstore_svg_hardening_and_html_media_type_escape(tmp_path: Path) -> None:
    blobs = BlobStore(tmp_path / "blobs")
    # UTF-16 script bypass
    utf16_svg = '<svg xmlns="http://www.w3.org/2000/svg"><script>alert(1)</script></svg>'.encode(
        "utf-16"
    )
    with pytest.raises(ValueError, match="Unsafe SVG"):
        blobs.put_bytes(utf16_svg, ext="svg")
    # Namespace-prefixed script
    ns_svg = b'<svg xmlns:s="http://www.w3.org/2000/svg"><s:script>alert(1)</s:script></svg>'
    with pytest.raises(ValueError, match="Unsafe SVG"):
        blobs.put_bytes(ns_svg, ext="svg")
    # Numeric entity javascript URI
    ent_svg = b'<svg xmlns="http://www.w3.org/2000/svg"><a href="&#106;avascript:alert(1)"/></svg>'
    with pytest.raises(ValueError, match="Unsafe SVG"):
        blobs.put_bytes(ent_svg, ext="svg")
    # Safe minimal SVG succeeds
    safe_ref = blobs.put_bytes(
        b'<svg xmlns="http://www.w3.org/2000/svg"><rect width="10" height="10"/></svg>', ext="svg"
    )
    assert safe_ref.ext == "svg"

    # Tampered media_type on deserialized AssetRef is rejected by BlobStore.resolve
    bad_ref = AssetRef(
        sha256=safe_ref.sha256,
        media_type='image/png" onload="alert(1)',
        ext="svg",
    )
    with pytest.raises(ValueError, match="Unsupported asset media_type"):
        blobs.resolve(bad_ref)

    # Normal HtmlCodec export embeds clean data URI
    doc = Document(
        doc_id="d1",
        title="T",
        source_format="html",
        source_sha256="0" * 64,
        sections=(Section(section_id="sec_0000", title="T", level=1, order=0),),
        blocks=(
            Block(
                block_id="b0",
                section_id="sec_0000",
                order=0,
                payload=FigurePayload(asset=safe_ref, caption="Fig"),
            ),
        ),
    )
    out_html = tmp_path / "out.html"
    HtmlCodec().export(doc, {}, blobs, out_html, ExportOptions())
    assert 'src="data:image/svg+xml;base64,' in out_html.read_text(encoding="utf-8")


def test_typst_math_security_recursion_symbols_and_ast() -> None:
    # \\# code-mode bypass rejected
    assert typstify_math(r"a \\#(1+2)") is None
    assert typstify_math("$x + y$") is None
    # Deeply nested \frac fails closed cleanly without RecursionError
    deep = r"\frac{" * 1000 + "1" + "}{1}" * 1000
    assert typstify_math(deep) is None
    # \Leftarrow maps to arrow.l.double, not <=
    assert typstify_math(r"A \Leftarrow B") == "A arrow.l.double B"
    # \text{loss and product} stays a single upright label
    assert typstify_math(r"\text{loss and product}") == '#"loss and product"'
    # Backslash inside CJK label is escaped for Typst string literal
    assert typstify_math(r"\text{总\}") == '#"总\\\\"'
    # Bracketed matrix entry [x] is preserved (not stripped as alignment arg)
    assert (
        transpile_latex_ast(
            r"\begin{pmatrix} [x] & y \\ z & w \end{pmatrix}",
            leaf_transpiler=typstify_math,
        )
        == "mat([x], y; z, w)"
    )
    # TypstMathProbe does not strip single $ and rejects bare $
    assert TypstMathProbe._normalize("$x + y$") == "$x + y$"
    assert TypstMathProbe().check("$x + y$") is False


def test_typst_prose_currency_display_math_and_regional_fonts(tmp_path: Path) -> None:
    assert render_typst_prose("The price rose from $5 to $10.") == (
        r"The price rose from \$5 to \$10."
    )
    assert render_typst_prose("Costs $5 and $10.") == r"Costs \$5 and \$10."
    assert render_typst_prose("Equation $$x^2$$ here.") == "Equation $ x^2 $ here."
    assert typst_lang_arguments("zh-hk") == ', lang: "zh", region: "HK"'
    assert typst_lang_arguments("zh-hant") == ', lang: "zh", region: "TW"'

    doc = Document(
        doc_id="d_ja",
        title="日本語テスト",
        source_format="markdown",
        source_sha256="1" * 64,
        sections=(Section(section_id="sec_0000", title="日本語テスト", level=1, order=0),),
        blocks=(
            Block(
                block_id="b0",
                section_id="sec_0000",
                order=0,
                payload=ParagraphPayload(text="日本語の本文です。"),
            ),
            Block(
                block_id="b1",
                section_id="sec_0000",
                order=1,
                payload=TablePayload(headers=("項目", ""), rows=(("値", "1"),)),
            ),
        ),
    )
    src = build_typst_source(
        doc,
        {},
        BlobStore(tmp_path / "blobs"),
        tmp_path / "build",
        ExportOptions(target_lang="ja"),
    )
    assert src.index("Noto Serif CJK JP") < src.index("Noto Serif CJK SC")
    assert "font: ubt_sans_font" in src
    assert "[**]" not in src


def test_gates_currency_math_cjk_glossary_ragged_table_and_major_block(tmp_path: Path) -> None:
    blk_currency = Block(
        block_id="b1",
        section_id="sec_0000",
        order=0,
        payload=ParagraphPayload(text="We spent $5 million on compute and $x$ variables."),
    )
    assert (
        check_math_compile(blk_currency, "We spent $5 million on compute and $x$ variables.") == []
    )
    assert check_math_compile(blk_currency, "Use `$$` for display math.") == []

    # CJK strict glossary matches inside unspaced Chinese sentences
    blk_zh = Block(
        block_id="b2",
        section_id="sec_0000",
        order=1,
        payload=ParagraphPayload(text="多头自注意力机制"),
    )
    term = GlossaryTerm(
        id=1, scope="global", source_term="自注意力", target_term="self-attention", strict=True
    )
    missed = check_glossary_enforcement(blk_zh, "multi-head mechanism", [term])
    assert len(missed) == 1 and missed[0].passed is False
    assert check_glossary_enforcement(blk_zh, "multi-head self-attention mechanism", [term]) == []

    # Ragged table row is caught even if another row has full column count
    blk_tbl = Block(
        block_id="b3",
        section_id="sec_0000",
        order=2,
        payload=TablePayload(headers=("A", "B", "C"), rows=(("1", "2", "3"), ("4", "5", "6"))),
    )
    ragged_md = "| A | B | C |\n| - | - | - |\n| 1 | 2 |\n| 4 | 5 | 6 |"
    tbl_findings = check_table_structure(blk_tbl, ragged_md)
    assert any(not f.passed and f.gate == "table_structure" for f in tbl_findings)

    # parse_gfm_table supports single-dash and escaped backslash before pipe
    h, r = parse_gfm_table("| Path | Ok |\n| - | - |\n| C:\\\\ | yes |")
    assert h == ("Path", "Ok")
    assert r == (("C:\\\\", "yes"),)

    # verify_and_export blocks on failing major artifact_integrity unless allow_issues=True
    src_md = tmp_path / "doc.md"
    src_md.write_text("# Title\n\nHello world.\n", encoding="utf-8")
    eng = TranslationEngine(Settings(data_dir=tmp_path / "data"))
    try:
        summary = eng.create_job(src_md, target_lang="zh")
        jid = summary.job.job_id
        for b in eng.store.list_blocks(jid):
            if b.translatable:
                eng.edit_block(jid, b.block_id, "中文译文内容。")
        major_fail = [
            GateFinding(
                gate="artifact_integrity",
                severity="major",
                passed=False,
                message="Compiled PDF lacks expected 'zh' script",
            )
        ]
        with (
            patch("ubt.engine.session.check_artifact_integrity", return_value=major_fail),
            pytest.raises(ValueError, match="integrity gate"),
        ):
            eng.verify_and_export(jid, export_format="html")
    finally:
        eng.close()


def test_vlm_parser_pdf_edge_cases_and_core_helpers(tmp_path: Path) -> None:
    # Multi-code-block page must NOT strip outer fences
    two_fences = "```python\nx = 1\n```\n\nProse in middle.\n\n```bash\necho hi\n```"
    blocks = parse_vlm_markdown_blocks(two_fences)
    assert len(blocks) == 3
    assert blocks[0].startswith("```python")
    assert blocks[1] == "Prose in middle."
    assert blocks[2].startswith("```bash")

    # Code fence regex literals containing \(...\) must NOT be rewritten to $...$
    code_with_parens = "```python\npat = r'\\(abc\\)'\n```\n\nMath \\(x + 1\\)."
    blocks2 = parse_vlm_markdown_blocks(code_with_parens)
    assert r"\(abc\)" in blocks2[0]
    assert "$x + 1$" in blocks2[1]

    # OTSL merged cell tags <lcel>/<ucel>/<xcel> and case-insensitive <NL>
    otsl = "<otsl><fcel>A<lcel><NL><fcel>1<fcel>2<NL></otsl>"
    assert "| A |  |" in otsl_to_gfm_table(otsl)
    assert any("| A |" in b for b in parse_vlm_markdown_blocks(otsl))

    # Explicit coord_system="points" preserves point coordinates without multiplying by page size
    assert _coerce_vlm_bbox(
        [0.2, 0.2, 0.8, 0.8], page_w=600.0, page_h=800.0, coord_sys="points"
    ) == (
        0.2,
        0.2,
        0.8,
        0.8,
    )
    # <md> wrapped JSON handled by parse_vlm_structured_lines
    wrapped_json = '<md>{"lines": [{"text": "Hello", "role": "text"}]}</md>'
    lines = parse_vlm_structured_lines(wrapped_json)
    assert len(lines) == 1 and lines[0].text == "Hello"

    # Two-column sort keeps top-spanning title ahead of columns regardless of input order
    items = [
        {"bbox": (40, 260, 260, 320), "lines": [{"spans": [{"text": "left col text one two"}]}]},
        {"bbox": (40, 340, 260, 400), "lines": [{"spans": [{"text": "left col text three four"}]}]},
        {"bbox": (320, 260, 560, 320), "lines": [{"spans": [{"text": "right col text one two"}]}]},
        {
            "bbox": (320, 340, 560, 400),
            "lines": [{"spans": [{"text": "right col text three four"}]}],
        },
        {"bbox": (40, 60, 560, 120), "lines": [{"spans": [{"text": "Spanning Paper Title"}]}]},
    ]
    ordered = _sort_pdf_blocks_reading_order(items, page_width=600.0)
    assert ordered[0]["bbox"] == (40, 60, 560, 120)

    # 0-page PDF raises DocumentParseError instead of IndexError
    empty_pdf = tmp_path / "empty.pdf"
    empty_pdf.write_bytes(
        b"%PDF-1.4\n"
        b"1 0 obj<< /Type /Catalog /Pages 2 0 R >>endobj\n"
        b"2 0 obj<< /Type /Pages /Kids [] /Count 0 >>endobj\n"
        b"xref\n0 3\n0000000000 65535 f \n0000000009 00000 n \n0000000058 00000 n \n"
        b"trailer<< /Size 3 /Root 1 0 R >>\nstartxref\n109\n%%EOF\n"
    )
    with pytest.raises(DocumentParseError, match="0 pages"):
        PdfCodec().parse(empty_pdf, BlobStore(tmp_path / "blobs"))

    # Core helpers
    assert parse_pages_spec(",,,") is None
    assert sanitize_xml_text("col1\text\tval") == "col1\text\tval"
    assert sanitize_xml_text("\text{_head}") == r"\text{_head}"


def test_api_sse_drains_over_200_events_and_import_limits_and_mcp_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = create_app(Settings(data_dir=tmp_path / "data"))
    with TestClient(app) as client:
        src = tmp_path / "data" / "book.md"
        src.parent.mkdir(parents=True, exist_ok=True)
        src.write_text("# Hi\n\nBody.\n", encoding="utf-8")
        created = client.post(
            "/api/jobs",
            json={"source_path": str(src), "target_lang": "zh", "run_llm": False},
        )
        assert created.status_code == 201
        jid = created.json()["job"]["job_id"]

        # Append 230 events (>200 default batch limit) on a non-running job
        store = app.state.engine.store
        for idx in range(230):
            store.append_event(jid, "block_updated", {"idx": idx})

        resp = client.get(f"/api/jobs/{jid}/events")
        assert resp.status_code == 200
        assert resp.text.count("event: block_updated") == 230
        assert "event: stream_end" in resp.text

        # Oversized glossary import returns 413 instead of silently truncating
        too_big = b"a,b\n" * (2 * 1024 * 1024)
        r413 = client.post(
            "/api/glossaries/import",
            files={"file": ("big.csv", io.BytesIO(too_big), "text/csv")},
        )
        assert r413.status_code == 413

    # JSON glossary "strict": "false" parses as False
    parsed_g = parse_glossary_import(
        b'[{"source_term": "Foo", "target_term": "Bar", "strict": "false"}]',
        "g.json",
    )
    assert parsed_g == [("Foo", "Bar", False, "")]

    # MCP default allowlist excludes cwd when UBT_ALLOWED_DIRS is unset
    cwd_file = tmp_path / "cwd_secret.md"
    cwd_file.write_text("secret", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    mcp_cfg = Settings(data_dir=tmp_path / "isolated_data", allowed_dirs="")
    with pytest.raises(Exception, match="outside allowed directories"):
        _validate_source_path(str(cwd_file), mcp_cfg)

    # subprocess_env strips PGPASSWORD, DATABASE_URL, and HF_TOKEN by default
    monkeypatch.setenv("PGPASSWORD", "s3cr3t")
    monkeypatch.setenv("DATABASE_URL", "postgres://user:pw@host/db")
    monkeypatch.setenv("HF_TOKEN", "hf_123")
    clean_env = subprocess_env()
    assert "PGPASSWORD" not in clean_env
    assert "DATABASE_URL" not in clean_env
    assert "HF_TOKEN" not in clean_env
    assert subprocess_env(allow_hf_token=True).get("HF_TOKEN") == "hf_123"
