"""Batch 2 regression tests covering B6–B15 and C-tier hardening."""

from __future__ import annotations

import asyncio
import io
import zipfile
from collections.abc import Sequence
from pathlib import Path

import pymupdf
import pytest
from fastapi.testclient import TestClient
from mcp.server.mcpserver.exceptions import ToolError
from PIL import Image

from ubt.api.app import create_app
from ubt.core.text_decode import decode_markup
from ubt.core.xml_safety import assert_no_doctype, strip_doctype_declarations
from ubt.engine import Settings, TranslationEngine
from ubt.formats import DocxCodec, EpubCodec, ExportOptions, export_document, parse_document
from ubt.formats.pdf.vlm_driver import parse_vlm_markdown_blocks
from ubt.gates.invariants import (
    check_artifact_integrity,
    check_completeness_and_language,
    check_math_compile,
    check_reference_conservation,
)
from ubt.ir import (
    BlobStore,
    Block,
    Document,
    FigurePayload,
    FormulaPayload,
    ListPayload,
    ParagraphPayload,
    Section,
)
from ubt.mcp.server import _parse_pages_spec
from ubt.render.typst.compiler import build_typst_source
from ubt.render.typst.typst_math_probe import TypstMathProbe

pytestmark = pytest.mark.fast


def _mk_block(text: str, bid: str = "b00000") -> Block:
    return Block(
        block_id=bid,
        section_id="sec_0000",
        order=0,
        payload=ParagraphPayload(text=text),
    )


def test_b7_math_currency_no_false_positive_and_display_math_checked() -> None:
    blk = _mk_block("The price is $100 today.")
    assert check_math_compile(blk, "今天的价格是 $100。") == []

    bad_display = check_math_compile(blk, r"结果如下：$$\frac{a}{$$")
    assert any(not f.passed for f in bad_display)

    unbalanced_display = check_math_compile(blk, "公式 $$x + y")
    assert any(f.severity == "critical" for f in unbalanced_display)


def test_c_gates_repetition_and_numeric_unit_conservation() -> None:
    blk = _mk_block("The Base model has 65M parameters and 98.5% accuracy in 2025.")
    missing_num = check_reference_conservation(blk, "基础模型在当年达到了很高准确率。")
    assert any("numeric/unit" in f.message for f in missing_num)

    ok_num = check_reference_conservation(blk, "基础模型在 2025 年有 65M 参数，准确率达 98.5%。")
    assert ok_num == []

    rep_text = "这是一段异常重复的幻觉测试句子。" * 5
    rep_findings = check_completeness_and_language(blk, rep_text, target_lang="zh")
    assert any("repetition" in f.message.lower() for f in rep_findings)


def test_b6_export_blocks_major_by_default_and_allows_override(tmp_path: Path) -> None:
    src = tmp_path / "book.md"
    src.write_text("# Transformer\n\nTransformer has 65M params.\n", encoding="utf-8")
    eng = TranslationEngine(Settings(data_dir=tmp_path / "data"))
    try:
        eng.store.upsert_glossary_term(
            scope="global", source_term="Transformer", target_term="变换器", strict=True
        )
        summary = eng.create_job(src, target_lang="zh")
        job_id = summary.job.job_id
        # Submit a translation violating strict glossary (major, not critical)
        pkgs = eng.claim_work(job_id, worker_id="w1", limit=1)
        eng.submit_work(
            job_id,
            work_unit_id=pkgs[0].work_unit_id,
            claim_token=pkgs[0].claim_token,
            translations={
                pkgs[0].blocks[0].block_id: "转换架构",
                pkgs[0].blocks[1].block_id: "该架构拥有 65M 参数。",
            },
        )
        with pytest.raises(ValueError, match="major gate issue"):
            eng.verify_and_export(job_id, export_format="markdown", allow_issues=False)

        forced = eng.verify_and_export(job_id, export_format="markdown", allow_issues=True)
        assert forced.artifact.size_bytes > 0
    finally:
        eng.close()


def test_b8_epub_with_image_produces_valid_xml_and_packs_images(tmp_path: Path) -> None:
    blobs = BlobStore(tmp_path / "blobs")
    buf = io.BytesIO()
    Image.new("RGB", (20, 20), color=(20, 120, 200)).save(buf, format="PNG")
    ref = blobs.put_bytes(buf.getvalue(), media_type="image/png", alt="Sample chart")

    sec = Section(section_id="sec_0000", title="Ch 1", level=1, order=0)
    blocks = (
        Block(block_id="b0", section_id="sec_0000", order=0, payload=ParagraphPayload(text="Hi")),
        Block(
            block_id="b1",
            section_id="sec_0000",
            order=1,
            payload=FigurePayload(asset=ref, caption="Fig 1"),
            translatable=False,
        ),
    )
    doc = Document(
        doc_id="doc_epub",
        source_path=str(tmp_path / "in.md"),
        source_sha256="a" * 64,
        source_format="markdown",
        title="Book With Figure",
        sections=(sec,),
        blocks=blocks,
    )
    out_epub = tmp_path / "out.epub"
    EpubCodec().export(doc, {"b0": "你好世界"}, blobs, out_epub, ExportOptions(target_lang="zh"))

    # Gate 6 parses every chapter XHTML with strict XML parser -> must pass cleanly
    assert check_artifact_integrity(out_epub, export_format="epub", target_lang="zh") == []
    with zipfile.ZipFile(out_epub, "r") as zf:
        names = zf.namelist()
        assert any(n.startswith("OEBPS/images/") and n.endswith(".png") for n in names)
        chap = zf.read("OEBPS/chap_0000.xhtml").decode("utf-8")
        assert "<img " in chap and "/>" in chap


def test_b9_b10_xml_safety_and_utf32le_decode_and_docx_xxe(tmp_path: Path) -> None:
    # B10: UTF-32LE BOM must not be misread as UTF-16
    raw_u32 = "Hello 世界".encode("utf-32-le")
    assert decode_markup(b"\xff\xfe\x00\x00" + raw_u32) == "Hello 世界"

    # B9: 20-layer nested DOCTYPE smuggling
    nested = "x"
    for _ in range(20):
        nested = f"<!DO{nested}CTYPE foo>"
    assert "DOCTYPE" not in strip_doctype_declarations(nested).upper()

    # B9: Comment containing `]` inside DOCTYPE internal subset
    tricky = '<!DOCTYPE root [ <!-- ] --> <!ENTITY x "y"> ]><root/>'
    assert strip_doctype_declarations(tricky) == "<root/>"

    # B9: >64 bytes whitespace before UTF-16LE DOCTYPE
    u16_payload = (" " * 120 + "<!DOCTYPE foo><root/>").encode("utf-16-le")
    with pytest.raises(Exception, match="DOCTYPE"):
        assert_no_doctype(u16_payload, context="test.xml")

    # B9: DOCX carrying DOCTYPE in word/document.xml rejected by DocxCodec
    evil_docx = tmp_path / "evil.docx"
    with zipfile.ZipFile(evil_docx, "w") as zf:
        zf.writestr("word/document.xml", '<?xml version="1.0"?><!DOCTYPE foo><w:document/>')
    with pytest.raises(Exception, match="DOCTYPE"):
        DocxCodec().parse(evil_docx, BlobStore(tmp_path / "blobs"))


def test_b11_api_job_id_validation_upload_limit_and_delete_cleanup(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path / "data", max_upload_mb=1)
    app = create_app(settings)
    with TestClient(app) as client:
        assert client.get("/api/jobs/../../etc/passwd").status_code in {400, 404}
        assert client.get("/api/jobs/not_a_valid_id").status_code == 400

        oversized = b"x" * (1024 * 1024 + 64)
        res = client.post(
            "/api/jobs/upload",
            files={"file": ("big.md", oversized, "text/markdown")},
            data={"target_lang": "zh"},
        )
        assert res.status_code == 413

        ok = client.post(
            "/api/jobs/upload",
            files={"file": ("small.md", b"# Hi\n\nBody.\n", "text/markdown")},
            data={"target_lang": "zh"},
        )
        assert ok.status_code == 201
        jid = ok.json()["job"]["job_id"]
        assert settings.job_dir(jid).exists()
        assert client.delete(f"/api/jobs/{jid}").status_code == 200
        assert not settings.job_dir(jid).exists()


def test_b12_b14_b15_typst_fence_probe_blob_svg_two_col_pdf_and_pages_dos(tmp_path: Path) -> None:
    # B12: Dynamic fence & block-comment probe rejection
    assert TypstMathProbe().check("x /* comment */ + y") is False
    blobs = BlobStore(tmp_path / "blobs")
    with pytest.raises(ValueError, match="Unsafe SVG"):
        blobs.put_bytes(b"<svg><script>alert(1)</script></svg>", ext="svg")

    sec = Section(section_id="s0", title="T", level=1, order=0)
    doc = Document(
        doc_id="d1",
        source_path=str(tmp_path / "a.md"),
        source_sha256="b" * 64,
        source_format="markdown",
        title="T",
        sections=(sec,),
        blocks=(
            Block(
                block_id="b0",
                section_id="s0",
                order=0,
                payload=FormulaPayload(latex="```bad```", display=True),
                translatable=False,
            ),
            Block(
                block_id="b1",
                section_id="s0",
                order=1,
                payload=ListPayload(items=("2025 revenue grew",), ordered=False),
            ),
        ),
    )
    typ = build_typst_source(doc, {"b1": "- 2025 营收增长"}, blobs, tmp_path / "b", ExportOptions())
    assert "2025 营收增长" in typ

    # B14: Refuses overwriting source_path
    src_file = tmp_path / "a.md"
    src_file.write_text("# A\n", encoding="utf-8")
    with pytest.raises(ValueError, match="overwrite source"):
        export_document(doc, {}, blobs, src_file, export_format="markdown", source_path=src_file)

    # B14: Malformed VLM JSON raises ValueError instead of passing raw JSON as prose
    with pytest.raises(ValueError, match="malformed JSON"):
        parse_vlm_markdown_blocks("{broken json")

    # B14: Two-column PDF reading order (left col top->bottom before right col)
    pdf_path = tmp_path / "two_col.pdf"
    pdoc = pymupdf.open()
    pg = pdoc.new_page(width=600, height=800)
    pg.insert_text((40, 100), "Left paragraph one", fontsize=11)
    pg.insert_text((40, 200), "Left paragraph two", fontsize=11)
    pg.insert_text((340, 100), "Right paragraph one", fontsize=11)
    pg.insert_text((340, 200), "Right paragraph two", fontsize=11)
    pdoc.save(pdf_path)
    pdoc.close()
    parsed_pdf = parse_document(pdf_path, BlobStore(tmp_path / "pblobs"), pdf_parser="fast")
    assert parsed_pdf.page_geometry is not None
    assert parsed_pdf.page_geometry.columns == 2
    texts = [b.source_text for b in parsed_pdf.blocks]
    assert texts.index("Left paragraph two") < texts.index("Right paragraph one")

    # B15: Oversized page range rejected (DoS guard)
    with pytest.raises(ToolError, match="Invalid or oversized"):
        _parse_pages_spec("1-100000000")


def test_b13_repair_loop_ignores_hallucinated_block_id(tmp_path: Path) -> None:
    calls = 0

    class _HallucinatingLlm:
        async def translate_batch(
            self,
            *,
            system_prefix: str,
            blocks: Sequence[tuple[str, str]],
            context_before: Sequence[str] = (),
            repair_feedback: dict[str, list[str]] | None = None,
        ) -> dict[str, str]:
            nonlocal calls
            calls += 1
            del system_prefix, context_before
            if repair_feedback:
                return {"hallucinated_id": "不应崩溃", blocks[0][0]: "正常中文修复译文 $x + y$。"}
            # Round 1 returns unbalanced math so math_compile genuinely fails and triggers repair
            return {bid: "不平衡公式 $x + y 触发修复循环。" for bid, _ in blocks}

    src = tmp_path / "repair.md"
    src.write_text(
        "# Heading\n\nCompute the sum $x + y$ for each sample.\n",
        encoding="utf-8",
    )
    eng = TranslationEngine(Settings(data_dir=tmp_path / "rdata"))
    try:
        summary = eng.create_job(src, target_lang="zh")
        out = asyncio.run(
            eng.run_llm_worker(
                summary.job.job_id, llm_client=_HallucinatingLlm(), max_repair_rounds=1
            )
        )
        assert calls >= 2, "Repair loop must actually execute on round-1 blocking failure"
        assert out.verified_blocks >= 1
    finally:
        eng.close()
