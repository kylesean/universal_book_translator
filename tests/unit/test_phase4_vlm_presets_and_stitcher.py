"""Phase 4 tests: MinerU 2.5 / PaddleOCR-VL presets, HTML table conversion, fallback, and cross-page stitcher."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pymupdf
import pytest
from PIL import Image

from ubt.api.app import collect_doctor_report
from ubt.engine.config import Settings
from ubt.formats.pdf import (
    PdfCodec,
    StructuredVlmDriver,
    html_table_to_gfm,
    resolve_vlm_preset,
    stitch_cross_page_blocks,
)
from ubt.formats.pdf.vlm_driver import (
    PageTranscript,
    VlmLine,
    parse_vlm_structured_lines,
)
from ubt.ir import (
    BlobStore,
    Block,
    ParagraphPayload,
    SourceAnchor,
    TablePayload,
    parse_gfm_table,
)

pytestmark = pytest.mark.fast


def test_vlm_preset_resolution_and_html_table_colspan_rowspan() -> None:
    assert resolve_vlm_preset("opendatalab/MinerU2.5-Pro-2605-1.2B") == "mineru2.5"
    assert resolve_vlm_preset("PaddlePaddle/PaddleOCR-VL-1.6") == "paddleocr-vl"
    assert resolve_vlm_preset("zai-org/GLM-OCR") == "glm-ocr"
    assert resolve_vlm_preset("deepseek-ai/DeepSeek-OCR-2") == "deepseek-ocr"
    assert resolve_vlm_preset("custom-model") == "generic"
    assert resolve_vlm_preset("custom-model", "paddleocr-vl") == "paddleocr-vl"

    drv_paddle = StructuredVlmDriver(model="PaddlePaddle/PaddleOCR-VL-1.6")
    assert drv_paddle.preset == "paddleocr-vl"
    assert drv_paddle.prompt == "OCR:"
    drv_paddle.close()

    # HTML table with colspan + rowspan + math delimiters (typical MinerU 2.5 / PaddleOCR-VL output)
    html = """
    <table>
      <tr><th rowspan="2">Model</th><th colspan="2">OmniDocBench</th></tr>
      <tr><th>Text</th><th>Formula</th></tr>
      <tr><td>PaddleOCR-VL</td><td>96.3</td><td>\\(94.1\\%\\)</td></tr>
    </table>
    """
    gfm = html_table_to_gfm(html)
    headers, rows = parse_gfm_table(gfm)
    assert len(headers) == 3
    assert headers[0] == "Model"
    assert headers[1] == "OmniDocBench"
    assert len(rows) == 2
    assert rows[0] == ("", "Text", "Formula")
    assert rows[1][0] == "PaddleOCR-VL"
    assert "$94.1\\%$" in rows[1][2]


def test_mineru_json_array_and_inline_box_tags_and_html_tables() -> None:
    # 1. MinerU 2.5 JSON array format with header/footer filtering, figure bbox, equation, and HTML table
    mineru_json = """
    [
      {"type": "page_header", "bbox": [0, 0, 1000, 50], "content": "Running Header"},
      {"type": "title", "bbox": [100, 80, 900, 130], "content": "Quantum Scaling Laws"},
      {"type": "image", "bbox": [100, 150, 900, 400], "content": "Figure 1: Scaling curve."},
      {"type": "equation", "bbox": [200, 420, 800, 480], "content": "E = mc^2"},
      {"type": "table", "bbox": [100, 500, 900, 750], "content": "<table><tr><th>A</th><th>B</th></tr><tr><td>1</td><td>2</td></tr></table>"},
      {"type": "page_number", "bbox": [480, 950, 520, 990], "content": "12"}
    ]
    """
    lines = parse_vlm_structured_lines(mineru_json, page_size_pt=(600.0, 800.0))
    # Running header & page number stripped
    assert len(lines) == 4
    assert lines[0].text == "## Quantum Scaling Laws"
    assert lines[1].role == "figure"
    assert lines[1].measured_box == (60.0, 120.0, 540.0, 320.0)
    assert "$$" in lines[2].text and "E = mc^2" in lines[2].text
    assert "| A | B |" in lines[3].text

    # 2. Inline <|box_start|>...<|box_end|><|ref_start|>role<|ref_end|> tagged output
    tagged = (
        "<|box_start|>100 100 900 180<|box_end|><|ref_start|>title<|ref_end|>Introduction\n"
        "<|box_start|>100 200 900 500<|box_end|><|ref_start|>text<|ref_end|>Body prose paragraph.\n"
        "<|box_start|>100 520 900 760<|box_end|><|ref_start|>image<|ref_end|>Figure 2"
    )
    t_lines = parse_vlm_structured_lines(tagged, page_size_pt=(500.0, 1000.0))
    assert len(t_lines) == 3
    assert t_lines[0].text == "## Introduction"
    assert t_lines[1].text == "Body prose paragraph."
    assert t_lines[2].role == "figure"
    assert t_lines[2].measured_box == (50.0, 520.0, 450.0, 760.0)

    # 3. Markdown transcript containing a multi-line HTML table
    md_with_html = (
        "# Results\n\n"
        "<table>\n"
        "  <tr><th>Metric</th><th>Score</th></tr>\n"
        "  <tr><td>TEDS</td><td>95.2</td></tr>\n"
        "</table>\n\n"
        "Concluding remarks."
    )
    m_lines = parse_vlm_structured_lines(md_with_html)
    assert len(m_lines) == 3
    assert "| Metric | Score |" in m_lines[1].text
    assert m_lines[2].text == "Concluding remarks."


def test_vlm_driver_single_page_fallback_on_truncation_and_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fallback = StructuredVlmDriver(endpoint="http://127.0.0.1:9091/v1", model="fallback-vlm")
    primary = StructuredVlmDriver(
        endpoint="http://127.0.0.1:9090/v1",
        model="PaddlePaddle/PaddleOCR-VL-1.6",
        fallback_driver=fallback,
    )
    img = Image.new("RGB", (64, 64), color=(255, 255, 255))

    # Case 1: primary truncated -> escalates to fallback
    monkeypatch.setattr(
        primary,
        "_recognize_once",
        lambda *_a, **_kw: PageTranscript(
            lines=(VlmLine(text="partial"),), engine="vlm:primary", truncated=True
        ),
    )
    monkeypatch.setattr(
        fallback,
        "_recognize_once",
        lambda *_a, **_kw: PageTranscript(
            lines=(VlmLine(text="complete fallback page"),), engine="vlm:fallback", truncated=False
        ),
    )
    res1 = primary.recognize(img, (600.0, 800.0), 2.0)
    assert res1.engine == "vlm:fallback"
    assert res1.lines[0].text == "complete fallback page"

    # Case 2: primary raises network error -> escalates to fallback
    def _boom(*_a: Any, **_kw: Any) -> PageTranscript:
        raise RuntimeError("vllm overloaded")

    monkeypatch.setattr(primary, "_recognize_once", _boom)
    res2 = primary.recognize(img, (600.0, 800.0), 2.0)
    assert res2.engine == "vlm:fallback"
    primary.close()


def test_cross_page_paragraph_stitching_and_table_merging(tmp_path: Path) -> None:
    # 1. Unit tests on stitch_cross_page_blocks directly:
    #    - hyphenated Latin paragraph continuation across page 1 -> 2
    #    - CJK sentence continuation across page 2 -> 3
    #    - complete sentence must NOT merge across page 3 -> 4
    #    - continuation table across page 4 -> 5 with "Table 1 (continued)" & repeated header
    b0 = Block(
        block_id="b00000",
        section_id="sec_0000",
        order=0,
        payload=ParagraphPayload(text="Distributed consensus enables fault-tolerant inter-"),
        anchor=SourceAnchor(page=1),
    )
    b1 = Block(
        block_id="b00001",
        section_id="sec_0000",
        order=1,
        payload=ParagraphPayload(text="national clusters to stay consistent across regions."),
        anchor=SourceAnchor(page=2),
    )
    b2 = Block(
        block_id="b00002",
        section_id="sec_0000",
        order=2,
        payload=ParagraphPayload(
            text="本节深入讨论在多节点网络分区条件下如何保证强一致性与高可用性"
        ),
        anchor=SourceAnchor(page=2),
    )
    b3 = Block(
        block_id="b00003",
        section_id="sec_0000",
        order=3,
        payload=ParagraphPayload(text="并在工程实践中验证其吞吐量边界。"),
        anchor=SourceAnchor(page=3),
    )
    b4 = Block(
        block_id="b00004",
        section_id="sec_0000",
        order=4,
        payload=ParagraphPayload(text="A completely separate paragraph on the next page."),
        anchor=SourceAnchor(page=4),
    )
    t1 = Block(
        block_id="b00005",
        section_id="sec_0000",
        order=5,
        payload=TablePayload(
            headers=("Model", "Score"),
            rows=(("MinerU 2.5", "95.7"),),
        ),
        anchor=SourceAnchor(page=4),
    )
    cont_marker = Block(
        block_id="b00006",
        section_id="sec_0000",
        order=6,
        payload=ParagraphPayload(text="Table 1 (continued)"),
        anchor=SourceAnchor(page=5),
    )
    t2 = Block(
        block_id="b00007",
        section_id="sec_0000",
        order=7,
        payload=TablePayload(
            headers=("Model", "Score"),
            rows=(("PaddleOCR-VL", "96.3"),),
        ),
        anchor=SourceAnchor(page=5),
    )

    stitched = stitch_cross_page_blocks([b0, b1, b2, b3, b4, t1, cont_marker, t2])
    assert len(stitched) == 4
    assert [b.block_id for b in stitched] == ["b00000", "b00001", "b00002", "b00003"]
    assert "international clusters" in stitched[0].source_text
    assert "高可用性并在工程实践中验证" in stitched[1].source_text
    assert stitched[2].source_text == "A completely separate paragraph on the next page."
    assert isinstance(stitched[3].payload, TablePayload)
    assert stitched[3].payload.headers == ("Model", "Score")
    # Repeated header deduplicated; both data rows preserved in one table
    assert stitched[3].payload.rows == (("MinerU 2.5", "95.7"), ("PaddleOCR-VL", "96.3"))

    # 2. End-to-end PdfCodec fast parse verifies cross-page stitching on real 2-page PDF
    pdf_path = tmp_path / "split_para.pdf"
    pdf = pymupdf.open()
    p1 = pdf.new_page(width=595, height=842)
    p1.insert_text(
        (72, 760),
        "Modern neural translation compilers require global book context and cross-page",
        fontsize=11,
    )
    p2 = pdf.new_page(width=595, height=842)
    p2.insert_text(
        (72, 90),
        "stitching so split sentences translate naturally without boundary artifacts.",
        fontsize=11,
    )
    pdf.save(str(pdf_path))
    pdf.close()

    doc = PdfCodec(parser="fast").parse(pdf_path, BlobStore(tmp_path / "blobs"))
    para_texts = [b.source_text for b in doc.blocks if isinstance(b.payload, ParagraphPayload)]
    assert len(para_texts) == 1
    assert "cross-page stitching so split sentences" in para_texts[0]

    # 3. Doctor reports resolved vlm_preset & optional fallback cleanly
    settings = Settings(
        data_dir=tmp_path / "data",
        vlm_model="opendatalab/MinerU2.5-Pro-2605-1.2B",
        vlm_fallback_endpoint="http://127.0.0.1:9099/v1",
    )
    report = collect_doctor_report(settings)
    vlm_chk = next(c for c in report.checks if c.name == "vision_vlm_parser")
    assert "preset=mineru2.5" in vlm_chk.detail
    assert "fallback=http://127.0.0.1:9099/v1" in vlm_chk.detail
