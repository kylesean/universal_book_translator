"""Unit tests for 2026-12 Structured VLM OCR driver and PDF/UA Tagged PDF parser."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pikepdf
import pytest
from PIL import Image

from ubt.adapters.pdf.coordinate_resolver import PageBBoxResolver
from ubt.adapters.pdf.tagged_pdf import inspect_tagged_pdf
from ubt.adapters.pdf.vlm.drivers.structured_vlm_driver import (
    VLM_OCR_PROFILES,
    StructuredVlmOcrDriver,
    infer_vlm_profile,
    is_structured_vlm_model,
    parse_structured_vlm_output,
)
from ubt.adapters.pdf.vlm.registry import list_drivers, probe_effective_driver

pytestmark = pytest.mark.fast


def test_vlm_profiles_and_registry_selection() -> None:
    assert "vlm-structured" in list_drivers()
    assert "unlimited-ocr2" not in list_drivers()
    assert set(VLM_OCR_PROFILES) >= {
        "ovisocr2",
        "paddleocr-vl-1.6",
        "glm-ocr",
        "lightonocr-3",
        "hunyuanocr-1.5",
        "granite-docling",
    }
    assert infer_vlm_profile("AIDC-AI/OvisOCR2").name == "ovisocr2"
    assert infer_vlm_profile("PaddlePaddle/PaddleOCR-VL-1.6").license == "Apache-2.0"
    assert is_structured_vlm_model("zai-org/GLM-OCR") is True
    assert is_structured_vlm_model("gpt-4o") is False

    name, driver = probe_effective_driver(
        mode="local",
        endpoint="http://127.0.0.1:8000/v1",
        model="AIDC-AI/OvisOCR2",
    )
    assert name == "vlm-structured"
    assert isinstance(driver, StructuredVlmOcrDriver)
    assert driver.profile.name == "ovisocr2"
    assert driver.measured_boxes is True


def test_parse_structured_vlm_json_and_grounded_boxes() -> None:
    resolver = PageBBoxResolver(
        page_width=600.0,
        page_height=800.0,
        image_width=1200.0,
        image_height=1600.0,
    )
    json_reply = json.dumps(
        {
            "coord_system": "normalized_1000",
            "lines": [
                {"text": "1. Introduction", "bbox": [100, 50, 500, 100], "confidence": 0.99},
                {"text": "$E = mc^2$", "bbox": [100, 150, 400, 200], "confidence": 0.97},
            ],
        }
    )
    lines, has_boxes = parse_structured_vlm_output(json_reply, resolver=resolver)
    assert has_boxes is True
    assert len(lines) == 2
    assert lines[0].text == "1. Introduction"
    assert lines[0].measured_box is not None
    # x0 = 100/1000 * 600 = 60, x1 = 500/1000 * 600 = 300
    assert lines[0].measured_box[0] == pytest.approx(60.0)
    assert lines[0].measured_box[2] == pytest.approx(300.0)

    grounded_reply = (
        "<|box_start|>(100, 100), (900, 200)<|box_end|> First paragraph text\n"
        "[100, 250, 900, 350] Second paragraph text"
    )
    g_lines, g_has_boxes = parse_structured_vlm_output(grounded_reply, resolver=resolver)
    assert g_has_boxes is True
    assert len(g_lines) == 2
    assert g_lines[0].text == "First paragraph text"
    assert g_lines[1].text == "Second paragraph text"


def test_structured_vlm_driver_recognize_end_to_end(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeResp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": json.dumps(
                                {
                                    "coord_system": "normalized_1000",
                                    "lines": [
                                        {
                                            "text": "Quantum Mechanics",
                                            "bbox": [100, 100, 800, 180],
                                            "confidence": 0.98,
                                        }
                                    ],
                                }
                            )
                        },
                    }
                ],
                "usage": {"prompt_tokens": 120, "completion_tokens": 35},
            }

    class _FakeClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def __enter__(self) -> _FakeClient:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def post(self, *args: Any, **kwargs: Any) -> _FakeResp:
            return _FakeResp()

    monkeypatch.setattr(
        "ubt.adapters.pdf.vlm.drivers.structured_vlm_driver.httpx.Client", _FakeClient
    )
    driver = StructuredVlmOcrDriver(
        endpoint="http://localhost:8000/v1",
        model="PaddlePaddle/PaddleOCR-VL-1.6",
    )
    img = Image.new("RGB", (600, 800), color="white")
    transcript = driver.recognize(img, page_size_pt=(600.0, 800.0), scale=1.0)
    assert transcript.measured_boxes is True
    assert transcript.truncated is False
    assert len(transcript.lines) == 1
    assert transcript.lines[0].text == "Quantum Mechanics"
    assert transcript.lines[0].measured_box is not None


def test_inspect_tagged_pdf_untagged_vs_tagged(tmp_path: Path) -> None:
    untagged_path = tmp_path / "untagged.pdf"
    with pikepdf.new() as pdf:
        pdf.add_blank_page(page_size=(595, 842))
        pdf.save(untagged_path)

    untagged = inspect_tagged_pdf(untagged_path)
    assert untagged.has_struct_tree is False
    assert untagged.is_healthy is False

    tagged_path = tmp_path / "tagged.pdf"
    with pikepdf.new() as pdf:
        page = pdf.add_blank_page(page_size=(595, 842))
        h1 = pdf.make_indirect(
            pikepdf.Dictionary(
                Type=pikepdf.Name("/StructElem"),
                S=pikepdf.Name("/ChapterTitle"),
                Pg=page.obj,
                K=0,
                ActualText="Chapter 1: Foundations",
            )
        )
        para = pdf.make_indirect(
            pikepdf.Dictionary(
                Type=pikepdf.Name("/StructElem"),
                S=pikepdf.Name("/P"),
                Pg=page.obj,
                K=pikepdf.Array([1, 2]),
            )
        )
        doc_node = pdf.make_indirect(
            pikepdf.Dictionary(
                Type=pikepdf.Name("/StructElem"),
                S=pikepdf.Name("/Document"),
                K=pikepdf.Array([h1, para]),
            )
        )
        pdf.Root.MarkInfo = pikepdf.Dictionary(Marked=True)
        pdf.Root.StructTreeRoot = pdf.make_indirect(
            pikepdf.Dictionary(
                Type=pikepdf.Name("/StructTreeRoot"),
                RoleMap=pikepdf.Dictionary(ChapterTitle=pikepdf.Name("/H1")),
                K=doc_node,
            )
        )
        pdf.save(tagged_path)

    tagged = inspect_tagged_pdf(tagged_path)
    assert tagged.has_struct_tree is True
    assert tagged.is_marked is True
    assert tagged.is_healthy is True
    assert tagged.pages_covered == 1
    assert len(tagged.nodes) == 2
    assert tagged.nodes[0].role == "H1"
    assert tagged.nodes[0].raw_role == "ChapterTitle"
    assert tagged.nodes[0].heading_level == 1
    assert tagged.nodes[0].mcids == (0,)
    assert tagged.nodes[0].actual_text == "Chapter 1: Foundations"
    assert tagged.nodes[1].role == "P"
    assert tagged.nodes[1].mcids == (1, 2)


def test_enrich_blocks_from_tagged_pdf_restores_heading_depth(tmp_path: Path) -> None:
    from ubt.adapters.pdf.tagged_pdf import enrich_blocks_from_tagged_pdf
    from ubt.core.ir.models import BlockType, FlowID, IRBlock, make_element
    from ubt.model.ast import Confidence, Heading
    from ubt.model.span import Span

    tagged_path = tmp_path / "tagged_enrich.pdf"
    with pikepdf.new() as pdf:
        page = pdf.add_blank_page(page_size=(595, 842))
        h3 = pdf.make_indirect(
            pikepdf.Dictionary(
                Type=pikepdf.Name("/StructElem"),
                S=pikepdf.Name("/H3"),
                Pg=page.obj,
                K=0,
                ActualText="1.2.1 Attention Scaling",
            )
        )
        p = pdf.make_indirect(
            pikepdf.Dictionary(
                Type=pikepdf.Name("/StructElem"),
                S=pikepdf.Name("/P"),
                Pg=page.obj,
                K=1,
            )
        )
        doc_node = pdf.make_indirect(
            pikepdf.Dictionary(
                Type=pikepdf.Name("/StructElem"),
                S=pikepdf.Name("/Document"),
                K=pikepdf.Array([h3, p]),
            )
        )
        pdf.Root.MarkInfo = pikepdf.Dictionary(Marked=True)
        pdf.Root.StructTreeRoot = pdf.make_indirect(
            pikepdf.Dictionary(Type=pikepdf.Name("/StructTreeRoot"), K=doc_node)
        )
        pdf.save(tagged_path)

    heading_block = IRBlock(
        element=make_element(
            id="h1",
            spine_index=0,
            block_type=BlockType.HEADING,
            flow_id=FlowID.MAIN_STORY,
            source_text="1.2.1 Attention Scaling",
            span=Span(page=1, bbox=(50.0, 50.0, 400.0, 80.0)),
            level=1,
            confidence=Confidence.INFERRED,
        )
    )
    count = enrich_blocks_from_tagged_pdf(tagged_path, [heading_block])
    assert count == 1
    assert isinstance(heading_block.element, Heading)
    assert heading_block.element.level == 3
    assert heading_block.element.confidence is Confidence.VERIFIED
    assert heading_block.provenance.parser == "tagged_pdf"


@pytest.mark.asyncio
async def test_vlm_pdf_adapter_registered_and_parses_directly(tmp_path: Path) -> None:
    from ubt.adapters.factory import get_adapter_for_path, is_pdf_engine_registered
    from ubt.adapters.pdf.vlm.types import PageTranscript, VlmLine
    from ubt.adapters.pdf.vlm_pdf_adapter import VlmPdfAdapter
    from ubt.core.ir.models import BlockType
    from ubt.delivery.contracts import DeliveryContract
    from ubt.delivery.planning import engine_supports_contract

    assert is_pdf_engine_registered("vlm") is True
    assert engine_supports_contract("vlm", DeliveryContract.READABLE) is True
    assert engine_supports_contract("vlm", DeliveryContract.FAITHFUL) is False

    pdf_path = tmp_path / "scan.pdf"
    with pikepdf.new() as pdf:
        pdf.add_blank_page(page_size=(595, 842))
        pdf.save(pdf_path)

    resolved = get_adapter_for_path(pdf_path, pdf_engine="vlm")
    assert isinstance(resolved, VlmPdfAdapter)

    class _FakeStructuredDriver:
        profile = VLM_OCR_PROFILES["ovisocr2"]
        endpoint = "http://127.0.0.1:8000/v1"

        def recognize(
            self,
            image: Any,
            page_size_pt: tuple[float, float],
            scale: float,
            rotation: int = 0,
            origin_pt: tuple[float, float] = (0.0, 0.0),
        ) -> PageTranscript:
            return PageTranscript(
                lines=(
                    VlmLine(
                        text="# 1. Quantum Foundations",
                        confidence=0.99,
                        measured_box=(50.0, 60.0, 450.0, 95.0),
                    ),
                    VlmLine(
                        text="$$E = mc^2$$",
                        confidence=0.98,
                        measured_box=(100.0, 120.0, 300.0, 160.0),
                    ),
                    VlmLine(
                        text="Every isolated system evolves unitarily.",
                        confidence=0.99,
                        measured_box=(50.0, 180.0, 520.0, 220.0),
                    ),
                ),
                engine="vlm-structured:ovisocr2:AIDC-AI/OvisOCR2",
                measured_boxes=True,
            )

    adapter = VlmPdfAdapter(driver=_FakeStructuredDriver())  # type: ignore[arg-type]
    manifest = await adapter.extract_manifest(pdf_path)
    assert manifest.metadata["pdf_engine"] == "vlm"
    chapters = [ch async for ch in adapter.parse_stream(pdf_path)]
    assert len(chapters) == 1
    blocks = chapters[0].blocks
    assert len(blocks) == 3
    assert blocks[0].block_type is BlockType.HEADING
    assert blocks[0].source_text == "1. Quantum Foundations"
    assert blocks[0].bbox is not None
    assert blocks[1].block_type is BlockType.FORMULA
    assert blocks[1].skip_translate is True
    assert blocks[2].block_type is BlockType.NARRATIVE
