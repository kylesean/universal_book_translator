"""Unit tests for offline vendored MiTeX LaTeX math compilation and clean fallback."""

from __future__ import annotations

from pathlib import Path

import pytest

from ubt.ir import (
    BlobStore,
    Block,
    Document,
    ExportOptions,
    FormulaPayload,
    ParagraphPayload,
    Section,
)
from ubt.render.typst import (
    MITEX_VERSION,
    build_typst_source,
    bundled_package_path,
    clean_math_fallback_text,
    compile_document_to_pdf,
    mitex_available,
    render_typst_prose,
    strip_math_delimiters,
    typst_available,
)
from ubt.render.typst.typst_math_probe import TypstMathProbe

pytestmark = pytest.mark.fast


def test_mitex_package_is_vendored_offline() -> None:
    assert mitex_available() is True
    pkg = bundled_package_path()
    assert pkg is not None
    assert (pkg / "local" / "mitex" / MITEX_VERSION / "mitex.wasm").is_file()


def test_strip_math_delimiters_and_fallback_text() -> None:
    assert strip_math_delimiters("$$E = mc^2$$") == "E = mc^2"
    assert strip_math_delimiters("$x + y$") == "x + y"
    assert strip_math_delimiters(r"\[a^2 + b^2\]") == "a^2 + b^2"
    assert strip_math_delimiters(r"\(\alpha + \beta\)") == r"\alpha + \beta"

    fb = clean_math_fallback_text(r"\frac{\alpha + \beta}{2} \leq \infty")
    assert "(α + β)/(2)" in fb
    assert "≤" in fb
    assert "∞" in fb


def test_render_typst_prose_uses_mitex_and_degrades_gracefully() -> None:
    rendered = render_typst_prose(
        r"Loss $\mathcal{L} = \sum_{i=1}^N x_i$ costs $5M.", use_mitex=True
    )
    assert '#mi("' in rendered
    assert r"\$5M" in rendered or "$5M" in rendered

    # Without MiTeX, falls back to clean Unicode text without crashing
    degraded = render_typst_prose(r"Rate $\alpha \to \beta$", use_mitex=False)
    assert "α" in degraded and "β" in degraded


@pytest.mark.skipif(not typst_available(), reason="typst CLI not installed")
def test_mitex_probe_and_full_pdf_compilation(tmp_path: Path) -> None:
    probe = TypstMathProbe(target_lang="zh")
    spans = [
        (r"\frac{1}{n}\sum_{i=1}^{n} x_i", False),
        (r"\begin{pmatrix} a & b \\ c & d \end{pmatrix}", True),
        (r"\begin{cases} 1 & x > 0 \\ 0 & x \le 0 \end{cases}", True),
    ]
    probe.check_mitex_many(spans)
    for expr, disp in spans:
        assert probe.check_mitex(expr, display=disp) is True

    blobs = BlobStore(tmp_path / "blobs")
    doc = Document(
        doc_id="mitex_doc",
        title="Math Test",
        source_format="markdown",
        source_sha256="a" * 64,
        sections=(Section(section_id="sec_0001", title="Math", level=1, order=0),),
        blocks=(
            Block(
                block_id="b00001",
                section_id="sec_0001",
                order=0,
                payload=ParagraphPayload(text=r"Inline $\alpha + \beta = \gamma$."),
            ),
            Block(
                block_id="b00002",
                section_id="sec_0001",
                order=1,
                payload=FormulaPayload(latex=r"\begin{pmatrix} 1 & 2 \\ 3 & 4 \end{pmatrix}"),
                translatable=False,
            ),
        ),
    )
    typ = build_typst_source(
        doc,
        {"b00001": r"行内公式 $\alpha + \beta = \gamma$。"},
        blobs,
        tmp_path,
        ExportOptions(target_lang="zh"),
        math_probe=probe,
    )
    assert "@local/mitex:" in typ
    out_pdf = compile_document_to_pdf(
        doc,
        {"b00001": r"行内公式 $\alpha + \beta = \gamma$。"},
        blobs,
        tmp_path / "math.pdf",
        ExportOptions(target_lang="zh"),
    )
    assert out_pdf.is_file() and out_pdf.stat().st_size > 1024
