"""License compliance, offline MiTeX math compilation, and Book Memory tests."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from ubt.api.app import collect_doctor_report, create_app
from ubt.engine import (
    MockLlmClient,
    Settings,
    TranslationEngine,
    build_cacheable_system_prefix,
    build_prescan_digest,
)
from ubt.formats import ExportOptions
from ubt.gates.invariants import check_math_compile
from ubt.ir import (
    BlobStore,
    Block,
    Document,
    FormulaPayload,
    HeadingPayload,
    ParagraphPayload,
    Section,
    TablePayload,
)
from ubt.mcp.server import (
    ubt_book_memory,
    ubt_claim_work,
    ubt_create_job,
    ubt_submit_work,
)
from ubt.render.typst import (
    MITEX_VERSION,
    build_typst_source,
    bundled_package_path,
    compile_document_to_pdf,
    mitex_available,
    typst_available,
)
from ubt.render.typst.mitex import (
    MITEX_IMPORT_LINE,
    clean_latex_for_mitex,
    escape_mitex_string,
)
from ubt.render.typst.typst_math_probe import TypstMathProbe
from ubt.store import EntityEntry

pytestmark = pytest.mark.fast

REPO_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# 1. License Compliance (AGPL-3.0-or-later)
# ---------------------------------------------------------------------------


def test_license_compliance_agpl_v3_across_manifests() -> None:
    license_text = (REPO_ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "GNU AFFERO GENERAL PUBLIC LICENSE" in license_text
    assert "Version 3, 19 November 2007" in license_text
    assert "MIT License" not in license_text

    notices_text = (REPO_ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
    for dep_name in ("PyMuPDF", "BabelDOC", "MiTeX", "Typst", "Noto", "MetricX"):
        assert dep_name in notices_text

    pyproject_text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'license = "AGPL-3.0-or-later"' in pyproject_text
    assert "THIRD_PARTY_NOTICES.md" in pyproject_text

    web_pkg_text = (REPO_ROOT / "web" / "package.json").read_text(encoding="utf-8")
    assert '"license": "AGPL-3.0-or-later"' in web_pkg_text

    dockerfile_text = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert 'org.opencontainers.image.licenses="AGPL-3.0-or-later"' in dockerfile_text

    readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "AGPL-3.0-or-later" in readme_text
    assert "THIRD_PARTY_NOTICES.md" in readme_text

    pkg_root = bundled_package_path()
    assert pkg_root is not None
    mitex_license = pkg_root / "local" / "mitex" / MITEX_VERSION / "LICENSE"
    assert mitex_license.is_file()
    assert "Apache License" in mitex_license.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 2. Offline Vendored MiTeX LaTeX Math Compilation
# ---------------------------------------------------------------------------


def test_mitex_offline_bundle_escaping_and_conditional_import(tmp_path: Path) -> None:
    assert mitex_available() is True
    pkg_root = bundled_package_path()
    assert pkg_root is not None
    assert (pkg_root / "local" / "mitex" / MITEX_VERSION / "mitex.wasm").is_file()

    # JSON-mangled control characters are restored before MiTeX string escaping
    assert clean_latex_for_mitex("\text{loss} + \x08eta") == r"\text{loss} + \beta"
    escaped = escape_mitex_string('a \\\\ b + "c"\nd')
    assert r"\\" in escaped
    assert r"\"" in escaped
    assert r"\n" in escaped

    blobs = BlobStore(tmp_path / "blobs")
    plain_doc = Document(
        doc_id="plain",
        title="Plain Text Book",
        source_format="markdown",
        source_sha256="0" * 64,
        sections=(Section(section_id="s0", title="Intro", level=1, order=0),),
        blocks=(
            Block(
                block_id="b0",
                section_id="s0",
                order=0,
                payload=ParagraphPayload(text="Just prose and $50 currency, no math."),
            ),
        ),
    )
    plain_src = build_typst_source(
        plain_doc, {}, blobs, tmp_path / "plain_build", ExportOptions(target_lang="zh")
    )
    assert MITEX_IMPORT_LINE not in plain_src

    math_doc = Document(
        doc_id="math",
        title="Math Book",
        source_format="markdown",
        source_sha256="1" * 64,
        sections=(Section(section_id="s0", title="Math", level=1, order=0),),
        blocks=(
            Block(
                block_id="b0",
                section_id="s0",
                order=0,
                payload=ParagraphPayload(text=r"Inline $\binom{n}{k}$ formula."),
            ),
            Block(
                block_id="b1",
                section_id="s0",
                order=1,
                payload=FormulaPayload(latex=r"\begin{aligned} y &= x^2 \end{aligned}"),
            ),
        ),
    )
    math_src = build_typst_source(
        math_doc, {}, blobs, tmp_path / "math_build", ExportOptions(target_lang="zh")
    )
    assert MITEX_IMPORT_LINE in math_src
    assert '#mi("\\\\binom{n}{k}");' in math_src
    assert '#mitex("\\\\begin{aligned} y &= x^2 \\\\end{aligned}");' in math_src

    # Title-only math (rendered via escape_typst, not MiTeX) must not pull in MiTeX WASM
    title_only_doc = Document(
        doc_id="title_only",
        title="Heading $x$",
        source_format="markdown",
        source_sha256="9" * 64,
        sections=(Section(section_id="s0", title="Heading $x$", level=1, order=0),),
        blocks=(
            Block(
                block_id="b0",
                section_id="s0",
                order=0,
                payload=HeadingPayload(level=1, text="Heading $x$"),
            ),
            Block(
                block_id="b1",
                section_id="s0",
                order=1,
                payload=ParagraphPayload(text="Plain body paragraph without any math."),
            ),
        ),
    )
    title_only_src = build_typst_source(
        title_only_doc, {}, blobs, tmp_path / "title_only_build", ExportOptions(target_lang="zh")
    )
    assert MITEX_IMPORT_LINE not in title_only_src


def test_mitex_compile_complex_latex_fallback_and_gate(tmp_path: Path) -> None:
    # Gate checks: valid complex LaTeX passes under MiTeX, broken envs/braces still fail
    blk = Block(
        block_id="b0",
        section_id="s0",
        order=0,
        payload=ParagraphPayload(text="Formula block"),
    )
    assert (
        check_math_compile(
            blk,
            r"二项式 $\binom{n}{k}$ 与对齐公式 $$\begin{align} a &= b + c \\ d &= e \end{align}$$",
        )
        == []
    )
    bad_env = check_math_compile(blk, r"缺失结束环境 $$\begin{pmatrix} 1 & 2$$")
    assert any(not f.passed and f.gate == "math_compile" for f in bad_env)
    mismatched_env = check_math_compile(blk, r"环境不匹配 $$\begin{pmatrix} 1 \end{bmatrix}$$")
    assert any(not f.passed and f.gate == "math_compile" for f in mismatched_env)

    # Doctor reports bundled offline MiTeX
    report = collect_doctor_report(Settings(data_dir=tmp_path / "doc_data"))
    mitex_checks = [c for c in report.checks if c.name == "mitex"]
    assert len(mitex_checks) == 1
    assert mitex_checks[0].ok is True
    assert MITEX_VERSION in mitex_checks[0].detail

    if not typst_available():
        return

    # Real offline Typst compilation with complex LaTeX + unknown environment graceful fallback
    probe = TypstMathProbe(target_lang="zh")
    probe.check_mitex_many(
        [
            (r"\binom{n}{k}", False),
            (r"\begin{unknownenv} x \end{unknownenv}", True),
        ]
    )
    assert probe.check_mitex(r"\binom{n}{k}", display=False) is True
    assert probe.check_mitex(r"\begin{unknownenv} x \end{unknownenv}", display=True) is False

    doc = Document(
        doc_id="mitex_pdf",
        title="MiTeX Publication Test",
        source_format="markdown",
        source_sha256="2" * 64,
        sections=(Section(section_id="s0", title="Formulas", level=1, order=0),),
        blocks=(
            Block(
                block_id="b0",
                section_id="s0",
                order=0,
                payload=HeadingPayload(level=1, text=r"复杂公式测试 $f(x)$"),
            ),
            Block(
                block_id="b1",
                section_id="s0",
                order=1,
                payload=ParagraphPayload(
                    text=r"支持二项式 $\binom{n}{k}$、集合 $\mathbb{R}^{n \times d}$ 以及未知环境降级 $\begin{unknownenv} x \end{unknownenv}$。"
                ),
            ),
            Block(
                block_id="b2",
                section_id="s0",
                order=2,
                payload=FormulaPayload(
                    latex=r"\begin{aligned} \text{Attention}(Q,K,V) &= \operatorname{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V \\ f(x) &= \begin{cases} x^2 & x \ge 0 \\ -x & x < 0 \end{cases} \end{aligned}"
                ),
            ),
            Block(
                block_id="b3",
                section_id="s0",
                order=3,
                payload=FormulaPayload(
                    latex=r"\begin{unknownenv} fallback_display \end{unknownenv}"
                ),
            ),
            Block(
                block_id="b4",
                section_id="s0",
                order=4,
                payload=TablePayload(
                    headers=(r"指标 $\mathcal{L}$", "说明"),
                    rows=((r"$\sum_{i=1}^n x_i$", "求和"),),
                ),
            ),
        ),
    )
    out_pdf = compile_document_to_pdf(
        doc,
        {},
        BlobStore(tmp_path / "blobs"),
        tmp_path / "mitex_out.pdf",
        ExportOptions(target_lang="zh"),
    )
    assert out_pdf.is_file()
    assert out_pdf.stat().st_size > 2000

    # Two-column layout with title block + MiTeX must also compile cleanly
    out_twocol = compile_document_to_pdf(
        doc,
        {},
        BlobStore(tmp_path / "blobs"),
        tmp_path / "mitex_twocol.pdf",
        ExportOptions(target_lang="zh", layout="two-col"),
    )
    assert out_twocol.is_file()
    assert out_twocol.stat().st_size > 2000


# ---------------------------------------------------------------------------
# 3. Book Memory Pre-Translation Scanner (LLM + MCP + API Shared)
# ---------------------------------------------------------------------------


def _write_multichapter_book(path: Path) -> Path:
    path.write_text(
        "# Foundations of Quantum Graphs\n\n"
        "Quantum Graph Neural Networks (QGNN) extend Graph Neural Networks to Hilbert spaces. "
        "Professor Elena Vance introduced the Quantum Graph framework in Zurich.\n\n"
        "## Chapter 1: Spectral Operators\n\n"
        "The Spectral Operator acts on QGNN state vectors across every vertex in the manifold. "
        "Elena Vance proved that Spectral Operator eigenvalues remain bounded.\n\n"
        "## Chapter 2: Empirical Benchmarks\n\n"
        "On the MoleculeNet benchmark, QGNN outperforms baseline Spectral Operator models by 12%. "
        "Later experiments by Elena Vance verified stability on large graphs.\n",
        encoding="utf-8",
    )
    return path


def test_book_memory_heuristic_llm_prescan_and_prefix_cache_stability(tmp_path: Path) -> None:
    src = _write_multichapter_book(tmp_path / "book.md")
    eng = TranslationEngine(Settings(data_dir=tmp_path / "data"))
    try:
        # Strict glossary entry must be locked inside Book Memory and never overwritten by LLM
        eng.store.upsert_glossary_term(
            scope="global",
            source_term="QGNN",
            target_term="量子图神经网络",
            strict=True,
        )
        summary = eng.create_job(src, target_lang="zh", profile="academic")
        jid = summary.job.job_id

        # Tier 1 heuristic Book Memory is populated immediately at create_job (0 tokens)
        mem_h = eng.get_book_memory(jid)
        assert mem_h.source == "heuristic"
        assert mem_h.revision == 1
        assert len(mem_h.chapters) >= 2
        assert "Foundations of Quantum Graphs" in mem_h.book_summary
        qgnn_entry = next((e for e in mem_h.entities if e.source == "QGNN"), None)
        assert qgnn_entry is not None
        assert qgnn_entry.target == "量子图神经网络"
        assert qgnn_entry.locked is True

        # Digest proportionally includes every chapter
        doc = eng.store.get_document(jid)
        assert doc is not None
        digest = build_prescan_digest(doc, existing_memory=mem_h, max_chars=4000)
        assert len(digest["sections"]) == len(mem_h.chapters)
        assert any("MoleculeNet" in s["excerpt"] for s in digest["sections"])

        # Tier 2 LLM pre-scan upgrades memory while preserving locked glossary targets
        class _SmartAnalyzer(MockLlmClient):
            async def analyze_book_memory(
                self,
                *,
                target_lang: str,
                profile: str,
                digest: dict[str, Any],
            ) -> dict[str, Any]:
                del target_lang, profile
                return {
                    "book_summary": "本书系统阐述量子图神经网络的谱算子理论与实验基准。",
                    "style_guide": "学术中文，人名采用音译，术语全书统一。",
                    "chapters": [
                        {
                            "section_id": s["section_id"],
                            "summary": f"本节介绍《{s['title']}》的核心推导。",
                            "key_terms": ["QGNN", "Spectral Operator"],
                        }
                        for s in digest["sections"]
                    ],
                    "entities": [
                        {
                            "source": "QGNN",
                            "target": "不应覆盖的译名",
                            "category": "term",
                            "notes": "attempt overwrite locked",
                        },
                        {
                            "source": "Elena Vance",
                            "target": "埃琳娜·万斯",
                            "category": "person",
                            "notes": "principal investigator",
                        },
                        {
                            "source": "Spectral Operator",
                            "target": "谱算子",
                            "category": "concept",
                            "notes": "core math operator",
                        },
                    ],
                }

        mem_llm = asyncio.run(eng.prescan_book_memory(jid, llm_client=_SmartAnalyzer("zh")))
        assert mem_llm.source == "llm"
        assert mem_llm.revision == 2
        assert "量子图神经网络的谱算子理论" in mem_llm.book_summary
        assert "学术中文" in mem_llm.style_guide
        by_src = {e.source: e for e in mem_llm.entities}
        # Locked strict glossary term MUST NOT be overwritten
        assert by_src["QGNN"].target == "量子图神经网络"
        assert by_src["QGNN"].locked is True
        assert by_src["Elena Vance"].target == "埃琳娜·万斯"
        assert by_src["Elena Vance"].category == "person"
        assert by_src["Spectral Operator"].target == "谱算子"

        # Idempotent when already LLM-scanned unless force=True
        mem_again = asyncio.run(eng.prescan_book_memory(jid, llm_client=MockLlmClient("zh")))
        assert mem_again.revision == mem_llm.revision
        assert mem_again.book_summary == mem_llm.book_summary

        # Claiming multiple chapters gives byte-identical system_prefix (Prefix Prompt Cache!)
        # while attaching distinct per-chapter ChapterContext + previous_chapter_summary
        pkgs = eng.claim_work(jid, worker_id="w1", limit=4)
        assert len(pkgs) >= 2
        prefixes = {p.system_prefix for p in pkgs}
        assert len(prefixes) == 1
        prefix = next(iter(prefixes))
        assert "Book brief:" in prefix
        assert "Style guide:" in prefix
        assert "Elena Vance -> 埃琳娜·万斯" in prefix
        assert "Spectral Operator -> 谱算子" in prefix
        # Chapter 2 carries Chapter 1's summary as previous_chapter_summary
        assert pkgs[0].chapter_context is not None
        assert pkgs[1].chapter_context is not None
        assert pkgs[1].chapter_context.previous_chapter_summary == pkgs[0].chapter_context.summary
    finally:
        eng.close()


def test_book_memory_fails_open_and_supports_legacy_llm_clients(tmp_path: Path) -> None:
    src = _write_multichapter_book(tmp_path / "book2.md")
    eng = TranslationEngine(Settings(data_dir=tmp_path / "data"))
    try:
        summary = eng.create_job(src, target_lang="zh")
        jid = summary.job.job_id

        # 1. Analyzer raises -> fails open to heuristic memory without blocking
        class _BrokenAnalyzer(MockLlmClient):
            async def analyze_book_memory(
                self, *, target_lang: str, profile: str, digest: dict[str, Any]
            ) -> dict[str, Any]:
                del target_lang, profile, digest
                raise RuntimeError("upstream 503 during prescan")

        mem = asyncio.run(eng.prescan_book_memory(jid, llm_client=_BrokenAnalyzer("zh")))
        assert mem.source == "heuristic"

        # 2. Custom LlmClient without analyze_book_memory still works seamlessly in run_llm_worker
        seen_ctx: list[list[str]] = []

        class _MinimalClient:
            async def translate_batch(
                self,
                *,
                system_prefix: str,
                blocks: Sequence[tuple[str, str]],
                context_before: Sequence[str] = (),
                repair_feedback: dict[str, list[str]] | None = None,
            ) -> dict[str, str]:
                del repair_feedback
                assert "Book brief:" in system_prefix
                seen_ctx.append(list(context_before))
                return {bid: f"译文：{text}" for bid, text in blocks}

        done = asyncio.run(eng.run_llm_worker(jid, llm_client=_MinimalClient()))
        assert done.verified_blocks == done.translatable_blocks
        assert any(any(line.startswith("[Chapter:") for line in ctx) for ctx in seen_ctx)
    finally:
        eng.close()


def test_book_memory_shared_between_mcp_agent_llm_and_rest_api(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "shared_data"
    book = _write_multichapter_book(tmp_path / "shared_book.md")
    monkeypatch.setenv("UBT_DATA_DIR", str(data_dir))
    monkeypatch.setenv("UBT_ALLOWED_DIRS", str(tmp_path))

    # 1. MCP creates job and runs dry-run LLM pre-scan
    created = ubt_create_job(str(book), target_lang="zh")
    jid = created["job"]["job_id"]
    mem0 = asyncio.run(ubt_book_memory(jid, action="get"))
    assert mem0["source"] == "heuristic"

    mem_scanned = asyncio.run(ubt_book_memory(jid, action="prescan", dry_run=True))
    assert mem_scanned["source"] == "llm"

    # 2. MCP Agent upserts a dynamically discovered entity into the shared ledger
    mem_up = asyncio.run(
        ubt_book_memory(
            jid,
            action="upsert_entities",
            entities=[
                {
                    "source": "MoleculeNet",
                    "target": "分子网络基准",
                    "category": "org",
                    "notes": "benchmark dataset",
                    "locked": True,
                }
            ],
        )
    )
    assert any(
        e["source"] == "MoleculeNet" and e["target"] == "分子网络基准" and e["locked"]
        for e in mem_up["entities"]
    )

    # Attempting to overwrite a locked entity via MCP without override_locked keeps locked target
    mem_keep = asyncio.run(
        ubt_book_memory(
            jid,
            action="upsert_entities",
            entities=[{"source": "MoleculeNet", "target": "错误译名", "category": "org"}],
        )
    )
    mol_keep = next(e for e in mem_keep["entities"] if e["source"] == "MoleculeNet")
    assert mol_keep["target"] == "分子网络基准"
    assert mol_keep["locked"] is True

    # Explicitly setting override_locked=True via MCP without `locked` preserves locked=True
    mem_over_keep_lock = asyncio.run(
        ubt_book_memory(
            jid,
            action="upsert_entities",
            entities=[
                {
                    "source": "MoleculeNet",
                    "target": "分子网络基准数据集",
                    "category": "term",
                }
            ],
            override_locked=True,
        )
    )
    mol_over = next(e for e in mem_over_keep_lock["entities"] if e["source"] == "MoleculeNet")
    assert mol_over["target"] == "分子网络基准数据集"
    assert mol_over["category"] == "term"
    assert mol_over["locked"] is True

    # Explicitly setting override_locked=True with locked=False via MCP unlocks the entry
    mem_unlock = asyncio.run(
        ubt_book_memory(
            jid,
            action="upsert_entities",
            entities=[
                {
                    "source": "MoleculeNet",
                    "target": "临时解锁译名",
                    "locked": False,
                }
            ],
            override_locked=True,
        )
    )
    mol_unlock = next(e for e in mem_unlock["entities"] if e["source"] == "MoleculeNet")
    assert mol_unlock["target"] == "临时解锁译名"
    assert mol_unlock["locked"] is False

    # Restore original locked target via override_locked=True so downstream REST assertion checks it
    mem_restore = asyncio.run(
        ubt_book_memory(
            jid,
            action="upsert_entities",
            entities=[
                {
                    "source": "MoleculeNet",
                    "target": "分子网络基准",
                    "category": "org",
                    "locked": True,
                }
            ],
            override_locked=True,
        )
    )
    mol_restore = next(e for e in mem_restore["entities"] if e["source"] == "MoleculeNet")
    assert mol_restore["target"] == "分子网络基准"
    assert mol_restore["locked"] is True

    # 3. MCP claims WorkUnit #1 and submits WITH a newly discovered entity
    claimed1 = ubt_claim_work(jid, worker_id="mcp-agent-1", limit=1)
    pkg1 = claimed1["packages"][0]
    assert "MoleculeNet -> 分子网络基准" in pkg1["system_prefix"]
    assert pkg1["chapter_context"] is not None

    translations1 = {b["block_id"]: f"译文：{b['source_text']}" for b in pkg1["blocks"]}
    ubt_submit_work(
        jid,
        work_unit_id=pkg1["work_unit_id"],
        claim_token=pkg1["claim_token"],
        translations=translations1,
        discovered_entities=[
            {
                "source": "Hilbert spaces",
                "target": "希尔伯特空间",
                "category": "concept",
                "notes": "discovered in ch1",
            }
        ],
    )

    # 4. Next claim (even by a different worker / LLM) IMMEDIATELY sees the newly discovered entity!
    claimed2 = ubt_claim_work(jid, worker_id="llm-worker-0", limit=1)
    pkg2 = claimed2["packages"][0]
    assert "Hilbert spaces -> 希尔伯特空间" in pkg2["system_prefix"]
    assert any(e["source"] == "Hilbert spaces" for e in pkg2["entity_ledger"])

    # 5. REST API exposes the exact same shared Book Memory
    app = create_app(Settings(data_dir=data_dir, allowed_dirs=str(tmp_path)))
    with TestClient(app) as client:
        r_get = client.get(f"/api/jobs/{jid}/memory")
        assert r_get.status_code == 200
        body = r_get.json()
        assert any(e["source"] == "Hilbert spaces" for e in body["entities"])

        # Attempting to overwrite a locked entity without override_locked keeps locked target
        r_ent = client.post(
            f"/api/jobs/{jid}/memory/entities",
            json={
                "entities": [{"source": "MoleculeNet", "target": "错误译名", "category": "org"}],
                "override_locked": False,
            },
        )
        assert r_ent.status_code == 200
        mol = next(e for e in r_ent.json()["entities"] if e["source"] == "MoleculeNet")
        assert mol["target"] == "分子网络基准"

        # PUT updates style guide cleanly
        r_put = client.put(
            f"/api/jobs/{jid}/memory",
            json={"style_guide": "统一使用中国大陆科技术语规范。"},
        )
        assert r_put.status_code == 200
        assert r_put.json()["style_guide"] == "统一使用中国大陆科技术语规范。"

        # POST prescan force=True with dry_run=True
        r_pre = client.post(
            f"/api/jobs/{jid}/memory/prescan",
            json={"dry_run": True, "force": True},
        )
        assert r_pre.status_code == 200
        assert r_pre.json()["source"] == "llm"

        # Non-existent job returns 404
        assert client.get("/api/jobs/job_000000000000/memory").status_code == 404


def test_build_cacheable_system_prefix_deduplicates_glossary_and_ledger() -> None:
    from ubt.store import BookMemoryRecord, GlossaryTerm

    glossary = [GlossaryTerm(source_term="Transformer", target_term="变换器", strict=True)]
    mem = BookMemoryRecord(
        job_id="job_000000000001",
        book_summary="A book on neural architectures.",
        style_guide="Concise technical prose.",
        entities=(
            EntityEntry(source="Transformer", target="不应重复", locked=False),
            EntityEntry(source="Attention Head", target="注意力头", category="concept"),
            EntityEntry(source="PendingTerm", target="", category="term"),
        ),
    )
    prefix = build_cacheable_system_prefix(
        title="Arch", target_lang="zh", profile="technical", glossary=glossary, book_memory=mem
    )
    assert "Transformer -> 变换器" in prefix
    assert "不应重复" not in prefix
    assert "Attention Head -> 注意力头" in prefix
    assert "PendingTerm" not in prefix


def test_mitex_adjacent_punctuation_and_cjk_pdf_text_fidelity(tmp_path: Path) -> None:
    """Verify #mi(...); / #mitex(...); never crash on (a)/.foo or swallow trailing semicolons."""
    if not typst_available():
        pytest.skip("typst binary unavailable")

    import pymupdf

    doc = Document(
        doc_id="mitex_boundary",
        title="MiTeX Boundary Fidelity",
        source_format="markdown",
        source_sha256="3" * 64,
        sections=(Section(section_id="s0", title="Boundaries", level=1, order=0),),
        blocks=(
            Block(
                block_id="b0",
                section_id="s0",
                order=0,
                payload=ParagraphPayload(
                    text=(
                        "Function $f$(a) and object $x$.foo and semicolon $y$; next. "
                        r"损失函数 $L = \text{交叉熵}(y, \hat{y})$(见公式 1)。"
                    )
                ),
            ),
            Block(
                block_id="b1",
                section_id="s0",
                order=1,
                payload=ParagraphPayload(text=r"Eq $$E = mc^2$$(1) followed by $$a^2$$.end"),
            ),
        ),
    )
    out_pdf = compile_document_to_pdf(
        doc,
        {},
        BlobStore(tmp_path / "blobs"),
        tmp_path / "boundary.pdf",
        ExportOptions(target_lang="zh"),
    )
    assert out_pdf.is_file()
    pdf_doc = pymupdf.open(str(out_pdf))
    try:
        extracted = "\n".join(page.get_text("text") for page in pdf_doc)
        pix = pdf_doc[0].get_pixmap(dpi=72)
        assert pix.width > 200 and pix.height > 200
    finally:
        pdf_doc.close()
    assert "(a)" in extracted
    assert ".foo" in extracted
    assert "; next." in extracted
    assert "交叉熵" in extracted
    assert "(1)" in extracted
    assert ".end" in extracted


def test_book_memory_hardening_nulls_digest_budget_locks_and_legacy(tmp_path: Path) -> None:
    import json

    from ubt.engine.book_memory import merge_book_memory

    # 1. Null and malformed items in LLM JSON never crash merge_book_memory
    small_doc = Document(
        doc_id="small",
        title="Small",
        source_format="markdown",
        source_sha256="4" * 64,
        sections=(Section(section_id="s0", title="Ch1", level=1, order=0),),
        blocks=(
            Block(
                block_id="b0",
                section_id="s0",
                order=0,
                payload=ParagraphPayload(text="Quantum Graphs intro."),
            ),
        ),
    )
    merged = merge_book_memory(
        job_id="job_000000000002",
        doc=small_doc,
        existing=None,
        raw_llm_output={
            "book_summary": "本书概述。",
            "style_guide": None,
            "chapters": [
                "not-a-dict",
                {"section_id": "s0", "summary": "第一章", "key_terms": None},
            ],
            "entities": [
                {"source": None, "target": "bad"},
                {"source": "QGNN", "target": "量子图神经网络", "category": None, "notes": None},
            ],
        },
    )
    assert merged.book_summary == "本书概述。"
    assert merged.style_guide == ""
    assert merged.chapters[0].summary == "第一章"
    assert len(merged.entities) == 1
    assert merged.entities[0].source == "QGNN"
    assert merged.entities[0].target == "量子图神经网络"

    # 2. 100-section book digest strictly honors max_chars and preserves first & last sections
    secs = tuple(
        Section(section_id=f"s{i}", title=f"Chapter {i}", level=1, order=i) for i in range(100)
    )
    blks = tuple(
        Block(
            block_id=f"b{i}",
            section_id=f"s{i}",
            order=i,
            payload=ParagraphPayload(text=f"Detailed content of chapter {i}. " * 30),
        )
        for i in range(100)
    )
    big_doc = Document(
        doc_id="big",
        title="Big Book",
        source_format="markdown",
        source_sha256="5" * 64,
        sections=secs,
        blocks=blks,
    )
    digest = build_prescan_digest(big_doc, max_chars=12000)
    assert len(digest["sections"]) <= 60
    assert digest["sections"][0]["section_id"] == "s0"
    assert digest["sections"][-1]["section_id"] == "s99"
    assert len(json.dumps(digest, ensure_ascii=False)) <= 12500

    # 3. Lock integrity, force=True failure revision preservation, pre-run upsert, and legacy submit
    src = _write_multichapter_book(tmp_path / "hardening.md")
    eng = TranslationEngine(Settings(data_dir=tmp_path / "data"))
    try:
        jid = eng.create_job(src, target_lang="zh").job.job_id

        # Upserting a locked entity before run_llm_worker keeps source="heuristic" so prescan runs
        eng.upsert_book_memory_entities(
            jid,
            [EntityEntry(source="QGNN", target="用户锁定译名", locked=True)],
        )
        assert eng.get_book_memory(jid).source == "heuristic"

        # Attempting to bypass lock with locked=True while override_locked=False MUST fail
        eng.upsert_book_memory_entities(
            jid,
            [EntityEntry(source="QGNN", target="越权覆盖", locked=True)],
            override_locked=False,
        )
        qgnn = next(e for e in eng.get_book_memory(jid).entities if e.source == "QGNN")
        assert qgnn.target == "用户锁定译名"
        assert qgnn.locked is True

        # Empty entity upsert does not bump revision
        rev_before_empty = eng.get_book_memory(jid).revision
        eng.upsert_book_memory_entities(jid, [EntityEntry(source="   ", target="ignored")])
        assert eng.get_book_memory(jid).revision == rev_before_empty

        # force=True LLM failure does NOT bump revision
        class _FailClient(MockLlmClient):
            async def analyze_book_memory(
                self, *, target_lang: str, profile: str, digest: dict[str, Any]
            ) -> dict[str, Any]:
                del target_lang, profile, digest
                raise RuntimeError("503 unavailable")

        rev_before_fail = eng.get_book_memory(jid).revision
        after_fail = asyncio.run(
            eng.prescan_book_memory(jid, llm_client=_FailClient("zh"), force=True)
        )
        assert after_fail.revision == rev_before_fail

        # run_llm_worker STILL runs Tier 2 LLM prescan despite prior entity upsert, keeping lock
        prescan_calls = 0

        class _SpyClient(MockLlmClient):
            async def analyze_book_memory(
                self, *, target_lang: str, profile: str, digest: dict[str, Any]
            ) -> dict[str, Any]:
                nonlocal prescan_calls
                prescan_calls += 1
                return await super().analyze_book_memory(
                    target_lang=target_lang, profile=profile, digest=digest
                )

        asyncio.run(eng.run_llm_worker(jid, llm_client=_SpyClient("zh")))
        assert prescan_calls == 1
        final_mem = eng.get_book_memory(jid)
        assert final_mem.source == "llm"
        qgnn_after = next(e for e in final_mem.entities if e.source == "QGNN")
        assert qgnn_after.target == "用户锁定译名"

        # override_locked=True with locked=False properly unlocks and updates target
        eng.upsert_book_memory_entities(
            jid,
            [EntityEntry(source="QGNN", target="解锁新译名", locked=False)],
            override_locked=True,
        )
        qgnn_unlocked = next(e for e in eng.get_book_memory(jid).entities if e.source == "QGNN")
        assert qgnn_unlocked.target == "解锁新译名"
        assert qgnn_unlocked.locked is False

        # Legacy job missing book_memory row: submit_work(discovered_entities) seeds heuristic first
        legacy_src = tmp_path / "legacy_book.md"
        legacy_src.write_text(
            "# Legacy Book\n\nLegacy paragraph on Quantum Graphs.\n", encoding="utf-8"
        )
        jid_legacy = eng.create_job(legacy_src, target_lang="zh").job.job_id
        wu, tok = eng.store.claim_work_units(jid_legacy, worker_id="w", limit=1)[0]
        with eng.store._lock, eng.store._tx():
            eng.store._conn.execute("DELETE FROM book_memory WHERE job_id = ?", (jid_legacy,))
        eng.submit_work(
            jid_legacy,
            work_unit_id=wu.work_unit_id,
            claim_token=tok,
            translations=dict.fromkeys(wu.block_ids, "旧版任务译文"),
            discovered_entities=[EntityEntry(source="Quantum Graphs", target="量子图")],
        )
        mem_legacy = eng.get_book_memory(jid_legacy)
        assert "Legacy Book" in mem_legacy.book_summary
        assert len(mem_legacy.chapters) >= 1
        assert any(
            e.source == "Quantum Graphs" and e.target == "量子图" for e in mem_legacy.entities
        )

        # update_book_memory drops blank-source entries and deduplicates case-insensitively
        updated_clean = eng.update_book_memory(
            jid_legacy,
            entities=[
                EntityEntry(source="   ", target="ignored"),
                EntityEntry(source="Beta", target="旧贝塔"),
                EntityEntry(source="beta", target="新贝塔", occurrences=0),
            ],
        )
        assert len(updated_clean.entities) == 1
        assert updated_clean.entities[0].source == "beta"
        assert updated_clean.entities[0].target == "新贝塔"
        assert updated_clean.entities[0].occurrences == 1

        # 100% TM-prefilled job (0 pending work units) skips auto LLM pre-scan to avoid wasted calls
        tm_book = tmp_path / "tm_book.md"
        tm_book.write_text("# TM Book\n\nCached paragraph text for TM prefill.\n", encoding="utf-8")
        jid_tm1 = eng.create_job(tm_book, target_lang="zh").job.job_id
        asyncio.run(eng.run_llm_worker(jid_tm1, llm_client=MockLlmClient("zh")))
        sum_tm2 = eng.create_job(tm_book, target_lang="zh")
        assert sum_tm2.total_work_units == 0
        tm_prescan_calls = 0

        class _TmSpyClient(MockLlmClient):
            async def analyze_book_memory(
                self, *, target_lang: str, profile: str, digest: dict[str, Any]
            ) -> dict[str, Any]:
                nonlocal tm_prescan_calls
                tm_prescan_calls += 1
                return await super().analyze_book_memory(
                    target_lang=target_lang, profile=profile, digest=digest
                )

        asyncio.run(eng.run_llm_worker(sum_tm2.job.job_id, llm_client=_TmSpyClient("zh")))
        assert tm_prescan_calls == 0
        # Explicit prescan_memory=True still runs pre-scan on demand
        asyncio.run(
            eng.run_llm_worker(
                sum_tm2.job.job_id, llm_client=_TmSpyClient("zh"), prescan_memory=True
            )
        )
        assert tm_prescan_calls == 1
    finally:
        eng.close()


def test_openai_compatible_analyze_book_memory_http_fallbacks_and_retries() -> None:
    import json

    import httpx

    from ubt.engine.llm import OpenAICompatibleClient

    seen_formats: list[Any] = []
    call_count = 0

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        payload = json.loads(request.content.decode("utf-8"))
        seen_formats.append(payload.get("response_format"))
        # 1st call: reject json_schema with 400
        if call_count == 1:
            return httpx.Response(400, json={"error": "json_schema unsupported"})
        # 2nd call: reject json_object with 400
        if call_count == 2:
            return httpx.Response(400, json={"error": "json_object unsupported"})
        # 3rd call (plain JSON): return 429 rate-limit with Retry-After: 0
        if call_count == 3:
            return httpx.Response(429, headers={"retry-after": "0"}, json={"error": "rate limit"})
        # 4th call: succeed with prose + fenced JSON
        body_json = json.dumps(
            {
                "book_summary": "HTTP 回退测试摘要。",
                "style_guide": "技术风格。",
                "chapters": [{"section_id": "s0", "summary": "章节摘要", "key_terms": ["QGNN"]}],
                "entities": [
                    {"source": "QGNN", "target": "量子图神经网络", "category": "term", "notes": ""}
                ],
            },
            ensure_ascii=False,
        )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": f"Sure, here is the JSON:\n```json\n{body_json}\n```"
                        },
                    }
                ]
            },
        )

    async def _run() -> dict[str, Any]:
        client = OpenAICompatibleClient(
            model="test-model", api_base="https://mock.local/v1", api_key="k"
        )
        client._client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
        client._client_loop = asyncio.get_running_loop()
        try:
            return await client.analyze_book_memory(
                target_lang="zh",
                profile="academic",
                digest={"title": "Test", "sections": []},
            )
        finally:
            await client.aclose()

    res = asyncio.run(_run())
    assert res["book_summary"] == "HTTP 回退测试摘要。"
    assert seen_formats[0]["type"] == "json_schema"
    assert seen_formats[1]["type"] == "json_object"
    assert seen_formats[2] is None
    assert seen_formats[3] is None

    # Truncated finish_reason="length" raises cleanly (so prescan_book_memory fails open)
    def _truncated_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [{"finish_reason": "length", "message": {"content": '{"book_summary":'}}]
            },
        )

    async def _run_truncated() -> None:
        client = OpenAICompatibleClient(model="test-model", api_base="https://mock.local/v1")
        client._client = httpx.AsyncClient(transport=httpx.MockTransport(_truncated_handler))
        client._client_loop = asyncio.get_running_loop()
        try:
            with pytest.raises(RuntimeError, match="truncated"):
                await client.analyze_book_memory(
                    target_lang="zh", profile="general", digest={"title": "T", "sections": []}
                )
        finally:
            await client.aclose()

    asyncio.run(_run_truncated())
