"""Phase 3 tests: UBT v2 SqliteJobStore (9-table async actor) & 6 Hard-Invariant Gates."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pymupdf
import pytest

from ubt.gates import check_artifact_integrity, verify_block, verify_job
from ubt.ir import (
    Block,
    Document,
    HeadingPayload,
    ParagraphPayload,
    Section,
    TablePayload,
)
from ubt.store import GateResultRecord, GlossaryTerm, SqliteJobStore, WorkUnitRecord

pytestmark = pytest.mark.fast


def _sample_doc() -> Document:
    return Document(
        doc_id="doc_001",
        title="Attention Book",
        source_format="markdown",
        source_sha256="a" * 64,
        source_lang="en",
        sections=(Section(section_id="sec_0000", title="Intro", level=1, order=0),),
        blocks=(
            Block(
                block_id="b00000",
                section_id="sec_0000",
                order=0,
                payload=HeadingPayload(text="Introduction", level=1),
                translatable=True,
            ),
            Block(
                block_id="b00001",
                section_id="sec_0000",
                order=1,
                payload=ParagraphPayload(
                    text="Self-attention computes $Q K^T$ using `softmax` as shown in [1] and [^fn1]."
                ),
                translatable=True,
            ),
            Block(
                block_id="b00002",
                section_id="sec_0000",
                order=2,
                payload=TablePayload(
                    headers=("Model", "BLEU"),
                    rows=(("Base", "27.3"), ("Big", "28.4")),
                ),
                translatable=True,
            ),
        ),
    )


def test_sqlite_job_store_lifecycle_leases_tm_glossary_and_summary(tmp_path: Path) -> None:
    store = SqliteJobStore(tmp_path / "ubt.sqlite")
    try:
        doc = _sample_doc()
        job = store.create_job(
            job_id="job_1",
            document=doc,
            source_path=tmp_path / "book.md",
            target_lang="zh",
        )
        assert job.status == "created"
        assert store.get_document("job_1") == doc

        # Plan work units and verify atomic claim + token check
        store.save_work_units(
            "job_1",
            [
                WorkUnitRecord(
                    work_unit_id="wu_0000",
                    job_id="job_1",
                    seq=0,
                    section_id="sec_0000",
                    block_ids=("b00000", "b00001"),
                ),
                WorkUnitRecord(
                    work_unit_id="wu_0001",
                    job_id="job_1",
                    seq=1,
                    section_id="sec_0000",
                    block_ids=("b00002",),
                ),
            ],
        )
        claimed = store.claim_work_units("job_1", worker_id="worker-a", limit=1)
        assert len(claimed) == 1
        wu0, token0 = claimed[0]
        assert wu0.work_unit_id == "wu_0000"
        assert wu0.status == "claimed"

        # Second worker gets the next work unit, never wu_0000 while lease is active
        claimed2 = store.claim_work_units("job_1", worker_id="worker-b", limit=2)
        assert [w.work_unit_id for w, _ in claimed2] == ["wu_0001"]

        # Wrong claim token must be rejected
        with pytest.raises(PermissionError, match="Invalid claim token"):
            store.submit_work_unit_atomic(
                job_id="job_1",
                work_unit_id="wu_0000",
                claim_token="wrong-token",
                block_updates=[("b00000", "引言", "verified")],
                gate_updates={},
                tm_updates=[],
                work_unit_status="verified",
            )

        store.submit_work_unit_atomic(
            job_id="job_1",
            work_unit_id="wu_0000",
            claim_token=token0,
            block_updates=[("b00000", "引言", "verified")],
            gate_updates={},
            tm_updates=[],
            work_unit_status="verified",
        )

        # Gate results, glossary, TM, events, artifacts
        store.replace_block_gate_results(
            "job_1",
            "b00001",
            [
                GateResultRecord(
                    job_id="job_1",
                    block_id="b00001",
                    revision=1,
                    gate="math_compile",
                    severity="critical",
                    passed=False,
                    message="unbalanced $",
                )
            ],
        )
        assert len(store.list_gate_results("job_1", only_failed=True)) == 1

        term = store.upsert_glossary_term(source_term="Self-attention", target_term="自注意力")
        assert term.target_term == "自注意力"
        assert len(store.list_glossary_terms(scope="job_1")) == 1
        assert store.delete_glossary_term(term.id) is True

        store.put_tm_entry(
            source_lang="en", target_lang="zh", source_text="Introduction", target_text="引言"
        )
        hit = store.lookup_tm_exact(source_lang="en", target_lang="zh", source_text="Introduction")
        assert hit is not None and hit.target_text == "引言"

        art_file = tmp_path / "out.md"
        art_file.write_text("# 引言\n", encoding="utf-8")
        art = store.record_artifact(
            job_id="job_1", fmt="markdown", layout_variant="single", path=art_file
        )
        assert art.size_bytes > 0

        summary = store.get_job_summary("job_1")
        assert summary is not None
        assert summary.verified_blocks == 1
        assert summary.open_critical_issues == 1
        assert len(summary.artifacts) == 1
        assert len(store.list_events("job_1")) >= 4
    finally:
        store.close()


def test_async_actor_concurrent_writes(tmp_path: Path) -> None:
    async def _run() -> None:
        store = SqliteJobStore(tmp_path / "async.sqlite")
        try:
            doc = _sample_doc()
            await store.run(
                store.create_job,
                job_id="job_async",
                document=doc,
                source_path=tmp_path / "book.md",
                target_lang="zh",
            )
            await asyncio.gather(
                store.run(
                    store.edit_block_atomic,
                    "job_async",
                    "b00000",
                    "引言",
                    status="verified",
                    gate_results=(),
                ),
                store.run(
                    store.edit_block_atomic,
                    "job_async",
                    "b00001",
                    "自注意力段落",
                    status="verified",
                    gate_results=(),
                ),
                store.run(
                    store.edit_block_atomic,
                    "job_async",
                    "b00002",
                    "| 模型 | 分数 |\n| --- | --- |\n| 基础 | 27.3 |\n| 大型 | 28.4 |",
                    status="verified",
                    gate_results=(),
                ),
            )
            tmap = await store.run(store.get_translations_map, "job_async")
            assert len(tmap) == 3
        finally:
            store.close()

    asyncio.run(_run())


def test_six_hard_invariant_gates(tmp_path: Path) -> None:
    doc = _sample_doc()
    glossary = [GlossaryTerm(source_term="Self-attention", target_term="自注意力", strict=True)]

    # 1. Clean translation passes every gate
    good_para = "自注意力使用 `softmax` 计算 $Q K^T$，如 [1] 和 [^fn1] 所示。"
    rep_ok = verify_block(doc.blocks[1], good_para, target_lang="zh", glossary=glossary)
    assert rep_ok.passed is True

    # 2. Blocking hard invariants (math_compile, glossary_enforcement) fail;
    #    soft checks (target script, citations/code) surface as non-blocking info advisories.
    bad_para = r"Attention computes $Q K^T using \textbf{bad} without markers."
    rep_bad = verify_block(doc.blocks[1], bad_para, target_lang="zh", glossary=glossary)
    assert rep_bad.passed is False
    failed_gates = {f.gate for f in rep_bad.failures}
    assert {"math_compile", "glossary_enforcement"} <= failed_gates
    advisory_gates = {f.gate for f in rep_bad.findings if f.severity == "info" and f.passed}
    assert {"completeness_and_language", "reference_conservation"} <= advisory_gates

    # 3. Table grid mismatch caught
    bad_table = "| 模型 |\n| --- |\n| 基础 |"
    rep_tbl = verify_block(doc.blocks[2], bad_table, target_lang="zh")
    assert rep_tbl.passed is False
    assert any(f.gate == "table_structure" for f in rep_tbl.failures)

    # 4. Whole-job verification catches untranslated blocks
    job_rep = verify_job("job_1", doc, {"b00000": "引言"}, target_lang="zh", glossary=glossary)
    assert job_rep.passed is False
    assert job_rep.critical_count >= 2

    # 5. Artifact integrity gate on PDF
    pdf_ok = tmp_path / "ok.pdf"
    with pymupdf.open() as pdf:
        pg = pdf.new_page(width=400, height=400)
        pg.insert_text((40, 80), "Hello translated PDF document check", fontsize=12)
        pdf.save(str(pdf_ok))
    assert check_artifact_integrity(pdf_ok, export_format="pdf", target_lang="en") == []

    pdf_blank = tmp_path / "blank.pdf"
    with pymupdf.open() as pdf:
        pdf.new_page(width=400, height=400)
        pdf.save(str(pdf_blank))
    blank_findings = check_artifact_integrity(pdf_blank, export_format="pdf", target_lang="zh")
    assert any(f.gate == "artifact_integrity" and f.severity == "critical" for f in blank_findings)


def test_academic_pdf_gate_false_positive_guards() -> None:
    """Academic refs, formulas, and tables pass without regex exemptions; objective bugs still fail."""

    def _blk(bid: str, text: str) -> Block:
        return Block(
            block_id=bid,
            section_id="sec_0",
            order=0,
            kind="paragraph",
            payload=ParagraphPayload(text=text),
        )

    # 1. CJK immediately after year ("2017年") and math-wrapped numbers produce zero advisories
    b_year = _blk("b_y", "In Proceedings of the 57th Annual Meeting, 2017.")
    assert verify_block(
        b_year, "在第57届计算语言学协会年会论文中，2017年。", target_lang="zh"
    ).passed
    b_math_num = _blk("b_m", "selected ω = 0.5 and collapse beyond ω = 0.6")
    assert verify_block(
        b_math_num,
        "选定的 $\\omega = 0.5$ 并在 $\\omega = 0.6$ 之后崩溃",
        target_lang="zh",
    ).passed

    # 2. Dropped numbers surface as non-blocking info advisory (never false-positive export block)
    b_drop = _blk("b_d", "arXiv:2610.02185v1 [cs.LG] 1 Oct 2026")
    drop_rep = verify_block(b_drop, "arXiv:2610.02185v1 [cs.LG] 1 Oct", target_lang="zh")
    assert drop_rep.passed is True
    assert any(
        f.gate == "reference_conservation" and f.severity == "info" for f in drop_rep.findings
    )

    # 3. Repeated table header already in source is NOT a hallucination; new loop IS caught
    b_hdr = _blk("b_h", "Model pass@1 pass@10 pass@1 pass@10 pass@1 pass@10 pass@1 pass@10")
    assert verify_block(b_hdr, b_hdr.source_text, target_lang="zh").passed
    b_prose = _blk("b_p", "This paragraph describes the looped transformer architecture.")
    rep_loop = verify_block(
        b_prose,
        "这是一段明显的重复幻觉文本。" * 4,
        target_lang="zh",
    )
    assert not rep_loop.passed
    assert any("repetition" in f.message.lower() for f in rep_loop.failures)

    # 4. Bibliography, author lists, and raw formulas pass with ZERO heuristic regex exemptions;
    #    untranslated long blocks emit non-blocking info advisory rather than false-blocking.
    for bid, text in [
        ("b_bib", "Jonathan Ho and Tim Salimans. Classifier-free diffusion guidance."),
        ("b_auth", "Weihao Liu Huangjie Zheng Tianrong Chen Rohit Dilip Richard He"),
        ("b_eq", "= lm_head(coda(h)), z = lm_head(coda(h)), ω ≥ 0."),
    ]:
        assert verify_block(_blk(bid, text), text, target_lang="zh").passed

    untranslated = verify_block(
        b_prose,
        "This paragraph describes the looped transformer architecture.",
        target_lang="zh",
    )
    assert untranslated.passed is True
    assert any(
        f.gate == "completeness_and_language" and f.severity == "info"
        for f in untranslated.findings
    )
