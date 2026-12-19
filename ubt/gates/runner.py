"""UBT v2 verification runner for blocks and whole jobs."""

from __future__ import annotations

from collections.abc import Sequence

from ubt.gates.invariants import (
    check_completeness_and_language,
    check_glossary_enforcement,
    check_math_compile,
    check_reference_conservation,
    check_table_structure,
)
from ubt.gates.models import BlockGateReport, GateFinding, JobGateReport
from ubt.ir import Block, Document
from ubt.store.models import GlossaryTerm


def verify_block(
    block: Block,
    translated_text: str,
    *,
    target_lang: str,
    glossary: Sequence[GlossaryTerm] = (),
) -> BlockGateReport:
    """Run all deterministic hard-invariant gates for a single translated block."""
    if not block.translatable:
        return BlockGateReport(block_id=block.block_id, passed=True, findings=())

    findings: list[GateFinding] = []
    findings.extend(
        check_completeness_and_language(block, translated_text, target_lang=target_lang)
    )
    findings.extend(check_math_compile(block, translated_text))
    findings.extend(check_reference_conservation(block, translated_text))
    findings.extend(check_table_structure(block, translated_text))
    if glossary:
        findings.extend(check_glossary_enforcement(block, translated_text, glossary))

    passed = all(f.passed for f in findings)
    return BlockGateReport(block_id=block.block_id, passed=passed, findings=tuple(findings))


def verify_job(
    job_id: str,
    document: Document,
    translations: dict[str, str],
    *,
    target_lang: str,
    glossary: Sequence[GlossaryTerm] = (),
) -> JobGateReport:
    """Run deterministic hard-invariant verification across every translatable block."""
    all_findings: list[GateFinding] = []
    for blk in document.translatable_blocks:
        trg = translations.get(blk.block_id)
        if trg is None:
            all_findings.append(
                GateFinding(
                    gate="completeness_and_language",
                    severity="critical",
                    passed=False,
                    message="Block has not been translated yet",
                    block_id=blk.block_id,
                )
            )
            continue
        rep = verify_block(blk, trg, target_lang=target_lang, glossary=glossary)
        all_findings.extend(rep.failures)

    crit = sum(1 for f in all_findings if f.severity == "critical" and not f.passed)
    maj = sum(1 for f in all_findings if f.severity == "major" and not f.passed)
    return JobGateReport(
        job_id=job_id,
        passed=(crit == 0 and maj == 0),
        critical_count=crit,
        major_count=maj,
        findings=tuple(all_findings),
    )


__all__ = ["verify_block", "verify_job"]
