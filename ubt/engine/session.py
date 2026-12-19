"""Unified WorkUnit TranslationEngine for UBT v2.

Single state machine serving CLI, HTTP ``/api``, Built-in ``LlmWorker``,
and external MCP Agents identically:

``create_job -> claim_work -> submit_work -> edit_block -> verify_and_export``
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import shutil
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from ubt.engine.config import Settings
from ubt.engine.llm import LlmClient, build_cacheable_system_prefix
from ubt.formats import (
    EXPORT_FORMAT_SUFFIX,
    ExportFormat,
    ExportOptions,
    LayoutVariant,
    PdfParserMode,
    export_document,
    parse_document,
)
from ubt.gates import (
    BlockGateReport,
    GateFinding,
    JobGateReport,
    check_artifact_integrity,
    verify_block,
    verify_job,
)
from ubt.ir import BlobStore, Block
from ubt.store import (
    ArtifactRecord,
    BlockRecord,
    BlockState,
    GateResultRecord,
    GlossaryTerm,
    JobSummary,
    SqliteJobStore,
    WorkUnitRecord,
    WorkUnitState,
)

logger = logging.getLogger(__name__)


class WorkBlockItem(BaseModel):
    model_config = ConfigDict(frozen=True)

    block_id: str
    section_id: str
    block_type: str
    source_text: str


class ClaimedWorkPackage(BaseModel):
    model_config = ConfigDict(frozen=True)

    job_id: str
    work_unit_id: str
    claim_token: str
    section_id: str
    target_lang: str
    system_prefix: str
    context_before: tuple[str, ...] = ()
    blocks: tuple[WorkBlockItem, ...] = ()
    glossary: tuple[GlossaryTerm, ...] = ()


class SubmitWorkResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    job_id: str
    work_unit_id: str
    accepted_blocks: tuple[str, ...] = ()
    failed_blocks: dict[str, list[GateFinding]] = Field(default_factory=dict)
    work_unit_status: str


class BlockEditResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    block: BlockRecord
    gate_report: BlockGateReport


class ExportResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    job_id: str
    artifact: ArtifactRecord
    job_gate: JobGateReport
    artifact_findings: tuple[GateFinding, ...] = ()


class TranslationEngine:
    """Single canonical UBT translation engine."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or Settings()
        self._settings.data_dir.mkdir(parents=True, exist_ok=True)
        self._store = SqliteJobStore(self._settings.db_path)

    @property
    def settings(self) -> Settings:
        return self._settings

    @property
    def store(self) -> SqliteJobStore:
        return self._store

    def close(self) -> None:
        self._store.close()

    def blob_store(self, job_id: str) -> BlobStore:
        return BlobStore(self._settings.blobs_dir(job_id))

    def delete_job(self, job_id: str) -> bool:
        """Delete job metadata from SQLite and purge its on-disk directory."""
        deleted = self._store.delete_job(job_id)
        if deleted:
            with contextlib.suppress(ValueError):
                shutil.rmtree(self._settings.job_dir(job_id), ignore_errors=True)
        return deleted

    # --- 1. Create & Plan --------------------------------------------------

    def create_job(
        self,
        source_path: Path,
        *,
        target_lang: str,
        profile: str = "general",
        pdf_parser: PdfParserMode | None = None,
        pages: set[int] | None = None,
        pdf_password: str | None = None,
        job_id: str | None = None,
        work_unit_max_chars: int | None = None,
    ) -> JobSummary:
        """Ingest ``source_path`` into immutable AST + BlobStore, prefill TM, and plan WorkUnits."""
        src = Path(source_path).resolve()
        if not src.is_file():
            raise FileNotFoundError(f"Source file not found: {src}")

        jid = job_id or f"job_{uuid.uuid4().hex[:12]}"
        blobs = self.blob_store(jid)
        parser_mode = pdf_parser or self._settings.pdf_parser
        vlm_driver: Any | None = None
        if parser_mode in {"vision", "auto"} and (
            self._settings.vlm_endpoint or self._settings.vlm_model
        ):
            from ubt.formats.pdf.vlm_driver import StructuredVlmDriver

            vlm_driver = StructuredVlmDriver(
                endpoint=self._settings.vlm_endpoint,
                model=self._settings.vlm_model,
                api_key=(
                    self._settings.vlm_api_key.get_secret_value()
                    if self._settings.vlm_api_key
                    else None
                ),
            )
        doc = parse_document(
            src,
            blobs,
            pdf_parser=parser_mode,
            pages=pages,
            pdf_password=pdf_password,
            vlm_driver=vlm_driver,
        )
        self._store.create_job(
            job_id=jid,
            document=doc,
            source_path=src,
            target_lang=target_lang,
            profile=profile,
            config={"pdf_parser": parser_mode},
        )

        # Prefill exact TM matches so already-translated blocks cost 0 tokens.
        source_lang = doc.source_lang or "auto"
        prefilled_ids: set[str] = set()
        for blk in doc.translatable_blocks:
            hit = self._store.lookup_tm_exact(
                source_lang=source_lang,
                target_lang=target_lang,
                source_text=blk.source_text,
            )
            if hit is not None:
                self._store.update_block_translation(
                    jid, blk.block_id, hit.target_text, status="verified"
                )
                prefilled_ids.add(blk.block_id)

        pending_blocks = [b for b in doc.translatable_blocks if b.block_id not in prefilled_ids]
        max_chars = work_unit_max_chars or self._settings.work_unit_max_chars
        units = _plan_work_units(jid, pending_blocks, max_chars=max_chars)
        self._store.save_work_units(jid, units)
        summary = self._store.get_job_summary(jid)
        assert summary is not None
        return summary

    # --- 2. Unified Claim / Submit Protocol --------------------------------

    def claim_work(
        self,
        job_id: str,
        *,
        worker_id: str,
        limit: int = 1,
        lease_seconds: int = 600,
    ) -> list[ClaimedWorkPackage]:
        """Claim pending work units with cacheable prefix, context, and matched glossary."""
        job = self._store.get_job(job_id)
        doc = self._store.get_document(job_id)
        if job is None or doc is None:
            raise KeyError(f"Job not found: {job_id}")

        block_by_id = {b.block_id: b for b in doc.blocks}
        glossary = self._store.list_glossary_terms(scope=job_id)
        system_prefix = build_cacheable_system_prefix(
            title=job.title,
            target_lang=job.target_lang,
            profile=job.profile,
            glossary=glossary,
        )
        tmap = self._store.get_translations_map(job_id)
        claimed = self._store.claim_work_units(
            job_id, worker_id=worker_id, limit=limit, lease_seconds=lease_seconds
        )
        packages: list[ClaimedWorkPackage] = []
        for wu, token in claimed:
            wu_blocks = [block_by_id[bid] for bid in wu.block_ids if bid in block_by_id]
            if not wu_blocks:
                continue
            first_order = wu_blocks[0].order
            preceding = [
                tmap.get(b.block_id) or b.source_text
                for b in doc.blocks[max(0, first_order - 2) : first_order]
                if b.source_text.strip()
            ]
            items = tuple(
                WorkBlockItem(
                    block_id=b.block_id,
                    section_id=b.section_id,
                    block_type=b.kind,
                    source_text=b.source_text,
                )
                for b in wu_blocks
            )
            packages.append(
                ClaimedWorkPackage(
                    job_id=job_id,
                    work_unit_id=wu.work_unit_id,
                    claim_token=token,
                    section_id=wu.section_id,
                    target_lang=job.target_lang,
                    system_prefix=system_prefix,
                    context_before=tuple(preceding),
                    blocks=items,
                    glossary=tuple(glossary),
                )
            )
        return packages

    def submit_work(
        self,
        job_id: str,
        *,
        work_unit_id: str,
        claim_token: str,
        translations: dict[str, str],
    ) -> SubmitWorkResult:
        """Idempotently persist submitted translations, run hard-invariant gates, and close lease."""
        job = self._store.get_job(job_id)
        doc = self._store.get_document(job_id)
        if job is None or doc is None:
            raise KeyError(f"Job not found: {job_id}")

        block_by_id = {b.block_id: b for b in doc.blocks}
        glossary = self._store.list_glossary_terms(scope=job_id)
        source_lang = job.source_lang or "auto"

        # Validate lease ownership strictly BEFORE mutating any blocks, gates, or TM
        wu = self._store.verify_work_unit_lease(job_id, work_unit_id, claim_token)

        accepted: list[str] = []
        failed: dict[str, list[GateFinding]] = {}

        for bid in wu.block_ids:
            blk = block_by_id.get(bid)
            if blk is None:
                continue
            trg = translations.get(bid)
            if trg is None:
                missing_finding = GateFinding(
                    gate="completeness_and_language",
                    severity="critical",
                    passed=False,
                    message="Translation missing from submission",
                    block_id=bid,
                )
                failed[bid] = [missing_finding]
                self._store.replace_block_gate_results(
                    job_id,
                    bid,
                    [
                        GateResultRecord(
                            job_id=job_id,
                            block_id=bid,
                            revision=0,
                            gate=missing_finding.gate,
                            severity=missing_finding.severity,
                            passed=False,
                            message=missing_finding.message,
                        )
                    ],
                )
                continue

            rep = verify_block(blk, trg, target_lang=job.target_lang, glossary=glossary)
            new_status: BlockState = "verified" if rep.passed else "needs_review"
            rec = self._store.update_block_translation(job_id, bid, trg, status=new_status)
            gate_records = [
                GateResultRecord(
                    job_id=job_id,
                    block_id=bid,
                    revision=rec.revision,
                    gate=f.gate,
                    severity=f.severity,
                    passed=f.passed,
                    message=f.message,
                    evidence=f.evidence,
                )
                for f in rep.findings
            ]
            self._store.replace_block_gate_results(job_id, bid, gate_records)
            if rep.passed:
                accepted.append(bid)
                self._store.put_tm_entry(
                    source_lang=source_lang,
                    target_lang=job.target_lang,
                    source_text=blk.source_text,
                    target_text=trg,
                )
            else:
                failed[bid] = list(rep.failures)

        wu_status: WorkUnitState = "verified" if not failed else "submitted"
        updated_wu = self._store.complete_work_unit(
            job_id, work_unit_id, claim_token, status=wu_status
        )
        return SubmitWorkResult(
            job_id=job_id,
            work_unit_id=work_unit_id,
            accepted_blocks=tuple(accepted),
            failed_blocks=failed,
            work_unit_status=updated_wu.status,
        )

    def edit_block(
        self,
        job_id: str,
        block_id: str,
        translated_text: str,
        *,
        sync_readiness: bool = True,
    ) -> BlockEditResult:
        """Directly update a block translation (Review Workbench / MCP) and re-verify gates."""
        job = self._store.get_job(job_id)
        doc = self._store.get_document(job_id)
        if job is None or doc is None:
            raise KeyError(f"Job not found: {job_id}")
        blk = next((b for b in doc.blocks if b.block_id == block_id), None)
        if blk is None:
            raise KeyError(f"Block {block_id!r} not found in job {job_id!r}")

        glossary = self._store.list_glossary_terms(scope=job_id)
        rep = verify_block(blk, translated_text, target_lang=job.target_lang, glossary=glossary)
        status: BlockState = "verified" if rep.passed else "needs_review"
        rec = self._store.update_block_translation(job_id, block_id, translated_text, status=status)
        self._store.replace_block_gate_results(
            job_id,
            block_id,
            [
                GateResultRecord(
                    job_id=job_id,
                    block_id=block_id,
                    revision=rec.revision,
                    gate=f.gate,
                    severity=f.severity,
                    passed=f.passed,
                    message=f.message,
                    evidence=f.evidence,
                )
                for f in rep.findings
            ],
        )
        if rep.passed:
            self._store.put_tm_entry(
                source_lang=job.source_lang or "auto",
                target_lang=job.target_lang,
                source_text=blk.source_text,
                target_text=translated_text,
            )
        if sync_readiness:
            self._sync_job_readiness(job_id)
        return BlockEditResult(block=rec, gate_report=rep)

    def _sync_job_readiness(self, job_id: str) -> None:
        summary = self._store.get_job_summary(job_id)
        if summary is None or summary.job.status in {"cancelled", "failed", "completed"}:
            return
        if summary.completed_work_units < summary.total_work_units:
            return
        detail = (
            f"{summary.needs_review_blocks} block(s) need review"
            if summary.needs_review_blocks > 0 or summary.open_critical_issues > 0
            else "All blocks verified; ready to export"
        )
        if summary.job.status != "verifying":
            self._store.set_job_status(job_id, "verifying", detail=detail)

    # --- 3. Built-in Concurrent LLM Worker (Same WorkUnit Protocol!) -------

    async def run_llm_worker(
        self,
        job_id: str,
        *,
        llm_client: LlmClient,
        concurrency: int | None = None,
        max_repair_rounds: int | None = None,
        repair_flagged: bool = False,
    ) -> JobSummary:
        """Consume pending WorkUnits via structured LLM calls + targeted single-block repair."""
        workers = max(1, concurrency or self._settings.max_concurrency)
        repair_cap = (
            self._settings.max_repair_rounds if max_repair_rounds is None else max_repair_rounds
        )

        async def _worker_loop(worker_idx: int) -> None:
            worker_name = f"llm-worker-{worker_idx}"
            while True:
                job = await self._store.run(self._store.get_job, job_id)
                if job is None or job.status == "cancelled":
                    return
                pkgs = await self._store.run(
                    self.claim_work, job_id, worker_id=worker_name, limit=1
                )
                if not pkgs:
                    return
                pkg = pkgs[0]
                pairs = [(b.block_id, b.source_text) for b in pkg.blocks]
                translations = await llm_client.translate_batch(
                    system_prefix=pkg.system_prefix,
                    blocks=pairs,
                    context_before=pkg.context_before,
                )
                result = await self._store.run(
                    self.submit_work,
                    job_id,
                    work_unit_id=pkg.work_unit_id,
                    claim_token=pkg.claim_token,
                    translations=translations,
                )

                # Targeted repair rounds for blocks that tripped hard-invariant gates
                src_by_id = {b.block_id: b.source_text for b in pkg.blocks}
                current_failed = result.failed_blocks
                for _round in range(repair_cap):
                    if not current_failed:
                        break
                    retry_pairs = [
                        (b.block_id, b.source_text)
                        for b in pkg.blocks
                        if b.block_id in current_failed
                    ]
                    feedback = {
                        bid: [f.message for f in flist] for bid, flist in current_failed.items()
                    }
                    repaired = await llm_client.translate_batch(
                        system_prefix=pkg.system_prefix,
                        blocks=retry_pairs,
                        context_before=pkg.context_before,
                        repair_feedback=feedback,
                    )
                    next_failed: dict[str, list[GateFinding]] = {}
                    for bid, orig_findings in current_failed.items():
                        new_text = repaired.get(bid)
                        if new_text is None and bid in src_by_id:
                            # Single-block fallback prevents batch ID-shift drops
                            single = await llm_client.translate_batch(
                                system_prefix=pkg.system_prefix,
                                blocks=[(bid, src_by_id[bid])],
                                context_before=pkg.context_before,
                                repair_feedback={bid: [f.message for f in orig_findings]},
                            )
                            new_text = single.get(bid)
                        if new_text is None:
                            next_failed[bid] = list(orig_findings)
                            continue
                        edit_res = await self._store.run(
                            self.edit_block, job_id, bid, new_text, sync_readiness=False
                        )
                        if not edit_res.gate_report.passed:
                            next_failed[bid] = list(edit_res.gate_report.failures)
                    current_failed = next_failed

        await asyncio.gather(*(_worker_loop(i) for i in range(workers)))

        # Rescue any remaining pending translatable blocks (e.g. dropped during a prior batch),
        # and when repair_flagged=True also re-translate needs_review blocks individually so
        # batch ID-shift or dropped-token defects are cleanly fixed without cross-block drift.
        job = await self._store.run(self._store.get_job, job_id)
        if job is not None and job.status != "cancelled":
            pending_blocks = [
                b
                for b in await self._store.run(self._store.list_blocks, job_id, status="pending")
                if b.translatable
            ]
            flagged_blocks = (
                [
                    b
                    for b in await self._store.run(
                        self._store.list_blocks, job_id, status="needs_review"
                    )
                    if b.translatable
                ]
                if repair_flagged
                else []
            )
            rescue_targets = [*pending_blocks, *flagged_blocks]
            if rescue_targets:
                await self._store.run(
                    self._store.set_job_status,
                    job_id,
                    "running",
                    detail=f"Repairing {len(rescue_targets)} block(s) individually",
                )
                glossary = await self._store.run(self._store.list_glossary_terms, scope=job_id)
                prefix = build_cacheable_system_prefix(
                    title=job.title,
                    target_lang=job.target_lang,
                    profile=job.profile,
                    glossary=glossary,
                )
                open_issues = await self._store.run(
                    self._store.list_gate_results, job_id, only_failed=True
                )
                issues_by_block: dict[str, list[str]] = {}
                for iss in open_issues:
                    if iss.block_id:
                        issues_by_block.setdefault(iss.block_id, []).append(iss.message)

                attempts = max(1, repair_cap)
                fixed_count = 0
                total_targets = len(rescue_targets)
                for idx, blk in enumerate(rescue_targets, start=1):
                    current_job = await self._store.run(self._store.get_job, job_id)
                    if current_job is None or current_job.status == "cancelled":
                        break
                    fb_msgs = issues_by_block.get(blk.block_id, [])
                    block_passed = False
                    for _attempt in range(attempts):
                        single = await llm_client.translate_batch(
                            system_prefix=prefix,
                            blocks=[(blk.block_id, blk.source_text)],
                            repair_feedback={blk.block_id: fb_msgs} if fb_msgs else None,
                        )
                        new_text = single.get(blk.block_id)
                        if new_text is None:
                            continue
                        edit_res = await self._store.run(
                            self.edit_block,
                            job_id,
                            blk.block_id,
                            new_text,
                            sync_readiness=False,
                        )
                        if edit_res.gate_report.passed:
                            block_passed = True
                            break
                        fb_msgs = [f.message for f in edit_res.gate_report.failures]
                    if block_passed:
                        fixed_count += 1
                    await self._store.run(
                        self._store.append_event,
                        job_id,
                        "repair_progress",
                        {
                            "current": idx,
                            "total": total_targets,
                            "block_id": blk.block_id,
                            "passed": block_passed,
                            "fixed": fixed_count,
                        },
                    )
                await self._store.run(
                    self._store.append_event,
                    job_id,
                    "repair_finished",
                    {
                        "attempted": total_targets,
                        "fixed": fixed_count,
                        "remaining": total_targets - fixed_count,
                    },
                )

        await self._store.run(self._sync_job_readiness, job_id)
        summary = await self._store.run(self._store.get_job_summary, job_id)
        assert summary is not None
        return summary

    def reverify_job(self, job_id: str) -> JobSummary:
        """Re-evaluate all translatable blocks against current hard-invariant gates."""
        job = self._store.get_job(job_id)
        doc = self._store.get_document(job_id)
        if job is None or doc is None:
            raise KeyError(f"Job not found: {job_id}")
        glossary = self._store.list_glossary_terms(scope=job_id)
        tmap = self._store.get_translations_map(job_id)
        for blk in doc.blocks:
            if not blk.translatable:
                continue
            trg = tmap.get(blk.block_id)
            if trg is None:
                missing_finding = GateFinding(
                    gate="completeness_and_language",
                    severity="critical",
                    passed=False,
                    message="Translation missing from submission",
                    block_id=blk.block_id,
                )
                self._store.replace_block_gate_results(
                    job_id,
                    blk.block_id,
                    [
                        GateResultRecord(
                            job_id=job_id,
                            block_id=blk.block_id,
                            revision=0,
                            gate=missing_finding.gate,
                            severity=missing_finding.severity,
                            passed=False,
                            message=missing_finding.message,
                        )
                    ],
                )
                continue
            rep = verify_block(blk, trg, target_lang=job.target_lang, glossary=glossary)
            new_status: BlockState = "verified" if rep.passed else "needs_review"
            rec = self._store.update_block_translation(job_id, blk.block_id, trg, status=new_status)
            self._store.replace_block_gate_results(
                job_id,
                blk.block_id,
                [
                    GateResultRecord(
                        job_id=job_id,
                        block_id=blk.block_id,
                        revision=rec.revision,
                        gate=f.gate,
                        severity=f.severity,
                        passed=f.passed,
                        message=f.message,
                        evidence=f.evidence,
                    )
                    for f in rep.findings
                ],
            )
        self._sync_job_readiness(job_id)
        summary = self._store.get_job_summary(job_id)
        assert summary is not None
        return summary

    # --- 4. Verify & Export ------------------------------------------------

    def verify_and_export(
        self,
        job_id: str,
        *,
        export_format: ExportFormat = "pdf",
        layout: LayoutVariant = "single",
        output_path: Path | None = None,
        allow_issues: bool = False,
        font_family: str | None = None,
    ) -> ExportResult:
        """Verify job invariants, export deliverable, check artifact integrity, and record it."""
        job = self._store.get_job(job_id)
        doc = self._store.get_document(job_id)
        if job is None or doc is None:
            raise KeyError(f"Job not found: {job_id}")

        tmap = self._store.get_translations_map(job_id)
        glossary = self._store.list_glossary_terms(scope=job_id)
        job_gate = verify_job(job_id, doc, tmap, target_lang=job.target_lang, glossary=glossary)
        if not job_gate.passed and not allow_issues:
            raise ValueError(
                f"Job {job_id} has {job_gate.critical_count} critical and "
                f"{job_gate.major_count} major gate issue(s); "
                "repair failing blocks or pass allow_issues=True to force export."
            )

        suffix = EXPORT_FORMAT_SUFFIX[export_format]
        target_out = output_path or (
            self._settings.artifacts_dir(job_id)
            / f"{Path(job.source_path).stem}_{job.target_lang}_{layout}{suffix}"
        )
        blobs = self.blob_store(job_id)
        opts = ExportOptions(
            target_lang=job.target_lang,
            layout=layout,
            font_family=font_family,
        )
        exported_path = export_document(
            doc,
            tmap,
            blobs,
            target_out,
            export_format=export_format,
            options=opts,
            source_path=Path(job.source_path) if job.source_path else None,
        )

        art_findings = check_artifact_integrity(
            exported_path, export_format=export_format, target_lang=job.target_lang
        )
        self._store.replace_block_gate_results(
            job_id,
            None,
            [
                GateResultRecord(
                    job_id=job_id,
                    block_id=None,
                    revision=0,
                    gate=f.gate,
                    severity=f.severity,
                    passed=f.passed,
                    message=f.message,
                    evidence=f.evidence,
                )
                for f in art_findings
            ],
        )
        art_critical = [f for f in art_findings if not f.passed and f.severity == "critical"]
        if art_critical and not allow_issues:
            exported_path.unlink(missing_ok=True)
            raise ValueError(f"Exported artifact failed integrity gate: {art_critical[0].message}")
        artifact = self._store.record_artifact(
            job_id=job_id,
            fmt=export_format,
            layout_variant=layout,
            path=exported_path,
        )
        if job_gate.passed and not any(
            not f.passed and f.severity == "critical" for f in art_findings
        ):
            self._store.set_job_status(job_id, "completed", detail=f"Exported {exported_path.name}")
        return ExportResult(
            job_id=job_id,
            artifact=artifact,
            job_gate=job_gate,
            artifact_findings=tuple(art_findings),
        )


def _plan_work_units(
    job_id: str,
    blocks: Sequence[Block],
    *,
    max_chars: int = 3500,
) -> list[WorkUnitRecord]:
    """Partition translatable blocks along section boundaries into bounded WorkUnits."""
    units: list[WorkUnitRecord] = []
    cur_sec: str | None = None
    cur_ids: list[str] = []
    cur_chars = 0

    def _flush() -> None:
        nonlocal cur_ids, cur_chars
        if not cur_ids or cur_sec is None:
            return
        seq = len(units)
        units.append(
            WorkUnitRecord(
                work_unit_id=f"{job_id}_wu_{seq:04d}",
                job_id=job_id,
                seq=seq,
                section_id=cur_sec,
                block_ids=tuple(cur_ids),
            )
        )
        cur_ids = []
        cur_chars = 0

    for blk in blocks:
        blen = len(blk.source_text)
        if cur_ids and (blk.section_id != cur_sec or cur_chars + blen > max_chars):
            _flush()
        cur_sec = blk.section_id
        cur_ids.append(blk.block_id)
        cur_chars += blen
    _flush()
    return units


__all__ = [
    "BlockEditResult",
    "ClaimedWorkPackage",
    "ExportResult",
    "SubmitWorkResult",
    "TranslationEngine",
    "WorkBlockItem",
]
