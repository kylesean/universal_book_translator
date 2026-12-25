"""Unified WorkUnit TranslationEngine for UBT v2.

Single state machine serving CLI, HTTP ``/api``, Built-in ``LlmWorker``,
and external MCP Agents identically:

``create_job -> claim_work -> submit_work -> edit_block -> verify_and_export``
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import logging
import shutil
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field

from ubt.engine.book_memory import (
    build_heuristic_book_memory,
    prescan_book_memory_with_llm,
)
from ubt.engine.cascade import CascadeReport, run_cascade_escalation, select_cascade_candidates
from ubt.engine.config import Settings
from ubt.engine.fingerprint import (
    IncrementalRecompilePlan,
    StaleBlockInfo,
    compute_job_fingerprints,
)
from ubt.engine.fingerprint import (
    inspect_stale_blocks as _inspect_stale_blocks_fn,
)
from ubt.engine.llm import (
    LlmClient,
    MockLlmClient,
    OpenAICompatibleClient,
    build_cacheable_system_prefix,
)
from ubt.engine.planner import plan_work_units
from ubt.engine.qe import score_block_heuristic
from ubt.engine.qe_service import (
    BlockRefineResult,
    GlossaryCandidate,
    run_refine_block,
    run_reverify_job,
    run_score_job_qe,
    run_score_job_qe_heuristic,
    run_suggest_glossary_candidates,
)
from ubt.formats import (
    EXPORT_FORMAT_SUFFIX,
    FACSIMILE_LAYOUTS,
    ExportFormat,
    ExportOptions,
    LayoutVariant,
    PdfParserMode,
    PdfRenderMode,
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
from ubt.ir import BlobStore
from ubt.store import (
    ArtifactRecord,
    BlockRecord,
    BlockState,
    BookMemoryRecord,
    BookMemorySource,
    ChapterMemory,
    EntityEntry,
    GateResultRecord,
    GlossaryTerm,
    JobSummary,
    QeSummary,
    SqliteJobStore,
    WorkUnitState,
)

logger = logging.getLogger(__name__)


class WorkBlockItem(BaseModel):
    model_config = ConfigDict(frozen=True)

    block_id: str
    section_id: str
    block_type: str
    source_text: str


class TmHint(BaseModel):
    model_config = ConfigDict(frozen=True)

    source_text: str
    target_text: str
    similarity: float


class ChapterContext(BaseModel):
    """Per-chapter context attached to a WorkUnit without busting the cached system prefix."""

    model_config = ConfigDict(frozen=True)

    section_id: str
    title: str
    summary: str = ""
    key_terms: tuple[str, ...] = ()
    previous_chapter_summary: str = ""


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
    tm_hints: tuple[TmHint, ...] = ()
    book_summary: str = ""
    style_guide: str = ""
    chapter_context: ChapterContext | None = None
    entity_ledger: tuple[EntityEntry, ...] = ()
    attempt: int = 1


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
    applied: bool = True


class ExportResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    job_id: str
    artifact: ArtifactRecord
    job_gate: JobGateReport
    artifact_findings: tuple[GateFinding, ...] = ()
    fallback_used: bool = False
    fallback_reason: str = ""


def _is_safe_for_tm(src: str, trg: str, target_lang: str) -> bool:
    """Reject obvious block-misalignment length explosions before polluting global TM."""
    s = src.strip()
    t = trg.strip()
    if not s or not t:
        return False
    lang_base = target_lang.strip().lower().split("-")[0].split("_")[0]
    mult = 3.5 if lang_base in {"zh", "ja", "ko"} else 5.0
    if len(s) < 80:
        return len(t) <= max(120, int(len(s) * mult))
    return (len(t) / len(s)) <= mult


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

    def resolve_llm_client(
        self,
        *,
        target_lang: str,
        dry_run: bool = False,
        provider_name: str | None = None,
    ) -> tuple[LlmClient, int | None]:
        """Resolve canonical LLM client across Web API, CLI, and MCP.

        Checks the named provider (or default provider) persisted in SQLite first,
        falling back to ``Settings`` environment configuration.
        """
        if dry_run:
            return MockLlmClient(target_lang=target_lang), None
        prov = (
            self._store.get_provider(provider_name)
            if provider_name
            else self._store.get_default_provider(role="fast")
        )
        if prov is not None:
            return (
                OpenAICompatibleClient(
                    model=prov.model,
                    api_base=prov.api_base,
                    api_key=prov.api_key,
                    timeout_s=prov.timeout_s,
                ),
                prov.max_concurrency,
            )
        return (
            OpenAICompatibleClient(
                model=self._settings.model,
                api_base=self._settings.api_base,
                api_key=(
                    self._settings.api_key.get_secret_value() if self._settings.api_key else ""
                ),
                timeout_s=self._settings.request_timeout_s,
            ),
            None,
        )

    def resolve_strong_llm_client(
        self,
        *,
        target_lang: str,
        dry_run: bool = False,
        strong_provider_name: str | None = None,
        strong_model: str | None = None,
    ) -> tuple[LlmClient, int, str] | None:
        """Resolve optional Stage-B strong model client for 3-tier cascade escalation."""
        if dry_run:
            return None
        if strong_provider_name:
            prov = self._store.get_provider(strong_provider_name)
            if prov is None:
                raise KeyError(f"Strong provider not found: {strong_provider_name}")
            return (
                OpenAICompatibleClient(
                    model=prov.model,
                    api_base=prov.api_base,
                    api_key=prov.api_key,
                    timeout_s=max(prov.timeout_s, 180.0),
                ),
                min(prov.max_concurrency, self._settings.strong_max_concurrency),
                prov.model,
            )

        if not strong_model:
            db_strong = self._store.get_default_provider(role="strong")
            if db_strong is not None:
                return (
                    OpenAICompatibleClient(
                        model=db_strong.model,
                        api_base=db_strong.api_base,
                        api_key=db_strong.api_key,
                        timeout_s=max(db_strong.timeout_s, 180.0),
                    ),
                    min(db_strong.max_concurrency, self._settings.strong_max_concurrency),
                    db_strong.model,
                )

        eff_model = (strong_model or self._settings.strong_model or "").strip()
        if not eff_model:
            return None
        default_prov = self._store.get_default_provider(role="fast")
        api_base = self._settings.strong_api_base or (
            default_prov.api_base if default_prov is not None else self._settings.api_base
        )
        api_key = (
            self._settings.strong_api_key.get_secret_value()
            if self._settings.strong_api_key
            else (
                default_prov.api_key
                if default_prov is not None
                else (self._settings.api_key.get_secret_value() if self._settings.api_key else "")
            )
        )
        return (
            OpenAICompatibleClient(
                model=eff_model,
                api_base=api_base,
                api_key=api_key,
                timeout_s=max(self._settings.request_timeout_s, 180.0),
            ),
            self._settings.strong_max_concurrency,
            eff_model,
        )

    def resolve_vision_config(
        self,
    ) -> (
        tuple[
            str | None,
            str | None,
            str | None,
            Literal["auto", "mineru2.5", "paddleocr-vl", "glm-ocr", "deepseek-ocr", "generic"],
        ]
        | None
    ):
        """Resolve Vision VLM OCR endpoint/model/key/preset (DB ``vision`` provider first, then env)."""
        valid_presets = {"auto", "mineru2.5", "paddleocr-vl", "glm-ocr", "deepseek-ocr", "generic"}
        db_vision = self._store.get_default_provider(role="vision")
        if db_vision is not None:
            raw_p = (db_vision.vlm_preset or "auto").strip().lower()
            preset: Literal[
                "auto", "mineru2.5", "paddleocr-vl", "glm-ocr", "deepseek-ocr", "generic"
            ] = raw_p if raw_p in valid_presets else "auto"  # type: ignore[assignment]
            return (
                db_vision.api_base,
                db_vision.model,
                db_vision.api_key or None,
                preset,
            )
        if self._settings.vlm_endpoint or self._settings.vlm_model:
            return (
                self._settings.vlm_endpoint,
                self._settings.vlm_model,
                (
                    self._settings.vlm_api_key.get_secret_value()
                    if self._settings.vlm_api_key
                    else None
                ),
                self._settings.vlm_preset,
            )
        return None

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
        pdf_render_mode: PdfRenderMode | None = None,
        pages: set[int] | None = None,
        pdf_password: str | None = None,
        trial_sections: int | None = None,
        section_ids: Sequence[str] | None = None,
        job_id: str | None = None,
        work_unit_max_chars: int | None = None,
    ) -> JobSummary:
        """Ingest ``source_path`` into immutable AST + BlobStore, prefill TM, and plan WorkUnits."""
        src = Path(source_path).resolve()
        if not src.is_file():
            raise FileNotFoundError(f"Source file not found: {src}")

        jid = job_id or f"job_{uuid.uuid4().hex[:12]}"
        blobs = self.blob_store(jid)
        parser_mode: PdfParserMode = pdf_parser or self._settings.pdf_parser
        # Single-source canonical BabelDOC IL ingest: when the user selects facsimile PDF
        # delivery and leaves parser on 'auto', use BabelDOC's canonical paragraph stream
        # directly (eliminates split-brain matching and unlocks 100% 1:1 exact hit rate).
        if pdf_render_mode == "facsimile" and parser_mode == "auto":
            from ubt.render.facsimile import babeldoc_available

            if babeldoc_available():
                parser_mode = "facsimile"
        vlm_driver: Any | None = None
        vision_cfg = self.resolve_vision_config()
        if parser_mode in {"vision", "auto", "facsimile"} and vision_cfg is not None:
            from ubt.formats.pdf.vlm_driver import StructuredVlmDriver

            v_ep, v_model, v_key, v_preset = vision_cfg
            fallback_driver: StructuredVlmDriver | None = None
            if self._settings.vlm_fallback_endpoint:
                fallback_driver = StructuredVlmDriver(
                    endpoint=self._settings.vlm_fallback_endpoint,
                    model=self._settings.vlm_fallback_model or v_model,
                    api_key=(
                        self._settings.vlm_fallback_api_key.get_secret_value()
                        if self._settings.vlm_fallback_api_key
                        else None
                    ),
                    preset="auto",
                )
            vlm_driver = StructuredVlmDriver(
                endpoint=v_ep,
                model=v_model,
                api_key=v_key,
                preset=v_preset,
                fallback_driver=fallback_driver,
            )
        doc = parse_document(
            src,
            blobs,
            pdf_parser=parser_mode,
            pages=pages,
            pdf_password=pdf_password,
            vlm_driver=vlm_driver,
        )
        render_mode: PdfRenderMode = (
            pdf_render_mode if (doc.source_format == "pdf" and pdf_render_mode) else "reflow"
        )
        translatable = doc.translatable_blocks
        trans_sec_set = {b.section_id for b in translatable}
        all_section_ids = [s.section_id for s in doc.sections if s.section_id in trans_sec_set]

        selected_section_ids: list[str] | None = None
        if section_ids:
            req_set = {sid.strip() for sid in section_ids if sid and sid.strip()}
            matched = [sid for sid in all_section_ids if sid in req_set]
            if matched and len(matched) < len(all_section_ids):
                selected_section_ids = matched
        elif (
            trial_sections is not None
            and trial_sections > 0
            and len(all_section_ids) > trial_sections
        ):
            selected_section_ids = all_section_ids[:trial_sections]

        job_config: dict[str, Any] = {
            "pdf_parser": parser_mode,
            "pdf_render_mode": render_mode,
        }
        if pages:
            job_config["pages"] = ",".join(str(p) for p in sorted(pages))
        if selected_section_ids is not None:
            job_config["trial_scope"] = True
            job_config["selected_section_ids"] = selected_section_ids
            job_config["total_section_count"] = len(all_section_ids)
            job_config["remaining_section_count"] = len(all_section_ids) - len(selected_section_ids)
        self._store.create_job(
            job_id=jid,
            document=doc,
            source_path=src,
            target_lang=target_lang,
            profile=profile,
            config=job_config,
        )

        # Tier 1 deterministic Book Memory pre-scan (0 tokens, immediately shared by LLM & MCP)
        glossary = self._store.list_glossary_terms(scope=jid)
        heuristic_mem = build_heuristic_book_memory(jid, doc, glossary=glossary)
        saved_mem = self._store.save_book_memory(jid, heuristic_mem)

        # Prefill exact TM matches in bulk + single atomic transaction (0 tokens).
        source_lang = doc.source_lang or "auto"
        tm_by_hash = self._store.lookup_tm_exact_many(
            source_lang=source_lang,
            target_lang=target_lang,
            source_texts=[blk.source_text for blk in translatable],
        )
        prefill_map: dict[str, str] = {}
        for blk in translatable:
            sh = hashlib.sha256(blk.source_text.strip().encode("utf-8")).hexdigest()
            hit = tm_by_hash.get(sh)
            if hit is not None:
                prefill_map[blk.block_id] = hit.target_text
        if prefill_map:
            fp_hashes, _ = compute_job_fingerprints(
                doc,
                target_lang=target_lang,
                profile=profile,
                glossary=glossary,
                book_memory=saved_mem,
            )
            self._store.prefill_block_translations_atomic(
                jid,
                prefill_map,
                status="verified",
                content_hashes={bid: fp_hashes.get(bid, "") for bid in prefill_map},
            )

        selected_sec_set = set(selected_section_ids) if selected_section_ids is not None else None
        pending_blocks = [
            b
            for b in translatable
            if b.block_id not in prefill_map
            and (selected_sec_set is None or b.section_id in selected_sec_set)
        ]
        max_chars = work_unit_max_chars or self._settings.work_unit_max_chars
        sec_titles = {s.section_id: s.title for s in doc.sections}
        units = plan_work_units(jid, pending_blocks, max_chars=max_chars, section_titles=sec_titles)
        self._store.save_work_units(jid, units)

        summary = self._store.get_job_summary(jid)
        assert summary is not None
        return summary

    def expand_job_scope(
        self,
        job_id: str,
        *,
        section_ids: Sequence[str] | None = None,
        work_unit_max_chars: int | None = None,
    ) -> dict[str, Any]:
        """Expand a chapter-scoped trial job to additional or all remaining sections (0 rework on trial)."""
        job = self._store.get_job(job_id)
        doc = self._store.get_document(job_id)
        if job is None or doc is None:
            raise KeyError(f"Job not found: {job_id}")

        translatable = doc.translatable_blocks
        trans_sec_set = {b.section_id for b in translatable}
        all_section_ids = [s.section_id for s in doc.sections if s.section_id in trans_sec_set]
        prev_selected_raw = job.config.get("selected_section_ids")
        already_selected = (
            [str(s) for s in prev_selected_raw]
            if isinstance(prev_selected_raw, list)
            else list(all_section_ids)
        )
        already_set = set(already_selected)
        remaining_all = [sid for sid in all_section_ids if sid not in already_set]

        if section_ids is not None:
            req_set = {sid.strip() for sid in section_ids if sid and sid.strip()}
            added_sections = [sid for sid in remaining_all if sid in req_set]
        else:
            added_sections = remaining_all

        if not added_sections:
            return {
                "job_id": job_id,
                "added_sections": [],
                "scheduled_blocks": 0,
                "scheduled_work_units": 0,
                "remaining_section_count": len(remaining_all),
            }

        added_set = set(added_sections)
        pending_ids = {
            b.block_id
            for b in self._store.list_blocks(job_id, status="pending")
            if b.translatable and b.section_id in added_set
        }
        existing_units = self._store.list_work_units(job_id)
        already_scheduled_blocks = {
            bid
            for wu in existing_units
            if wu.status in {"pending", "claimed"}
            for bid in wu.block_ids
        }
        target_blocks = [
            b
            for b in translatable
            if b.block_id in pending_ids and b.block_id not in already_scheduled_blocks
        ]

        next_seq = (max((wu.seq for wu in existing_units), default=-1) + 1) if existing_units else 0
        max_chars = work_unit_max_chars or self._settings.work_unit_max_chars
        sec_titles = {s.section_id: s.title for s in doc.sections}
        raw_units = plan_work_units(
            job_id, target_blocks, max_chars=max_chars, section_titles=sec_titles
        )
        offset_units = [
            wu.model_copy(
                update={
                    "work_unit_id": f"{job_id}_wu_{next_seq + idx:04d}",
                    "seq": next_seq + idx,
                }
            )
            for idx, wu in enumerate(raw_units)
        ]

        new_selected = [*already_selected, *added_sections]
        new_remaining = max(0, len(all_section_ids) - len(set(new_selected)))
        new_config = dict(job.config)
        new_config["selected_section_ids"] = new_selected
        new_config["total_section_count"] = len(all_section_ids)
        new_config["remaining_section_count"] = new_remaining
        if new_remaining == 0:
            new_config["trial_scope"] = False

        if offset_units:
            self._store.append_work_units(
                job_id,
                offset_units,
                updated_config=new_config,
                added_sections=added_sections,
            )
        else:
            self._store.update_job_config(job_id, new_config)

        return {
            "job_id": job_id,
            "added_sections": added_sections,
            "scheduled_blocks": len(target_blocks),
            "scheduled_work_units": len(offset_units),
            "remaining_section_count": new_remaining,
        }

    # --- 1b. Shared Book Memory (LLM + MCP) --------------------------------

    def get_book_memory(self, job_id: str) -> BookMemoryRecord:
        """Return ``job_id``'s Book Memory, lazily seeding heuristic memory for legacy jobs."""
        existing = self._store.get_book_memory(job_id)
        if existing is not None:
            return existing
        doc = self._store.get_document(job_id)
        if doc is None:
            raise KeyError(f"Job not found: {job_id}")
        glossary = self._store.list_glossary_terms(scope=job_id)
        heuristic = build_heuristic_book_memory(job_id, doc, glossary=glossary)
        return self._store.save_book_memory(job_id, heuristic)

    def update_book_memory(
        self,
        job_id: str,
        *,
        book_summary: str | None = None,
        style_guide: str | None = None,
        chapters: Sequence[ChapterMemory] | None = None,
        entities: Sequence[EntityEntry] | None = None,
        source: BookMemorySource = "agent",
    ) -> BookMemoryRecord:
        """Update selected fields of ``job_id``'s Book Memory atomically."""
        current = self.get_book_memory(job_id)
        cleaned_chapters = current.chapters
        if chapters is not None:
            dedup_ch: dict[str, ChapterMemory] = {}
            for ch in chapters:
                sid = ch.section_id.strip()
                if not sid:
                    continue
                dedup_ch[sid] = ChapterMemory(
                    section_id=sid,
                    title=ch.title.strip() or sid,
                    summary=ch.summary.strip(),
                    key_terms=tuple(
                        dict.fromkeys(t.strip() for t in ch.key_terms if t and t.strip())
                    ),
                )
            cleaned_chapters = tuple(dedup_ch.values())

        cleaned_entities = current.entities
        if entities is not None:
            dedup_ent: dict[str, EntityEntry] = {}
            for ent in entities:
                src = ent.source.strip()
                if not src:
                    continue
                dedup_ent[src.lower()] = ent.model_copy(
                    update={
                        "source": src,
                        "target": ent.target.strip(),
                        "notes": ent.notes.strip(),
                        "occurrences": max(1, ent.occurrences),
                    }
                )
            cleaned_entities = tuple(dedup_ent.values())

        updated = current.model_copy(
            update={
                "book_summary": current.book_summary
                if book_summary is None
                else book_summary.strip(),
                "style_guide": current.style_guide if style_guide is None else style_guide.strip(),
                "chapters": cleaned_chapters,
                "entities": cleaned_entities,
                "source": source,
            }
        )
        return self._store.save_book_memory(job_id, updated)

    def upsert_book_memory_entities(
        self,
        job_id: str,
        entities: Sequence[EntityEntry],
        *,
        source: BookMemorySource | None = None,
        override_locked: bool = False,
    ) -> BookMemoryRecord:
        """Merge newly discovered or locked entity/term entries into the shared ledger."""
        if self._store.get_job(job_id) is None:
            raise KeyError(f"Job not found: {job_id}")
        # Ensure heuristic baseline exists before merging entities
        self.get_book_memory(job_id)
        return self._store.upsert_book_memory_entities(
            job_id, entities, source=source, override_locked=override_locked
        )

    async def prescan_book_memory(
        self,
        job_id: str,
        *,
        llm_client: LlmClient,
        force: bool = False,
    ) -> BookMemoryRecord:
        """Run Tier 2 LLM pre-translation scan to enrich Book Memory (idempotent unless ``force``)."""
        job = await self._store.run(self._store.get_job, job_id)
        doc = await self._store.run(self._store.get_document, job_id)
        if job is None or doc is None:
            raise KeyError(f"Job not found: {job_id}")
        current = await self._store.run(self.get_book_memory, job_id)
        if not force and current.source != "heuristic":
            return current
        glossary = await self._store.run(self._store.list_glossary_terms, scope=job_id)
        enriched = await prescan_book_memory_with_llm(
            job_id=job_id,
            doc=doc,
            target_lang=job.target_lang,
            profile=job.profile,
            llm_client=llm_client,
            existing=current,
            glossary=glossary,
        )
        if enriched is not current:
            return await self._store.run(self._store.save_book_memory, job_id, enriched)
        return current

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
        block_by_id = self._store.get_document_block_map(job_id)
        if job is None or doc is None or block_by_id is None:
            raise KeyError(f"Job not found: {job_id}")

        glossary = self._store.list_glossary_terms(scope=job_id)
        book_memory = self.get_book_memory(job_id)
        system_prefix = build_cacheable_system_prefix(
            title=job.title,
            target_lang=job.target_lang,
            profile=job.profile,
            glossary=glossary,
            book_memory=book_memory,
        )
        chapter_by_sec = {c.section_id: c for c in book_memory.chapters}
        chapter_order = [c.section_id for c in book_memory.chapters]
        tmap = self._store.get_translations_map(job_id)
        source_lang = job.source_lang or "auto"
        claimed = self._store.claim_work_units(
            job_id, worker_id=worker_id, limit=limit, lease_seconds=lease_seconds
        )
        block_idx_by_id = {b.block_id: idx for idx, b in enumerate(doc.blocks)}
        has_tm = self._store.has_tm_entries(job.target_lang)
        packages: list[ClaimedWorkPackage] = []
        for wu, token in claimed:
            wu_blocks = [block_by_id[bid] for bid in wu.block_ids if bid in block_by_id]
            if not wu_blocks:
                continue
            first_idx = block_idx_by_id.get(wu_blocks[0].block_id, 0)
            preceding = [
                tmap.get(b.block_id) or b.source_text
                for b in doc.blocks[max(0, first_idx - 2) : first_idx]
                if b.source_text.strip()
            ]
            # Collect up to 3 high-similarity fuzzy TM reference pairs for this unit
            seen_hints: set[str] = set()
            tm_hints: list[TmHint] = []
            if has_tm:
                for blk in wu_blocks:
                    if len(tm_hints) >= 3 or len(blk.source_text.strip()) < 20:
                        break
                    for entry, sim in self._store.lookup_tm_fuzzy(
                        source_lang=source_lang,
                        target_lang=job.target_lang,
                        source_text=blk.source_text,
                        limit=2,
                        min_similarity=0.78,
                    ):
                        if entry.source_hash not in seen_hints:
                            seen_hints.add(entry.source_hash)
                            tm_hints.append(
                                TmHint(
                                    source_text=entry.source_text,
                                    target_text=entry.target_text,
                                    similarity=sim,
                                )
                            )
                        if len(tm_hints) >= 3:
                            break
            items = tuple(
                WorkBlockItem(
                    block_id=b.block_id,
                    section_id=b.section_id,
                    block_type=b.kind,
                    source_text=b.source_text,
                )
                for b in wu_blocks
            )
            ch_mem = chapter_by_sec.get(wu.section_id)
            chapter_ctx: ChapterContext | None = None
            if ch_mem is not None:
                prev_summary = ""
                with contextlib.suppress(ValueError):
                    pos = chapter_order.index(wu.section_id)
                    if pos > 0:
                        prev_ch = chapter_by_sec.get(chapter_order[pos - 1])
                        if prev_ch is not None and prev_ch.summary:
                            prev_summary = prev_ch.summary
                chapter_ctx = ChapterContext(
                    section_id=ch_mem.section_id,
                    title=ch_mem.title,
                    summary=ch_mem.summary,
                    key_terms=ch_mem.key_terms,
                    previous_chapter_summary=prev_summary,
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
                    tm_hints=tuple(tm_hints),
                    book_summary=book_memory.book_summary,
                    style_guide=book_memory.style_guide,
                    chapter_context=chapter_ctx,
                    entity_ledger=book_memory.entities,
                    attempt=wu.attempt,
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
        discovered_entities: Sequence[EntityEntry] | None = None,
    ) -> SubmitWorkResult:
        """Atomically persist submitted translations, run hard-invariant gates, and close lease."""
        job = self._store.get_job(job_id)
        block_by_id = self._store.get_document_block_map(job_id)
        if job is None or block_by_id is None:
            raise KeyError(f"Job not found: {job_id}")

        glossary = self._store.list_glossary_terms(scope=job_id)
        source_lang = job.source_lang or "auto"

        # Validate lease ownership strictly BEFORE running gates or mutating state
        wu = self._store.verify_work_unit_lease(job_id, work_unit_id, claim_token)

        accepted: list[str] = []
        failed: dict[str, list[GateFinding]] = {}
        block_updates: list[tuple[str, str, BlockState]] = []
        gate_updates: dict[str, list[GateResultRecord]] = {}
        tm_updates: list[tuple[str, str, str, str]] = []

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
                gate_updates[bid] = [
                    GateResultRecord(
                        job_id=job_id,
                        block_id=bid,
                        revision=0,
                        gate=missing_finding.gate,
                        severity=missing_finding.severity,
                        passed=False,
                        message=missing_finding.message,
                    )
                ]
                continue

            rep = verify_block(blk, trg, target_lang=job.target_lang, glossary=glossary)
            new_status: BlockState = "verified" if rep.passed else "needs_review"
            block_updates.append((bid, trg, new_status))
            gate_updates[bid] = [
                GateResultRecord(
                    job_id=job_id,
                    block_id=bid,
                    revision=0,
                    gate=f.gate,
                    severity=f.severity,
                    passed=f.passed,
                    message=f.message,
                    evidence=f.evidence,
                )
                for f in rep.findings
            ]
            if rep.passed:
                accepted.append(bid)
                if _is_safe_for_tm(blk.source_text, trg, job.target_lang):
                    tm_updates.append((source_lang, job.target_lang, blk.source_text, trg))
            else:
                failed[bid] = list(rep.failures)

        wu_status: WorkUnitState = "verified" if not failed else "submitted"
        doc_for_fp = self._store.get_document(job_id)
        mem_for_fp = self._store.get_book_memory(job_id)
        fp_map: dict[str, str] = {}
        if doc_for_fp is not None:
            all_fp, _ = compute_job_fingerprints(
                doc_for_fp,
                target_lang=job.target_lang,
                profile=job.profile,
                glossary=glossary,
                book_memory=mem_for_fp,
                block_ids=[bid for bid, _, _ in block_updates],
            )
            fp_map = {bid: all_fp.get(bid, "") for bid, _, _ in block_updates}
        preview_excerpt: dict[str, str] | None = None
        for bid, trg, _ in block_updates:
            src_blk = block_by_id.get(bid)
            if src_blk is not None and src_blk.source_text.strip() and trg.strip():
                preview_excerpt = {
                    "block_id": bid,
                    "source_excerpt": " ".join(src_blk.source_text.split())[:160],
                    "translated_excerpt": " ".join(trg.split())[:160],
                }
                break
        updated_wu = self._store.submit_work_unit_atomic(
            job_id=job_id,
            work_unit_id=work_unit_id,
            claim_token=claim_token,
            block_updates=block_updates,
            gate_updates=gate_updates,
            tm_updates=tm_updates,
            work_unit_status=wu_status,
            content_hashes=fp_map,
            preview=preview_excerpt,
        )
        if discovered_entities:
            self.upsert_book_memory_entities(job_id, discovered_entities)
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
        expected_revision: int | None = None,
    ) -> BlockEditResult:
        """Directly update a block translation (Review Workbench / MCP) and re-verify gates."""
        job = self._store.get_job(job_id)
        block_by_id = self._store.get_document_block_map(job_id)
        if job is None or block_by_id is None:
            raise KeyError(f"Job not found: {job_id}")
        blk = block_by_id.get(block_id)
        if blk is None:
            raise KeyError(f"Block {block_id!r} not found in job {job_id!r}")

        glossary = self._store.list_glossary_terms(scope=job_id)
        rep = verify_block(blk, translated_text, target_lang=job.target_lang, glossary=glossary)
        status: BlockState = "verified" if rep.passed else "needs_review"
        gate_records = [
            GateResultRecord(
                job_id=job_id,
                block_id=block_id,
                revision=0,
                gate=f.gate,
                severity=f.severity,
                passed=f.passed,
                message=f.message,
                evidence=f.evidence,
            )
            for f in rep.findings
        ]
        tm_pair = (
            (job.source_lang or "auto", job.target_lang, blk.source_text)
            if rep.passed and _is_safe_for_tm(blk.source_text, translated_text, job.target_lang)
            else None
        )
        doc_for_fp = self._store.get_document(job_id)
        mem = self._store.get_book_memory(job_id)
        blk_hash: str | None = None
        if doc_for_fp is not None:
            all_fp, _ = compute_job_fingerprints(
                doc_for_fp,
                target_lang=job.target_lang,
                profile=job.profile,
                glossary=glossary,
                book_memory=mem,
                block_ids=(block_id,),
            )
            blk_hash = all_fp.get(block_id, "")
        rec = self._store.edit_block_atomic(
            job_id,
            block_id,
            translated_text,
            status=status,
            gate_results=gate_records,
            tm_pair=tm_pair,
            expected_revision=expected_revision,
            content_hash=blk_hash,
        )
        if rec is None:
            # Optimistic concurrency guard: block was modified concurrently (e.g. manual edit).
            current = self._store.get_block(job_id, block_id)
            assert current is not None
            return BlockEditResult(block=current, gate_report=rep, applied=False)
        qe_rec = score_block_heuristic(
            job_id=job_id,
            block=rec,
            target_lang=job.target_lang,
            gate_issues=gate_records,
            glossary=glossary,
            entities=mem.entities if mem is not None else (),
        )
        self._store.upsert_qe_scores_batch(job_id, [qe_rec], emit_event=False)
        refreshed = self._store.get_block(job_id, block_id) or rec
        if sync_readiness:
            self._sync_job_readiness(job_id)
        return BlockEditResult(block=refreshed, gate_report=rep)

    def _sync_job_readiness(self, job_id: str) -> None:
        summary = self._store.get_job_summary(job_id)
        if summary is None or summary.job.status in {"cancelled", "paused", "failed", "completed"}:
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

    async def _flush_client_usage(
        self,
        job_id: str,
        client: LlmClient,
        *,
        src_chars: int = 0,
    ) -> None:
        """Persist drained real LLM usage counters into ``job_usage`` if supported."""
        drain_fn = getattr(client, "drain_usage", None)
        if callable(drain_fn):
            delta = drain_fn()
            p_tok = int(getattr(delta, "prompt_tokens", 0) or 0)
            c_tok = int(getattr(delta, "completion_tokens", 0) or 0)
            cache_tok = int(getattr(delta, "cached_tokens", 0) or 0)
            reqs = int(getattr(delta, "llm_requests", 0) or 0)
            el_ms = int(getattr(delta, "elapsed_ms", 0) or 0)
        else:
            p_tok = c_tok = cache_tok = reqs = el_ms = 0
        if any((p_tok, c_tok, cache_tok, reqs, src_chars, el_ms)):
            await self._store.run(
                self._store.add_job_usage,
                job_id,
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                cached_tokens=cache_tok,
                llm_requests=reqs,
                translated_src_chars=src_chars,
                elapsed_ms=el_ms,
            )

    # --- 3. Built-in Concurrent LLM Worker (Same WorkUnit Protocol!) -------

    async def run_llm_worker(
        self,
        job_id: str,
        *,
        llm_client: LlmClient,
        concurrency: int | None = None,
        max_repair_rounds: int | None = None,
        repair_flagged: bool = False,
        prescan_memory: bool | None = None,
        strong_client: LlmClient | None = None,
        strong_concurrency: int | None = None,
        strong_model_name: str = "",
        enable_cascade: bool | None = None,
    ) -> JobSummary:
        """Consume pending WorkUnits via structured LLM calls + targeted single-block repair."""
        workers = max(1, concurrency or self._settings.max_concurrency)
        repair_cap = (
            self._settings.max_repair_rounds if max_repair_rounds is None else max_repair_rounds
        )
        should_prescan = (
            self._settings.enable_book_memory_prescan if prescan_memory is None else prescan_memory
        )
        if should_prescan and hasattr(llm_client, "analyze_book_memory"):
            cur_summary = await self._store.run(self._store.get_job_summary, job_id)
            has_pending_units = (
                cur_summary is not None
                and cur_summary.completed_work_units < cur_summary.total_work_units
            )
            if (
                cur_summary is not None
                and cur_summary.job.status not in {"cancelled", "paused"}
                and (prescan_memory is True or has_pending_units)
            ):
                cur_mem = await self._store.run(self.get_book_memory, job_id)
                if cur_mem.source == "heuristic":
                    await self._store.run(
                        self._store.set_job_status,
                        job_id,
                        "running",
                        detail="Pre-scanning book memory (summaries & entity ledger)",
                    )
                    await self.prescan_book_memory(job_id, llm_client=llm_client)
                    await self._flush_client_usage(job_id, llm_client)

        stop_event = asyncio.Event()
        fatal_error: list[Exception] = []

        async def _worker_loop(worker_idx: int) -> None:
            worker_name = f"llm-worker-{worker_idx}"
            while not stop_event.is_set():
                job = await self._store.run(self._store.get_job, job_id)
                if job is None or job.status in {"cancelled", "paused"}:
                    return
                pkgs = await self._store.run(
                    self.claim_work, job_id, worker_id=worker_name, limit=1
                )
                if not pkgs:
                    return
                pkg = pkgs[0]
                pairs = [(b.block_id, b.source_text) for b in pkg.blocks]
                ctx_before = list(pkg.context_before)
                if pkg.tm_hints:
                    hint_lines = [
                        f"[TM reference ({h.similarity:.0%})] {h.source_text} => {h.target_text}"
                        for h in pkg.tm_hints
                    ]
                    ctx_before = [*hint_lines, *ctx_before]
                if pkg.chapter_context is not None and (
                    pkg.chapter_context.summary or pkg.chapter_context.previous_chapter_summary
                ):
                    ch_parts = [f"[Chapter: {pkg.chapter_context.title}]"]
                    if pkg.chapter_context.summary:
                        ch_parts.append(pkg.chapter_context.summary)
                    if pkg.chapter_context.key_terms:
                        ch_parts.append(
                            "Key terms: " + ", ".join(pkg.chapter_context.key_terms[:6])
                        )
                    if pkg.chapter_context.previous_chapter_summary:
                        ch_parts.append(
                            f"Previous chapter: {pkg.chapter_context.previous_chapter_summary}"
                        )
                    ctx_before = [" | ".join(ch_parts), *ctx_before]

                try:
                    translations = await llm_client.translate_batch(
                        system_prefix=pkg.system_prefix,
                        blocks=pairs,
                        context_before=ctx_before,
                    )
                    await self._flush_client_usage(
                        job_id,
                        llm_client,
                        src_chars=sum(len(src) for _, src in pairs),
                    )
                    result = await self._store.run(
                        self.submit_work,
                        job_id,
                        work_unit_id=pkg.work_unit_id,
                        claim_token=pkg.claim_token,
                        translations=translations,
                    )
                except asyncio.CancelledError:
                    await self._flush_client_usage(job_id, llm_client)
                    await self._store.run(
                        self._store.release_work_unit_lease,
                        job_id,
                        pkg.work_unit_id,
                        pkg.claim_token,
                        mark_failed=False,
                        error="Worker paused or cancelled",
                    )
                    raise
                except Exception as exc:  # noqa: BLE001 - isolate unit error and release lease cleanly
                    is_auth_err = (
                        isinstance(exc, httpx.HTTPStatusError)
                        and exc.response is not None
                        and exc.response.status_code in {401, 403}
                    )
                    await self._store.run(
                        self._store.release_work_unit_lease,
                        job_id,
                        pkg.work_unit_id,
                        pkg.claim_token,
                        mark_failed=(not is_auth_err and pkg.attempt >= 3),
                        error=str(exc),
                    )
                    logger.warning(
                        "Worker %s failed on %s (attempt %d): %s",
                        worker_name,
                        pkg.work_unit_id,
                        pkg.attempt,
                        exc,
                    )
                    if is_auth_err:
                        fatal_error.append(exc)
                        stop_event.set()
                        return
                    continue

                # Targeted repair rounds for blocks that tripped hard-invariant gates
                src_by_id = {b.block_id: b.source_text for b in pkg.blocks}
                current_failed = result.failed_blocks
                for _round in range(repair_cap):
                    if not current_failed or stop_event.is_set():
                        break
                    retry_pairs = [
                        (b.block_id, b.source_text)
                        for b in pkg.blocks
                        if b.block_id in current_failed
                    ]
                    feedback = {
                        bid: [f.message for f in flist] for bid, flist in current_failed.items()
                    }
                    try:
                        repaired = await llm_client.translate_batch(
                            system_prefix=pkg.system_prefix,
                            blocks=retry_pairs,
                            context_before=ctx_before,
                            repair_feedback=feedback,
                        )
                        await self._flush_client_usage(job_id, llm_client)
                    except Exception as exc:  # noqa: BLE001 - fall back to single-block rescue later
                        logger.warning("Repair batch failed on %s: %s", pkg.work_unit_id, exc)
                        break
                    next_failed: dict[str, list[GateFinding]] = {}
                    for bid, orig_findings in current_failed.items():
                        new_text = repaired.get(bid)
                        if new_text is None and bid in src_by_id:
                            # Single-block fallback prevents batch ID-shift drops
                            try:
                                single = await llm_client.translate_batch(
                                    system_prefix=pkg.system_prefix,
                                    blocks=[(bid, src_by_id[bid])],
                                    context_before=ctx_before,
                                    repair_feedback={bid: [f.message for f in orig_findings]},
                                )
                                new_text = single.get(bid)
                            except Exception as exc:  # noqa: BLE001 - handled by rescue pass
                                logger.warning("Single-block fallback failed on %s: %s", bid, exc)
                                new_text = None
                        if new_text is None:
                            next_failed[bid] = list(orig_findings)
                            continue
                        cur_blk = await self._store.run(self._store.get_block, job_id, bid)
                        if cur_blk is None or cur_blk.status == "verified":
                            continue
                        expected_rev = cur_blk.revision
                        edit_res = await self._store.run(
                            self.edit_block,
                            job_id,
                            bid,
                            new_text,
                            sync_readiness=False,
                            expected_revision=expected_rev,
                        )
                        if edit_res.block.revision == expected_rev:
                            # Concurrent manual edit won; do not overwrite or retry.
                            continue
                        if not edit_res.gate_report.passed:
                            next_failed[bid] = list(edit_res.gate_report.failures)
                    current_failed = next_failed

        await asyncio.gather(*(_worker_loop(i) for i in range(workers)))
        if fatal_error:
            raise fatal_error[0]

        # Rescue any remaining pending translatable blocks (e.g. dropped during a prior batch),
        # and when repair_flagged=True also re-translate needs_review blocks individually so
        # batch ID-shift or dropped-token defects are cleanly fixed without cross-block drift.
        job = await self._store.run(self._store.get_job, job_id)
        if job is not None and job.status not in {"cancelled", "paused"}:
            selected_sec_cfg = job.config.get("selected_section_ids")
            allowed_secs = (
                {str(s) for s in selected_sec_cfg}
                if isinstance(selected_sec_cfg, list) and bool(job.config.get("trial_scope"))
                else None
            )
            pending_blocks = [
                b
                for b in await self._store.run(self._store.list_blocks, job_id, status="pending")
                if b.translatable and (allowed_secs is None or b.section_id in allowed_secs)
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
                book_memory = await self._store.run(self.get_book_memory, job_id)
                prefix = build_cacheable_system_prefix(
                    title=job.title,
                    target_lang=job.target_lang,
                    profile=job.profile,
                    glossary=glossary,
                    book_memory=book_memory,
                )
                open_issues = await self._store.run(
                    self._store.list_gate_results, job_id, only_failed=True
                )
                issues_by_block: dict[str, list[str]] = {}
                for iss in open_issues:
                    if iss.block_id:
                        issues_by_block.setdefault(iss.block_id, []).append(iss.message)

                attempts = max(1, repair_cap)
                total_targets = len(rescue_targets)
                sem = asyncio.Semaphore(workers)
                progress_lock = asyncio.Lock()
                completed_count = 0
                fixed_count = 0

                async def _rescue_one(blk: BlockRecord) -> None:
                    nonlocal completed_count, fixed_count
                    async with sem:
                        current_job = await self._store.run(self._store.get_job, job_id)
                        if current_job is None or current_job.status in {"cancelled", "paused"}:
                            return
                        fb_msgs = list(issues_by_block.get(blk.block_id, []))
                        expected_rev = blk.revision
                        block_passed = False
                        for _attempt in range(attempts):
                            try:
                                single = await llm_client.translate_batch(
                                    system_prefix=prefix,
                                    blocks=[(blk.block_id, blk.source_text)],
                                    repair_feedback={blk.block_id: fb_msgs} if fb_msgs else None,
                                )
                                await self._flush_client_usage(job_id, llm_client)
                            except Exception as exc:  # noqa: BLE001 - isolate single-block failure
                                logger.warning(
                                    "Rescue attempt failed for %s: %s", blk.block_id, exc
                                )
                                continue
                            new_text = single.get(blk.block_id)
                            if new_text is None:
                                continue
                            edit_res = await self._store.run(
                                self.edit_block,
                                job_id,
                                blk.block_id,
                                new_text,
                                sync_readiness=False,
                                expected_revision=expected_rev,
                            )
                            if edit_res.block.revision == expected_rev:
                                # Concurrent manual edit occurred; stop overwriting this block.
                                block_passed = edit_res.block.status == "verified"
                                break
                            expected_rev = edit_res.block.revision
                            if edit_res.gate_report.passed:
                                block_passed = True
                                break
                            fb_msgs = [f.message for f in edit_res.gate_report.failures]
                        async with progress_lock:
                            completed_count += 1
                            if block_passed:
                                fixed_count += 1
                            cur_idx = completed_count
                            cur_fixed = fixed_count
                        await self._store.run(
                            self._store.append_event,
                            job_id,
                            "repair_progress",
                            {
                                "current": cur_idx,
                                "total": total_targets,
                                "block_id": blk.block_id,
                                "passed": block_passed,
                                "fixed": cur_fixed,
                            },
                        )

                await asyncio.gather(*(_rescue_one(blk) for blk in rescue_targets))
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
        qe_before = await self._store.run(self.score_job_qe_heuristic, job_id, emit_event=True)

        # Stage B: Optional Strong-Model Cascade Escalation (single grouped pass = 1 GPU swap)
        should_cascade = (
            self._settings.cascade_enabled if enable_cascade is None else enable_cascade
        )
        # Never leak real strong-model HTTP calls when running in MockLlmClient dry-run mode
        if isinstance(llm_client, MockLlmClient) and strong_client is None:
            should_cascade = False
        job_after_a = await self._store.run(self._store.get_job, job_id)
        if (
            should_cascade
            and job_after_a is not None
            and job_after_a.status not in {"cancelled", "paused"}
        ):
            resolved_strong = strong_client
            eff_strong_conc = strong_concurrency or self._settings.strong_max_concurrency
            eff_strong_name = strong_model_name or (self._settings.strong_model or "")
            owns_strong = False
            if resolved_strong is None:
                auto_strong = await self._store.run(
                    self.resolve_strong_llm_client, target_lang=job_after_a.target_lang
                )
                if auto_strong is not None:
                    resolved_strong, eff_strong_conc, eff_strong_name = auto_strong
                    owns_strong = True

            if resolved_strong is not None:
                try:
                    await self.run_cascade_polish(
                        job_id,
                        strong_client=resolved_strong,
                        strong_model_name=eff_strong_name or "strong",
                        concurrency=eff_strong_conc,
                        avg_qe_before=qe_before.avg_score,
                    )
                finally:
                    if owns_strong and isinstance(resolved_strong, OpenAICompatibleClient):
                        await resolved_strong.aclose()

        summary = await self._store.run(self._store.get_job_summary, job_id)
        assert summary is not None
        return summary

    async def run_cascade_polish(
        self,
        job_id: str,
        *,
        strong_client: LlmClient,
        strong_model_name: str = "strong",
        concurrency: int | None = None,
        qe_threshold: float | None = None,
        max_fraction: float | None = None,
        min_blocks: int | None = None,
        avg_qe_before: float | None = None,
    ) -> CascadeReport:
        """Run Stage-B strong-model MQM polish over gate-failed, TOC/heading, and riskiest QE blocks."""
        job = await self._store.run(self._store.get_job, job_id)
        if job is None:
            raise KeyError(f"Job not found: {job_id}")
        doc = await self._store.run(self._store.get_document, job_id)
        if doc is None:
            raise KeyError(f"Document not found for job: {job_id}")
        block_by_id = {b.block_id: b for b in doc.blocks}

        blocks = await self._store.run(self._store.list_blocks, job_id)
        qe_rows = await self._store.run(self._store.list_qe_scores, job_id)
        if not qe_rows:
            qe_sum = await self._store.run(self.score_job_qe_heuristic, job_id, emit_event=False)
            qe_rows = await self._store.run(self._store.list_qe_scores, job_id)
            before_avg = qe_sum.avg_score if avg_qe_before is None else avg_qe_before
        else:
            before_avg = (
                avg_qe_before
                if avg_qe_before is not None
                else sum(r.score for r in qe_rows) / max(1, len(qe_rows))
            )
        qe_by_block = {r.block_id: r for r in qe_rows}

        candidates = select_cascade_candidates(
            blocks,
            qe_by_block,
            qe_threshold=(
                self._settings.cascade_qe_threshold if qe_threshold is None else qe_threshold
            ),
            max_fraction=(
                self._settings.cascade_max_fraction if max_fraction is None else max_fraction
            ),
            min_blocks=self._settings.cascade_min_blocks if min_blocks is None else min_blocks,
        )
        if not candidates:
            return CascadeReport(
                enabled=True,
                strong_model=strong_model_name,
                avg_qe_before=round(before_avg, 4),
                avg_qe_after=round(before_avg, 4),
            )

        await self._store.run(
            self._store.set_job_status,
            job_id,
            "running",
            detail=f"Escalating {len(candidates)} high-impact block(s) to {strong_model_name}",
        )
        glossary = await self._store.run(self._store.list_glossary_terms, scope=job_id)
        book_memory = await self._store.run(self.get_book_memory, job_id)

        async def _apply_if_valid(
            bid: str, candidate_text: str, expected_rev: int
        ) -> tuple[bool, int]:
            ir_blk = block_by_id.get(bid)
            cur = await self._store.run(self._store.get_block, job_id, bid)
            if ir_blk is None or cur is None:
                return False, expected_rev
            gate_rep = verify_block(
                ir_blk, candidate_text, target_lang=job.target_lang, glossary=glossary
            )
            # Never regress an already-verified block into needs_review
            if not gate_rep.passed and cur.status == "verified":
                return False, cur.revision
            res = await self._store.run(
                self.edit_block,
                job_id,
                bid,
                candidate_text,
                sync_readiness=False,
                expected_revision=expected_rev,
            )
            return res.applied and res.gate_report.passed, res.block.revision

        report = await run_cascade_escalation(
            job_id=job_id,
            target_lang=job.target_lang,
            profile=job.profile,
            strong_client=strong_client,
            strong_model_name=strong_model_name,
            candidates=candidates,
            qe_by_block=qe_by_block,
            book_memory=book_memory,
            glossary=glossary,
            apply_edit_fn=_apply_if_valid,
            concurrency=concurrency or self._settings.strong_max_concurrency,
            avg_qe_before=round(before_avg, 4),
        )
        await self._flush_client_usage(job_id, strong_client)
        await self._store.run(self._sync_job_readiness, job_id)
        qe_after = await self._store.run(self.score_job_qe_heuristic, job_id, emit_event=True)
        final_report = report.model_copy(update={"avg_qe_after": round(qe_after.avg_score, 4)})
        await self._store.run(
            self._store.append_event,
            job_id,
            "cascade_escalated",
            {
                "strong_model": final_report.strong_model,
                "candidates": final_report.candidates_selected,
                "revised": final_report.revised_count,
                "accepted": final_report.accepted_count,
                "failed": final_report.failed_count,
                "avg_qe_before": final_report.avg_qe_before,
                "avg_qe_after": final_report.avg_qe_after,
            },
        )
        return final_report

    # --- 3b. Content-Addressed Incremental Recompilation -------------------

    def inspect_stale_blocks(self, job_id: str) -> IncrementalRecompilePlan:
        """Diff stored block fingerprints against current glossary/Book Memory/profile."""
        job = self._store.get_job(job_id)
        doc = self._store.get_document(job_id)
        if job is None or doc is None:
            raise KeyError(f"Job not found: {job_id}")
        glossary = self._store.list_glossary_terms(scope=job_id)
        mem = self._store.get_book_memory(job_id)
        expected_hashes, matched_terms = compute_job_fingerprints(
            doc,
            target_lang=job.target_lang,
            profile=job.profile,
            glossary=glossary,
            book_memory=mem,
        )
        blocks = self._store.list_blocks(job_id)
        return _inspect_stale_blocks_fn(job_id, blocks, expected_hashes, matched_terms)

    def plan_incremental_recompile(
        self,
        job_id: str,
        *,
        block_ids: Sequence[str] | None = None,
        work_unit_max_chars: int | None = None,
    ) -> IncrementalRecompilePlan:
        """Invalidate ONLY stale blocks and schedule minimal incremental WorkUnits."""
        plan = self.inspect_stale_blocks(job_id)
        job = self._store.get_job(job_id)
        doc = self._store.get_document(job_id)
        if job is None or doc is None:
            raise KeyError(f"Job not found: {job_id}")

        selected_sec_cfg = job.config.get("selected_section_ids")
        allowed_secs = (
            {str(s) for s in selected_sec_cfg}
            if isinstance(selected_sec_cfg, list) and bool(job.config.get("trial_scope"))
            else None
        )
        target_set = set(block_ids) if block_ids is not None else set(plan.stale_block_ids)
        pending_ids = {
            b.block_id
            for b in self._store.list_blocks(job_id, status="pending")
            if b.translatable and (allowed_secs is None or b.section_id in allowed_secs)
        }
        invalidate_ids = [b.block_id for b in doc.translatable_blocks if b.block_id in target_set]
        all_to_schedule = [
            b
            for b in doc.translatable_blocks
            if b.block_id in target_set or b.block_id in pending_ids
        ]
        if not all_to_schedule:
            return plan

        max_chars = work_unit_max_chars or self._settings.work_unit_max_chars
        sec_titles = {s.section_id: s.title for s in doc.sections}
        units = plan_work_units(
            job_id, all_to_schedule, max_chars=max_chars, section_titles=sec_titles
        )
        if invalidate_ids:
            self._store.invalidate_blocks_for_recompile(
                job_id, invalidate_ids, units, reasons=plan.reasons
            )
        else:
            self._store.save_work_units(job_id, units)

        return plan.model_copy(
            update={
                "applied": True,
                "scheduled_work_units": len(units),
                "stale_blocks": len(invalidate_ids),
                "stale_block_ids": tuple(invalidate_ids),
            }
        )

    # --- 3c. Tiered Quality Estimation (QE) & AI Refine --------------------

    def score_job_qe_heuristic(self, job_id: str, *, emit_event: bool = True) -> QeSummary:
        """Run fast zero-dependency Layer 0 QE scoring over all translated blocks."""
        return run_score_job_qe_heuristic(self._store, job_id, emit_event=emit_event)

    async def score_job_qe(
        self,
        job_id: str,
        *,
        backend: Literal[
            "auto", "heuristic", "metricx", "cometkiwi", "xcomet", "llm_critique", "hybrid"
        ] = "auto",
        model_name: str | None = None,
        llm_client: Any | None = None,
        critique_top_k: int = 5,
    ) -> QeSummary:
        """Run tiered QE scoring (Layer 0 signals, optional Layer 1 neural, optional Layer 2 LLM)."""
        return await run_score_job_qe(
            self._store,
            self.get_book_memory,
            job_id,
            backend=backend,
            model_name=model_name,
            llm_client=llm_client,
            critique_top_k=critique_top_k,
        )

    async def refine_block(
        self,
        job_id: str,
        block_id: str,
        *,
        llm_client: Any,
        apply: bool = False,
    ) -> BlockRefineResult:
        """Run targeted LLM MQM critique + revision on one block (preview or apply)."""
        return await run_refine_block(
            self._store,
            self.get_book_memory,
            self.edit_block,
            job_id,
            block_id,
            llm_client=llm_client,
            apply=apply,
        )

    def reverify_job(self, job_id: str) -> JobSummary:
        """Re-evaluate all translatable blocks against current hard-invariant gates."""
        return run_reverify_job(self._store, self._sync_job_readiness, job_id)

    def suggest_glossary_candidates(
        self,
        job_id: str,
        *,
        limit: int = 30,
        min_occurrences: int = 2,
    ) -> list[GlossaryCandidate]:
        """Deterministically mine recurring technical terms/acronyms from the job AST."""
        return run_suggest_glossary_candidates(
            self._store, job_id, limit=limit, min_occurrences=min_occurrences
        )

    def render_page_preview_pdf(
        self,
        job_id: str,
        page_num: int,
        *,
        layout: LayoutVariant | None = None,
    ) -> Path:
        """Render a single-page live preview PDF matching the job's delivery engine."""
        if page_num < 1:
            raise ValueError(f"Invalid page number: {page_num}")
        job = self._store.get_job(job_id)
        doc = self._store.get_document(job_id)
        if job is None or doc is None:
            raise KeyError(f"Job not found: {job_id}")
        if job.source_format != "pdf":
            raise ValueError("Single-page PDF preview is only available for PDF jobs")

        tmap = self._store.get_translations_map(job_id)
        blobs = self.blob_store(job_id)
        previews_dir = self._settings.job_dir(job_id) / "previews"
        previews_dir.mkdir(parents=True, exist_ok=True)
        out_path = previews_dir / f"page_{page_num}.pdf"

        source_pdf_path = str(Path(job.source_path).resolve()) if job.source_path else None
        render_mode = str(job.config.get("pdf_render_mode") or "reflow")
        from ubt.render.facsimile import babeldoc_available

        use_facsimile = (
            (layout in FACSIMILE_LAYOUTS)
            if layout is not None
            else (render_mode == "facsimile" and babeldoc_available())
        )

        if use_facsimile and source_pdf_path and Path(source_pdf_path).is_file():
            fac_layout: LayoutVariant = (
                layout if (layout is not None and layout in FACSIMILE_LAYOUTS) else "facsimile"
            )
            try:
                return export_document(
                    doc,
                    tmap,
                    blobs,
                    out_path,
                    export_format="pdf",
                    options=ExportOptions(
                        target_lang=job.target_lang,
                        layout=fac_layout,
                        source_pdf_path=source_pdf_path,
                        pages=str(page_num),
                        fallback_to_reflow=False,
                    ),
                    source_path=Path(source_pdf_path),
                )
            except Exception as exc:  # noqa: BLE001 - graceful fallback to single-page Typst reflow
                logger.warning(
                    "Single-page facsimile preview failed on %s p.%d (%s); falling back to Typst",
                    job_id,
                    page_num,
                    exc,
                )

        # Single-page Typst reflow slice containing ONLY blocks attributed to page_num
        page_blocks = tuple(
            b for b in doc.blocks if b.anchor is not None and b.anchor.page == page_num
        )
        if not page_blocks:
            page_blocks = doc.blocks[:20]
        sec_ids = {b.section_id for b in page_blocks}
        page_sections = (
            tuple(s for s in doc.sections if s.section_id in sec_ids) or doc.sections[:1]
        )
        page_doc = doc.model_copy(update={"sections": page_sections, "blocks": page_blocks})
        reflow_layout: LayoutVariant = (
            "bilingual" if layout in {"bilingual", "facsimile-bilingual"} else "single"
        )
        return export_document(
            page_doc,
            tmap,
            blobs,
            out_path,
            export_format="pdf",
            options=ExportOptions(
                target_lang=job.target_lang,
                layout=reflow_layout,
                source_pdf_path=source_pdf_path,
                fallback_to_reflow=True,
            ),
            source_path=Path(source_pdf_path) if source_pdf_path else None,
        )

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
        fallback_to_reflow: bool = True,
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
        effective_layout: LayoutVariant = layout
        fallback_used = False
        fallback_reason = ""
        target_out = output_path or (
            self._settings.artifacts_dir(job_id)
            / f"{Path(job.source_path).stem}_{job.target_lang}_{layout}{suffix}"
        )
        blobs = self.blob_store(job_id)
        pages_cfg = job.config.get("pages")
        pages_str = (
            str(pages_cfg).strip() if isinstance(pages_cfg, str) and pages_cfg.strip() else None
        )
        source_pdf_path = (
            str(Path(job.source_path).resolve())
            if job.source_format == "pdf" and job.source_path
            else None
        )
        opts = ExportOptions(
            target_lang=job.target_lang,
            layout=layout,
            font_family=font_family,
            source_pdf_path=source_pdf_path,
            pages=pages_str,
            fallback_to_reflow=False
            if (export_format == "pdf" and layout in FACSIMILE_LAYOUTS)
            else fallback_to_reflow,
        )
        try:
            exported_path = export_document(
                doc,
                tmap,
                blobs,
                target_out,
                export_format=export_format,
                options=opts,
                source_path=Path(job.source_path) if job.source_path else None,
            )
        except Exception as exc:
            if not (export_format == "pdf" and layout in FACSIMILE_LAYOUTS and fallback_to_reflow):
                raise
            fallback_used = True
            fallback_reason = str(exc)
            effective_layout = "bilingual" if layout == "facsimile-bilingual" else "single"
            logger.warning(
                "Facsimile PDF export failed for %s (%s); gracefully falling back to Typst %s",
                job_id,
                fallback_reason,
                effective_layout,
            )
            fallback_out = output_path or (
                self._settings.artifacts_dir(job_id)
                / f"{Path(job.source_path).stem}_{job.target_lang}_{effective_layout}{suffix}"
            )
            exported_path = export_document(
                doc,
                tmap,
                blobs,
                fallback_out,
                export_format=export_format,
                options=opts.model_copy(update={"layout": effective_layout}),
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
        art_blocking = [
            f for f in art_findings if not f.passed and f.severity in {"critical", "major"}
        ]
        if art_blocking and not allow_issues:
            exported_path.unlink(missing_ok=True)
            raise ValueError(f"Exported artifact failed integrity gate: {art_blocking[0].message}")
        artifact = self._store.record_artifact(
            job_id=job_id,
            fmt=export_format,
            layout_variant=effective_layout,
            path=exported_path,
        )
        if job_gate.passed and not art_blocking:
            self._store.set_job_status(job_id, "completed", detail=f"Exported {exported_path.name}")
        return ExportResult(
            job_id=job_id,
            artifact=artifact,
            job_gate=job_gate,
            artifact_findings=tuple(art_findings),
            fallback_used=fallback_used,
            fallback_reason=fallback_reason,
        )


__all__ = [
    "BlockEditResult",
    "BlockRefineResult",
    "CascadeReport",
    "ChapterContext",
    "ClaimedWorkPackage",
    "ExportResult",
    "GlossaryCandidate",
    "IncrementalRecompilePlan",
    "StaleBlockInfo",
    "SubmitWorkResult",
    "TmHint",
    "TranslationEngine",
    "WorkBlockItem",
]
