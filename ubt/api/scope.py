"""Shared per-app state for the UBT API route registrars.

``create_app`` builds one of these and hands it to each ``_register_*`` function
in :mod:`ubt.api.app`. It is parameter packing (config + manager + the job/artifact
helpers), not a service layer: the handlers keep their original local names via
the registrar's binding preamble.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ubt.api.app import JobManager
    from ubt.api.config_source import ConfigSource
    from ubt.api.sse_broadcaster import QueueSseBroadcaster
    from ubt.core.config import UBTConfig
    from ubt.core.engine.job_queue import JobQueue
    from ubt.core.ir.models import IRBlock


class ApiScope:
    """The app-wide collaborators and path helpers every registrar needs."""

    def __init__(
        self,
        *,
        config: UBTConfig,
        manager: JobManager,
        job_queue: JobQueue | None,
        assess_semaphore: asyncio.Semaphore,
        sse_broadcaster: QueueSseBroadcaster | None = None,
        source: ConfigSource | None = None,
    ) -> None:
        #: ``source`` is the live view; ``config`` is the boot-time snapshot that
        #: deployment-bound fields (ledger dir, auth gate, job mode) were decided
        #: from. Routes that report *model* configuration must read ``source``:
        #: the snapshot is frozen at boot, so a console save would never appear.
        self.source = source
        self._boot_config = config
        self.manager = manager
        self.job_queue = job_queue
        self.assess_semaphore = assess_semaphore
        #: Queue-mode SSE fan-out poller (None in embedded mode).
        self.sse_broadcaster = sse_broadcaster

    @property
    def config(self) -> UBTConfig:
        """The configuration in force right now.

        Re-reads the file when it changed, so a console save is visible without a
        restart. Deployment-bound fields (``DEPLOYMENT_FIELDS``) are still the
        boot values, because they are evaluated once by design — see
        :mod:`ubt.api.config_source`.
        """
        if self.source is not None:
            return self.source.config
        return self._boot_config

    def tenant_allows(self, job_id: str, tenant: str) -> bool:
        """False when a queued job exists but belongs to another tenant.

        Tenant is a starvation/isolation boundary, not authentication — the API
        key still grants whole-service access. Scoping reads and cancels stops
        one tenant from reading or cancelling another tenant's job. Embedded
        (non-queue) mode has no tenant dimension, so it always allows.
        """
        if self.job_queue is None:
            return True
        job = self.job_queue.get(job_id)
        return job is None or job.tenant_id == tenant

    def tenant_from_header(self, raw: str | None) -> str:
        """Resolve the request's tenant, honoring the header only when trusted.

        The ``X-UBT-Tenant`` header is client-forgeable; it is read only when the
        operator declared a trusted front proxy (``config.trust_tenant_header``).
        Otherwise every request is the single ``default`` tenant, so a forged
        header cannot scope a caller into another tenant's job.
        """
        from ubt.api.security import _tenant_from_header

        return _tenant_from_header(raw, trust=self.config.trust_tenant_header)

    async def tenant_allows_async(self, job_id: str, tenant: str) -> bool:
        if self.job_queue is None:
            return True
        job = await asyncio.to_thread(self.job_queue.get, job_id)
        return job is None or job.tenant_id == tenant

    def artifact_path(self, valid_id: str, key: str) -> str | None:
        """Disk fallback for an artifact path a completed job persisted.

        The in-memory ``JobRecord`` is pruned/evicted across restarts, so the
        path is read back from whichever durable store actually holds it:
        ``output_file``/``report_file``/``artifact_report_file`` live in the job
        ledger for an embedded run and in the queue row's payload for
        ``job_mode="queue"`` (the worker never writes ledger metadata). Before
        both were consulted a queued job 404'd its own download forever.
        """
        from ubt.core.engine.ledger import SQLiteJobLedger as _Ledger

        db_path = self.config.db_dir / f"{valid_id}.sqlite"
        if db_path.exists():
            try:
                with _Ledger(db_path, read_only=True) as ledger:
                    value = ledger.get_job_metadata_value(valid_id, key)
            except Exception:
                value = None
            if value:
                return str(value)
        if self.job_queue is not None:
            job = self.job_queue.get(valid_id)
            if job is not None:
                queued = (job.progress or {}).get(key)
                if queued:
                    return str(queued)
        return None

    async def artifact_path_async(self, valid_id: str, key: str) -> str | None:
        return await asyncio.to_thread(self.artifact_path, valid_id, key)

    async def primary_output_file(self, valid_id: str) -> str | None:
        """The primary artifact path for a job, from memory then durable stores."""
        record = self.manager.get_job(valid_id)
        output_file = record.progress.output_file if record else None
        if not output_file:
            output_file = await self.artifact_path_async(valid_id, "output_file")
        return output_file

    def job_db_path(self, valid_id: str) -> Path:
        return self.config.db_dir / f"{valid_id}.sqlite"

    async def is_job_ledger(self, valid_id: str) -> bool:
        """Whether ``db_dir/{valid_id}.sqlite`` is a real job ledger for this id.

        ``validate_job_id`` constrains the *charset*, not the meaning: ``tm`` and
        ``job_queue`` are legal ids that name the shared translation memory and
        the live queue database. A route that only checks ``.exists()`` therefore
        opens a *service* database through ``SQLiteJobLedger``, whose
        ``user_version == 0`` path runs the whole ledger DDL and stamps version
        1000 into it. A job ledger is one whose ``job_meta`` carries a row for
        this id — the same test the delete route and the queue listing use.
        """
        from ubt.api.job_catalog import summarize_job

        ledger_path = self.job_db_path(valid_id)
        if not ledger_path.exists():
            return False
        summary = await asyncio.to_thread(summarize_job, ledger_path)
        return summary is not None and str(summary.get("job_id")) == valid_id

    async def job_is_running(self, valid_id: str) -> bool:
        """True when the job is actively running (an interactive edit must not race it)."""
        from ubt.core.engine.job_queue import JobStatus as _JobStatus

        record = self.manager.get_job(valid_id)
        if record is not None and record.status == _JobStatus.RUNNING:
            return True
        if self.job_queue is not None:
            job = await asyncio.to_thread(self.job_queue.get, valid_id)
            if job is not None and job.status == _JobStatus.RUNNING:
                return True
        return False

    async def read_job_blocks(self, valid_id: str) -> list[IRBlock] | None:
        """All blocks for a job, or ``None`` when the ledger does not exist."""
        from ubt.core.engine.ledger import SQLiteJobLedger as _Ledger

        db_path = self.job_db_path(valid_id)
        if not db_path.exists():
            return None

        def _read() -> list[IRBlock]:
            with _Ledger(db_path, read_only=True) as ledger:
                return ledger.get_all_blocks(valid_id)

        return await asyncio.to_thread(_read)

    async def read_segments_paged(
        self,
        valid_id: str,
        *,
        status_filter: str | None = None,
        block_type: str | None = None,
        limit: int = 100,
        offset: int = 0,
        sort: str = "spine",
        filter_fn: Any = None,
    ) -> tuple[int, list[IRBlock]] | None:
        """A page of blocks for a job, or ``None`` when the ledger does not exist."""
        from ubt.core.engine.ledger import SQLiteJobLedger as _Ledger

        db_path = self.job_db_path(valid_id)
        if not db_path.exists():
            return None

        def _read() -> tuple[int, list[IRBlock]]:
            with _Ledger(db_path, read_only=True) as ledger:
                return ledger.query_segments_paged(
                    valid_id,
                    status_filter=status_filter,
                    block_type=block_type,
                    limit=limit,
                    offset=offset,
                    sort=sort,
                    filter_fn=filter_fn,
                )

        return await asyncio.to_thread(_read)

    async def read_job_block(self, valid_id: str, block_id: str) -> IRBlock | None:
        """Fetch a single block by ID, or ``None`` when absent."""
        from ubt.core.engine.ledger import SQLiteJobLedger as _Ledger

        db_path = self.job_db_path(valid_id)
        if not db_path.exists():
            return None

        def _read() -> IRBlock | None:
            with _Ledger(db_path, read_only=True) as ledger:
                return ledger.get_block(block_id, job_id=valid_id)

        return await asyncio.to_thread(_read)

    def managed_dir(self, name: str) -> Path:
        """A UBT-managed subtree under ``db_dir`` (or the operator allowlist).

        ``db_dir`` is an implicit sandbox base, so managed trees (uploaded
        sources, derived deliverables) pass :func:`resolve_secure_path` with no
        operator configuration. When an operator allowlist excludes ``db_dir``,
        placing files there would 403 on the very next request — fall back to
        the first allowlisted base instead.
        """
        from ubt.api.security import effective_allowed_bases

        db_sub = (self.config.db_dir / name).resolve()
        bases = effective_allowed_bases(self.config)
        if any(db_sub == b or b in db_sub.parents for b in bases):
            return db_sub
        if bases:
            return (bases[0] / name).resolve()
        return db_sub

    def uploads_dir(self) -> Path:
        """Staging area for documents uploaded through the web console."""
        return self.managed_dir("uploads")
