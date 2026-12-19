"""UBT v2 deterministic hard-invariant gate models."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from ubt.store.models import GateSeverity


class GateFinding(BaseModel):
    """Single deterministic verification check outcome."""

    model_config = ConfigDict(frozen=True)

    gate: str
    severity: GateSeverity
    passed: bool
    message: str
    block_id: str | None = None
    evidence: dict[str, Any] = Field(default_factory=dict)


class BlockGateReport(BaseModel):
    """Aggregated deterministic gate outcome for one translated block."""

    model_config = ConfigDict(frozen=True)

    block_id: str
    passed: bool
    findings: tuple[GateFinding, ...] = ()

    @property
    def failures(self) -> tuple[GateFinding, ...]:
        return tuple(f for f in self.findings if not f.passed)


class JobGateReport(BaseModel):
    """Whole-job deterministic verification verdict."""

    model_config = ConfigDict(frozen=True)

    job_id: str
    passed: bool
    critical_count: int
    major_count: int
    findings: tuple[GateFinding, ...] = ()


__all__ = ["BlockGateReport", "GateFinding", "JobGateReport"]
