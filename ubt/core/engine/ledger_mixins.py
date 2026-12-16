"""Backward-compatible facade re-exporting split SQLiteJobLedger mixins.

The implementation lives in focused modules:
- :mod:`ubt.core.engine.ledger_shared` — shared types, SQL helpers, and ``_LedgerHost``
- :mod:`ubt.core.engine.ledger_jobs` — :class:`LedgerJobsMixin`
- :mod:`ubt.core.engine.ledger_blocks` — :class:`LedgerBlocksMixin`
- :mod:`ubt.core.engine.ledger_batch` — :class:`LedgerBatchMixin`
"""

from __future__ import annotations

from ubt.core.engine.ledger_batch import LedgerBatchMixin
from ubt.core.engine.ledger_blocks import LedgerBlocksMixin
from ubt.core.engine.ledger_jobs import LedgerJobsMixin
from ubt.core.engine.ledger_shared import (
    AGENT_REQUEST_FINGERPRINT_KEY,
    AGENT_SESSION_KEY,
    MAX_CUMULATIVE_REDRAFTS,
    AgentSessionState,
    _as_usage_totals,
    agent_package_accepted_blocks,
    merge_usage_totals,
)

__all__ = [
    "AGENT_REQUEST_FINGERPRINT_KEY",
    "AGENT_SESSION_KEY",
    "AgentSessionState",
    "LedgerBatchMixin",
    "LedgerBlocksMixin",
    "LedgerJobsMixin",
    "MAX_CUMULATIVE_REDRAFTS",
    "_as_usage_totals",
    "agent_package_accepted_blocks",
    "merge_usage_totals",
]
