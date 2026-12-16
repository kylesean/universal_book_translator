"""Domain partitions for the SQLite job ledger: job lifecycle/metadata/usage,
block reads/writes, and Batch API task persistence.

These are *mixins*, not subclasses: they add methods to the host and expect
:class:`~ubt.core.engine.ledger_base.LedgerBase` to supply the connection and
scope. ``SQLiteJobLedger`` is the only class that inherits
``LedgerBase`` -- the previous shape had every mixin extend ``LedgerBase`` and
then re-combine, which was a God Object cut into three files wearing a mixin
costume (the diamond was linear, but the type said "is-a base" four times).
"""

import json
from collections.abc import Mapping
from enum import StrEnum
from typing import TYPE_CHECKING, Any, cast


def _is_recoverable_config_failure(flag: str) -> bool:
    """Whether a legacy "unrecoverable" draft failure is a fixed configuration.

    ``NON_RETRYABLE_DRAFT_PREFIX`` also covers malformed source/content errors
    that must stay terminal. Only provider routing/auth failures become
    retryable after an operator changes the configuration, so this predicate
    accepts the known status codes and llama-swap's missing-route sentence.
    """
    lowered = flag.lower()
    return any(
        marker in lowered
        for marker in (
            "(401)",
            "(403)",
            "(404)",
            "status_code': 401",
            "status_code': 403",
            "status_code': 404",
            'status_code": 401',
            'status_code": 403',
            'status_code": 404',
            "no router for requested model",
        )
    )


if TYPE_CHECKING:
    # Methods reach into the host's connection/scope; at runtime the host is
    # ``SQLiteJobLedger`` (LedgerBase + these mixins), at type-check time the
    # mixin methods type against LedgerBase's API.
    from ubt.core.engine.ledger_base import LedgerBase

    _LedgerHost = LedgerBase

    class _LedgerHostWithMetadata(_LedgerHost):
        def get_job_metadata_value(self, job_id: str, key: str) -> Any | None: ...
else:
    _LedgerHost = object
    _LedgerHostWithMetadata = object

#: Metadata key holding the Agent translation session (leases and package
#: state). Kept in ``job_meta.metadata_json`` rather than a new table: the
#: session is a small, job-scoped state machine and must commit atomically with
#: the block rows it owns.
AGENT_SESSION_KEY = "agent_session"


class AgentSessionState(StrEnum):
    """The durable Agent session machine (``job_meta.agent_session.state``).

    One quiescence state, one quiescence guard, and three resting outcomes.
    Every transition is a ledger transaction, and the finishing guard is what
    makes them safe::

        awaiting_agent ── begin_agent_finish, no active leases ──▶ finishing
        finishing ── begin_agent_finish, active leases ──────────▶ awaiting_agent
        finishing ── finish success, gate clean ─────────────────▶ completed
        finishing ── finish success, repairs pending ────────────▶ repair_required
        finishing ── finish success, human attention ────────────▶ needs_attention
        finishing ── finish failure ─────────────────────────────▶ awaiting_agent

    While ``finishing``, claims are refused outright (``begin_agent_claim``)
    and only already-leased packages may submit. ``AgentFinishResult.status``
    reports these same values (finish re-derives them from the blocks) plus
    the report-only ``failed``. A rest state such as ``repair_required`` is
    re-derived from the blocks on the next finish, never trusted as fact.

    ``set_agent_session_state`` accepts only these values so the matrix above
    stays the one way in.
    """

    AWAITING_AGENT = "awaiting_agent"
    FINISHING = "finishing"
    COMPLETED = "completed"
    REPAIR_REQUIRED = "repair_required"
    NEEDS_ATTENTION = "needs_attention"


#: Metadata key holding the deterministic request fingerprint used by Agent
#: prepare. A repeated prepare with the same id and different inputs must not
#: silently reuse the prior ledger.
AGENT_REQUEST_FINGERPRINT_KEY = "agent_request_fingerprint"

#: The two fields a **submitted** package no longer needs: its lease is spent,
#: its blocks are checkpointed, and the idempotent-replay surface reads only
#: ``state`` / ``lease_token_hash`` / ``submission_hash``. They are also the
#: O(blocks) payload that made every claim and submit rewrite the whole
#: session — the map grew by one package per claim and every write re-serialized
#: all prior packages with their per-block payloads, an O(n²)-in-blocks term.
#: Compaction drops exactly these two fields and keeps a ``block_count``
#: scalar for the replay report; claimed and expired packages are untouched.
_SUBMITTED_PACKAGE_DROP_FIELDS = ("block_ids", "expected_statuses")

#: Lifetime ceiling on full re-drafts (text-NULLing PENDING resets) per block.
#: ``repair_rounds`` bounds spend within one run; this bounds it across every
#: resume of the job. A block whose failures are always transient used to be
#: re-drafted from round 0 on each resume — per-run bounded, unbounded
#: cumulative spend. At the cap the block is held at ``NEEDS_HUMAN`` with any
#: surviving text kept.
MAX_CUMULATIVE_REDRAFTS = 3


def _compact_submitted_packages(packages: dict[str, Any]) -> dict[str, Any]:
    """Drop the spent payload from every submitted package, in place."""
    for package_id, package in packages.items():
        if not isinstance(package, dict) or package.get("state") != "submitted":
            continue
        if "block_ids" not in package and "expected_statuses" not in package:
            continue  # already compacted
        compacted = {
            key: value
            for key, value in package.items()
            if key not in _SUBMITTED_PACKAGE_DROP_FIELDS
        }
        compacted["block_count"] = len(package.get("block_ids", []))
        packages[package_id] = compacted
    return packages


def agent_package_accepted_blocks(package: Mapping[str, Any]) -> int:
    """The replay report's block count for a stored package.

    A claimed package still carries ``block_ids``; a compacted submitted one
    carries the ``block_count`` scalar the compaction wrote when it dropped
    the list. Both spellings answer the same question, so the replay report
    cannot drift from what was actually accepted.
    """
    block_ids = package.get("block_ids")
    if isinstance(block_ids, list):
        return len(block_ids)
    return int(package.get("block_count") or 0)


def _style_json(style: Any) -> str | None:
    """Serialize a checkpoint's style for the ``style_json`` column.

    Accepts a ``StyleMeta`` (the draft stage's parsed target runs), a raw JSON
    string, or ``None``; ``None`` leaves the stored column untouched via the
    caller's ``COALESCE``.
    """
    if style is None:
        return None
    if isinstance(style, str):
        return style
    dump = getattr(style, "model_dump_json", None)
    if dump is not None:
        return cast(str, dump())
    return json.dumps(style, ensure_ascii=False)


def _chapter_match(chapter_id: str) -> tuple[str, tuple[str, ...]]:
    """SQL fragment + params selecting every block that belongs to one chapter.

    Blocks carry ids shaped ``<chapter_id>#<n>`` (or ``<chapter_id>:<n>``).
    ``chapter_id`` is parser-derived and routinely contains ``_`` (``ch_001``,
    ``docx_main``), which is a ``LIKE`` wildcard: interpolating it unescaped let
    ``ch_001`` match ``chX001`` and made a chapter-scoped read or reset touch
    foreign rows. Escape ``\\``, ``%`` and ``_`` and declare ``ESCAPE`` so the
    prefix match is literal.
    """
    escaped = chapter_id.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    clause = " AND (block_id = ? OR block_id LIKE ? ESCAPE '\\' OR block_id LIKE ? ESCAPE '\\')"
    return clause, (chapter_id, f"{escaped}#%", f"{escaped}:%")


def _as_usage_totals(raw: Any) -> dict[str, dict[str, int]]:
    """Coerce a stored or in-flight usage mapping into ``{model: {counter: int}}``.

    A non-numeric counter is dropped rather than guessed at, because these totals
    are what the job is priced from.
    """
    totals: dict[str, dict[str, int]] = {}
    if not isinstance(raw, dict):
        return totals
    for model, counters in raw.items():
        if not isinstance(counters, dict):
            continue
        clean = {
            str(key): int(value)
            for key, value in counters.items()
            if isinstance(value, (int, float)) and not isinstance(value, bool)
        }
        if clean:
            totals[str(model)] = clean
    return totals


def merge_usage_totals(
    lifetime: dict[str, dict[str, int]], delta: dict[str, dict[str, int]]
) -> dict[str, dict[str, int]]:
    """Key-wise sum of two per-model usage maps; ``lifetime`` is not modified."""
    merged: dict[str, dict[str, int]] = {
        model: dict(counters) for model, counters in lifetime.items()
    }
    for model, counters in delta.items():
        target = merged.setdefault(model, {})
        for key, value in counters.items():
            target[key] = int(target.get(key, 0)) + int(value)
    return merged
