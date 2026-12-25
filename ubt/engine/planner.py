"""Type-aware heterogeneous WorkUnit planner for UBT v3.

Separates prose, TOC blocks, pipe tables, and bibliography/reference lists into
isolated, well-balanced batches with per-bucket character and block-count ceilings.
This prevents:
- TOC dot-leader/multi-entry blocks from polluting adjacent prose batches;
- Giant 40+ block stragglers that starve parallel LLM worker slots;
- Table column-count drift from mixing pipe tables with long narrative text.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from ubt.core.toc import is_toc_block
from ubt.ir import Block, HeadingPayload, TablePayload
from ubt.store.models import WorkUnitRecord

PackingBucket = Literal["toc", "table", "reference", "prose"]

_REFERENCE_SEC_TOKENS = frozenset(
    {"references", "bibliography", "works cited", "参考文献", "参考书目"}
)

_BUCKET_LIMITS: dict[PackingBucket, tuple[int, int]] = {
    # (max_chars_cap, max_blocks_per_unit)
    "toc": (1200, 8),
    "table": (2400, 2),
    "reference": (2400, 14),
    "prose": (3500, 18),
}


def classify_block_bucket(block: Block, *, section_title: str = "") -> PackingBucket:
    """Assign ``block`` to a homogeneous packing bucket."""
    src = block.source_text.strip()
    if (isinstance(block.payload, TablePayload) or (src.startswith("|") and "\n|" in src)) and len(
        src
    ) >= 240:
        return "table"
    if is_toc_block(src, section_title=section_title):
        return "toc"
    sec_norm = section_title.strip().lower()
    if (
        sec_norm in _REFERENCE_SEC_TOKENS or any(tok in sec_norm for tok in _REFERENCE_SEC_TOKENS)
    ) and not isinstance(block.payload, HeadingPayload):
        return "reference"
    return "prose"


def plan_work_units(
    job_id: str,
    blocks: Sequence[Block],
    *,
    max_chars: int = 3500,
    section_titles: dict[str, str] | None = None,
) -> list[WorkUnitRecord]:
    """Partition translatable blocks into section-bounded, type-homogeneous WorkUnits."""
    sec_map = section_titles or {}
    units: list[WorkUnitRecord] = []
    cur_sec: str | None = None
    cur_bucket: PackingBucket | None = None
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
        sec_title = sec_map.get(blk.section_id, "")
        bucket = classify_block_bucket(blk, section_title=sec_title)
        bucket_char_cap, bucket_block_cap = _BUCKET_LIMITS[bucket]
        eff_max_chars = max_chars if bucket == "prose" else min(max_chars, bucket_char_cap)
        blen = len(blk.source_text)
        if cur_ids and (
            blk.section_id != cur_sec
            or bucket != cur_bucket
            or cur_chars + blen > eff_max_chars
            or len(cur_ids) >= bucket_block_cap
        ):
            _flush()
        cur_sec = blk.section_id
        cur_bucket = bucket
        cur_ids.append(blk.block_id)
        cur_chars += blen

    _flush()
    return units


__all__ = ["PackingBucket", "classify_block_bucket", "plan_work_units"]
