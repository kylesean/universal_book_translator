"""Bounded 1-based page specification parser shared by API and MCP entry points."""

from __future__ import annotations

_MAX_PAGE_SPEC_COUNT = 10_000
_MAX_PAGE_NUMBER = 100_000


def parse_pages_spec(spec: str | None) -> set[int] | None:
    """Parse a 1-based page specification like ``'1-5, 8, 12-14'`` with DoS bounds."""
    if not spec or not spec.strip():
        return None
    out: set[int] = set()
    for part in spec.split(","):
        token = part.strip()
        if not token:
            continue
        if "-" in token:
            lo_s, hi_s = token.split("-", 1)
            lo, hi = int(lo_s.strip()), int(hi_s.strip())
            if lo < 1 or hi < lo or hi > _MAX_PAGE_NUMBER or (hi - lo + 1) > _MAX_PAGE_SPEC_COUNT:
                raise ValueError(f"Invalid or oversized page range: {token!r}")
            out.update(range(lo, hi + 1))
        else:
            val = int(token)
            if val < 1 or val > _MAX_PAGE_NUMBER:
                raise ValueError(f"Invalid page number: {token!r}")
            out.add(val)
        if len(out) > _MAX_PAGE_SPEC_COUNT:
            raise ValueError(f"Page specification exceeds {_MAX_PAGE_SPEC_COUNT} pages cap")
    return out or None


__all__ = ["parse_pages_spec"]
