"""Typst MiTeX compile-gate probe for LaTeX math expressions.

The Typst publisher compiles a whole book in one invocation, so a single broken
LaTeX formula inside ``#mi(...)`` / ``#mitex(...)`` would fail the entire PDF.
:class:`TypstMathProbe` resolves every unique ``(latex, display)`` span in one
batched Typst compile and bisects only on failure (O(log n) extra compiles),
allowing the renderer to degrade any rejected span to readable Unicode text.
"""

from __future__ import annotations

import logging
import tempfile
from collections.abc import Iterable
from pathlib import Path

from ubt.render.typst.mitex import (
    MITEX_IMPORT_LINE,
    clean_latex_for_mitex,
    mitex_available,
    render_mitex_expr,
)

logger = logging.getLogger(__name__)

_MITEX_PROBE_HEADER = f"{MITEX_IMPORT_LINE}\n#set page(width: 200pt, height: 80pt, margin: 4pt)\n"


class TypstMathProbe:
    """Pure-cache compile-gated verdict for LaTeX math spans via offline MiTeX."""

    def __init__(self, binary: str = "typst", *, target_lang: str | None = None) -> None:
        self._mitex_cache: dict[tuple[str, bool], bool] = {}
        self._binary = binary
        self._target_lang = target_lang

    def check_mitex(self, latex: str, *, display: bool = False) -> bool:
        """Compile-gate a raw LaTeX expression through offline MiTeX (cached)."""
        clean = clean_latex_for_mitex(latex)
        key = (clean, display)
        if key in self._mitex_cache:
            return self._mitex_cache[key]
        if not clean or not mitex_available():
            self._mitex_cache[key] = False
            return False
        expr = render_mitex_expr(clean, display=display)
        ok = self._compile_source(f"{_MITEX_PROBE_HEADER}{expr}\n")
        self._mitex_cache[key] = ok
        return ok

    def check_mitex_many(self, items: Iterable[tuple[str, bool]]) -> None:
        """Resolve many ``(latex, display)`` spans in one batched MiTeX Typst invocation."""
        if not mitex_available():
            for latex, display in items:
                self._mitex_cache[(clean_latex_for_mitex(latex), display)] = False
            return
        pending: list[tuple[str, bool]] = []
        seen: set[tuple[str, bool]] = set()
        for latex, display in items:
            clean = clean_latex_for_mitex(latex)
            key = (clean, display)
            if not clean:
                self._mitex_cache[key] = False
                continue
            if key in self._mitex_cache or key in seen:
                continue
            seen.add(key)
            pending.append(key)
        self._probe_mitex_batch(pending)

    def _probe_mitex_batch(self, items: list[tuple[str, bool]]) -> None:
        if not items:
            return
        body = "\n#pagebreak()\n".join(
            render_mitex_expr(latex, display=display) for latex, display in items
        )
        if self._compile_source(f"{_MITEX_PROBE_HEADER}{body}\n"):
            for key in items:
                self._mitex_cache[key] = True
            return
        if len(items) == 1:
            self._mitex_cache[items[0]] = False
            return
        mid = len(items) // 2
        self._probe_mitex_batch(items[:mid])
        self._probe_mitex_batch(items[mid:])

    def _compile_source(self, source: str) -> bool:
        from ubt.render.typst.typst_compile import typst_compile

        try:
            with tempfile.TemporaryDirectory() as tmp:
                typ_path = f"{tmp}/probemath.typ"
                Path(typ_path).write_text(source, encoding="utf-8")
                ok, _ = typst_compile(
                    typ_path,
                    f"{tmp}/probemath.pdf",
                    binary=self._binary,
                    target_lang=self._target_lang,
                )
            return ok
        except Exception:  # probe must never break a render
            logger.debug("Typst math probe failed", exc_info=True)
            return False


__all__ = ["TypstMathProbe"]
