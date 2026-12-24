"""Typst math-syntax probe: the compile gate for a converted math body.

``typstify_math`` converts LaTeX to Typst math by rewriting, not by parsing, so
it can emit a body that reads as valid in its own grammar but does not compile
in Typst: ``\\frac{a}{}`` becomes ``frac(a, )``, ``\\hat{}`` becomes ``hat()``,
``a^`` becomes ``a^``. The publish renderer compiles the whole document in one
invocation, so a single such body fails the *entire* book. This probe compiles a
minimal document per body and answers whether Typst accepts it; the renderer
degrades a rejected span to readable Unicode instead of emitting it.

``//`` is rejected without compiling (line-comment hazard); ``#`` is
legitimate here — the math transpiler emits code-mode strings (``#"th"``) and
rejects user-supplied ``#`` upstream.

The probe is pure-cache: same body, same verdict, one compile ever. A whole
document's bodies can be resolved in a handful of compiles via
:meth:`TypstMathProbe.check_many`, which lays every not-yet-known body out as a
page of one document and bisects on failure — a Typst invocation costs ~0.7s of
startup, so one process per body would dominate a math-dense render.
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

_PROBE_DOC = "#set page(width: 60pt, height: 20pt, margin: 0pt)\n${body}$\n"
_MITEX_PROBE_HEADER = f"{MITEX_IMPORT_LINE}\n#set page(width: 200pt, height: 80pt, margin: 4pt)\n"


class TypstMathProbe:
    """Compile-gated verdict for one math body (cached).

    ``binary`` must be the same Typst the surrounding document is compiled
    with: a probe pinned to PATH ``typst`` while the real compile honors a
    different binary reports a false-negative verdict for every formula,
    silently escaping all math to text yet still "succeeding" — and because the
    probe is pure-cache, that wrong verdict is then reused for the whole run.
    """

    def __init__(self, binary: str = "typst", *, target_lang: str | None = None) -> None:
        self._cache: dict[str, bool] = {}
        self._mitex_cache: dict[tuple[str, bool], bool] = {}
        self._binary = binary
        self._target_lang = target_lang

    @staticmethod
    def _normalize(body: str) -> str:
        return (body or "").strip()

    @staticmethod
    def _is_probeable(clean: str) -> bool:
        return bool(
            clean and "$" not in clean and "//" not in clean.replace(" ", "") and "/*" not in clean
        )

    def check(self, body: str) -> bool:
        clean = self._normalize(body)
        if clean in self._cache:
            return self._cache[clean]
        ok = False
        if self._is_probeable(clean):
            ok = self._compile_source(_PROBE_DOC.format(body=clean.replace("\n", " ")))
        self._cache[clean] = ok
        return ok

    def check_many(self, bodies: Iterable[str]) -> None:
        """Resolve many bodies at once, populating the same cache ``check`` reads.

        Every not-yet-known body is laid out as a page of one document; if it
        compiles, all of them pass in a single Typst invocation. A failure is
        bisected, so a handful of bad bodies costs O(log n) extra compiles
        rather than one per body. Verdicts are identical to per-body ``check``:
        bodies never share state, so a subset compiles iff each member does.
        """
        pending = [
            clean
            for clean in dict.fromkeys(self._normalize(body) for body in bodies)
            if clean not in self._cache and self._is_probeable(clean)
        ]
        self._probe_batch(pending)

    def _probe_batch(self, bodies: list[str]) -> None:
        if not bodies:
            return
        source = "\n#pagebreak()\n".join(
            _PROBE_DOC.format(body=body.replace("\n", " ")) for body in bodies
        )
        if self._compile_source(source):
            for body in bodies:
                self._cache[body] = True
            return
        if len(bodies) == 1:
            self._cache[bodies[0]] = False
            return
        mid = len(bodies) // 2
        self._probe_batch(bodies[:mid])
        self._probe_batch(bodies[mid:])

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
