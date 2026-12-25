"""Offline vendored MiTeX integration for Typst LaTeX math compilation.

MiTeX (Rust + WASM, Apache-2.0) compiles LaTeX math natively inside Typst via
``#import "@local/mitex:<ver>": mi, mitex`` using ``typst compile --package-path``.
Because it is bundled under ``@local/`` inside the UBT package, Typst never
performs any network access during math compilation or probing.
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

from ubt.core.text_decode import sanitize_xml_text

MITEX_VERSION = "0.2.8"
MITEX_IMPORT_LINE = f'#import "@local/mitex:{MITEX_VERSION}": mi, mitex'

_FALLBACK_SYMBOLS: dict[str, str] = {
    "alpha": "α",
    "beta": "β",
    "gamma": "γ",
    "delta": "δ",
    "epsilon": "ε",
    "varepsilon": "ε",
    "theta": "θ",
    "lambda": "λ",
    "mu": "μ",
    "pi": "π",
    "sigma": "σ",
    "tau": "τ",
    "phi": "φ",
    "varphi": "φ",
    "omega": "ω",
    "Gamma": "Γ",
    "Delta": "Δ",
    "Theta": "Θ",
    "Lambda": "Λ",
    "Sigma": "Σ",
    "Omega": "Ω",
    "times": "×",
    "cdot": "·",
    "pm": "±",
    "leq": "≤",
    "le": "≤",
    "geq": "≥",
    "ge": "≥",
    "neq": "≠",
    "ne": "≠",
    "approx": "≈",
    "infty": "∞",
    "sum": "∑",
    "prod": "∏",
    "int": "∫",
    "partial": "∂",
    "nabla": "∇",
    "in": "∈",
    "notin": "∉",
    "subset": "⊂",
    "subseteq": "⊆",
    "cup": "∪",
    "cap": "∩",
    "forall": "∀",
    "exists": "∃",
    "to": "→",
    "rightarrow": "→",
    "leftarrow": "←",
    "Rightarrow": "⇒",
    "leftrightarrow": "↔",
    "ldots": "…",
    "cdots": "⋯",
}
_LATEX_CMD_RE = re.compile(r"\\([A-Za-z]+)")
_TEXT_WRAPPER_RE = re.compile(
    r"\\(?:text|mathrm|mathbf|mathit|mathsf|mathtt|mathcal|mathbb|operatorname)\{([^{}]*)\}"
)
_FRAC_RE = re.compile(r"\\d?frac\{([^{}]*)\}\{([^{}]*)\}")


@lru_cache(maxsize=1)
def bundled_package_path() -> Path | None:
    """Return the local Typst ``--package-path`` directory containing MiTeX, or None."""
    pkg_root = Path(__file__).resolve().parent / "packages"
    mitex_dir = pkg_root / "local" / "mitex" / MITEX_VERSION
    if (mitex_dir / "mitex.wasm").is_file() and (mitex_dir / "lib.typ").is_file():
        return pkg_root
    return None


def mitex_available() -> bool:
    """Return True when the offline vendored MiTeX package is present on disk."""
    return bundled_package_path() is not None


def strip_math_delimiters(text: str) -> str:
    """Strip outer LaTeX math delimiters (``$$..$$``, ``$..$``, ``\\[..\\]``, ``\\(..\\)``)."""
    s = (text or "").strip()
    if len(s) >= 4 and s.startswith("$$") and s.endswith("$$"):
        return s[2:-2].strip()
    if len(s) >= 2 and s.startswith("$") and s.endswith("$"):
        return s[1:-1].strip()
    if len(s) >= 4 and s.startswith(r"\[") and s.endswith(r"\]"):
        return s[2:-2].strip()
    if len(s) >= 4 and s.startswith(r"\(") and s.endswith(r"\)"):
        return s[2:-2].strip()
    return s


@lru_cache(maxsize=4096)
def clean_latex_for_mitex(latex: str) -> str:
    """Repair JSON-mangled control characters and normalize line endings for MiTeX."""
    cleaned = sanitize_xml_text(latex)
    if "\r" in cleaned:
        cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    return cleaned.strip()


def clean_math_fallback_text(latex: str) -> str:
    """Best-effort readable Unicode fallback when MiTeX rejects a malformed LaTeX span."""
    s = clean_latex_for_mitex(strip_math_delimiters(latex))
    for _ in range(3):
        nxt = _FRAC_RE.sub(r"(\1)/(\2)", s)
        nxt = _TEXT_WRAPPER_RE.sub(r"\1", nxt)
        if nxt == s:
            break
        s = nxt
    s = _LATEX_CMD_RE.sub(lambda m: _FALLBACK_SYMBOLS.get(m.group(1), m.group(1)), s)
    s = s.replace("{", "").replace("}", "")
    return re.sub(r"\s+", " ", s).strip()


def escape_mitex_string(latex: str) -> str:
    """Escape a LaTeX math body for embedding inside a Typst double-quoted string literal."""
    cleaned = clean_latex_for_mitex(latex)
    return (
        cleaned.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\t", "\\t")
    )


def render_mitex_expr(latex: str, *, display: bool = False) -> str:
    """Return a semicolon-terminated Typst call invoking MiTeX (``#mi(...);`` / ``#mitex(...);``).

    The trailing ``;`` terminates Typst's code expression so adjacent prose like
    ``$f$(a)``, ``$x$.foo``, or ``$x$;`` is never parsed as a postfix call, field
    access, or swallowed terminator.
    """
    escaped = escape_mitex_string(latex)
    return f'#mitex("{escaped}");' if display else f'#mi("{escaped}");'


__all__ = [
    "MITEX_IMPORT_LINE",
    "MITEX_VERSION",
    "bundled_package_path",
    "clean_latex_for_mitex",
    "clean_math_fallback_text",
    "escape_mitex_string",
    "mitex_available",
    "render_mitex_expr",
    "strip_math_delimiters",
]
