"""Typst compilation primitives shared by the PDF typesetting paths.

Subprocess helpers used by the document render and the math compile probe.

Both are total: a missing binary, a timeout, or an OS error becomes a
``(False, message)`` verdict (or a clean availability check) instead of an
unhandled ``FileNotFoundError`` / ``TimeoutExpired``.

**Compiles are byte-reproducible.** Typst stamps ``/CreationDate`` and
``/ModDate`` with the wall clock by default, so two compiles of the same source
produced different bytes — violating the renderer's "same blocks in, same bytes
out" invariant and making every artifact diff a false positive. The compile
now pins the timestamp (see :data:`REPRODUCIBLE_TIMESTAMP`).
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from ubt.core.env import subprocess_env

#: The timestamp every compile stamps into the PDF's document info.
#:
#: A fixed instant, not "now": the artifact is a function of the IR, and a
#: wall-clock field makes two renders of one document differ in bytes while
#: being identical in content. 2000-01-01T00:00:00Z is arbitrary but stable and
#: unambiguous — a reader can tell the value is synthetic at a glance, which a
#: plausible-looking real date would hide.
REPRODUCIBLE_TIMESTAMP = 946_684_800


def resolve_typst_binary(binary: str = "typst") -> str | None:
    """Return the executable path, or None when it cannot be found."""
    found = shutil.which(binary)
    if found:
        return found
    # An explicit path (not on PATH) still counts when it exists.
    candidate = Path(binary)
    return str(candidate) if candidate.is_file() else None


def typst_available(binary: str = "typst") -> bool:
    return resolve_typst_binary(binary) is not None


def _font_args(target_lang: str | None) -> list[str]:
    """Typst flags for this target: none, ``--font-path``, or fully isolated.

    Three states, and the middle one is deliberate:

    * no usable set → ``[]``: ambient fonts, previous behaviour;
    * set present but it cannot typeset this script → ``--font-path`` only:
      the extra faces are still a useful fallback, and system fonts stay
      reachable so the book does not become tofu;
    * set present and it covers the script → ``--font-path`` +
      ``--ignore-system-fonts``: the reproducible path.
    """
    try:
        from ubt.render.typst.fonts import bundled_font_dir, can_isolate
    except Exception:  # noqa: BLE001 - a font lookup must never stop a compile
        return []
    directory = bundled_font_dir()
    if directory is None:
        return []
    args = ["--font-path", str(directory)]
    if can_isolate(target_lang, directory=directory):
        args.append("--ignore-system-fonts")
    return args


def _package_args() -> list[str]:
    """Return ``--package-path`` flags for offline vendored Typst packages (e.g. MiTeX)."""
    try:
        from ubt.render.typst.mitex import bundled_package_path
    except Exception:  # noqa: BLE001 - package lookup must never stop a compile
        return []
    pkg_dir = bundled_package_path()
    if pkg_dir is None:
        return []
    return ["--package-path", str(pkg_dir)]


def typst_compile(
    typ_path: str,
    pdf_path: str,
    binary: str = "typst",
    timeout: float = 120.0,
    target_lang: str | None = None,
    root_dir: str | None = None,
) -> tuple[bool, str]:
    """Compile one Typst file; return ``(ok, stderr_tail)``. Never raises.

    The compile is pinned to :data:`REPRODUCIBLE_TIMESTAMP` so the produced PDF
    is a function of the Typst source alone. See the module docstring.
    """
    resolved = resolve_typst_binary(binary)
    if resolved is None:
        return False, f"Typst compiler binary '{binary}' not found on PATH"
    # A bundled font set makes the PDF a function of the source alone: the same
    # book renders identically on a workstation and in an Alpine container.
    #
    # ``--ignore-system-fonts`` is what actually delivers that promise — the
    # path flag alone only *adds* a search location, so a family the host
    # happens to have can still win a glyph the bundled set should have served.
    # But it is absolute: Typst then sees nothing outside ``--font-path``, and
    # the current set carries no kana, no hangul and no Arabic. Applying it to
    # a Japanese book would typeset every page as tofu, which is far worse than
    # a good page that is merely host-dependent. So isolation is per target:
    # only a language whose script the set actually covers is sealed off; the
    # rest keep system fonts and the report says ``bundled: false``.
    font_args = _font_args(target_lang)
    package_args = _package_args()
    resolved_typ = str(Path(typ_path).resolve())
    resolved_pdf = str(Path(pdf_path).resolve())
    resolved_root = str(Path(root_dir).resolve()) if root_dir else str(Path(resolved_typ).parent)
    try:
        proc = subprocess.run(
            [
                resolved,
                "compile",
                "--root",
                resolved_root,
                "--creation-timestamp",
                str(REPRODUCIBLE_TIMESTAMP),
                *package_args,
                *font_args,
                resolved_typ,
                resolved_pdf,
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            # typst keeps PATH/HOME/XDG_*/fontconfig; keys are not its business.
            env=subprocess_env(),
        )
    except subprocess.TimeoutExpired:
        return False, f"Typst compilation timed out after {int(timeout)}s"
    except OSError as exc:
        return False, f"Typst compiler could not be executed: {exc}"
    return proc.returncode == 0, proc.stderr[-1500:]


def typst_version(binary: str = "typst") -> str | None:
    """Return the installed Typst version string, or None if unavailable."""
    resolved = resolve_typst_binary(binary)
    if resolved is None:
        return None
    try:
        proc = subprocess.run(
            [resolved, "--version"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5.0,
            env=subprocess_env(),
        )
        if proc.returncode == 0:
            return proc.stdout.strip()
    except Exception:  # probe only: an unparsable version is reported as absent
        pass
    return None


__all__ = ["resolve_typst_binary", "typst_available", "typst_compile", "typst_version"]
