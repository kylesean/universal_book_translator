#!/usr/bin/env python3
"""UBT architecture layering & zero-cycle verification gate.

Enforces the strict UBT layered DAG:
  core (leaf) <- ir <- render <- formats <- store <- gates <- engine <- {api, mcp} <- cli

Exits non-zero if any upward/forbidden edge or top-level circular import SCC exists.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

_LAYER_ORDER: dict[str, int] = {
    "core": 0,
    "ir": 1,
    "render": 2,
    "formats": 3,
    "store": 4,
    "gates": 5,
    "engine": 6,
    "mcp": 7,
    "api": 7,
    "cli": 8,
}


def _top_layer(module_name: str) -> str | None:
    parts = module_name.split(".")
    if len(parts) < 2 or parts[0] != "ubt":
        return None
    return parts[1]


def _iter_imported_modules(
    node: ast.AST,
    *,
    current_mod: str,
    is_package_init: bool,
) -> list[tuple[int, str]]:
    """Resolve both absolute and relative ``import`` / ``from ... import`` targets."""
    out: list[tuple[int, str]] = []
    if isinstance(node, ast.Import):
        for alias in node.names:
            out.append((node.lineno, alias.name))
    elif isinstance(node, ast.ImportFrom):
        if node.level > 0:
            pkg_parts = current_mod.split(".") if is_package_init else current_mod.split(".")[:-1]
            trim = node.level - 1
            base_parts = pkg_parts[: len(pkg_parts) - trim] if trim <= len(pkg_parts) else []
            if node.module:
                base_parts = [*base_parts, *node.module.split(".")]
            base = ".".join(base_parts)
        else:
            base = node.module or ""
        if base:
            out.append((node.lineno, base))
            for alias in node.names:
                if alias.name != "*":
                    out.append((node.lineno, f"{base}.{alias.name}"))
    return out


def main() -> int:
    root = Path("ubt")
    modules: dict[str, Path] = {}
    for path in root.rglob("*.py"):
        rel = path.relative_to(".").with_suffix("")
        parts = list(rel.parts)
        if parts[-1] == "__init__":
            parts = parts[:-1]
        modules[".".join(parts)] = path

    graph: dict[str, set[str]] = {m: set() for m in modules}
    layer_violations: list[str] = []

    for mod, path in sorted(modules.items()):
        src_layer = _top_layer(mod)
        is_pkg = path.name == "__init__.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        seen_violations: set[tuple[int, str]] = set()
        for node in ast.walk(tree):
            for lineno, target_mod in _iter_imported_modules(
                node, current_mod=mod, is_package_init=is_pkg
            ):
                dst_layer = _top_layer(target_mod)
                if (
                    src_layer in _LAYER_ORDER
                    and dst_layer in _LAYER_ORDER
                    and src_layer != dst_layer
                    and _LAYER_ORDER[src_layer] < _LAYER_ORDER[dst_layer]
                ):
                    key = (lineno, dst_layer)
                    if key not in seen_violations:
                        seen_violations.add(key)
                        layer_violations.append(
                            f"{path}:{lineno}: {src_layer} -> {dst_layer} ({target_mod})"
                        )

        # Top-level edges for Tarjan SCC cycle check
        for node in tree.body:
            for _lineno, cand in _iter_imported_modules(
                node, current_mod=mod, is_package_init=is_pkg
            ):
                name = cand
                while name and name not in modules:
                    name = name.rsplit(".", 1)[0] if "." in name else ""
                if name and name != mod:
                    graph[mod].add(name)

    index = 0
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    sccs: list[list[str]] = []

    def strongconnect(v: str) -> None:
        nonlocal index
        indices[v] = lowlink[v] = index
        index += 1
        stack.append(v)
        on_stack.add(v)
        for w in graph[v]:
            if w not in indices:
                strongconnect(w)
                lowlink[v] = min(lowlink[v], lowlink[w])
            elif w in on_stack:
                lowlink[v] = min(lowlink[v], indices[w])
        if lowlink[v] == indices[v]:
            comp: list[str] = []
            while True:
                w = stack.pop()
                on_stack.remove(w)
                comp.append(w)
                if w == v:
                    break
            if len(comp) > 1:
                sccs.append(sorted(comp))

    for v in sorted(graph):
        if v not in indices:
            strongconnect(v)

    print(f"UBT modules checked: {len(modules)}")
    print(f"Layering violations: {len(layer_violations)}")
    for v in layer_violations:
        print(f"  VIOLATION: {v}")
    print(f"Top-level circular import SCCs: {len(sccs)}")
    for c in sccs:
        print(f"  SCC: {c}")

    return 1 if (layer_violations or sccs) else 0


if __name__ == "__main__":
    sys.exit(main())
