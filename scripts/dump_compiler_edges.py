#!/usr/bin/env python3
"""UBT v2 architecture layering & zero-cycle verification gate.

Enforces the strict UBT v2 layered DAG:
  core (leaf) <- ir <- render <- formats <- store <- gates <- engine <- {cli, api, mcp}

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
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom) or not node.module:
                continue
            target_mod = node.module
            dst_layer = _top_layer(target_mod)
            if (
                src_layer in _LAYER_ORDER
                and dst_layer in _LAYER_ORDER
                and src_layer != dst_layer
                and _LAYER_ORDER[src_layer] < _LAYER_ORDER[dst_layer]
            ):
                layer_violations.append(
                    f"{path}:{node.lineno}: {src_layer} -> {dst_layer} ({target_mod})"
                )

        # Top-level edges for Tarjan SCC cycle check
        for node in tree.body:
            if isinstance(node, ast.ImportFrom) and node.module:
                base = node.module
                for alias in node.names:
                    for cand in (f"{base}.{alias.name}", base):
                        name = cand
                        while name and name not in modules:
                            name = name.rsplit(".", 1)[0] if "." in name else ""
                        if name and name != mod:
                            graph[mod].add(name)
                            break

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

    print(f"UBT v2 modules checked: {len(modules)}")
    print(f"Layering violations: {len(layer_violations)}")
    for v in layer_violations:
        print(f"  VIOLATION: {v}")
    print(f"Top-level circular import SCCs: {len(sccs)}")
    for c in sccs:
        print(f"  SCC: {c}")

    return 1 if (layer_violations or sccs) else 0


if __name__ == "__main__":
    sys.exit(main())
