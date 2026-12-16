"""PDF/UA Tagged PDF (``/StructTreeRoot``) logical structure reader.

Modern academic publications, LaTeX (``tagpdf``), Typst, InDesign, and compliance
PDFs embed an authoritative Logical Structure Tree (ISO 32000-2 / PDF/UA) declaring
headings (``H1``..``H6``), paragraphs (``P``), tables (``Table``/``TR``/``TH``/``TD``),
lists (``L``/``LI``), formulas (``Formula``), footnotes (``Note``), and exact logical
reading order.

Reading this tree *first* (and verifying its health before trusting it) eliminates
noisy geometric column-splitting and reading-order guesswork whenever a publisher
already shipped semantic structure.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pikepdf

logger = logging.getLogger(__name__)

_STANDARD_ROLES = frozenset(
    {
        "Document",
        "Part",
        "Art",
        "Sect",
        "Div",
        "H",
        "H1",
        "H2",
        "H3",
        "H4",
        "H5",
        "H6",
        "P",
        "L",
        "LI",
        "Lbl",
        "LBody",
        "Table",
        "TR",
        "TH",
        "TD",
        "THead",
        "TBody",
        "TFoot",
        "Caption",
        "Figure",
        "Formula",
        "Note",
        "Reference",
        "BibEntry",
        "Code",
        "BlockQuote",
        "Quote",
        "TOC",
        "TOCI",
        "Index",
        "Artifact",
    }
)

_LEAF_SEMANTIC_ROLES = frozenset(
    {
        "H",
        "H1",
        "H2",
        "H3",
        "H4",
        "H5",
        "H6",
        "P",
        "LI",
        "LBody",
        "TH",
        "TD",
        "Caption",
        "Figure",
        "Formula",
        "Note",
        "BibEntry",
        "Code",
        "BlockQuote",
        "TOCI",
    }
)

_HEADING_LEVELS: dict[str, int] = {
    "H": 1,
    "H1": 1,
    "H2": 2,
    "H3": 3,
    "H4": 4,
    "H5": 5,
    "H6": 6,
}

#: Guard against malicious or cyclic PDF structure trees.
_MAX_STRUCT_NODES = 100_000
_MAX_STRUCT_DEPTH = 64


@dataclass(frozen=True)
class TaggedStructureNode:
    """One semantic node extracted from a PDF's ``/StructTreeRoot`` in reading order."""

    role: str
    raw_role: str
    page_no: int | None = None
    mcids: tuple[int, ...] = ()
    actual_text: str = ""
    alt_text: str = ""
    heading_level: int | None = None


@dataclass(frozen=True)
class TaggedPdfSummary:
    """Health & semantic inventory of a PDF's Logical Structure Tree."""

    has_struct_tree: bool
    is_marked: bool
    node_count: int
    semantic_roles: dict[str, int]
    pages_covered: int
    total_pages: int
    nodes: tuple[TaggedStructureNode, ...] = ()

    @property
    def page_coverage(self) -> float:
        return (self.pages_covered / self.total_pages) if self.total_pages > 0 else 0.0

    @property
    def is_healthy(self) -> bool:
        """True when the PDF carries a genuine, usable logical structure tree.

        Rejects stub/degenerate trees (e.g. a single ``Document`` wrapper or
        <50% page coverage on multi-page books).
        """
        if not self.has_struct_tree or self.node_count < 2:
            return False
        nontrivial = sum(
            cnt for role, cnt in self.semantic_roles.items() if role in _LEAF_SEMANTIC_ROLES
        )
        if nontrivial < 1:
            return False
        return not (self.total_pages >= 2 and self.page_coverage < 0.5)


def _clean_name(obj: Any) -> str:
    raw = str(obj)
    return raw[1:] if raw.startswith("/") else raw


def _resolve_role_map(struct_root: Any) -> dict[str, str]:
    raw_map = struct_root.get("/RoleMap")
    if not isinstance(raw_map, pikepdf.Dictionary):
        return {}
    out: dict[str, str] = {}
    for k, v in raw_map.items():
        out[_clean_name(k)] = _clean_name(v)
    return out


def _map_role(raw_role: str, role_map: dict[str, str]) -> str:
    role = raw_role
    seen: set[str] = set()
    while role in role_map and role not in _STANDARD_ROLES and role not in seen:
        seen.add(role)
        role = role_map[role]
    return role


def _extract_mcids(kids: Any) -> tuple[int, ...]:
    if isinstance(kids, int):
        return (int(kids),)
    if not isinstance(kids, pikepdf.Array):
        return ()
    mcids: list[int] = []
    for item in kids:
        if isinstance(item, int):
            mcids.append(int(item))
        elif isinstance(item, pikepdf.Dictionary) and _clean_name(item.get("/Type", "")) == "MCR":
            mcid = item.get("/MCID")
            if isinstance(mcid, int):
                mcids.append(int(mcid))
    return tuple(mcids)


def inspect_tagged_pdf(path: Path | str, *, collect_nodes: bool = True) -> TaggedPdfSummary:
    """Inspect a PDF's ``/StructTreeRoot`` and extract ordered semantic structure nodes."""
    with pikepdf.open(str(path)) as pdf:
        total_pages = len(pdf.pages)
        root = pdf.Root
        mark_info = root.get("/MarkInfo")
        is_marked = bool(isinstance(mark_info, pikepdf.Dictionary) and mark_info.get("/Marked"))
        struct_root = root.get("/StructTreeRoot")
        if not isinstance(struct_root, pikepdf.Dictionary):
            return TaggedPdfSummary(
                has_struct_tree=False,
                is_marked=is_marked,
                node_count=0,
                semantic_roles={},
                pages_covered=0,
                total_pages=total_pages,
            )

        page_objgen_to_no: dict[tuple[int, int], int] = {
            page.obj.objgen: idx for idx, page in enumerate(pdf.pages, start=1)
        }
        role_map = _resolve_role_map(struct_root)
        role_counts: dict[str, int] = {}
        pages_seen: set[int] = set()
        nodes: list[TaggedStructureNode] = []
        visited: set[tuple[int, int]] = set()
        total_visited = 0

        def _walk(elem: Any, depth: int, inherited_page: int | None) -> None:
            nonlocal total_visited
            if depth > _MAX_STRUCT_DEPTH or total_visited >= _MAX_STRUCT_NODES:
                return
            if not isinstance(elem, pikepdf.Dictionary):
                return
            objgen = getattr(elem, "objgen", (0, 0))
            if objgen != (0, 0):
                if objgen in visited:
                    return
                visited.add(objgen)
            total_visited += 1

            pg = elem.get("/Pg")
            page_no = inherited_page
            if pg is not None and hasattr(pg, "objgen"):
                mapped = page_objgen_to_no.get(pg.objgen)
                if mapped is not None:
                    page_no = mapped

            raw_s = elem.get("/S")
            kids = elem.get("/K")
            if raw_s is not None:
                raw_role = _clean_name(raw_s)
                role = _map_role(raw_role, role_map)
                role_counts[role] = role_counts.get(role, 0) + 1
                if page_no is not None and role in _LEAF_SEMANTIC_ROLES:
                    pages_seen.add(page_no)
                if collect_nodes and role in _LEAF_SEMANTIC_ROLES:
                    mcids = _extract_mcids(kids)
                    actual = str(elem.get("/ActualText", "") or "").strip()
                    alt = str(elem.get("/Alt", "") or "").strip()
                    nodes.append(
                        TaggedStructureNode(
                            role=role,
                            raw_role=raw_role,
                            page_no=page_no,
                            mcids=mcids,
                            actual_text=actual,
                            alt_text=alt,
                            heading_level=_HEADING_LEVELS.get(role),
                        )
                    )

            if isinstance(kids, pikepdf.Dictionary):
                _walk(kids, depth + 1, page_no)
            elif isinstance(kids, pikepdf.Array):
                for child in kids:
                    if isinstance(child, pikepdf.Dictionary):
                        _walk(child, depth + 1, page_no)

        root_kids = struct_root.get("/K")
        if isinstance(root_kids, pikepdf.Dictionary):
            _walk(root_kids, 0, None)
        elif isinstance(root_kids, pikepdf.Array):
            for child in root_kids:
                _walk(child, 0, None)

        return TaggedPdfSummary(
            has_struct_tree=True,
            is_marked=is_marked,
            node_count=total_visited,
            semantic_roles=role_counts,
            pages_covered=len(pages_seen),
            total_pages=total_pages,
            nodes=tuple(nodes),
        )


__all__ = [
    "TaggedPdfSummary",
    "TaggedStructureNode",
    "inspect_tagged_pdf",
]
