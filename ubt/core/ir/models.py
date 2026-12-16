"""The pipeline's mutable block record and the vocabularies it shares.

``IRBlock`` is the working record: its *structure* is the typed
:class:`~ubt.model.ast.Element` it carries (single source of truth: one attribute, one
origin); everything structural -- ``block_type``, ``flow_id``, ``region``,
``source_text``, ``bbox``, ``spine_index`` -- is derived from that element, so the
two cannot disagree. What is left on the block is execution state (status,
translation, scores) plus the adapter's typography.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable, Mapping
from enum import StrEnum
from typing import Annotated, Any, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator

from ubt.core.ir.run_metadata import RunMetadata
from ubt.model.ast import (
    Caption,
    CodeBlock,
    Confidence,
    Dialogue,
    Element,
    ElementKind,
    ElementT,
    Figure,
    FlowKind,
    Formula,
    Heading,
    ListItem,
    Paragraph,
    RegionKind,
    Table,
    TextElement,
)
from ubt.model.span import CompositeSpan, Span


class FlowID(StrEnum):
    """Semantic flow types: determines physical boundaries for sliding context windows.

    The names say what lives in a flow; only two need spelling out:
    ``FOOTNOTE`` covers endnotes as well, and ``SIDEBAR_ASIDE`` covers textbook
    callout boxes and feature cards, not just page-margin sidebars.
    """

    MAIN_STORY = "main_story"
    SIDEBAR_ASIDE = "sidebar_aside"
    FOOTNOTE = "footnote"
    TABLE_GRID = "table_grid"
    CAPTION = "caption"


class BlockType(StrEnum):
    """Semantic type of IRBlock."""

    NARRATIVE = "narrative"
    DIALOGUE = "dialogue"
    HEADING = "heading"
    CODE = "code"  # triggers token masking
    FORMULA = "formula"  # LaTeX protection
    IMAGE = "image"
    TABLE = "table"
    LIST_ITEM = "list_item"


class BlockStatus(StrEnum):
    """Lifecycle status of IRBlock."""

    PENDING = "pending"
    DRAFTED = "drafted"  # by the tier-1 cheaper model
    MTQE_PASSED = "mtqe_passed"
    REPAIR_PENDING = "repair_pending"
    REPAIRED = "repaired"  # by the tier-2 flagship model
    FAILED = "failed"
    NEEDS_HUMAN = "needs_human"  # MQM Major: shippable, queued for human PE
    BLOCKED_HUMAN = "blocked_human"  # MQM Critical: MUST NOT ship machine output


# Single source of truth for the lifecycle's terminal states. is_finalized,
# the ledger's NON_TERMINAL_STATUSES and the repair eligibility SQL all derive
# from this frozenset, so adding a status cannot drift between them.
TERMINAL_STATUSES: frozenset[BlockStatus] = frozenset(
    {
        BlockStatus.MTQE_PASSED,
        BlockStatus.REPAIRED,
        BlockStatus.FAILED,
        BlockStatus.NEEDS_HUMAN,
        BlockStatus.BLOCKED_HUMAN,
    }
)


class BoundingBox(BaseModel):
    """Bounding box for fixed layout formats (e.g. PDF)."""

    model_config = ConfigDict(frozen=True)

    page: int
    x0: float
    y0: float
    x1: float
    y1: float


class InlineRun(BaseModel):
    """A styled span of a block's source text, found by the pdfium char probe.

    ``text`` is the span's literal characters (not offsets): the renderer maps it
    onto the translated text by locating the same substring, which only succeeds
    for spans that survive translation verbatim (masked citations and emails,
    footnote symbols). A translated span simply finds no match and is drawn plain.
    """

    model_config = ConfigDict(extra="ignore")

    text: str
    bold: bool = False
    italic: bool = False
    #: Raised marker (e.g. the footnote daggers ``†``/``‡``): a smaller font size
    #: than the block's body text.
    superscript: bool = False
    #: ``#RRGGBB`` when the source drew the span in a non-black fill (a blue
    #: citation link); ``None`` for default black.
    color_hex: str | None = None


class StyleMeta(BaseModel):
    """Typography and layout metadata (the adapter's finding, not structure)."""

    model_config = ConfigDict(extra="ignore")

    font_name: str | None = None
    font_size: float | None = None
    color_hex: str | None = None
    #: Horizontal alignment measured from the source's own line boxes; recorded
    #: so a *centered* title can be re-centered rather than drawn flush left.
    #: The Typst renderer centers headings by its own rules, so this is
    #: measurement rather than a live input; it stays in the model because the
    #: fact is cheap to capture and survives in the ledger.
    alignment: str | None = None
    #: First-line indent (pt) of the source paragraph, or of a list item's
    #: marker column, measured from the source's own line boxes.
    #:
    #: **Deliberately not applied to the target text.** Professional
    #: multilingual typesetting preserves the source's *structure* — which
    #: blocks exist, what is a heading, where emphasis falls — and re-sets the
    #: *typography* to the target language's conventions. Per multilingual
    #: typesetting practice, a translated edition is "set to the conventions its
    #: readers expect, while keeping the design recognizably the same book";
    #: carrying the source's own metrics across is how a page reads as
    #: "second-hand" to its intended audience. Concretely: a Chinese book
    #: translated into English must not keep a two-character indent (English
    #: sets one em, or none with paragraph spacing), and an English book into
    #: Chinese should not keep its flush-left paragraphs.
    #:
    #: So the value stays a *measurement*, and the renderer takes the amount
    #: from :data:`ubt.layout.theme._TYPOGRAPHIC_CONVENTIONS` instead. It is not
    #: dead: it is retained per block in the ledger, it feeds diagnostics, and
    #: it is the evidence a future "match the source geometry" print mode would
    #: need — a mode this engine would only offer when asked explicitly.
    first_line_indent_pt: float | None = None
    #: Styled spans of the source text (colour, superscript, weight), applied to
    #: the target where the span survives verbatim. Empty for an unstyled block.
    inline_runs: tuple[InlineRun, ...] = ()
    #: Styled spans of the *target* text the model bracketed with the bold
    #: sentinels (see :mod:`ubt.core.ir.emphasis`), for emphasis the translation
    #: rewrote and the source-derived ``inline_runs`` cannot locate. Kept apart
    #: from ``inline_runs`` so a re-draft still has the source spans to re-inject.
    target_runs: tuple[InlineRun, ...] = ()
    #: Fixed-container geometry hints (in PDF points) recorded by in-place
    #: codecs so the draft stage can derive a target-language character budget
    #: before overflowing at render time. ``None`` for reflow/unconstrained docs.
    box_width_pt: float | None = None
    box_height_pt: float | None = None
    line_height_pt: float | None = None
    #: Optional precomputed target character budget (excluding inline tags).
    char_budget: int | None = None


# --------------------------------------------------------------------------- #
# Element <-> block-type / flow vocabulary
# --------------------------------------------------------------------------- #
_FLOW_TO_KIND: dict[FlowID, FlowKind] = {
    FlowID.MAIN_STORY: FlowKind.MAIN,
    FlowID.SIDEBAR_ASIDE: FlowKind.SIDEBAR,
    FlowID.FOOTNOTE: FlowKind.FOOTNOTE,
    FlowID.TABLE_GRID: FlowKind.TABLE_GRID,
    FlowID.CAPTION: FlowKind.CAPTION,
}
_KIND_TO_FLOW: dict[FlowKind, FlowID] = {kind: flow for flow, kind in _FLOW_TO_KIND.items()}

#: Element kind -> block type. Not a bijection: a caption is a ``NARRATIVE``
#: block type in the caption region, so ``CAPTION`` and ``PARAGRAPH`` both
#: project to it.
_KIND_TO_BLOCK_TYPE: dict[ElementKind, BlockType] = {
    ElementKind.HEADING: BlockType.HEADING,
    ElementKind.PARAGRAPH: BlockType.NARRATIVE,
    ElementKind.DIALOGUE: BlockType.DIALOGUE,
    ElementKind.LIST_ITEM: BlockType.LIST_ITEM,
    ElementKind.CAPTION: BlockType.NARRATIVE,
    ElementKind.CODE_BLOCK: BlockType.CODE,
    ElementKind.FORMULA: BlockType.FORMULA,
    ElementKind.TABLE: BlockType.TABLE,
    ElementKind.FIGURE: BlockType.IMAGE,
}


def _element_block_type(element: Element) -> BlockType:
    return _KIND_TO_BLOCK_TYPE[element.kind]


def _element_source(element: Element) -> str:
    if isinstance(element, TextElement):
        return element.text
    if isinstance(element, Formula):
        return element.source
    if isinstance(element, Table):
        return element.markup
    if isinstance(element, Figure):
        return element.asset_id
    return ""


def _with_element_source(element: ElementT, text: str) -> ElementT:
    """Replace an element's carried text (the field differs per class)."""
    if isinstance(element, TextElement):
        return _replace_element(element, text=text)
    if isinstance(element, Formula):
        return _replace_element(element, source=text)
    if isinstance(element, Table):
        return _replace_element(element, markup=text)
    if isinstance(element, Figure):
        return _replace_element(element, asset_id=text)
    return element


def _replace_element(element: ElementT, **changes: Any) -> ElementT:
    """``dataclasses.replace`` with the union type preserved for mypy."""
    return dataclasses.replace(element, **changes)


def _region_from_flow(flow_id: FlowID) -> RegionKind:
    if flow_id == FlowID.CAPTION:
        return RegionKind.CAPTION
    if flow_id == FlowID.FOOTNOTE:
        return RegionKind.FOOTNOTE
    return RegionKind.BODY


def _span_of(bbox: BoundingBox | None, chars: tuple[int, int] | None = None) -> Span:
    if bbox is None:
        return Span(chars=chars)
    return Span(page=bbox.page, bbox=(bbox.x0, bbox.y0, bbox.x1, bbox.y1), chars=chars)


def _bbox_of(span: Span | CompositeSpan) -> BoundingBox | None:
    if span.bbox is None:
        return None
    x0, y0, x1, y1 = span.bbox
    return BoundingBox(page=span.page, x0=x0, y0=y0, x1=x1, y1=y1)


def make_element(
    *,
    id: str,
    spine_index: int,
    block_type: BlockType,
    flow_id: FlowID = FlowID.MAIN_STORY,
    region: RegionKind | None = None,
    source_text: str = "",
    bbox: BoundingBox | None = None,
    span: Span | CompositeSpan | None = None,
    skip_translate: bool = False,
    confidence: Confidence = Confidence.INFERRED,
    decorative: bool = False,
    level: int = 1,
    marker: str = "",
    chars: tuple[int, int] | None = None,
) -> ElementT:
    """Build the typed element a block is made of (the structure, once).

    The one place that maps the extractor's flat finding (block type + flow +
    region + text + geometry) onto the closed element union. A ``None`` region
    falls back to the explicit flow (no guessing beyond what the flow states).
    """
    common: dict[str, Any] = {
        "id": id,
        "spine_index": spine_index,
        "span": span if span is not None else _span_of(bbox, chars),
        "confidence": confidence,
        "decorative": decorative,
        "flow": _FLOW_TO_KIND.get(flow_id, FlowKind.MAIN),
        "region": region if region is not None else _region_from_flow(flow_id),
        "skip_translate": skip_translate,
    }
    if block_type is BlockType.HEADING:
        return Heading(text=source_text, level=level, **common)
    if block_type is BlockType.DIALOGUE:
        return Dialogue(text=source_text, **common)
    if block_type is BlockType.LIST_ITEM:
        return ListItem(text=source_text, marker=marker, **common)
    if block_type is BlockType.CODE:
        return CodeBlock(text=source_text, **common)
    if block_type is BlockType.FORMULA:
        return Formula(source=source_text, **common)
    if block_type is BlockType.TABLE:
        return Table(markup=source_text, **common)
    if block_type is BlockType.IMAGE:
        return Figure(asset_id=source_text, **common)
    # A narrative in the caption region is a caption; the rest is a paragraph.
    if common["region"] is RegionKind.CAPTION:
        return Caption(text=source_text, **common)
    return Paragraph(text=source_text, **common)


class BlockProvenance(BaseModel):
    """Strongly typed provenance metadata for an IRBlock."""

    model_config = ConfigDict(extra="allow", populate_by_name=True)

    physical_boxes: list[dict[str, Any]] = Field(default_factory=list)
    source_page: int | None = None
    page_kind: str | None = None

    is_bold: bool | None = None
    is_italic: bool | None = None
    font_size: float | None = None
    font_family: str | None = None
    font_name: str | None = None
    alignment: str | None = None

    toc_entry: bool | None = None
    toc_page: str | None = None
    toc_leaders: bool | None = None

    fused_sources: list[str] = Field(default_factory=list)
    fused_block_ids: list[str] = Field(default_factory=list)
    fused_count: int | None = None
    bifurcated_from: str | None = None
    bifurcated_order: int | None = None
    bifurcated_total: int | None = None
    bifurcation_index: int | None = None

    vlm_lines: list[Any] = Field(default_factory=list)
    anchor_provenance: str | None = None
    anchor_stats: dict[str, Any] | None = None
    parser: str | None = None
    needs_review: bool | None = None
    ocr_truncated: bool | None = None
    docling_span_split_tail: bool | None = None
    space_repair: str | None = None
    math_symbol_repair: str | None = None
    iou_crosscheck: str | None = None
    html_id: str | None = None
    is_diagram_text: bool | None = None
    has_complex_symbols: bool | None = None


class IRBlock(BaseModel):
    """Atomic content block in Universal Book Translator IR.

    ``element`` is the block's structure (single source of truth); the remaining
    fields are execution state and the adapter's typography. Structural reads
    go through the properties below, so a caller cannot set ``block_type`` or
    ``region`` to a value disagreeing with the element.
    """

    model_config = ConfigDict(
        extra="ignore", arbitrary_types_allowed=True, validate_assignment=True
    )

    #: The typed structure: element class = type, flow, region, span, text.
    element: Annotated[ElementT, Field(discriminator="kind")]
    style: StyleMeta | None = None

    # Content payloads (state)
    target_text: str | None = None  # Final translated text
    draft_text: str | None = None  # First draft backup

    # Status and quality metrics
    status: BlockStatus = BlockStatus.PENDING
    #: Exact translation-memory hit: ``mtqe_score`` is a pass stamp, not a
    #: measurement, so score aggregates exclude it by provenance (see
    #: ``ubt.core.qe.score_policy``) rather than by a magic score value.
    tm_hit: bool = False
    glossary_hits: list[str] = Field(default_factory=list)  # Matched glossary terms
    mtqe_score: float | None = None  # Quality metric score (0.00 ~ 1.00)
    #: Which engine produced ``mtqe_score``. ``"heuristic"`` is a discrete
    #: defect-class band, not a measurement, and must never be aggregated as
    #: one. ``"tm"`` is the exact-hit pass stamp. Calibrated runners write
    #: ``"llm_judge"`` / ``"decision_judge:*"`` / ``"tiered"``.
    mtqe_score_source: str | None = None
    #: Calibrated statistical confidence (0.00 ~ 1.00) emitted by a Decision Model
    #: (Gemini Decision 2 / SystemOne / Brier Logprob). Drives uncertainty-first HITL review.
    decision_confidence: float | None = None
    #: Dynamic complexity/model routing tier assigned to this block (trivial/standard/complex/extreme).
    route_tier: str | None = None
    repair_rounds: int = 0  # Completed targeted repair iterations (max 2)
    #: Lifetime count of full re-drafts (text-NULLing PENDING resets). Unlike
    #: ``repair_rounds`` this survives resumes on purpose: without a cumulative
    #: counter, a block whose failures are always transient is re-drafted and
    # re-repaired from round 0 on every resume — per-run bounded, but
    #: unbounded spend across the job's lifetime.
    redraft_count: int = 0
    error_flags: list[str] = Field(default_factory=list)  # e.g., ["math_token_corrupt"]

    # MQM severity triage
    mqm_severity: str | None = None  # "critical" | "major" | "minor" (None = not triaged)
    mqm_spans: list[dict[str, Any]] = Field(default_factory=list)  # Serialized MQMErrorSpan dicts

    # Policy verdict (single source of truth: the pipeline's decision, not the extractor's)
    policy_translate: bool | None = None  # None = undecided, fall back to skip_translate
    policy_reason: str | None = None  # Required when policy_translate is False
    provenance: BlockProvenance = Field(default_factory=BlockProvenance)

    @field_validator("provenance", mode="before")
    @classmethod
    def _validate_provenance(cls, v: Any) -> Any:
        if isinstance(v, BlockProvenance):
            return v
        if isinstance(v, dict):
            return BlockProvenance(**v)
        if v is None:
            return BlockProvenance()
        return v

    # ------------------------------------------------------------------ #
    # Structural projections of ``element`` (read-only; one source)
    # ------------------------------------------------------------------ #
    @property
    def id(self) -> str:
        return self.element.id

    @property
    def spine_index(self) -> int:
        return self.element.spine_index

    @property
    def block_type(self) -> BlockType:
        return _element_block_type(self.element)

    @property
    def flow_id(self) -> FlowID:
        return _KIND_TO_FLOW.get(self.element.flow, FlowID.MAIN_STORY)

    @property
    def region(self) -> RegionKind:
        return self.element.region

    @property
    def source_text(self) -> str:
        return _element_source(self.element)

    @property
    def bbox(self) -> BoundingBox | None:
        return _bbox_of(self.element.span)

    @property
    def skip_translate(self) -> bool:
        return self.element.skip_translate

    @skip_translate.setter
    def skip_translate(self, value: bool) -> None:
        if self.element.skip_translate != value:
            self.element = _replace_element(self.element, skip_translate=value)

    @property
    def is_finalized(self) -> bool:
        return self.status in TERMINAL_STATUSES

    def transition_to(
        self,
        new_status: BlockStatus | str,
        *,
        allow_override: bool = False,
    ) -> None:
        """Transition the block's lifecycle status according to the state machine rules.

        Raises:
            InvalidBlockStatusTransitionError: If the transition is not permitted.
        """
        from ubt.core.ir.state_machine import validate_status_transition

        validate_status_transition(
            self.status, new_status, block_id=self.id, allow_override=allow_override
        )
        self.status = (
            new_status if isinstance(new_status, BlockStatus) else BlockStatus(str(new_status))
        )

    # ------------------------------------------------------------------ #
    # Structural writes rebuild the element (still one source)
    # ------------------------------------------------------------------ #
    def set_id(self, block_id: str) -> None:
        self.element = _replace_element(self.element, id=block_id)

    def set_spine_index(self, spine_index: int) -> None:
        self.element = _replace_element(self.element, spine_index=spine_index)

    def set_source_text(self, text: str) -> None:
        self.element = _with_element_source(self.element, text)

    def set_heading_level(self, level: int) -> None:
        """Set a heading's depth, clamped to the document range 1..6.

        A no-op on a non-heading element: only :class:`Heading` carries a
        ``level``, and every other element's dataclass would reject the keyword.
        """
        if isinstance(self.element, Heading):
            self.element = _replace_element(self.element, level=min(6, max(1, int(level))))

    def model_copy(self, *, update: Mapping[str, Any] | None = None, deep: bool = True) -> Self:
        """A copy of the model, supporting updates to both execution state and structural element fields.

        Defaults to ``deep=True``: a shallow copy shares the mutable state
        containers (``error_flags``, ``glossary_hits``, ``mqm_spans``,
        ``provenance``), so a later ``copy.error_flags.append(...)`` would mutate
        the original block. The deep copy is cheap (small scalar fields plus one
        element dataclass) and removes the whole class of aliasing bugs; pass
        ``deep=False`` only when the copy is read and never mutated.
        """
        if not update:
            return super().model_copy(deep=deep)

        remaining_update = dict(update)
        if "status" in remaining_update:
            target_status = remaining_update["status"]
            allow_override = remaining_update.pop(
                "allow_terminal_override", False
            ) or remaining_update.pop("allow_override", False)
            from ubt.core.ir.state_machine import validate_status_transition

            validate_status_transition(
                self.status, target_status, block_id=self.id, allow_override=allow_override
            )
        element = remaining_update.pop("element", self.element)
        element_changes: dict[str, Any] = {}

        # Aliases that name a structural fact rather than an element field.
        if "source_text" in remaining_update:
            element = _with_element_source(element, remaining_update.pop("source_text"))
        if "flow_id" in remaining_update:
            flow_val = remaining_update.pop("flow_id")
            element_changes["flow"] = _FLOW_TO_KIND.get(flow_val, FlowKind.MAIN)
        if "bbox" in remaining_update:
            bbox_val = remaining_update.pop("bbox")
            page = bbox_val.page if bbox_val is not None else element.span.page
            new_span = _span_of(bbox_val, element.span.chars)
            if bbox_val is None and page:
                new_span = dataclasses.replace(new_span, page=page)
            element_changes["span"] = new_span

        # Anything left that is a real field of the element dataclass moves onto it.
        el_fields = {f.name for f in dataclasses.fields(element)}
        for f in list(remaining_update.keys()):
            if f in el_fields:
                element_changes[f] = remaining_update.pop(f)

        if element_changes:
            element = _replace_element(element, **element_changes)

        remaining_update["element"] = element
        return super().model_copy(update=remaining_update, deep=deep)

    @classmethod
    def from_element(cls, element: ElementT, *, style: StyleMeta | None = None) -> IRBlock:
        return cls(element=element, style=style)

    @classmethod
    def from_elements(cls, elements: Iterable[ElementT]) -> list[IRBlock]:
        return [cls(element=el) for el in elements]

    def with_source_text(self, text: str) -> IRBlock:
        """A copy whose carried source text is replaced (rebuilds the element)."""
        return self.model_copy(update={"source_text": text})

    def set_bbox(self, bbox: BoundingBox | None) -> None:
        page = bbox.page if bbox is not None else self.element.span.page
        new_span = _span_of(bbox, self.element.span.chars)
        if bbox is None and page:
            new_span = dataclasses.replace(new_span, page=page)
        self.element = _replace_element(self.element, span=new_span)


class ChapterMeta(BaseModel):
    """Lightweight metadata for a document chapter or spine item."""

    model_config = ConfigDict(frozen=True)

    chapter_id: str
    title: str
    spine_index: int
    source_file: str | None = None


class BookManifest(BaseModel):
    """Top-level book manifest: identity, languages, chapter index, run decisions."""

    doc_id: str
    title: str
    source_path: str
    source_lang: str = "en"
    target_lang: str = "zh"
    chapters: list[ChapterMeta] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="what the source document and the rendered artifact look like "
        "(author, opf_path, page_kinds, typst_version, ...). Run decisions do NOT "
        "go here — they are typed fields on :attr:`run`.",
    )
    run: RunMetadata = Field(default_factory=RunMetadata)

    @property
    def total_chapters(self) -> int:
        return len(self.chapters)


class ChapterIR(BaseModel):
    """Streamed partition chunk of a document for constant memory execution."""

    doc_id: str
    chapter_id: str
    title: str
    spine_index: int
    blocks: list[IRBlock] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)  # e.g. page_kinds

    @property
    def total_blocks(self) -> int:
        return len(self.blocks)
