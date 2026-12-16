"""``ubt.segment`` -- the placeholder engine: protect spans, then restore them.

The maskers share one owner. The *detectors* are
unchanged (they know LaTeX vs fenced code vs citations), but the order they run
in, the reverse order they restore in, and the integrity reporting are stated
once, here, instead of being restated -- and kept in sync by hand -- at the
draft call site.

The order is load-bearing: **email -> code -> math -> soup -> citation**. Earlier
families must already be opaque to later ones, so a citation-like bracket inside
a math span is caught as math, not stolen by the citation pass, and an address
inside a URL is caught by the URL pass, not the bare-email pass. Restore runs the
exact reverse, threading the text so every namespace is verified with the same
checksummed contract.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

from ubt.core.cleaners.citation_masker import CitationMasker
from ubt.core.cleaners.code_masker import CodeMasker
from ubt.core.cleaners.email_masker import EmailMasker
from ubt.core.cleaners.mask_tokens import TokenFactory, UnmaskReport, order_by_position
from ubt.core.cleaners.math_masker import MathMasker
from ubt.core.cleaners.soup_math import SoupMathMasker
from ubt.model.segment import Placeholder

_KINDS = ("email", "code", "math", "soup", "citation")
_RIGID_ANCHOR_RE = re.compile(r"<[fnx]\d+/>")

#: Citation reference identifiers, not citation spans. ``[1][2]`` and
#: ``[1,2]`` both carry two references, so a span count would call the first
#: form a loss of one; bracket groups contribute one per number, author-year
#: references one per year.
_CITATION_NUMBERS_RE = re.compile(r"\d+")
_CITATION_YEARS_RE = re.compile(r"(?:19|20)\d{2}")
#: Localized Chinese punctuation around a citation: full-width parentheses,
#: brackets, comma and semicolon. A translated ``（Smith，2020）`` is the same
#: reference as ``(Smith, 2020)``, not a deleted one.
_FULLWIDTH_CITATION_RE = re.compile(r"[（），；［］]")
_CITATION_WIDTH_TRANSLATION = str.maketrans(
    {"（": "(", "）": ")", "，": ",", "；": ";", "［": "[", "］": "]"}
)

#: ``\text{...}`` wrappers a draft puts around identifiers inside explicit math
#: (``\text{lm\_head}``). The inner payload is the literal the source printed.
_LATEX_TEXT_RE = re.compile(r"\\text\{([^{}]*)\}")
#: Prime glyphs the source and the draft use for the same mark.
_PRIME_TRANSLATION = str.maketrans({"′": "'", "″": '"', "’": "'", "´": "'"})


def _math_normal_form(span: str) -> str:
    """A comparison view of one math span: LaTeX wrappers and spacing removed.

    A delimiter-free soup atom (``softmax(z′)``, ``lm_head(coda(h′))``) is a
    literal the source printed. A faithful draft may typeset it as explicit
    LaTeX math (``$\\text{softmax}(z')$``); the atom survived, so the family it
    is filed under must not decide whether it was lost.
    """
    text = _LATEX_TEXT_RE.sub(r"\1", span)
    text = text.replace("\\_", "_").replace("$", "")
    text = text.translate(_PRIME_TRANSLATION)
    text = re.sub(r"\\left|\\right", "", text)
    return re.sub(r"\s+", "", text)


@dataclass(frozen=True, slots=True)
class MaskedSource:
    """A source string with its protected spans replaced, plus the per-family maps."""

    text: str
    email_map: dict[str, str]
    code_map: dict[str, str]
    math_map: dict[str, str]
    soup_map: dict[str, str]
    cite_map: dict[str, str]

    @property
    def placeholders(self) -> tuple[Placeholder, ...]:
        """Every *visible* protected span, tagged by family, in mask order.

        A token hidden inside another token's original (a math environment
        nested inside inline math) is not in the masked text; it is an
        implementation detail of the restore pass, not part of the segment a
        translator or an XLIFF reader sees.
        """
        maps = {
            "email": self.email_map,
            "code": self.code_map,
            "math": self.math_map,
            "soup": self.soup_map,
            "citation": self.cite_map,
        }
        return tuple(
            Placeholder(token=token, kind=kind, original=original)
            for kind in _KINDS
            for token, original in maps[kind].items()
            if token in self.text
        )


@dataclass(frozen=True, slots=True)
class RestoreOutcome:
    """The restored text plus one integrity report per family."""

    text: str
    email: UnmaskReport
    code: UnmaskReport
    math: UnmaskReport
    soup: UnmaskReport
    citation: UnmaskReport

    @property
    def reports(self) -> tuple[tuple[str, UnmaskReport], ...]:
        """(flag-label, report) in the order the draft stage records them."""
        return (
            ("email_token_corrupt", self.email),
            ("soup_token_corrupt", self.soup),
            ("math_token_corrupt", self.math),
            ("cite_token_corrupt", self.citation),
            ("code_token_corrupt", self.code),
        )

    @property
    def clean(self) -> bool:
        return all(report.clean for _, report in self.reports)


class PlaceholderEngine:
    """Owns the placeholder mask order and its exact reverse."""

    def __init__(
        self,
        *,
        email: EmailMasker,
        code: CodeMasker,
        math: MathMasker,
        soup: SoupMathMasker,
        citation: CitationMasker,
    ) -> None:
        self._email = email
        self._code = code
        self._math = math
        self._soup = soup
        self._citation = citation

    def mask(self, text: str) -> MaskedSource:
        # Gate 1: addresses and URLs are the most literal spans; masking them
        # first keeps a URL's ``user@host`` from being split by the email pass
        # and a query string's brackets from being read as a citation.
        masked, email_map = self._email.mask(text)
        masked, code_map = self._code.mask(masked)
        # Gate 2: inline math is masked before citations so mathematical
        # intervals ($x \in [0, 1]$) and matrix brackets are protected as math
        # atoms and never intercepted by the citation pass.
        masked, math_map = self._math.mask(masked)
        # Protect rigid inline formula anchors (<f1/>) inside the math mask
        # namespace so LLMs treat them as opaque placeholders instead of
        # rewriting angle brackets into LaTeX ($\langle f1/\rangle$).
        if _RIGID_ANCHOR_RE.search(masked):
            anchor_factory = TokenFactory(
                self._math.mask_prefix,
                mapping=dict(math_map),
                _counter=len(math_map) + 1,
            )
            masked = _RIGID_ANCHOR_RE.sub(lambda m: anchor_factory.next(m.group(0)), masked)
            math_map = order_by_position(masked, anchor_factory.mapping)
        # Gate 2b: delimiter-free unicode math merged into narrative is masked
        # behind its own namespace; restored verbatim below.
        masked, soup_map = self._soup.mask(masked)
        masked, cite_map = self._citation.mask(masked)
        return MaskedSource(
            text=masked,
            email_map=email_map,
            code_map=code_map,
            math_map=math_map,
            soup_map=soup_map,
            cite_map=cite_map,
        )

    def restore(self, text: str, masked: MaskedSource) -> RestoreOutcome:
        citation = self._citation.unmask_checked(text, masked.cite_map)
        soup = self._soup.unmask_checked(citation.text, masked.soup_map or {})
        math = self._math.unmask_checked(soup.text, masked.math_map)
        code = self._code.unmask_checked(math.text, masked.code_map)
        email = self._email.unmask_checked(code.text, masked.email_map)
        return RestoreOutcome(
            text=email.text, email=email, code=code, math=math, soup=soup, citation=citation
        )

    def _citation_reference_count(self, cite_map: dict[str, str]) -> int:
        """Count reference identifiers, not citation spans.

        ``[1][2]`` and ``[1,2]`` are two references written two ways; a span
        count called the first form a loss of one. A bracket group contributes
        one reference per number and an author-year group one per year.
        """
        total = 0
        for original in cite_map.values():
            token = original.lstrip()
            if token.startswith("["):
                total += len(_CITATION_NUMBERS_RE.findall(token))
            else:
                total += len(_CITATION_YEARS_RE.findall(token))
        return total

    def missing_literal_spans(
        self, source_text: str, target_text: str
    ) -> tuple[tuple[str, str], ...]:
        """Literal protected spans in ``source_text`` that are absent from ``target_text``.

        The draft stage restores emails/URLs and code *before* repair sees the
        block, so a repair candidate that drops one leaves no mask token behind
        for FastPass's residual-token check to find. Compare the maskers'
        own inventories instead; order is irrelevant (translations reorder
        spans legitimately), only multiplicity counts.

        Math is deliberately excluded: FastPass already compares math spans.
        Citations are counted by reference identifier, not by span or value —
        renumbering and grouping are legitimate, a net deletion is not. Soup
        spans (delimiter-free unicode math mixed into prose) are literal atoms
        and are compared exactly, like code -- except that a faithful draft may
        re-typeset one as explicit LaTeX math, which counts as preserved.
        """
        source = self.mask(source_text)
        target = self.mask(target_text)
        missing: list[tuple[str, str]] = []
        #: A soup atom re-typeset as explicit LaTeX math is preserved, not
        #: lost: ``softmax(z′)`` comes back as ``$\text{softmax}(z')$`` and
        #: ``lm_head(coda(h′))`` as part of ``$z' = \text{lm\_head}(...)$``.
        #: Math spans themselves are compared by FastPass, so only the *soup*
        #: remainder consults them, and only as an equivalence witness.
        target_math_spans = [
            form for form in (_math_normal_form(v) for v in target.math_map.values()) if form
        ]
        for label, source_map, target_map in (
            ("email", source.email_map, target.email_map),
            ("code", source.code_map, target.code_map),
            ("soup", source.soup_map, target.soup_map),
        ):
            remainder = Counter(source_map.values()) - Counter(target_map.values())
            for original, count in remainder.items():
                lost = count
                if label == "soup":
                    form = _math_normal_form(original)
                    if form:
                        lost -= min(count, sum(1 for span in target_math_spans if form in span))
                missing.extend((label, original) for _ in range(max(0, lost)))
        # Citations may be renumbered and regrouped, so values are not compared
        # literally; a net loss of reference identifiers is what matters. A
        # repair that drops one marker leaves the reader an uncited claim,
        # which the exact-value families above cannot see because every citation
        # span is different by design. Localized full-width punctuation is
        # normalized only when the raw count looks short, so an ordinary
        # Chinese sentence is not re-masked on every repair candidate.
        source_citations = self._citation_reference_count(source.cite_map)
        target_citations = self._citation_reference_count(target.cite_map)
        if source_citations > target_citations and _FULLWIDTH_CITATION_RE.search(target_text):
            normalized = target_text.translate(_CITATION_WIDTH_TRANSLATION)
            target_citations = self._citation_reference_count(self.mask(normalized).cite_map)
        lost_citations = source_citations - target_citations
        if lost_citations > 0:
            missing.extend(
                ("citation", f"{lost_citations} marker(s) missing") for _ in range(lost_citations)
            )
        return tuple(missing)


def default_placeholder_engine() -> PlaceholderEngine:
    """The standard engine: the detectors, wired in the one owned order.

    Callers that want the pipeline's placeholder behaviour construct this rather
    than restating the order (draft, export's XLIFF companion, the quality
    report), so the order has a single owner.
    """
    return PlaceholderEngine(
        email=EmailMasker(),
        code=CodeMasker(),
        math=MathMasker(),
        soup=SoupMathMasker(),
        citation=CitationMasker(),
    )


__all__ = [
    "MaskedSource",
    "PlaceholderEngine",
    "RestoreOutcome",
    "default_placeholder_engine",
]
