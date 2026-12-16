"""First-class calibrated Decision Model plane for UBT v2.

Exports typed decision primitives, three-way calibrated gating, cloud and
self-hosted decision providers (Gemini Decision 2, SystemOne, Brier Logprob),
multimodal post-render visual QA, and boundary/terminology disambiguation.
"""

from ubt.core.decision.models import (
    CalibratedGate,
    ChoiceQuestion,
    DecisionAnswer,
    DecisionBatchResponse,
    DecisionContext,
    DecisionQuestion,
    GateVerdict,
    MediaAttachment,
    NoulQuestion,
    ScoreQuestion,
)
from ubt.core.decision.providers import (
    DEFAULT_BRIER_BASE_URL,
    DEFAULT_GEMINI_DECISION_BASE_URL,
    DEFAULT_GEMINI_DECISION_MODEL,
    DEFAULT_SYSTEMONE_BASE_URL,
    DEFAULT_SYSTEMONE_MODEL,
    BrierLogprobDecisionProvider,
    DecisionBackendName,
    DecisionHttpPostFn,
    DecisionProvider,
    GeminiDecisionProvider,
    SystemOneDecisionProvider,
    create_decision_provider,
)
from ubt.core.decision.triage import (
    SEMANTIC_BLOCK_ROLES,
    BoundaryCandidate,
    BoundaryResolution,
    PolysemousTermCandidate,
    TermDisambiguationResult,
    disambiguate_polysemous_terms,
    resolve_boundary_blocks,
)
from ubt.core.decision.visual_qa import (
    VISUAL_DEFECT_SPEC,
    PageImageInput,
    PageVisualQAResult,
    evaluate_rendered_page,
    evaluate_rendered_pages,
)

__all__ = [
    "BoundaryCandidate",
    "BoundaryResolution",
    "BrierLogprobDecisionProvider",
    "CalibratedGate",
    "ChoiceQuestion",
    "DEFAULT_BRIER_BASE_URL",
    "DEFAULT_GEMINI_DECISION_BASE_URL",
    "DEFAULT_GEMINI_DECISION_MODEL",
    "DEFAULT_SYSTEMONE_BASE_URL",
    "DEFAULT_SYSTEMONE_MODEL",
    "DecisionAnswer",
    "DecisionBackendName",
    "DecisionBatchResponse",
    "DecisionContext",
    "DecisionHttpPostFn",
    "DecisionProvider",
    "DecisionQuestion",
    "GateVerdict",
    "GeminiDecisionProvider",
    "MediaAttachment",
    "NoulQuestion",
    "PageImageInput",
    "PageVisualQAResult",
    "PolysemousTermCandidate",
    "SEMANTIC_BLOCK_ROLES",
    "ScoreQuestion",
    "SystemOneDecisionProvider",
    "TermDisambiguationResult",
    "VISUAL_DEFECT_SPEC",
    "create_decision_provider",
    "disambiguate_polysemous_terms",
    "evaluate_rendered_page",
    "evaluate_rendered_pages",
    "resolve_boundary_blocks",
]
