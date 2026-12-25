"""Original-layout-preserving PDF facsimile engine (BabelDOC optional integration)."""

from ubt.render.facsimile.babeldoc_engine import (
    FACSIMILE_INSTALL_HINT,
    FacsimileNotInstalledError,
    FacsimileSandboxError,
    babeldoc_available,
    babeldoc_version,
    compile_facsimile_pdf,
    extract_babeldoc_paragraphs,
    normalize_babeldoc_lang,
)
from ubt.render.facsimile.matcher import (
    MatchStats,
    UbtTranslationIndex,
    alnum_key,
    extract_babeldoc_placeholders,
    normalize_for_match,
    reconcile_babeldoc_placeholders,
    strip_babeldoc_placeholders,
)

__all__ = [
    "FACSIMILE_INSTALL_HINT",
    "FacsimileNotInstalledError",
    "FacsimileSandboxError",
    "MatchStats",
    "UbtTranslationIndex",
    "alnum_key",
    "babeldoc_available",
    "babeldoc_version",
    "compile_facsimile_pdf",
    "extract_babeldoc_paragraphs",
    "extract_babeldoc_placeholders",
    "normalize_babeldoc_lang",
    "normalize_for_match",
    "reconcile_babeldoc_placeholders",
    "strip_babeldoc_placeholders",
]
