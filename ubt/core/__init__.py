"""Pure leaf utility modules for UBT v2 (zero domain or framework dependencies)."""

from ubt.core.exceptions import (
    DocumentParseError,
    UBTError,
    UnsupportedDocumentFormatError,
)
from ubt.core.pages import parse_pages_spec

__all__ = [
    "DocumentParseError",
    "UBTError",
    "UnsupportedDocumentFormatError",
    "parse_pages_spec",
]
