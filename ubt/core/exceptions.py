"""UBT v2 minimal domain exception hierarchy."""

from __future__ import annotations

from typing import Any


class UBTError(Exception):
    """Base exception for all Universal Book Translator domain errors."""

    def __init__(
        self,
        message: str,
        doc_id: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.doc_id = doc_id
        self.details = details or {}

    def __str__(self) -> str:
        base = super().__str__()
        if self.doc_id:
            base += f" [doc_id={self.doc_id}]"
        if self.details:
            base += f" [details={self.details}]"
        return base


class DocumentParseError(UBTError):
    """Raised when document parsing or compilation fails."""


class UnsupportedDocumentFormatError(DocumentParseError):
    """Raised when an input or export format is not supported."""


class OptionalDependencyError(UBTError):
    """Raised when an optional extra (such as ``[scan]``) is required but not installed."""


__all__ = [
    "DocumentParseError",
    "OptionalDependencyError",
    "UBTError",
    "UnsupportedDocumentFormatError",
]
