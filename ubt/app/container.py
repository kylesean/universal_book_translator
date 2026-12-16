"""Explicit dependency-injection container for application-layer services.

Replaces ad-hoc process-wide global registration calls with a single typed
composition object that wires adapter implementations into core engine protocols.
"""

from __future__ import annotations

from dataclasses import dataclass

from ubt.app.artifact_services import AdapterArtifactServices
from ubt.app.document_services import AdapterDocumentServices
from ubt.app.pdf_facts import AdapterPdfFacts
from ubt.core.engine.artifact_services import ArtifactServices, configure_artifact_services
from ubt.core.engine.document_services import DocumentServices, configure_document_services
from ubt.core.engine.pdf_facts import PdfFactsProvider, configure_pdf_facts


@dataclass(frozen=True, slots=True)
class EngineServicesContainer:
    """Typed composition container owning adapter-backed engine service implementations."""

    pdf_facts: PdfFactsProvider
    artifact_services: ArtifactServices
    document_services: DocumentServices

    def install(self) -> None:
        """Bind this container's providers onto the core protocol registries."""
        configure_pdf_facts(self.pdf_facts)
        configure_artifact_services(self.artifact_services)
        configure_document_services(self.document_services)


def build_default_container() -> EngineServicesContainer:
    """Construct the standard production service container backed by ``ubt.adapters``."""
    return EngineServicesContainer(
        pdf_facts=AdapterPdfFacts(),
        artifact_services=AdapterArtifactServices(),
        document_services=AdapterDocumentServices(),
    )


__all__ = [
    "EngineServicesContainer",
    "build_default_container",
]
