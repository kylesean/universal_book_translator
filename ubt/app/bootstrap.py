"""Composition root: install the application services core resolves through."""

from __future__ import annotations

import threading

from ubt.app.container import EngineServicesContainer, build_default_container

_installed = False
_container: EngineServicesContainer | None = None
_lock = threading.Lock()


def install_services(container: EngineServicesContainer | None = None) -> EngineServicesContainer:
    """Install the adapter-backed services core calls through its protocols.

    Idempotent when called without an explicit ``container``: the CLI, API app
    factory, MCP server, and test session all call it; the first call builds
    and binds the default container.
    """
    global _installed, _container
    if container is None and _installed and _container is not None:
        return _container
    with _lock:
        if container is None and _installed and _container is not None:
            return _container
        active = container or build_default_container()
        active.install()
        _container = active
        _installed = True
        return active


def get_services_container() -> EngineServicesContainer:
    """Return the active :class:`EngineServicesContainer`, installing defaults if needed."""
    return install_services()


def reset_services_for_testing() -> None:
    """Allow tests to re-install default services after swapping fake providers."""
    global _installed, _container
    with _lock:
        _installed = False
        _container = None


__all__ = ["get_services_container", "install_services", "reset_services_for_testing"]
