"""Hatch build hook: package optional fonts/ and build-time web/dist/ into the wheel.

Neither ``fonts/`` nor ``ubt/api/static/`` is committed to Git. When present at
wheel-build time (CI, release, or Docker build), this hook maps them cleanly
into ``ubt/fonts`` and ``ubt/api/static``.
"""

from __future__ import annotations

from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


class AssetBuildHook(BuildHookInterface):
    """Include build-time ``fonts/`` and compiled ``web/dist/`` inside the wheel."""

    PLUGIN_NAME = "custom"

    def initialize(self, version: str, build_data: dict[str, object]) -> None:
        del version
        root = Path(self.root)
        force_include = build_data.setdefault("force_include", {})
        assert isinstance(force_include, dict)

        fonts = root / "fonts"
        if fonts.is_dir() and any(fonts.iterdir()):
            force_include[str(fonts)] = "ubt/fonts"

        web_dist = root / "web" / "dist"
        if web_dist.is_dir() and (web_dist / "index.html").is_file():
            force_include[str(web_dist)] = "ubt/api/static"
