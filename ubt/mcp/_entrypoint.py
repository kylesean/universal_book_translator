"""CLI entrypoint for ``ubt-mcp``."""

from __future__ import annotations

from ubt.mcp.server import mcp


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
