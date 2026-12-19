"""Entrypoint for the UBT stdio MCP server."""

from __future__ import annotations

import logging
import sys

from ubt.mcp.server import mcp


def main() -> None:
    # Keep stdout clean exclusively for JSON-RPC stdio transport frames
    logging.basicConfig(stream=sys.stderr, level=logging.WARNING, force=True)
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
