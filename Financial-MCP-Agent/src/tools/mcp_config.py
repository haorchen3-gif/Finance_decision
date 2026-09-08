"""MCP server configuration shared by Windows and macOS."""

import sys
from pathlib import Path


WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
MCP_SERVER_PATH = (
    WORKSPACE_ROOT / "a-share-mcp-is-just-i-need" / "mcp_server.py"
)

SERVER_CONFIGS = {
    "a_share_mcp_v2": {
        # Reuse the interpreter that runs the Agent. This removes the old
        # Windows-only path and avoids depending on a globally installed `uv`.
        "command": sys.executable,
        "args": [str(MCP_SERVER_PATH)],
        "transport": "stdio",
    }
}
