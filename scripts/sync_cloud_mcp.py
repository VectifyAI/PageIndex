"""Refresh pageindex/cloud_mcp.json, the local tools' copy of the cloud MCP
server, from the live server: its tool definitions, instructions and
cited_answer prompts.

    PAGEINDEX_API_KEY=... python scripts/sync_cloud_mcp.py

Then fit the local rewrites in pageindex/agent_tools.py to what changed.
The live parity tests fail while this file and the server differ."""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pageindex.mcp_bridge import McpBridge, render_prompt_text  # noqa: E402

TOOLS = ("browse_documents", "list_collections", "search_documents",
         "get_folder_structure", "get_document", "get_document_structure",
         "search_pages", "get_page_content", "view_pages", "remove_document")
CITATION_FORMATS = ("markdown", "cite", "cite_with_boxes")

bridge = McpBridge("https://api.pageindex.ai/mcp",
                   {"Authorization": f"Bearer {os.environ['PAGEINDEX_API_KEY']}"})
live = {tool["name"]: tool for tool in bridge.list_tools()}
copy = {
    "tools": {name: {
        "annotations": live[name]["annotations"],
        "description": live[name]["description"],
        "schema": {key: value for key, value in live[name]["inputSchema"].items()
                   if key != "$schema"},
    } for name in TOOLS},
    "instructions": bridge.instructions(),
    "citation_prompts": {
        format: render_prompt_text(
            bridge.get_prompt("cited_answer", {"format": format})[1])
        for format in CITATION_FORMATS},
}
(ROOT / "pageindex" / "cloud_mcp.json").write_text(
    json.dumps(copy, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
