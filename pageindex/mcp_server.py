"""The local library as an MCP server over stdio, for the agents people already use (Claude,
Cursor, Claude Code, ...): document_tools, over the documents in a storage folder.

    pageindex mcp                          # ~/.pageindex
    pageindex mcp --storage path/to/store  # the storage_path given to PageIndexClient
    pageindex mcp --manage                 # with remove_document too

Documents are added with the SDK (``PageIndexClient(storage_path=...).submit_document``) or
``pageindex add file.pdf``.
"""
from __future__ import annotations

import argparse
import asyncio
import os
import sys
from typing import Any

DEFAULT_STORAGE = os.environ.get("PAGEINDEX_STORAGE") or "~/.pageindex"


def build_server(client, include_management: bool = False, name: str = "pageindex"):
    """An MCP server over the client's local store, on the installed mcp package (1.x or 2.x)."""
    import mcp.types as types
    from mcp.server.lowlevel import Server

    from . import document_tools

    specs = document_tools.specs(include_management)
    names = {spec[0] for spec in specs}
    tools = [types.Tool(name=n, description=d, inputSchema=schema, annotations=types.ToolAnnotations(**hints))
             for n, d, schema, hints in specs]
    instructions = document_tools.INSTRUCTIONS

    def content(blocks: list) -> list:
        return [types.TextContent(type="text", text=b["text"]) if b.get("type") == "text"
                else types.ImageContent(type="image", data=b["data"], mimeType=b["mimeType"])
                for b in blocks]

    async def run_tool(tool: str, arguments: dict | None) -> Any:
        if tool not in names:
            return types.CallToolResult(content=[types.TextContent(
                type="text", text=f"Unknown tool: {tool}")], isError=True)
        blocks, is_error = await asyncio.to_thread(document_tools.call, client, tool, arguments or {})
        return types.CallToolResult(content=content(blocks), isError=bool(is_error))

    try:  # mcp 2.x: handlers given to the server
        async def on_list_tools(ctx, params):
            return types.ListToolsResult(tools=tools)

        async def on_call_tool(ctx, params):
            return await run_tool(params.name, params.arguments)

        return Server(name, instructions=instructions, on_list_tools=on_list_tools,
                      on_call_tool=on_call_tool)
    except TypeError:  # mcp 1.x: handlers registered on it
        server = Server(name, instructions=instructions)

        @server.list_tools()
        async def list_tools():
            return tools

        @server.call_tool()
        async def call_tool(tool, arguments):
            return await run_tool(tool, arguments)

        return server


async def serve(storage: str, include_management: bool = False) -> None:
    from mcp.server.stdio import stdio_server

    from .client import PageIndexClient

    client = PageIndexClient(storage_path=os.path.expanduser(storage))
    server = build_server(client, include_management)
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="pageindex", description="PageIndex's local library.")
    commands = parser.add_subparsers(dest="command", required=True)
    serve_cmd = commands.add_parser("mcp", help="serve the local library over MCP (stdio)")
    serve_cmd.add_argument("--storage", default=DEFAULT_STORAGE,
                           help=f"the library's folder (default {DEFAULT_STORAGE})")
    serve_cmd.add_argument("--manage", action="store_true",
                           help="also offer remove_document")
    add_cmd = commands.add_parser("add", help="index PDFs into the local library")
    add_cmd.add_argument("files", nargs="+")
    add_cmd.add_argument("--storage", default=DEFAULT_STORAGE)
    add_cmd.add_argument("--mode", choices=("flash", "standard"), default=None)
    args = parser.parse_args(argv)

    if args.command == "mcp":
        asyncio.run(serve(args.storage, args.manage))
        return
    from .client import PageIndexClient
    from .errors import PageIndexAPIError

    client = PageIndexClient(storage_path=os.path.expanduser(args.storage))
    failed = 0
    for path in args.files:
        try:
            result = client.submit_document(path, mode=args.mode)
            print(f"{result['name']}\t{result['doc_id']}")
        except (PageIndexAPIError, FileNotFoundError) as e:
            failed += 1
            print(f"{path}: {e}", file=sys.stderr)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
