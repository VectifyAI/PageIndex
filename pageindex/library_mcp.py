"""An MCP server over stdio for a library: `pageindex mcp`."""
from __future__ import annotations

from typing import Any

from ._version import sdk_version
from .library import TOOLS, Library

INSTRUCTIONS = (
    "PageIndex reads the user's local PDF library. A document is addressed by its "
    "`path`: copy it as a tool gave it. Read pages before you answer from them, and "
    "cite the document's path and the page number."
)


def server(library: Library):
    """The library's tools as a server of the installed mcp, 1.x or 2.x: the two
    take their handlers differently."""
    import anyio.to_thread
    from mcp import types
    from mcp.server.lowlevel import Server

    tools = types.ListToolsResult.model_validate({"tools": TOOLS})

    async def call(name: str, arguments: "dict[str, Any] | None"):
        content, is_error = await anyio.to_thread.run_sync(library.call, name, arguments)
        return types.CallToolResult.model_validate(
            {"content": content, "isError": is_error})

    about = {"version": sdk_version(), "instructions": INSTRUCTIONS}
    if hasattr(Server, "call_tool"):  # 1.x
        made = Server("pageindex", **about)

        async def list_v1(_request):
            return types.ServerResult(tools)

        async def call_v1(request):
            return types.ServerResult(
                await call(request.params.name, request.params.arguments))
        # Not through its decorators, which refuse a wrong argument in words of their own.
        made.request_handlers[types.ListToolsRequest] = list_v1
        made.request_handlers[types.CallToolRequest] = call_v1
        return made

    async def list_v2(_context, _params):
        return tools

    async def call_v2(_context, params):
        return await call(params.name, params.arguments)
    return Server("pageindex", on_list_tools=list_v2, on_call_tool=call_v2, **about)


def serve(library: Library) -> None:
    """Serves the library on stdin and stdout until stdin closes."""
    import anyio
    from mcp.server.stdio import stdio_server

    async def run():
        made = server(library)
        async with stdio_server() as (read, write):
            await made.run(read, write, made.create_initialization_options())
    anyio.run(run)
