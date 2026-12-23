"""An MCP server over stdio for a local library: `pageindex mcp`. Its tools are the
ones a local chat has (agent_tools), those that only read."""
from __future__ import annotations

import json
from typing import Any

from ._version import sdk_version
from .agent_tools import AGENT_INSTRUCTIONS, _tool_specs
from .client import PageIndexLocalClient


class _Reader(PageIndexLocalClient):
    """A client to read a store with: without the settings of the models that
    index and answer, whose libraries a server need not load."""

    def __init__(self, store, search_api_key: "str | None" = None):
        from .local_api import LocalAPI, search_api
        self._api = LocalAPI("", store=store,
                             search_api=search_api(search_api_key, self.BASE_URL))


def definitions(client=None) -> "list[dict[str, Any]]":
    """The tools as `tools/list` gives them, for a program that lists them itself:
    the desktop app does, without starting a server. Of ``client``, whose search may be
    by meaning; without one, by words."""
    from .integrations.claude_agent_sdk import MAX_RESULT_CHARS
    annotations: "dict[str, Any]" = {}
    return [{"name": name, "description": description, "inputSchema": schema,
             "annotations": annotations[name],
             "_meta": {"anthropic/maxResultSizeChars": MAX_RESULT_CHARS}}
            for name, description, schema, _ in _tool_specs(client, annotations=annotations)]


def server(store, search_api_key: "str | None" = None):
    """The store's tools as a server of the installed mcp, 1.x or 2.x: the two
    take their handlers differently."""
    import anyio.to_thread
    from mcp import types
    from mcp.server.lowlevel import Server

    reader = _Reader(store, search_api_key)
    invoke = {name: call for name, _, _, call in _tool_specs(reader)}
    tools = types.ListToolsResult.model_validate({"tools": definitions(reader)})

    async def call(name: str, arguments: "dict[str, Any] | None"):
        if name in invoke:
            content, is_error = await anyio.to_thread.run_sync(invoke[name], arguments or {})
        else:
            content, is_error = [{"type": "text", "text": json.dumps(
                {"error": f"Unknown tool: {name}", "available_tools": list(invoke)})}], True
        return types.CallToolResult.model_validate(
            {"content": content, "isError": is_error})

    about = {"version": sdk_version(), "instructions": AGENT_INSTRUCTIONS}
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


def serve(store, search_api_key: "str | None" = None) -> None:
    """Serves the store on stdin and stdout until stdin closes."""
    import anyio
    from mcp.server.stdio import stdio_server

    async def run():
        made = server(store, search_api_key)
        async with stdio_server() as (read, write):
            await made.run(read, write, made.create_initialization_options())
    anyio.run(run)
