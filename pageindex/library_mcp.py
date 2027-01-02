"""An MCP server over stdio for a collection of a local library: `pageindex mcp`. Its
tools are the ones a local chat has (agent_tools): those that only read, and with
`--manage` the one that deletes. Its prompt is the cloud server's `cited_answer`."""
from __future__ import annotations

import json
from typing import Any

from ._version import sdk_version
from .agent_tools import AGENT_INSTRUCTIONS, _tool_specs, fetch_citation_prompt
from .client import PageIndexLocalClient
from .errors import PageIndexAPIError


class _Reader(PageIndexLocalClient):
    """A client to serve a library with, given its folder: without the settings of the models that
    index and answer, whose libraries a server need not load."""

    _keyword_search = "--search keyword"

    def __init__(self, library, api_key: "str | None" = None, search: "str | None" = None):
        from .local_api import LocalAPI, search_api
        self._api = LocalAPI("", library=library,
                             search_api=search_api(api_key, self.BASE_URL), search=search)


def definitions(client=None, include_management: bool = False,
                searches: "tuple[str, ...] | None" = None) -> "list[dict[str, Any]]":
    """The tools as `tools/list` gives them, for a program that lists them itself:
    the desktop app does, without starting a server. They are described for the
    ``searches`` given, such as ("keyword", "relevance"), else those ``client`` has;
    without either, for Keyword Search."""
    from .integrations.claude_agent_sdk import MAX_RESULT_CHARS
    annotations: "dict[str, Any]" = {}
    return [{"name": name, "description": description, "inputSchema": schema,
             "annotations": annotations[name],
             "_meta": {"anthropic/maxResultSizeChars": MAX_RESULT_CHARS}}
            for name, description, schema, _ in _tool_specs(
                client, include_management, annotations=annotations, searches=searches)]


_CITED_ANSWER = {
    "name": "cited_answer",
    "description": (
        "Answer strictly from your PageIndex documents, with an exact page citation "
        "behind every claim. Optional `format`: markdown (default), page or box."),
    "arguments": [{"name": "format", "required": False, "description": (
        "How citations are written: markdown (bracketed reference, default), page "
        "(<cite/> tags) or box (<cite/> tags that also name the part of the page; the "
        "model looks at each page it cites).")}],
}


def _prompt(name: str, arguments: "dict[str, str] | None") -> "dict[str, Any]":
    if name != _CITED_ANSWER["name"]:
        raise PageIndexAPIError(f"Unknown prompt: {name}")
    written = (arguments or {}).get("format") or "markdown"
    if written not in ("markdown", "page", "box"):
        raise PageIndexAPIError(f"format is markdown, page or box, not {written!r}")
    return {"description": _CITED_ANSWER["description"], "messages": [{
        "role": "user",
        "content": {"type": "text", "text": fetch_citation_prompt(None, written)}}]}


def server(library, include_management: bool = False, api_key: "str | None" = None,
           collection: "str | None" = None, collection_id: "str | None" = None,
           search: "str | None" = None):
    """The tools of the collection of this name or ID, by default the default one, as
    a server of the installed mcp, 1.x or 2.x: the two take their handlers
    differently."""
    import anyio.to_thread
    from mcp import types
    from mcp.server.lowlevel import Server

    reader = _Reader(library, api_key, search)
    if collection is not None:
        collection_id = reader.get_collection_id(collection)
    elif collection_id is not None:
        collection_id = reader.get_collection(collection_id)["id"]
    names = [row["name"] for row in reader.list_collections()["collections"]]
    if collection_id is None and names and None not in reader._api._places():
        raise PageIndexAPIError("This library has no default collection. Name with "
                                f"--collection one of its collections: {', '.join(names)}")
    invoke = {name: call for name, _, _, call in _tool_specs(
        reader, include_management, collection=collection_id)}
    tools = types.ListToolsResult.model_validate(
        {"tools": definitions(reader, include_management)})
    prompts = types.ListPromptsResult.model_validate({"prompts": [_CITED_ANSWER]})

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

        async def prompts_v1(_request):
            return types.ServerResult(prompts)

        async def prompt_v1(request):
            return types.ServerResult(types.GetPromptResult.model_validate(
                _prompt(request.params.name, request.params.arguments)))
        # Not through its decorators, which refuse a wrong argument in words of their own.
        made.request_handlers[types.ListToolsRequest] = list_v1
        made.request_handlers[types.CallToolRequest] = call_v1
        made.request_handlers[types.ListPromptsRequest] = prompts_v1
        made.request_handlers[types.GetPromptRequest] = prompt_v1
        return made

    async def list_v2(_context, _params):
        return tools

    async def call_v2(_context, params):
        return await call(params.name, params.arguments)

    async def prompts_v2(_context, _params):
        return prompts

    async def prompt_v2(_context, params):
        try:
            return types.GetPromptResult.model_validate(
                _prompt(params.name, params.arguments))
        except PageIndexAPIError as e:  # any other error loses its message
            from mcp import MCPError
            raise MCPError(types.INVALID_PARAMS, str(e)) from None
    return Server("pageindex", on_list_tools=list_v2, on_call_tool=call_v2,
                  on_list_prompts=prompts_v2, on_get_prompt=prompt_v2, **about)


def serve(library, include_management: bool = False, api_key: "str | None" = None,
          collection: "str | None" = None, collection_id: "str | None" = None,
          search: "str | None" = None) -> None:
    """Serves the library in this folder on stdin and stdout until stdin closes."""
    import anyio
    from mcp.server.stdio import stdio_server

    async def run():
        made = server(library, include_management, api_key, collection, collection_id, search)
        async with stdio_server() as (read, write):
            await made.run(read, write, made.create_initialization_options())
    anyio.run(run)
