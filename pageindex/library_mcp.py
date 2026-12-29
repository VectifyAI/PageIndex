"""An MCP server over stdio for a collection of a local library: `pageindex mcp`. Its
tools are the ones a local chat has (agent_tools): those that only read, and with
`--manage` the one that deletes. Its prompt is the cloud server's `cited_answer`.

`tools()` gives the same tools and prompt without the server, for a program that serves
them itself: it needs no `mcp` package, nor the `cryptography` that package needs."""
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

    def __init__(self, library, api_key: "str | None" = None):
        from .local_api import LocalAPI, search_api
        self._api = LocalAPI("", library=library,
                             search_api=search_api(api_key, self.BASE_URL))


def definitions(client=None, include_management: bool = False) -> "list[dict[str, Any]]":
    """The tools as `tools/list` gives them, for a program that lists them itself:
    the desktop app does, without starting a server. They are described for the search
    ``client`` has; without one, for Keyword Search."""
    from .integrations.claude_agent_sdk import MAX_RESULT_CHARS
    annotations: "dict[str, Any]" = {}
    return [{"name": name, "description": description, "inputSchema": schema,
             "annotations": annotations[name],
             "_meta": {"anthropic/maxResultSizeChars": MAX_RESULT_CHARS}}
            for name, description, schema, _ in _tool_specs(
                client, include_management, annotations=annotations)]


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


class LibraryTools:
    """The tools and the prompt of a collection of a local library, as `pageindex mcp`
    serves them, in the shapes of MCP's results. Each call runs on the thread it is made
    on, and calls can be made on several threads at once."""

    def __init__(self, reader: _Reader, include_management: bool,
                 collection_id: "str | None"):
        self._invoke = {name: call for name, _, _, call in _tool_specs(
            reader, include_management, collection=collection_id)}
        #: What `initialize` answers with: the server's name, version and instructions.
        self.server_info = {"name": "pageindex", "version": sdk_version()}
        self.instructions = AGENT_INSTRUCTIONS
        #: What `tools/list` and `prompts/list` answer with.
        self.definitions = definitions(reader, include_management)
        self.prompts = [_CITED_ANSWER]

    def call(self, name: str, arguments: "dict[str, Any] | None" = None) -> "dict[str, Any]":
        """What `tools/call` answers with: `content` and `isError`. A tool that fails,
        or that is not one of these, is an error result for the model to read."""
        if name in self._invoke:
            content, is_error = self._invoke[name](arguments or {})
        else:
            content, is_error = [{"type": "text", "text": json.dumps(
                {"error": f"Unknown tool: {name}", "available_tools": list(self._invoke)})}], True
        return {"content": content, "isError": is_error}

    def prompt(self, name: str, arguments: "dict[str, str] | None" = None) -> "dict[str, Any]":
        """What `prompts/get` answers with. A prompt or a format that is not there raises
        PageIndexAPIError."""
        return _prompt(name, arguments)


def tools(library, include_management: bool = False, api_key: "str | None" = None,
          collection: "str | None" = None,
          collection_id: "str | None" = None) -> LibraryTools:
    """The tools of the collection of this name or ID, by default the default one, of
    the library in this folder (as `library_in` or `library_at` gives it), without a
    server. A collection that is not there, or a library with collections but no
    default one when none is named, raises PageIndexAPIError."""
    reader = _Reader(library, api_key)
    if collection is not None:
        collection_id = reader.get_collection_id(collection)
    elif collection_id is not None:
        collection_id = reader.get_collection(collection_id)["id"]
    names = [row["name"] for row in reader.list_collections()["collections"]]
    if collection_id is None and names and None not in reader._api._places():
        raise PageIndexAPIError("This library has no default collection. Name with "
                                f"--collection one of its collections: {', '.join(names)}")
    return LibraryTools(reader, include_management, collection_id)


def server(library, include_management: bool = False, api_key: "str | None" = None,
           collection: "str | None" = None, collection_id: "str | None" = None):
    """The tools of the collection of this name or ID, by default the default one, as
    a server of the installed mcp, 1.x or 2.x: the two take their handlers
    differently."""
    import anyio.to_thread
    from mcp import types
    from mcp.server.lowlevel import Server

    served = tools(library, include_management, api_key, collection, collection_id)
    tools_listed = types.ListToolsResult.model_validate({"tools": served.definitions})
    prompts = types.ListPromptsResult.model_validate({"prompts": served.prompts})

    async def call(name: str, arguments: "dict[str, Any] | None"):
        return types.CallToolResult.model_validate(
            await anyio.to_thread.run_sync(served.call, name, arguments))

    about = {"version": served.server_info["version"], "instructions": served.instructions}
    if hasattr(Server, "call_tool"):  # 1.x
        made = Server("pageindex", **about)

        async def list_v1(_request):
            return types.ServerResult(tools_listed)

        async def call_v1(request):
            return types.ServerResult(
                await call(request.params.name, request.params.arguments))

        async def prompts_v1(_request):
            return types.ServerResult(prompts)

        async def prompt_v1(request):
            return types.ServerResult(types.GetPromptResult.model_validate(
                served.prompt(request.params.name, request.params.arguments)))
        # Not through its decorators, which refuse a wrong argument in words of their own.
        made.request_handlers[types.ListToolsRequest] = list_v1
        made.request_handlers[types.CallToolRequest] = call_v1
        made.request_handlers[types.ListPromptsRequest] = prompts_v1
        made.request_handlers[types.GetPromptRequest] = prompt_v1
        return made

    async def list_v2(_context, _params):
        return tools_listed

    async def call_v2(_context, params):
        return await call(params.name, params.arguments)

    async def prompts_v2(_context, _params):
        return prompts

    async def prompt_v2(_context, params):
        try:
            return types.GetPromptResult.model_validate(
                served.prompt(params.name, params.arguments))
        except PageIndexAPIError as e:  # any other error loses its message
            from mcp import MCPError
            raise MCPError(types.INVALID_PARAMS, str(e)) from None
    return Server("pageindex", on_list_tools=list_v2, on_call_tool=call_v2,
                  on_list_prompts=prompts_v2, on_get_prompt=prompt_v2, **about)


def serve(library, include_management: bool = False, api_key: "str | None" = None,
          collection: "str | None" = None, collection_id: "str | None" = None) -> None:
    """Serves the library in this folder on stdin and stdout until stdin closes."""
    import anyio
    from mcp.server.stdio import stdio_server

    async def run():
        made = server(library, include_management, api_key, collection, collection_id)
        async with stdio_server() as (read, write):
            await made.run(read, write, made.create_initialization_options())
    anyio.run(run)
