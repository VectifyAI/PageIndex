"""OpenAI Agents SDK adapter for the Agent(tools=...) slot.

Cloud clients default to the live read tool set via the MCP bridge; pass
hosted=True to use a single HostedMCPTool instead (the model connects to
the PageIndex cloud MCP server from OpenAI's side — the read-only
``?tools=read`` endpoint by default). Local clients get the in-process
tools.

Either way the tool set reaches the framework as an MCP server (an
in-process one over the bridge or the local store), and the FunctionTools
are the framework's own conversion of it: the schema goes to the model
verbatim, and tool results reach it in the framework's shapes (text as
text, images as images, except on its OpenAIChatCompletionsModel, which
keeps only text). The SDK carries MCP types and renders nothing.
"""
from __future__ import annotations

import asyncio

from ..errors import _pageindex_cause

_NO_PICTURE = {"type": "text", "text": (
    "(Picture left out: this model takes no pictures. Go by the page's text, and "
    "say so where it may be incomplete.)")}


def _tool_failure(ctx, error):
    """The framework's tool-failure formatter, narrowed: a PageIndex failure
    the invoker re-raised (auth, limits, post-retry transport) escapes the run
    instead of becoming model-visible text; anything else keeps the
    framework default."""
    from agents.tool import default_tool_error_function
    if _pageindex_cause(error) is not None:
        raise error
    return default_tool_error_function(ctx, error)


def build_mcp_server(client, include_management: bool = False, doc_ids=None,
                     collection=None, seen=None, pictures: bool = True):
    """The tool set as an in-process MCP server for the Agents SDK. ``pictures`` is
    false for a model not known to take them. A line then stands for each picture of a
    local document. On the cloud read_pages() gives text unless asked for pictures, and
    those are passed on: many models that take pictures are not known to."""
    from agents.mcp import MCPServer
    from mcp import types as mcp_types
    from ..agent_tools import _tool_specs

    cloud = bool(getattr(client, "api_key", None))
    specs = _tool_specs(client, include_management, doc_ids, collection=collection,
                        seen=seen if cloud or pictures else None)

    class _ToolServer(MCPServer):
        def __init__(self):
            super().__init__(failure_error_function=_tool_failure)
            self.tools = [mcp_types.Tool(name=name, description=description,
                                         inputSchema=schema)
                          for name, description, schema, _ in specs]
            self._invoke = {name: invoke for name, _, _, invoke in specs}

        @property
        def name(self) -> str:
            return "pageindex"

        async def connect(self):
            pass

        async def cleanup(self):
            pass

        async def list_tools(self, run_context=None, agent=None):
            return self.tools

        async def call_tool(self, tool_name: str, arguments, meta=None):
            arguments = arguments or {}
            if cloud and not pictures and tool_name == "read_pages":
                arguments = {"mode": "text", **arguments}
            blocks, is_error = await asyncio.to_thread(self._invoke[tool_name], arguments)
            if not cloud and not pictures:
                blocks = [_NO_PICTURE if block.get("type") == "image" else block
                          for block in blocks]
            return mcp_types.CallToolResult.model_validate(
                {"content": blocks, "isError": is_error})

        async def list_prompts(self):
            return mcp_types.ListPromptsResult(prompts=[])

        async def get_prompt(self, name: str, arguments=None):
            raise ValueError(f"No prompt named {name!r}")

    return _ToolServer()


def build_openai_tools(client, include_management: bool = False,
                       hosted: bool = False, doc_ids=None,
                       collection=None, seen=None, pictures: bool = True) -> list:
    from agents import HostedMCPTool
    from agents.mcp import MCPUtil
    if getattr(client, "api_key", None) and hosted:
        # include_management picks the endpoint — the URL itself is the
        # gate (?tools=read serves only readOnlyHint-annotated tools), so
        # nothing needs the Responses API approval flow.
        suffix = "" if include_management else "?tools=read"
        return [HostedMCPTool(tool_config={
            "type": "mcp",
            "server_label": "pageindex",
            "server_url": f"{client.BASE_URL}/mcp{suffix}",
            "headers": {"Authorization": f"Bearer {client.api_key}"},
            "require_approval": "never",
        })]

    server = build_mcp_server(client, include_management, doc_ids, collection,
                              seen, pictures)
    return [MCPUtil.to_function_tool(tool, server, False)
            for tool in server.tools]
