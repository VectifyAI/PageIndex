---
name: pageindex-agent-tools
description: Give your own agent PageIndex's document tools and instructions, for the OpenAI Agents SDK, the Anthropic SDK, the Claude Agent SDK, or plain Python functions, over locally indexed or PageIndex Cloud documents.
---

# PageIndex tools for your agent

With this route your agent keeps its own model, so the client needs no `chat=`. The tools follow the PageIndex cloud MCP tool contract: `browse_documents`, `get_document`, `get_document_structure`, `get_page_content`, plus `remove_document` when management is enabled.

```python
from pageindex import PageIndexClient

client = PageIndexClient(index="gpt-6-luna")
doc_id = client.submit_document("report.pdf")["doc_id"]

instructions = client.agent_instructions()
messages = [
    {"role": "user", "content": client.document_context(doc_id)},  # one ID or a list
    {"role": "user", "content": "What are the auditor's main concerns?"},
]
```

Leave out the first message to let the agent look across every indexed document. The context guides the agent; it does not lock it to those documents.

## OpenAI Agents SDK

```python
from agents import Agent, Runner

agent = Agent(name="PageIndex", instructions=instructions,
              tools=client.as_openai_tools(), model="gpt-6.2-sol")
result = Runner.run_sync(agent, messages)
print(result.final_output)
```

## Anthropic SDK

Install `pip install -U "pageindex[anthropic]"`.

```python
import anthropic

runner = anthropic.Anthropic().beta.messages.tool_runner(
    model="claude-opus-5-5", max_tokens=16000,
    system=instructions, tools=client.as_anthropic_tools(),  # asynchronous=True for AsyncAnthropic
    messages=messages,
)
final = runner.until_done()
print("".join(b.text for b in final.content if b.type == "text"))
```

## Claude Agent SDK

Install `pip install -U "pageindex[claude]"`. `as_claude_mcp()` returns an in-process MCP server for the SDK's `mcp_servers` slot.

```python
from claude_agent_sdk import ClaudeAgentOptions, ResultMessage, query

options = ClaudeAgentOptions(
    model="claude-opus-5-5",
    system_prompt=instructions,
    mcp_servers={"pageindex": client.as_claude_mcp()},
    allowed_tools=["mcp__pageindex"],
)
```

## Other frameworks

`client.agent_tools()` returns plain Python functions for LangChain, PydanticAI or any other framework. Each takes JSON arguments and returns a JSON string.

## More options

- One-call setup: `Agent(**client.openai_agent_config(model=...))`, `client.anthropic_runner_config(model=...)`, `ClaudeAgentOptions(**client.claude_agent_config(model=...))`.
- Citations: `instructions = client.agent_instructions() + "\n\n" + client.citation_prompt()`; read the tags back with `client.resolve_citations()`.
- Document management: the tools are read-only by default. Pass `include_management=True` to `agent_instructions()` and the tool method to also allow deleting documents.
- Cloud folders and collections: `client.folder_context(folder_id)` and `client.collection_context(collection_id)`.
