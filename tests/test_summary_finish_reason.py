"""Node summaries must not store a provider's truncated JSON response."""

import asyncio
from types import SimpleNamespace

import litellm
import pytest

import pageindex.utils as utils


@pytest.mark.parametrize("finish_reason, reply, expected", [
    ("length", '{"summary": "truncated', "A; B"),
    ("stop", '{"summary": "complete"}', "complete"),
    ("stop", "plain summary", "plain summary"),
])
def test_parent_summary_uses_fallback_only_for_length_stop(monkeypatch, finish_reason, reply, expected):
    async def complete(**kwargs):
        prompt = kwargs["messages"][0]["content"]
        parent = "Section Title" in prompt
        return SimpleNamespace(choices=[SimpleNamespace(
            finish_reason=finish_reason if parent else "stop",
            message=SimpleNamespace(content=reply if parent else '{"summary": "leaf"}'),
        )])

    monkeypatch.setattr(litellm, "acompletion", complete)
    pages = [("alpha " * 300, 0), ("beta " * 300, 0)]
    nodes = [{"title": "R", "start_index": 1, "end_index": 2, "nodes": [
        {"title": "A", "start_index": 1, "end_index": 1},
        {"title": "B", "start_index": 2, "end_index": 2},
    ]}]

    out = asyncio.run(utils.summarize_tree(nodes, pages, model="gpt-4o-mini", small_node_tokens=0))

    assert [node["summary"] for node in utils._subtree(out)] == [expected, "leaf", "leaf"]


def test_async_completion_outside_summary_returns_partial_content(monkeypatch):
    async def complete(**kwargs):
        return SimpleNamespace(choices=[SimpleNamespace(
            finish_reason="length", message=SimpleNamespace(content="partial"),
        )])

    monkeypatch.setattr(litellm, "acompletion", complete)

    assert asyncio.run(utils.llm_acompletion("gpt-4o-mini", "prompt")) == "partial"
