import json

import pytest

from pageindex.client import PageIndexClient
from pageindex.utils import default_summary_reasoning_effort, llm_completion, summary_effort_ladder


def test_flash_uses_server_default_thinking(monkeypatch):
    monkeypatch.setattr("litellm.get_model_info", lambda model: {})
    assert default_summary_reasoning_effort("minimax/MiniMax-M3.1-Flash") is None
    assert default_summary_reasoning_effort("litellm/minimax/MiniMax-M3.1-Flash") is None


@pytest.mark.parametrize("model", ["MiniMax-M4", "minimax/MiniMax-M4", "litellm/openai/MiniMax-M4"])
def test_m4_summary_starts_at_low_without_probing_invalid_levels(model):
    assert default_summary_reasoning_effort(model) == "low"
    assert [rung["reasoning_effort"] for rung in summary_effort_ladder(model)] == ["low"]


def test_m3_omits_ignored_effort_field(monkeypatch):
    monkeypatch.setattr("litellm.get_model_info", lambda model: {})
    assert default_summary_reasoning_effort("minimax/MiniMax-M3") is None


def test_openai_compatible_wire_request(monkeypatch):
    captured = {}

    def fake_completion(**kwargs):
        captured.update(kwargs)
        return type("Response", (), {
            "choices": [type("Choice", (), {
                "message": type("Message", (), {"content": "ok"})(),
                "finish_reason": "stop",
            })()],
        })()

    monkeypatch.setattr("litellm.completion", fake_completion)
    token = __import__("pageindex.utils", fromlist=["_llm_backend"])._llm_backend.set({
        "api_key": "test-key",
        "api_base": "https://api.minimax.io/v1",
    })
    try:
        assert llm_completion("minimax/MiniMax-M3.1-Flash", "hello") == "ok"
    finally:
        __import__("pageindex.utils", fromlist=["_llm_backend"])._llm_backend.reset(token)
    assert captured["model"] == "minimax/MiniMax-M3.1-Flash"
    assert captured["messages"] == [{"role": "user", "content": "hello"}]
    assert captured["api_base"] == "https://api.minimax.io/v1"
    assert "reasoning_effort" not in captured


def test_client_preserves_model_and_backend_configuration(tmp_path):
    client = PageIndexClient(
        mode="local",
        index={
            "model": "minimax/MiniMax-M3.1-Flash",
            "summary_model": "minimax/MiniMax-M3.1-Flash",
            "backend": {
                "api_key": "test-key",
                "api_base": "https://api.minimax.io/v1",
            },
            "storage_path": str(tmp_path),
        },
        chat={
            "model": "minimax/MiniMax-M3",
            "backend": {
                "api_key": "test-key",
                "api_base": "https://api.minimax.io/v1",
            },
        },
    )
    assert client.model == "minimax/MiniMax-M3.1-Flash"
    assert client.summary_model == "minimax/MiniMax-M3.1-Flash"
    assert client.chat_model == "minimax/MiniMax-M3"
    assert client._api._index_backend["api_base"] == "https://api.minimax.io/v1"


@pytest.mark.parametrize(
    ("model", "base_url"),
    [
        ("minimax/MiniMax-M3.1-Flash", "https://api.minimax.io/v1"),
        ("minimax/MiniMax-M3", "https://api.minimaxi.com/v1"),
        ("minimax/MiniMax-M4", "https://api.minimax.io/v1"),
        ("openai/MiniMax-M4", "https://api.minimax.cn/v1"),
    ],
)
def test_litellm_endpoint_urls_offline(monkeypatch, model, base_url):
    from pageindex.utils import _llm_backend

    pytest.importorskip("litellm")
    httpx = pytest.importorskip("httpx")
    captured = []

    def fake_send(_client, request, *args, **kwargs):
        captured.append({"url": str(request.url), "body": json.loads(request.content)})
        payload = {
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "created": 0,
            "model": model.rsplit("/", 1)[-1],
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "ok"},
                "finish_reason": "stop",
            }],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }
        return httpx.Response(200, json=payload, request=request)

    monkeypatch.setattr(httpx.Client, "send", fake_send)
    backend = {"api_base": base_url, "api_key": "test-key"}
    if model.endswith("/MiniMax-M4"):
        backend.update(summary_effort_ladder(model)[0])
    token = _llm_backend.set(backend)
    try:
        assert llm_completion(model, "hello") == "ok"
    finally:
        _llm_backend.reset(token)
    assert captured[0]["url"] == base_url + "/chat/completions"
    assert captured[0]["body"]["model"] == model.rsplit("/", 1)[-1]
    if model.endswith("/MiniMax-M4"):
        assert captured[0]["body"]["reasoning_effort"] == "low"
    else:
        assert "reasoning_effort" not in captured[0]["body"]
