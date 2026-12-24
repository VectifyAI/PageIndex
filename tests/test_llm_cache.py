"""Tests for the on-disk SHA-256 (model, prompt) LLM cache."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from pageindex import utils
from pageindex.llm_cache import (
    DiskCache,
    _llm_cache,
    cache_key,
    file_sha256,
    get_active_cache,
)
from pageindex.local_store import DocStore


def _fake_response(content: str):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content), finish_reason="stop")],
        usage=None,
    )


def test_cache_key_is_sha256_of_model_and_prompt():
    k1 = cache_key("gpt-4o", "hello")
    k2 = cache_key("gpt-4o", "hello")
    assert len(k1) == 64
    assert k1 == k2
    assert k1 != cache_key("gpt-4o-mini", "hello")
    assert k1 != cache_key("gpt-4o", "hello!")
    # No boundary collision between model and prompt
    assert cache_key("a", "bc") != cache_key("ab", "c")


def test_disk_cache_roundtrip_and_guards(tmp_path):
    cache = DiskCache(tmp_path / "cache")
    assert cache.get("m", "p") is None

    cache.set("m", "p", "")
    assert cache.get("m", "p") is None

    cache.set("m", "p", "summary text")
    assert cache.get("m", "p") == "summary text"
    assert cache.get("other", "p") is None

    # Corrupt entry is treated as a miss
    key = cache_key("m", "p")
    entry = tmp_path / "cache" / key[:2] / f"{key}.json"
    entry.write_text("{not json", encoding="utf-8")
    assert cache.get("m", "p") is None


def test_llm_acompletion_uses_disk_cache(tmp_path, monkeypatch):
    calls = []

    async def fake_acompletion(**kwargs):
        calls.append(kwargs)
        return _fake_response("cached summary")

    import litellm
    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    monkeypatch.setenv("PAGEINDEX_CACHE_DIR", str(tmp_path / "llm_cache"))
    monkeypatch.delenv("PAGEINDEX_CACHE", raising=False)

    first = asyncio.run(utils.llm_acompletion("openai/gpt-4o", "summarize me"))
    second = asyncio.run(utils.llm_acompletion("openai/gpt-4o", "summarize me"))
    third = asyncio.run(utils.llm_acompletion("openai/gpt-4o-mini", "summarize me"))

    assert first == second == third == "cached summary"
    assert len(calls) == 2  # second call was a cache hit


def test_llm_acompletion_cache_disabled_by_env(tmp_path, monkeypatch):
    calls = []

    async def fake_acompletion(**kwargs):
        calls.append(kwargs)
        return _fake_response("fresh")

    import litellm
    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    monkeypatch.setenv("PAGEINDEX_CACHE_DIR", str(tmp_path / "llm_cache"))
    monkeypatch.setenv("PAGEINDEX_CACHE", "0")

    assert get_active_cache() is None
    asyncio.run(utils.llm_acompletion("openai/gpt-4o", "p"))
    asyncio.run(utils.llm_acompletion("openai/gpt-4o", "p"))
    assert len(calls) == 2


def test_llm_completion_caches_plain_calls_only(tmp_path, monkeypatch):
    calls = []

    def fake_completion(**kwargs):
        calls.append(kwargs)
        return _fake_response("plain reply")

    import litellm
    monkeypatch.setattr(litellm, "completion", fake_completion)
    token = _llm_cache.set(DiskCache(tmp_path / "llm_cache"))
    try:
        assert utils.llm_completion("openai/gpt-4o", "hi") == "plain reply"
        assert utils.llm_completion("openai/gpt-4o", "hi") == "plain reply"
        assert len(calls) == 1

        # chat_history and return_finish_reason bypass the cache
        utils.llm_completion("openai/gpt-4o", "hi", chat_history=[{"role": "user", "content": "x"}])
        reply, reason = utils.llm_completion("openai/gpt-4o", "hi", return_finish_reason=True)
        assert reply == "plain reply"
        assert reason == "finished"
        assert len(calls) == 3
    finally:
        _llm_cache.reset(token)


def test_doc_store_find_by_file_hash(tmp_path):
    pdf = tmp_path / "sample.pdf"
    pdf.write_bytes(b"%PDF-1.4 fake content")
    digest = file_sha256(pdf)

    store = DocStore(str(tmp_path / "store"))
    assert store.find_by_file_hash(digest) is None

    meta = {
        "id": "pi-abc",
        "name": "sample.pdf",
        "description": None,
        "status": "completed",
        "createdAt": "2026-01-01T00:00:00",
        "pageNum": 1,
        "folderId": None,
        "metadata": None,
        "mode": "flash",
        "fileHash": digest,
    }
    store.save_document("pi-abc", meta, [], [{"page_index": 1, "markdown": "hi"}])

    found = store.find_by_file_hash(digest)
    assert found is not None
    assert found["id"] == "pi-abc"
    assert store.find_by_file_hash("0" * 64) is None
