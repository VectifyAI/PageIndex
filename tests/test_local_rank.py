"""Local BM25 ranker and MCP search_hits (no LLM)."""
import json

import pytest

from pageindex import PageIndexLocalClient
from pageindex.agent_tools import call_tool
from pageindex.local_rank import rank_documents, tokenize
from pageindex.local_store import DocStore


def seed(storage_path, doc_id, name, *, description="A test document",
         tree=None, pages=None, created_at="2026-08-01T10:00:00.123000"):
    pages = pages if pages is not None else [
        {"page_index": 1, "markdown": "Page one"},
    ]
    tree = tree if tree is not None else [{
        "title": "Doc", "node_id": "0000", "start_index": 1, "end_index": 1,
        "summary": "root", "nodes": [],
    }]
    meta = {
        "id": doc_id, "name": name, "description": description,
        "status": "completed", "createdAt": created_at,
        "pageNum": len(pages), "folderId": None, "metadata": None,
        "mode": "standard",
    }
    DocStore(storage_path).save_document(doc_id, meta, tree, pages)
    return meta


@pytest.fixture
def store_path(tmp_path):
    return str(tmp_path / "store")


@pytest.fixture
def client(store_path):
    return PageIndexLocalClient(storage_path=store_path)


def test_tokenize_splits_camelcase_and_drops_stops():
    tokens = tokenize("ImmediatePythonclass.pdf")
    assert "immediate" in tokens
    assert "pythonclass" in tokens
    assert "the" not in tokenize("the python book")


def test_rank_prefers_python_course_over_iot(client, store_path):
    seed(store_path, "pi-iot", "Programming-The-Internet-of-Things.pdf",
         description="Programming the Internet of Things",
         tree=[{"title": "MQTT", "node_id": "0000", "start_index": 1,
                "end_index": 1, "summary": "broker", "nodes": [
                    {"title": "CoAP", "node_id": "0001", "start_index": 1,
                     "end_index": 1, "summary": "observe"}]}],
         pages=[{"page_index": 1, "markdown": "MQTT and CoAP on constrained devices"}])
    seed(store_path, "pi-py", "ImmediatePythonclass.pdf",
         description="Classroom etiquette for in-person learning",
         tree=[{"title": "Network Programming", "node_id": "0000",
                "start_index": 1, "end_index": 1,
                "summary": "queues JSON HTTP", "nodes": [
                    {"title": "JSON serialization", "node_id": "0001",
                     "start_index": 1, "end_index": 1,
                     "summary": "json dumps"}]}],
         pages=[{"page_index": 1,
                 "markdown": "asyncio queue json.dumps aiohttp scraper"}])
    docs = client.list_documents(limit=10)["documents"]
    page, total = rank_documents(
        client, "async python scraper queues json aiohttp", docs)
    assert total == 2
    assert page[0]["id"] == "pi-py"
    assert page[0]["relevance"] == 1.0
    assert page[1]["id"] == "pi-iot"
    assert page[1]["relevance"] < page[0]["relevance"]


def test_filename_substring_finds_python_without_description(client, store_path):
    seed(store_path, "pi-py", "ImmediatePythonclass.pdf",
         description="Classroom etiquette")
    seed(store_path, "pi-other", "Field-Manual.pdf",
         description="Radio procedures")
    docs = client.list_documents(limit=10)["documents"]
    page, _ = rank_documents(client, "python", docs)
    assert page[0]["id"] == "pi-py"


def test_mcp_search_hits_scopes_folder(client, store_path, monkeypatch, tmp_path):
    seed(store_path, "pi-py", "ImmediatePythonclass.pdf",
         description="Classroom etiquette",
         pages=[{"page_index": 1, "markdown": "python queues json"}])
    seed(store_path, "pi-rel", "Enoch.pdf",
         description="Apocrypha")
    catalog = tmp_path / "folders.json"
    catalog.write_text(json.dumps({
        "folders": {"Programming": ["pi-py"], "Religion": ["pi-rel"]},
        "counts": {"Programming": 1, "Religion": 1},
    }), encoding="utf-8")
    import mcp_server
    monkeypatch.setattr(mcp_server, "_client", client)
    monkeypatch.setattr(mcp_server, "_folder_data", json.loads(
        catalog.read_text(encoding="utf-8")))
    hits = mcp_server.search_hits("python queues", folder="Programming")
    assert "error" not in hits
    assert hits["results"][0]["id"] == "pi-py"
    unknown = mcp_server.search_hits("python", folder="NoSuch")
    assert unknown["error"].startswith("unknown folder")


def test_browse_relevance_respects_doc_id_scope(client, store_path):
    seed(store_path, "pi-py", "ImmediatePythonclass.pdf",
         pages=[{"page_index": 1, "markdown": "python asyncio"}])
    seed(store_path, "pi-other", "Other.pdf",
         pages=[{"page_index": 1, "markdown": "python asyncio queues json"}])
    text, is_error = call_tool(
        client, "browse_documents",
        {"sort": "relevance", "query": "python asyncio"},
        doc_ids=["pi-py"])
    payload = json.loads(text)
    assert not is_error
    assert [doc["id"] for doc in payload["documents"]] == ["pi-py"]


def test_mcp_get_client_turns_thinking_off(monkeypatch, tmp_path):
    import mcp_server
    monkeypatch.setattr(mcp_server, "_client", None)
    monkeypatch.setattr(mcp_server, "STORAGE_PATH", str(tmp_path / "store"))
    monkeypatch.setattr(mcp_server, "LLM_KEY", "test-key")
    built = mcp_server.get_client()
    off = {"chat_template_kwargs": {"enable_thinking": False}}
    assert built.chat_backend["reasoning_effort"] == "none"
    assert built.chat_backend["extra_body"] == off
    assert built._api._index_backend["reasoning_effort"] == "none"
    assert built._api._index_backend["extra_body"] == off


def test_mcp_chat_turns_thinking_off(client, store_path, monkeypatch, tmp_path):
    seed(store_path, "pi-py", "ImmediatePythonclass.pdf",
         description="Classroom etiquette",
         pages=[{"page_index": 1, "markdown": "python queues json"}])
    catalog = tmp_path / "folders.json"
    catalog.write_text(json.dumps({
        "folders": {"Programming": ["pi-py"]},
        "counts": {"Programming": 1},
    }), encoding="utf-8")
    import mcp_server
    captured = {}

    def fake_chat(*args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        return "grounded"

    monkeypatch.setattr(mcp_server, "_client", client)
    monkeypatch.setattr(client, "chat", fake_chat)
    monkeypatch.setattr(mcp_server, "_folder_data", json.loads(
        catalog.read_text(encoding="utf-8")))
    payload = json.loads(mcp_server.chat("python queues", folder="Programming"))
    assert payload["answer"] == "grounded"
    assert captured["kwargs"]["reasoning_effort"] == "none"
    assert captured["kwargs"]["extra_body"] == mcp_server.THINKING_OFF_BODY
    assert captured["kwargs"]["extra_body"]["chat_template_kwargs"][
        "enable_thinking"] is False
    assert captured["kwargs"]["doc_id"] == ["pi-py"]
