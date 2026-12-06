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


def _deep_tree():
    return [{
        "title": "Root", "node_id": "0000", "start_index": 1, "end_index": 20,
        "nodes": [
            {"title": "Concurrent Execution", "node_id": "0001",
             "start_index": 10, "end_index": 20, "nodes": [
                 {"title": "asyncio", "node_id": "0002",
                  "start_index": 12, "end_index": 18, "nodes": [
                      {"title": "Queues", "node_id": "0003",
                       "start_index": 14, "end_index": 15},
                  ]},
                 {"title": "threading", "node_id": "0004",
                  "start_index": 19, "end_index": 20},
             ]},
            {"title": "JSON", "node_id": "0005", "start_index": 5, "end_index": 6},
        ],
    }]


def test_clip_structure_default_is_chapter_titles_only():
    import mcp_server
    clipped = mcp_server.clip_structure(_deep_tree(), max_depth=0)
    assert [n["title"] for n in clipped] == ["Root"]
    assert clipped[0]["child_count"] == 2
    assert "nodes" not in clipped[0]


def test_outline_query_keeps_asyncio_branch():
    import mcp_server
    outline = mcp_server.outline_structure(
        _deep_tree(), query="asyncio queue", max_depth=2)
    titles = json.dumps(outline["structure"])
    assert "asyncio" in titles
    assert "Queues" in titles
    assert "JSON" not in titles
    assert "threading" not in titles


def test_title_matches_queue_skips_kqueue_and_handler():
    import mcp_server
    assert mcp_server.title_matches("Queues", ["queue"])
    assert mcp_server.title_matches("queue", ["queue"])
    assert not mcp_server.title_matches("kqueue", ["queue"])
    assert not mcp_server.title_matches(
        "logging.handlers.QueueHandler", ["queue"])
    assert mcp_server.title_matches("asyncio", ["asyncio"])


def test_mcp_list_folders_default_omits_document_ids(
        client, store_path, monkeypatch, tmp_path):
    seed(store_path, "pi-py", "ImmediatePythonclass.pdf")
    catalog = {
        "folders": {"Programming": ["pi-py"], "Religion": ["pi-rel"]},
        "counts": {"Programming": 1, "Religion": 1},
    }
    import mcp_server
    monkeypatch.setattr(mcp_server, "_client", client)
    monkeypatch.setattr(mcp_server, "_folder_data", catalog)
    default = json.loads(mcp_server.list_folders())
    assert "documents" not in default
    assert "pi-py" not in json.dumps(default)
    assert default["folder_names"] == ["Programming", "Religion"]
    one = json.loads(mcp_server.list_folders("Programming"))
    assert one["folder"] == "Programming"
    assert one["documents"][0]["id"] == "pi-py"
    assert one["documents"][0]["name"] == "ImmediatePythonclass.pdf"


def test_search_hits_include_matching_sections(
        client, store_path, monkeypatch):
    seed(store_path, "pi-lib", "Python-3.13-library.pdf",
         tree=_deep_tree(),
         pages=[{"page_index": i, "markdown": f"p{i}"} for i in range(1, 21)])
    import mcp_server
    monkeypatch.setattr(mcp_server, "_client", client)
    hits = mcp_server.search_hits("asyncio queue", folder="all")
    assert "error" not in hits
    assert hits["results"][0]["id"] == "pi-lib"
    titles = [row["title"] for row in hits["results"][0]["sections"]]
    assert "asyncio" in titles
    assert "Queues" in titles
    assert "hint" in hits


def test_mcp_get_document_structure_does_not_dump_full_tree(
        client, store_path, monkeypatch):
    seed(store_path, "pi-lib", "Python-3.13-library.pdf",
         tree=_deep_tree(),
         pages=[{"page_index": i, "markdown": f"p{i}"} for i in range(1, 21)])
    import mcp_server
    monkeypatch.setattr(mcp_server, "_client", client)
    payload = json.loads(mcp_server.get_document_structure("pi-lib"))
    assert payload["doc_id"] == "pi-lib"
    assert payload["max_depth"] == 0
    root = payload["structure"][0]
    assert root["title"] == "Root"
    assert root["child_count"] == 2
    assert "nodes" not in root
    zoom = json.loads(mcp_server.get_document_structure(
        "pi-lib", node_id="0001", max_depth=1))
    titles = [n["title"] for n in zoom["structure"][0]["nodes"]]
    assert titles == ["asyncio", "threading"]
    queried = json.loads(mcp_server.get_document_structure(
        "pi-lib", query="asyncio"))
    blob = json.dumps(queried["structure"])
    assert "asyncio" in blob
    assert "JSON" not in blob


def test_rank_small_folder_does_not_load_every_pages_json(
        client, store_path, monkeypatch):
    """Critical #3: folder <= restage window must not materialize every OCR."""
    from pageindex import local_rank

    # Cheap-score bait in titles so only the top restage window needs pages.
    for i in range(12):
        seed(store_path, f"pi-{i:02d}", f"Doc-{i}.pdf",
             description=f"document {i}",
             tree=[{"title": "TopicAlpha" if i < 3 else f"Other{i}",
                    "node_id": "0000", "start_index": 1, "end_index": 1,
                    "summary": "s", "nodes": []}],
             pages=[{"page_index": 1,
                     "markdown": "uniquebodytoken" if i == 0 else f"pad{i}"}])
    docs = client.list_documents(limit=20)["documents"]
    assert len(docs) == 12

    loaded = []
    real_get_pages = client._api._store.get_pages

    def tracking_get_pages(doc_id):
        loaded.append(doc_id)
        return real_get_pages(doc_id)

    monkeypatch.setattr(client._api._store, "get_pages", tracking_get_pages)
    local_rank.clear_cache()
    page, total = rank_documents(client, "TopicAlpha", docs, limit=5)
    assert total == 12
    assert page[0]["id"] in {"pi-00", "pi-01", "pi-02"}
    # Only the restage window may touch pages.json — never all 12.
    assert len(loaded) <= local_rank._PAGE_RESTAGE
    assert len(loaded) < len(docs)


def test_mcp_get_page_content_requires_pages(client, store_path, monkeypatch):
    seed(store_path, "pi-py", "ImmediatePythonclass.pdf",
         pages=[{"page_index": 1, "markdown": "hello"},
                {"page_index": 2, "markdown": "world"}])
    import mcp_server
    monkeypatch.setattr(mcp_server, "_client", client)
    missing = json.loads(mcp_server.get_page_content("pi-py", pages=""))
    assert "error" in missing
    wide = json.loads(mcp_server.get_page_content(
        "pi-py", pages="1-100"))
    assert "error" in wide
    ok = json.loads(mcp_server.get_page_content("pi-py", pages="1-2"))
    assert isinstance(ok, list)
    assert len(ok) == 2
    assert ok[0]["page_index"] == 1


def test_mcp_host_loopback_helper_and_default():
    import mcp_server
    assert mcp_server._is_loopback("127.0.0.1")
    assert mcp_server._is_loopback("localhost")
    assert mcp_server._is_loopback("::1")
    assert not mcp_server._is_loopback("0.0.0.0")
    assert not mcp_server._is_loopback("192.168.1.114")
    # Source default (env may override in a live shell).
    assert 'os.environ.get("PAGEINDEX_HOST", "127.0.0.1")' in open(
        mcp_server.__file__, encoding="utf-8").read()
