"""Local BM25 ranker and MCP search_hits (no LLM)."""
import json
import os
import threading
import time
from collections import Counter
from pathlib import Path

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


def test_rank_drops_non_matches_before_limit(client, store_path):
    """Relevance <= 0 does not pad limit, and total counts matches only."""
    seed(store_path, "pi-hit", "Python-Manual.pdf",
         description="The Python Library Reference",
         created_at="2026-08-01T10:00:00.123000")
    for i in range(4):
        seed(store_path, f"pi-miss-{i}", f"Other-{i}.pdf",
             description="Unrelated field notes",
             created_at=f"2026-12-0{i+1}T10:00:00.123000")
    docs = client.list_documents(limit=10)["documents"]
    assert len(docs) == 5
    page, total = rank_documents(client, "python", docs, limit=10)
    assert total == 1
    assert [row["id"] for row in page] == ["pi-hit"]
    assert page[0]["relevance"] > 0
    assert rank_documents(client, "", docs, limit=10) == ([], 0)
    later, later_total = rank_documents(client, "python", docs, offset=1, limit=10)
    assert later == []
    assert later_total == 1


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
    assert [row["id"] for row in page] == ["pi-py"]
    assert total == 1
    assert page[0]["relevance"] == 1.0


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
    monkeypatch.setattr(mcp_server, "FOLDERS_PATH", str(catalog))
    monkeypatch.setattr(mcp_server, "_folder_data", None)
    monkeypatch.setattr(mcp_server, "_folder_mtime", None)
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


def test_mcp_get_client_leaves_reasoning_to_server(monkeypatch, tmp_path):
    import mcp_server
    monkeypatch.setattr(mcp_server, "_client", None)
    monkeypatch.setattr(mcp_server, "STORAGE_PATH", str(tmp_path / "store"))
    monkeypatch.setattr(mcp_server, "LLM_KEY", "test-key")
    built = mcp_server.get_client()
    assert "reasoning_effort" not in built.chat_backend
    assert "extra_body" not in built.chat_backend
    assert "reasoning_effort" not in built._api._index_backend
    assert "extra_body" not in built._api._index_backend


def test_mcp_chat_sends_no_reasoning_override(client, store_path, monkeypatch, tmp_path):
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
    monkeypatch.setattr(mcp_server, "FOLDERS_PATH", str(catalog))
    monkeypatch.setattr(mcp_server, "_folder_data", None)
    monkeypatch.setattr(mcp_server, "_folder_mtime", None)
    payload = json.loads(mcp_server.chat("python queues", folder="Programming"))
    assert payload["answer"] == "grounded"
    assert "reasoning_effort" not in captured["kwargs"]
    assert "extra_body" not in captured["kwargs"]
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


def test_compound_token_matches_joined_heading_words():
    """taskgroup hits Task Groups and does not become a BM25 query of group."""
    import mcp_server
    from pageindex.local_rank import tokenize_query
    assert tokenize_query("asyncio.TaskGroup") == ["asyncio", "taskgroup"]
    assert "group" not in tokenize_query("asyncio.TaskGroup")
    assert "task" not in tokenize_query("asyncio.TaskGroup")
    assert mcp_server._title_terms("asyncio.TaskGroup") == ["asyncio", "taskgroup"]
    assert mcp_server.title_matches("Task Groups", ["taskgroup"])
    assert mcp_server.title_matches("Terminating a Task Group", ["taskgroup"])
    assert mcp_server.title_matches("asyncio — Asynchronous I/O", ["asyncio"])
    assert not mcp_server.title_matches("Group roles", ["taskgroup"])
    assert not mcp_server.title_matches("kqueue", ["queue"])
    tree = [
        {"title": "Group roles", "node_id": "0002", "start_index": 1,
         "end_index": 2, "nodes": []},
        {"title": "asyncio — Asynchronous I/O", "node_id": "0000",
         "start_index": 1091, "end_index": 1191, "nodes": [
             {"title": "Task Groups", "node_id": "0001",
              "start_index": 1099, "end_index": 1101, "nodes": []},
         ]},
    ]
    titles = [row["title"] for row in
              mcp_server.matching_sections(tree, "asyncio.TaskGroup")]
    assert "Task Groups" in titles
    assert "asyncio — Asynchronous I/O" in titles
    assert "Group roles" not in titles


def test_title_matches_queue_skips_kqueue_and_handler():
    import mcp_server
    assert mcp_server.title_matches("Queues", ["queue"])
    assert mcp_server.title_matches("queue", ["queue"])
    assert not mcp_server.title_matches("kqueue", ["queue"])
    assert not mcp_server.title_matches(
        "logging.handlers.QueueHandler", ["queue"])
    assert mcp_server.title_matches("asyncio", ["asyncio"])


def test_title_matches_keeps_cyrillic_tokens():
    """The ASCII-only title regex dropped every Cyrillic token."""
    import mcp_server
    terms = mcp_server._title_terms("кадровая ведомость")
    assert terms == ["кадровая", "ведомость"]
    assert mcp_server.title_matches("Кадровая ведомость", terms)
    assert mcp_server.title_matches(
        "Кадровая ведомость: порядок учёта", terms)
    assert not mcp_server.title_matches("Ведомости по кадрам", terms)


def test_list_folders_counts_follow_the_folders_dict(
        client, store_path, monkeypatch, tmp_path):
    """A stale counts key cannot add a folder or override a list length."""
    seed(store_path, "pi-py", "ImmediatePythonclass.pdf")
    seed(store_path, "pi-other", "Other.pdf")
    catalog_path = tmp_path / "folders.json"
    catalog_path.write_text(json.dumps({
        "folders": {
            "Programming": ["pi-py", "pi-other"],
            "Religion": ["pi-rel"],
        },
        "counts": {
            "Programming": 99,
            "Religion": 0,
            "OFPHearing2026": 123,
        },
        "total_indexed": 736,
    }), encoding="utf-8")
    import mcp_server
    monkeypatch.setattr(mcp_server, "_client", client)
    monkeypatch.setattr(mcp_server, "FOLDERS_PATH", str(catalog_path))
    monkeypatch.setattr(mcp_server, "_folder_data", None)
    monkeypatch.setattr(mcp_server, "_folder_mtime", None)
    default = json.loads(mcp_server.list_folders())
    assert default["folder_names"] == ["Programming", "Religion"]
    assert set(default["counts"]) == set(default["folder_names"])
    assert default["counts"]["Programming"] == 2
    assert default["counts"]["Religion"] == 1
    assert "OFPHearing2026" not in json.dumps(default)
    one = json.loads(mcp_server.list_folders("Programming"))
    assert one["count"] == 2
    assert [doc["id"] for doc in one["documents"]] == ["pi-py", "pi-other"]
    missing = json.loads(mcp_server.list_folders("OFPHearing2026"))
    assert missing["error"].startswith("unknown folder")
    assert "OFPHearing2026" not in missing["folders"]


def test_mcp_list_folders_default_omits_document_ids(
        client, store_path, monkeypatch, tmp_path):
    seed(store_path, "pi-py", "ImmediatePythonclass.pdf")
    catalog_path = tmp_path / "folders.json"
    catalog_path.write_text(json.dumps({
        "folders": {"Programming": ["pi-py"], "Religion": ["pi-rel"]},
        "counts": {"Programming": 1, "Religion": 1},
    }), encoding="utf-8")
    import mcp_server
    monkeypatch.setattr(mcp_server, "_client", client)
    monkeypatch.setattr(mcp_server, "FOLDERS_PATH", str(catalog_path))
    monkeypatch.setattr(mcp_server, "_folder_data", None)
    monkeypatch.setattr(mcp_server, "_folder_mtime", None)
    default = json.loads(mcp_server.list_folders())
    assert "documents" not in default
    assert "pi-py" not in json.dumps(default)
    assert default["folder_names"] == ["Programming", "Religion"]
    one = json.loads(mcp_server.list_folders("Programming"))
    assert one["folder"] == "Programming"
    assert one["documents"][0]["id"] == "pi-py"
    assert one["documents"][0]["name"] == "ImmediatePythonclass.pdf"


def test_search_hit_without_section_or_pages_hints_structure(
        client, store_path, monkeypatch):
    """A hit with neither sections nor matched_pages points at the outline.

    pageNum stays the page count.
    """
    seed(store_path, "pi-bare", "ZephyrManual.pdf",
         description="A field manual",
         tree=[{"title": "Contents", "node_id": "0000", "start_index": 1,
                "end_index": 4, "summary": "front matter", "nodes": []}],
         pages=[{"page_index": i, "markdown": "soup recipes"} for i in range(1, 5)])
    seed(store_path, "pi-pages", "ZephyrField.pdf",
         description="A field guide",
         tree=[{"title": "Contents", "node_id": "0000", "start_index": 1,
                "end_index": 1, "summary": "front matter", "nodes": []}],
         pages=[{"page_index": 1, "markdown": "zephyr quartz"}])
    import mcp_server
    monkeypatch.setattr(mcp_server, "_client", client)
    hits = mcp_server.search_hits("zephyr", folder="all")
    by_id = {row["id"]: row for row in hits["results"]}
    bare = by_id["pi-bare"]
    assert bare["pageNum"] == 4
    assert "sections" not in bare
    assert "matched_pages" not in bare
    assert bare["hint"] == "Call get_document_structure with this query."
    assert "hint" not in by_id["pi-pages"]
    assert by_id["pi-pages"]["matched_pages"] == "1"
    assert by_id["pi-pages"]["pageNum"] == 1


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
    assert total == 3
    assert len(page) == 3
    assert {row["id"] for row in page} == {"pi-00", "pi-01", "pi-02"}
    assert all(row["relevance"] > 0 for row in page)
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
    assert ok[0]["page"] == 1
    assert ok[0]["markdown"] == "hello"
    assert ok[0]["text"] == "hello"


def test_lan_token_gate_allows_loopback_and_checks_bearer():
    import asyncio
    import mcp_server

    async def app(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    gate = mcp_server._LanTokenGate(app, "secret")

    async def call(peer, headers):
        messages = []

        async def send(msg):
            messages.append(msg)

        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}

        await gate(
            {"type": "http", "client": (peer, 1234), "headers": headers, "path": "/mcp"},
            receive,
            send,
        )
        return messages[0]["status"]

    async def run():
        assert await call("127.0.0.1", []) == 200
        assert await call("::1", []) == 200
        assert await call("::ffff:127.0.0.1", []) == 200
        assert await call("192.168.1.140", []) == 401
        assert await call("192.168.1.114", []) == 401
        ok = [(b"authorization", b"Bearer secret")]
        assert await call("192.168.1.140", ok) == 200
        assert await call("192.168.1.140", [(b"authorization", b"Bearer wrong")]) == 401
        assert await call("192.168.1.140", [(b"authorization", b"Bearer Bearer secret")]) == 200
        assert await call("192.168.1.140", [(b"authorization", b"secret")]) == 200

    asyncio.run(run())
    assert mcp_server._bearer_matches([(b"authorization", b"Bearer secret")], "secret")
    assert not mcp_server._bearer_matches([], "secret")
    assert mcp_server._auth_reject_reason([], "secret") == "no Authorization header"
    assert mcp_server._auth_reject_reason(
        [(b"authorization", b"Bearer ")], "secret") == "Authorization header is empty"
    assert "expected" in mcp_server._auth_reject_reason(
        [(b"authorization", b"Bearer no")], "secret")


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


def test_sidecar_built_lazily_for_existing_document_and_reused(
        client, store_path):
    """A document indexed before the sidecar existed gets it built and
    persisted on first search, then reused (not rebuilt) afterward."""
    import os
    from pageindex import local_rank
    seed(store_path, "pi-py", "ImmediatePythonclass.pdf",
         description="Classroom etiquette",
         tree=[{"title": "Queues", "node_id": "0000", "start_index": 1,
                "end_index": 1, "summary": "queue", "nodes": []}],
         pages=[{"page_index": 1, "markdown": "python queues json"}])
    store = DocStore(store_path)
    sidecar_path = store._docs / "pi-py" / "tokens.json"
    # An existing document has no sidecar until something searches for it.
    assert not sidecar_path.exists()
    docs = client.list_documents(limit=10)["documents"]
    local_rank.clear_cache()
    rank_documents(client, "python queues", docs)
    # Lazy fallback computed and persisted the document-level token map.
    assert sidecar_path.exists()
    data = json.loads(sidecar_path.read_text(encoding="utf-8"))
    assert data["version"] == local_rank._SIDECAR_VERSION
    assert set(data["fields"]) >= {"name", "description", "titles",
                                   "titles_deep", "summaries"}
    assert "immediate" in data["fields"]["name"]
    # Compact: per-page token counts are never stored in the sidecar.
    assert "pages" not in data
    # A second search reuses the sidecar instead of rewriting it.
    before = sidecar_path.stat().st_mtime_ns
    local_rank.clear_cache()
    rank_documents(client, "python queues", docs)
    assert sidecar_path.stat().st_mtime_ns == before


def test_matched_pages_capped_and_formatted(client, store_path):
    """matched_pages is a formatted page spec capped to the top pages."""
    from pageindex.agent_tools import _expand_pages
    from pageindex.local_rank import _MATCHED_PAGES_CAP
    seed(store_path, "pi-big", "Big.pdf",
         description="lots of pages",
         tree=[{"title": "Python chapters", "node_id": "0000", "start_index": 1,
                "end_index": 20, "nodes": []}],
         pages=[{"page_index": i, "markdown": f"python page {i}"}
                for i in range(1, 21)])
    docs = client.list_documents(limit=10)["documents"]
    page, _ = rank_documents(client, "python", docs)
    assert page[0]["id"] == "pi-big"
    matched = page[0]["matched_pages"]
    assert isinstance(matched, str)
    # A 20-page all-match must not hand back a 20-page range.
    pages = _expand_pages(matched)
    assert len(pages) <= _MATCHED_PAGES_CAP
    assert pages == list(range(1, _MATCHED_PAGES_CAP + 1))


def test_mcp_search_hits_expose_matched_pages(client, store_path, monkeypatch):
    seed(store_path, "pi-py", "ImmediatePythonclass.pdf",
         description="Classroom etiquette",
         pages=[{"page_index": 1, "markdown": "python asyncio queues"}])
    import mcp_server
    monkeypatch.setattr(mcp_server, "_client", client)
    hits = mcp_server.search_hits("python asyncio", folder="all")
    assert "error" not in hits
    row = hits["results"][0]
    assert row["id"] == "pi-py"
    assert row.get("matched_pages") == "1"


def test_delete_document_removes_token_sidecar(client, store_path):
    from pageindex import local_rank
    seed(store_path, "pi-py", "ImmediatePythonclass.pdf",
         description="x",
         pages=[{"page_index": 1, "markdown": "python"}])
    store = DocStore(store_path)
    docs = client.list_documents(limit=10)["documents"]
    local_rank.clear_cache()
    rank_documents(client, "python", docs)
    sidecar = store._docs / "pi-py" / "tokens.json"
    assert sidecar.exists()
    assert store.delete_document("pi-py") is True
    assert store.get_tokens("pi-py") is None
    assert not sidecar.exists()


def test_llm_defaults_match_this_pc_and_key_is_required(monkeypatch):
    import mcp_server
    source = open(mcp_server.__file__, encoding="utf-8").read()
    assert 'os.environ.get("PAGEINDEX_LLM_MODEL", "Qwen4-35B-A3B")' in source
    assert 'os.environ.get(\n    "PAGEINDEX_LLM_BASE", "http://127.0.0.1:8082/v1")' in source
    monkeypatch.setattr(mcp_server, "LLM_KEY", "   ")
    monkeypatch.setattr(mcp_server, "HOST", "127.0.0.1")
    with pytest.raises(SystemExit, match="PAGEINDEX_LLM_KEY"):
        mcp_server.main()


def test_submit_document_stays_inside_inbox(tmp_path, monkeypatch):
    import mcp_server
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    inside = inbox / "ok.pdf"
    inside.write_bytes(b"%PDF-1.4")
    outside = tmp_path / "secret.pdf"
    outside.write_bytes(b"%PDF-1.4")
    monkeypatch.setattr(mcp_server, "INBOX", "")
    missing = json.loads(mcp_server.submit_document(str(inside)))
    assert "PAGEINDEX_INBOX is not set" in missing["error"]
    monkeypatch.setattr(mcp_server, "INBOX", str(inbox))
    called = {}

    class FakeClient:
        def submit_document(self, path):
            called["path"] = path
            return {"doc_id": "pi-new"}

    monkeypatch.setattr(mcp_server, "get_client", lambda: FakeClient())
    ok = json.loads(mcp_server.submit_document(str(inside)))
    assert ok["doc_id"] == "pi-new"
    assert Path(called["path"]) == inside.resolve()
    blocked = json.loads(mcp_server.submit_document(str(outside)))
    assert "outside PAGEINDEX_INBOX" in blocked["error"]
    linked = inbox / "link.pdf"
    try:
        linked.symlink_to(outside)
    except OSError:
        return
    escaped = json.loads(mcp_server.submit_document(str(linked)))
    assert "outside PAGEINDEX_INBOX" in escaped["error"]


def test_chat_does_not_expand_to_the_whole_folder(monkeypatch):
    import mcp_server
    monkeypatch.setattr(mcp_server, "search_hits", lambda *a, **k: {
        "results": [], "folder": "Programming", "query": "nothing",
    })

    def fail_chat(*args, **kwargs):
        raise AssertionError("chat must not run with an empty ranking")

    monkeypatch.setattr(mcp_server, "get_client", lambda: type(
        "C", (), {"chat": staticmethod(fail_chat)})())
    payload = json.loads(mcp_server.chat("nothing", folder="Programming"))
    assert payload["error"] == "no ranked hits"
    assert "folder_docs" not in payload.get("hint", "")


def test_tool_errors_are_json(monkeypatch):
    import mcp_server
    from pageindex.errors import PageIndexAPIError

    class Boom:
        def get_document_structure(self, doc_id):
            raise PageIndexAPIError("Document not found.")

    monkeypatch.setattr(mcp_server, "get_client", lambda: Boom())
    payload = json.loads(mcp_server.get_document_structure("pi-missing"))
    assert payload["error"] == "Document not found."


def test_folder_catalog_reloads_when_the_file_changes(tmp_path, monkeypatch):
    import mcp_server
    catalog = tmp_path / "folders.json"
    catalog.write_text(json.dumps({
        "folders": {"Programming": ["pi-py"]},
        "counts": {"Programming": 1},
    }), encoding="utf-8")
    monkeypatch.setattr(mcp_server, "FOLDERS_PATH", str(catalog))
    monkeypatch.setattr(mcp_server, "_folder_data", None)
    monkeypatch.setattr(mcp_server, "_folder_mtime", None)
    assert "Religion" not in mcp_server.get_folders()
    catalog.write_text(json.dumps({
        "folders": {"Programming": ["pi-py"], "Religion": ["pi-rel"]},
        "counts": {"Programming": 1, "Religion": 1},
    }), encoding="utf-8")
    # Windows mtime can stay put for a fast rewrite; bump it.
    os.utime(catalog, (time.time() + 5, time.time() + 5))
    assert mcp_server.get_folders()["Religion"] == ["pi-rel"]


def test_manifest_write_errors_propagate_and_lock_excludes(tmp_path):
    store = DocStore(tmp_path)
    store._manifest = tmp_path / "missing-dir" / "manifest.json"
    with pytest.raises(OSError):
        store._write_manifest({})
    store = DocStore(tmp_path / "locked")
    entered = threading.Event()
    release = threading.Event()
    second = threading.Event()

    def hold():
        with store.lock():
            entered.set()
            assert release.wait(5)

    def other():
        assert entered.wait(5)
        with store.lock():
            second.set()

    first = threading.Thread(target=hold)
    waiter = threading.Thread(target=other)
    first.start()
    waiter.start()
    assert entered.wait(5)
    time.sleep(0.2)
    assert not second.is_set()
    release.set()
    first.join(5)
    waiter.join(5)
    assert second.is_set()


def test_agent_instructions_require_a_page_range():
    from pageindex.agent_tools import AGENT_INSTRUCTIONS
    assert "omit pages for the full document" not in AGENT_INSTRUCTIONS
    assert "tight page range" in AGENT_INSTRUCTIONS
    assert "do not omit pages" in AGENT_INSTRUCTIONS


def test_tokenize_folds_simple_plurals():
    assert "queue" in tokenize("queues")
    assert "box" in tokenize("boxes")
    assert "class" in tokenize("classes")
    assert "pythonclass" in tokenize("ImmediatePythonclass.pdf")
    assert tokenize("class") == ["class"]


def test_zero_cheap_scores_do_not_read_pages(client, store_path, monkeypatch):
    from pageindex import local_rank
    seed(store_path, "pi-new", "Newest.pdf",
         description="nothing useful",
         tree=[{"title": "Intro", "node_id": "0000", "start_index": 1,
                "end_index": 1, "summary": "overview", "nodes": []}],
         pages=[{"page_index": 1, "markdown": "xylophone resonance chamber"}])
    seed(store_path, "pi-old", "Older.pdf",
         description="also nothing",
         pages=[{"page_index": 1, "markdown": "xylophone again"}])
    docs = client.list_documents(limit=10)["documents"]

    def fail_get_pages(doc_id):
        raise AssertionError(f"pages.json should not be read for {doc_id}")

    monkeypatch.setattr(client._api._store, "get_pages", fail_get_pages)
    local_rank.clear_cache()
    page, total = rank_documents(client, "xylophone", docs)
    assert page == []
    assert total == 0


def test_page_text_does_not_replace_the_cheap_score(client, store_path):
    """A filename hit stays ahead of a page-only hit in the restage window."""
    from pageindex import local_rank
    seed(store_path, "pi-name", "Python-Manual.pdf",
         description="A field guide",
         tree=[{"title": "Contents", "node_id": "0000", "start_index": 1,
                "end_index": 1, "summary": "chapters", "nodes": []}],
         pages=[{"page_index": 1, "markdown": "soup recipes and bread"}])
    seed(store_path, "pi-body", "Cookbook.pdf",
         description="Dinner ideas",
         tree=[{"title": "Soups", "node_id": "0000", "start_index": 1,
                "end_index": 1, "summary": "broth", "nodes": []}],
         pages=[{"page_index": 1, "markdown": "python " * 40}])
    docs = client.list_documents(limit=10)["documents"]
    local_rank.clear_cache()
    page, _ = rank_documents(client, "python", docs)
    assert [row["id"] for row in page][0] == "pi-name"
    assert page[0]["relevance"] == 1.0
    assert page[1]["relevance"] < 1.0


def test_shallow_title_outranks_a_deep_heading(client, store_path):
    from pageindex import local_rank
    deep = {"title": "Zephyr detail", "node_id": "0003", "start_index": 4,
            "end_index": 4, "summary": "buried", "nodes": []}
    seed(store_path, "pi-deep", "Deep.pdf",
         tree=[{"title": "Root", "node_id": "0000", "start_index": 1,
                "end_index": 4, "summary": "top", "nodes": [
                    {"title": "Chapter", "node_id": "0001", "start_index": 1,
                     "end_index": 4, "nodes": [
                         {"title": "Section", "node_id": "0002",
                          "start_index": 2, "end_index": 4, "nodes": [deep]}
                     ]}]}])
    seed(store_path, "pi-high", "High.pdf",
         tree=[{"title": "Zephyr", "node_id": "0000", "start_index": 1,
                "end_index": 2, "summary": "chapter", "nodes": []}])
    docs = client.list_documents(limit=10)["documents"]
    local_rank.clear_cache()
    page, _ = rank_documents(client, "zephyr", docs)
    assert page[0]["id"] == "pi-high"


def test_prefix_summary_is_searchable(client, store_path):
    from pageindex import local_rank
    seed(store_path, "pi-pre", "Notes.pdf",
         tree=[{"title": "Chapter", "node_id": "0000", "start_index": 1,
                "end_index": 3, "summary": "",
                "prefix_summary": "quantum tunneling notes", "nodes": []}])
    seed(store_path, "pi-other", "Other.pdf",
         description="unrelated gardening",
         tree=[{"title": "Soil", "node_id": "0000", "start_index": 1,
                "end_index": 1, "summary": "compost", "nodes": []}])
    docs = client.list_documents(limit=10)["documents"]
    local_rank.clear_cache()
    page, _ = rank_documents(client, "tunneling", docs)
    assert page[0]["id"] == "pi-pre"
    assert page[0]["relevance"] > 0


def test_phrase_in_filename_or_title_outranks_split_terms(client, store_path):
    from pageindex import local_rank
    seed(store_path, "pi-split", "Split.pdf",
         tree=[{"title": "Asyncio internals", "node_id": "0000",
                "start_index": 1, "end_index": 2, "nodes": [
                    {"title": "Python objects", "node_id": "0001",
                     "start_index": 2, "end_index": 2, "nodes": []}]}])
    seed(store_path, "pi-phrase", "Guide.pdf",
         tree=[{"title": "Async Python", "node_id": "0000", "start_index": 1,
                "end_index": 4, "summary": "patterns", "nodes": []}])
    docs = client.list_documents(limit=10)["documents"]
    local_rank.clear_cache()
    page, _ = rank_documents(client, "async python", docs)
    assert page[0]["id"] == "pi-phrase"


def _spy_json(monkeypatch):
    """Record the size of every JSON parse inside the store."""
    import pageindex.local_store as store

    sizes = []
    real_loads = store.json.loads
    real_load = store.json.load

    def spy_loads(text, *args, **kwargs):
        sizes.append(len(text))
        return real_loads(text, *args, **kwargs)

    def spy_load(fp, *args, **kwargs):
        start = fp.tell()
        result = real_load(fp, *args, **kwargs)
        sizes.append(fp.tell() - start)
        return result

    monkeypatch.setattr(store.json, "loads", spy_loads)
    monkeypatch.setattr(store.json, "load", spy_load)
    return sizes, real_loads


def test_page_slice_parses_only_the_requested_objects(client, store_path, monkeypatch):
    pages = []
    for n in range(1, 41):
        # markdown before page_index, plus braces and a fake page_index in the text
        pages.append({
            "markdown": ("PAGE%02d " % n) + ("x" * 4000) + ' say "} {ok} {"page_index": 999}',
            "page_index": n,
        })
    seed(store_path, "pi-slice", "Fatbook.pdf", pages=pages)
    doc_dir = Path(store_path) / "docs" / "pi-slice"
    pages_path = doc_dir / "pages.json"
    file_size = pages_path.stat().st_size
    assert file_size > 100_000

    sizes, real_loads = _spy_json(monkeypatch)
    got = client.get_page_content("pi-slice", "9,7")
    assert [p["page_index"] for p in got] == [7, 9]
    assert [p["page"] for p in got] == [7, 9]
    assert got[0]["markdown"].startswith("PAGE07 ")
    assert got[0]["text"].startswith("PAGE07 ")
    assert got[1]["markdown"].startswith("PAGE09 ")
    assert got[1]["text"].startswith("PAGE09 ")
    assert '{"page_index": 999}' in got[0]["markdown"]
    assert sizes, "expected the two page objects to be parsed"
    assert max(sizes) < file_size / 4
    assert sum(sizes) < file_size / 4
    # The spy is still installed, so this full parse must use the saved loader.
    # It is the oracle for the slice, and its size is not part of the budget.
    whole = real_loads(pages_path.read_text(encoding="utf-8"))
    by_index = {p["page_index"]: p for p in whole}
    assert got[0]["page_index"] == by_index[7]["page_index"]
    assert got[0]["markdown"] == by_index[7]["markdown"]
    assert got[0]["page"] == by_index[7]["page_index"]
    assert got[0]["text"] == by_index[7]["markdown"]
    assert got[1]["markdown"] == by_index[9]["markdown"]
    assert got[1]["text"] == by_index[9]["markdown"]

    sizes.clear()
    again = client.get_page_content("pi-slice", "7")
    assert again[0]["markdown"].startswith("PAGE07 ")
    assert sizes and max(sizes) < file_size / 4
    assert sum(sizes) < file_size / 4

    missing = client.get_page_content("pi-slice", "100")
    assert missing == []


def test_page_slice_rejects_an_empty_page_file(client, store_path):
    seed(store_path, "pi-empty", "Empty.pdf", pages=[])
    with pytest.raises(Exception, match="no page content"):
        client.get_page_content("pi-empty", "1")


def test_page_slice_rebuilds_when_pages_change(client, store_path, monkeypatch):
    seed(store_path, "pi-edit", "Edit.pdf", pages=[
        {"page_index": 1, "markdown": "alpha " + ("a" * 2000)},
        {"page_index": 2, "markdown": "beta " + ("b" * 2000)},
    ])
    first = client.get_page_content("pi-edit", "1")
    assert first[0]["markdown"].startswith("alpha ")
    seed(store_path, "pi-edit", "Edit.pdf", pages=[
        {"page_index": 1, "markdown": "gamma " + ("c" * 2500)},
        {"page_index": 2, "markdown": "delta " + ("d" * 2500)},
    ])
    sizes, _real_loads = _spy_json(monkeypatch)
    second = client.get_page_content("pi-edit", "1-2")
    pages_path = Path(store_path) / "docs" / "pi-edit" / "pages.json"
    assert [p["markdown"][:5] for p in second] == ["gamma", "delta"]
    assert max(sizes) < pages_path.stat().st_size


def _expected_page_terms(pages):
    from pageindex.local_rank import tokenize
    counts = Counter()
    for page in pages:
        counts.update(tokenize(page["markdown"]))
    return counts


def test_page_terms_match_tokenize_and_do_not_parse_the_array(
        client, store_path, monkeypatch):
    from pageindex import local_rank
    pages = [
        {"page_index": 1, "markdown": "alpha quartz specimen"},
        {"page_index": 2, "markdown": "alpha zephyr notes"},
    ]
    seed(store_path, "pi-big", "FieldManual.pdf",
         tree=[{"title": "Manual", "node_id": "0000", "start_index": 1,
                "end_index": 2, "summary": "chapters", "nodes": []}],
         pages=pages)
    expected = _expected_page_terms(pages)
    assert "alpha" in expected
    monkeypatch.setattr(local_rank, "_PAGE_JSON_MAX_BYTES", 1)
    import pageindex.local_store as store
    array_parses = []
    opened = []
    real_loads = store.json.loads
    real_load = store.json.load

    def spy_loads(text, *args, **kwargs):
        if isinstance(text, str) and text.lstrip().startswith("["):
            array_parses.append(text)
        return real_loads(text, *args, **kwargs)

    def spy_load(fp, *args, **kwargs):
        opened.append(str(getattr(fp, "name", "")).replace("\\", "/"))
        return real_load(fp, *args, **kwargs)

    monkeypatch.setattr(store.json, "loads", spy_loads)
    monkeypatch.setattr(store.json, "load", spy_load)

    def fail_get_pages(doc_id):
        raise AssertionError(f"pages.json should not be parsed for {doc_id}")

    monkeypatch.setattr(client._api._store, "get_pages", fail_get_pages)
    docs = client.list_documents(limit=10)["documents"]
    local_rank.clear_cache()
    ranked, _ = rank_documents(client, "manual alpha", docs)
    pages_path = Path(store_path) / "docs" / "pi-big" / "pages.json"
    pages_text = pages_path.read_text(encoding="utf-8")
    assert pages_path.stat().st_size > 1
    assert pages_text not in array_parses
    assert not any(name.endswith("/pages.json") for name in opened)
    assert ranked[0]["id"] == "pi-big"
    assert ranked[0]["relevance"] == 1.0
    assert "matched_pages" not in ranked[0]
    sidecar = real_loads(
        (pages_path.with_name("page_terms.json")).read_text(encoding="utf-8"))
    assert Counter(sidecar["terms"]) == expected
    tokens_text = (pages_path.with_name("tokens.json")).read_text(encoding="utf-8")
    assert "alpha" not in tokens_text
    assert "quartz" not in tokens_text


def test_page_terms_rebuild_when_pages_change(client, store_path, monkeypatch):
    from pageindex import local_rank
    seed(store_path, "pi-edit-pages", "FieldManual.pdf",
         tree=[{"title": "Manual", "node_id": "0000", "start_index": 1,
                "end_index": 1, "summary": "chapters", "nodes": []}],
         pages=[{"page_index": 1, "markdown": "alpha quartz specimen"}])
    monkeypatch.setattr(local_rank, "_PAGE_JSON_MAX_BYTES", 1)
    docs = client.list_documents(limit=10)["documents"]
    local_rank.clear_cache()
    rank_documents(client, "manual alpha", docs)
    pages_path = Path(store_path) / "docs" / "pi-edit-pages" / "pages.json"
    sidecar_path = pages_path.with_name("page_terms.json")
    assert sidecar_path.is_file()
    # Leave the old sidecar in place. A new pages.json must not reuse it.
    pages_path.write_text(json.dumps(
        [{"page_index": 1, "markdown": "beta quarry notes and more words"}]
    ), encoding="utf-8")
    local_rank.clear_cache()
    rank_documents(client, "manual beta", docs)
    payload = json.loads(sidecar_path.read_text(encoding="utf-8"))
    expected = _expected_page_terms(
        [{"page_index": 1, "markdown": "beta quarry notes and more words"}])
    assert Counter(payload["terms"]) == expected
    assert "alpha" not in payload["terms"]
    assert payload["size"] == pages_path.stat().st_size


def test_oversized_body_term_ranks_when_cheap_fields_miss(
        client, store_path, monkeypatch):
    """A headword only in an oversized book's pages still ranks first.

    Cheap fields all miss, so a zero-relevance neighbor would otherwise
    pad the page. page_terms.json is consulted for the oversized book.
    The small PDF is not parsed and is omitted.
    """
    from pageindex import local_rank
    seed(store_path, "pi-dict", "Merriam-Webster-Collegiate.pdf",
         description="A dictionary",
         created_at="2026-08-01T10:00:00.123000",
         tree=[{"title": "A", "node_id": "0000", "start_index": 1,
                "end_index": 1, "summary": "letters", "nodes": []}],
         pages=[{"page_index": 4530,
                 "markdown": "photometry measurement of light " + ("alpha " * 80)}])
    seed(store_path, "pi-new", "Design.pdf",
         description="A recent design book",
         created_at="2026-12-01T10:00:00.123000",
         tree=[{"title": "Layout", "node_id": "0000", "start_index": 1,
                "end_index": 1, "summary": "grids", "nodes": []}],
         pages=[{"page_index": 1, "markdown": "typography and color"}])
    dict_pages = Path(store_path) / "docs" / "pi-dict" / "pages.json"
    new_pages = Path(store_path) / "docs" / "pi-new" / "pages.json"
    assert new_pages.stat().st_size < dict_pages.stat().st_size
    monkeypatch.setattr(local_rank, "_PAGE_JSON_MAX_BYTES", new_pages.stat().st_size)

    def fail_get_pages(doc_id):
        raise AssertionError(f"pages.json should not be parsed for {doc_id}")

    monkeypatch.setattr(client._api._store, "get_pages", fail_get_pages)
    docs = client.list_documents(limit=10)["documents"]
    local_rank.clear_cache()
    ranked, total = rank_documents(client, "photometry", docs)
    assert [row["id"] for row in ranked] == ["pi-dict"]
    assert total == 1
    assert ranked[0]["relevance"] == 1.0
    assert "matched_pages" not in ranked[0]
    assert dict_pages.with_name("page_terms.json").is_file()
    assert not new_pages.with_name("page_terms.json").is_file()


def test_body_only_frequency_beats_a_shorter_mention(
        client, store_path, monkeypatch):
    """Two mentions in a short book must not beat five in a long one.

    Both matches are body-only, so the usual page-length penalty would
    rank the shorter textbook first.
    """
    from pageindex import local_rank
    seed(store_path, "pi-short", "Devices.pdf",
         description="Device properties",
         created_at="2026-12-01T10:00:00.123000",
         tree=[{"title": "Devices", "node_id": "0000", "start_index": 1,
                "end_index": 1, "summary": "components", "nodes": []}],
         pages=[{"page_index": 1, "markdown": "photometry photometry notes"}])
    seed(store_path, "pi-dict", "Merriam-Webster-Collegiate.pdf",
         description="A dictionary",
         created_at="2026-08-01T10:00:00.123000",
         tree=[{"title": "A", "node_id": "0000", "start_index": 1,
                "end_index": 1, "summary": "letters", "nodes": []}],
         pages=[{"page_index": 1,
                 "markdown": "photometry " * 5 + "alpha " * 4000}])
    monkeypatch.setattr(local_rank, "_PAGE_JSON_MAX_BYTES", 1)
    docs = client.list_documents(limit=10)["documents"]
    local_rank.clear_cache()
    ranked, _ = rank_documents(client, "photometry", docs)
    assert ranked[0]["id"] == "pi-dict"
    assert ranked[0]["relevance"] == 1.0
    assert ranked[1]["id"] == "pi-short"
    assert 0 < ranked[1]["relevance"] < 1.0


def test_camel_identifier_outranks_a_split_fragment(client, store_path):
    """``TaskGroup`` must not be searched as the common word ``group``."""
    from pageindex import local_rank
    from pageindex.local_rank import tokenize_query
    assert tokenize_query("asyncio.TaskGroup") == ["asyncio", "taskgroup"]
    assert "group" not in tokenize_query("asyncio.TaskGroup")
    assert tokenize_query("message queues") == ["message", "queue"]
    assert "group" in tokenize("TaskGroup")
    seed(store_path, "pi-group", "an-introduction-to-group-communication.pdf",
         description="An Introduction to Group Communication",
         created_at="2026-12-01T10:00:00.123000",
         tree=[{"title": "Group roles", "node_id": "0000", "start_index": 1,
                "end_index": 1, "summary": "how groups form", "nodes": [
                    {"title": "Group conflict", "node_id": "0001",
                     "start_index": 1, "end_index": 1,
                     "summary": "group dynamics"}]}],
         pages=[{"page_index": 1, "markdown": "A group is people who interact."}])
    seed(store_path, "pi-py", "Python-3.13-library.pdf",
         description="The Python Library Reference",
         created_at="2026-08-01T10:00:00.123000",
         tree=[{"title": "asyncio — asynchronous I/O", "node_id": "0000",
                "start_index": 1, "end_index": 1, "summary": "coroutines",
                "nodes": [
                    {"title": "Task groups", "node_id": "0001",
                     "start_index": 1, "end_index": 1, "summary": "waiting"}]}],
         pages=[{"page_index": 1,
                 "markdown": "asyncio.TaskGroup runs tasks concurrently."}])
    docs = client.list_documents(limit=10)["documents"]
    local_rank.clear_cache()
    ranked, total = rank_documents(client, "asyncio.TaskGroup", docs)
    assert [row["id"] for row in ranked] == ["pi-py"]
    assert total == 1
    assert ranked[0]["relevance"] == 1.0


def test_under_cap_parse_does_not_write_page_terms(client, store_path):
    from pageindex import local_rank
    seed(store_path, "pi-small", "FieldManual.pdf",
         tree=[{"title": "Manual", "node_id": "0000", "start_index": 1,
                "end_index": 1, "summary": "chapters", "nodes": []}],
         pages=[{"page_index": 1, "markdown": "alpha quartz specimen"}])
    docs = client.list_documents(limit=10)["documents"]
    local_rank.clear_cache()
    ranked, _ = rank_documents(client, "manual alpha", docs)
    assert ranked[0]["id"] == "pi-small"
    assert "matched_pages" in ranked[0]
    assert not (Path(store_path) / "docs" / "pi-small" / "page_terms.json").is_file()


def test_over_cap_rank_matches_a_full_parse(client, store_path, monkeypatch):
    from pageindex import local_rank
    seed(store_path, "pi-big", "FieldManual.pdf",
         tree=[{"title": "Manual", "node_id": "0000", "start_index": 1,
                "end_index": 2, "summary": "chapters", "nodes": []}],
         pages=[{"page_index": 1, "markdown": "alpha quartz specimen"},
                {"page_index": 2, "markdown": "soup recipes"}])
    seed(store_path, "pi-other", "OtherManual.pdf",
         tree=[{"title": "Manual", "node_id": "0000", "start_index": 1,
                "end_index": 1, "summary": "chapters", "nodes": []}],
         pages=[{"page_index": 1, "markdown": "bread recipes"}])
    docs = client.list_documents(limit=10)["documents"]
    monkeypatch.setattr(local_rank, "_PAGE_JSON_MAX_BYTES", 1)
    local_rank.clear_cache()
    low, _ = rank_documents(client, "manual alpha", docs)
    monkeypatch.setattr(local_rank, "_PAGE_JSON_MAX_BYTES", 10 ** 9)
    local_rank.clear_cache()
    high, _ = rank_documents(client, "manual alpha", docs)
    assert [row["id"] for row in low] == [row["id"] for row in high]
    assert [row["relevance"] for row in low] == [row["relevance"] for row in high]
    assert low[0]["id"] == "pi-big"


def test_cyrillic_query_matches_cyrillic_titles(client, store_path):
    """The reviewer's regression: an exact Cyrillic title match returned
    nothing because the tokenizer dropped every non-ASCII token."""
    from pageindex import local_rank
    seed(store_path, "pi-transfer", "Perevod-studentov.pdf",
         description="University administration notes",
         created_at="2026-08-01T10:00:00.123000",
         tree=[{"title": "Перевод студентов", "node_id": "0000",
                "start_index": 1, "end_index": 1,
                "summary": "зачётная книжка", "nodes": []}])
    seed(store_path, "pi-sheet", "Kadrovaia-vedomost.pdf",
         description="Payroll records",
         created_at="2026-08-02T10:00:00.123000",
         tree=[{"title": "Кадровая ведомость", "node_id": "0000",
                "start_index": 1, "end_index": 1,
                "summary": "оклад", "nodes": []}])
    seed(store_path, "pi-en", "Python-Manual.pdf",
         description="The Python Library Reference",
         created_at="2026-08-03T10:00:00.123000",
         tree=[{"title": "Queues", "node_id": "0000",
                "start_index": 1, "end_index": 1,
                "summary": "queue", "nodes": []}])
    docs = client.list_documents(limit=10)["documents"]
    local_rank.clear_cache()
    assert local_rank.tokenize_query("перевод студентов") == [
        "перевод", "студентов"]
    page, total = rank_documents(client, "перевод студентов", docs)
    assert total == 1
    assert page[0]["id"] == "pi-transfer"
    page, total = rank_documents(client, "кадровая ведомость", docs)
    assert total == 1
    assert page[0]["id"] == "pi-sheet"
    # English and no-match controls are unchanged.
    page, total = rank_documents(client, "python queues", docs)
    assert total == 1
    assert page[0]["id"] == "pi-en"
    assert rank_documents(client, "весёлый слон", docs) == ([], 0)


def test_cyrillic_body_only_hit_in_oversized_book(
        client, store_path, monkeypatch):
    """The reviewer's second case: a Cyrillic headword that only appears
    in an oversized book's body still ranks, from page_terms.json."""
    from pageindex import local_rank
    seed(store_path, "pi-ru-big", "Encyclopedia-Tom.pdf",
         description="A large reference",
         created_at="2026-08-01T10:00:00.123000",
         tree=[{"title": "Содержание", "node_id": "0000",
                "start_index": 1, "end_index": 1,
                "summary": "разделы", "nodes": []}],
         pages=[{"page_index": 7,
                 "markdown": "кадровая ведомость учёта "
                 + ("alpha " * 80)}])
    seed(store_path, "pi-en", "Design.pdf",
         description="A recent design book",
         created_at="2026-12-01T10:00:00.123000",
         tree=[{"title": "Layout", "node_id": "0000",
                "start_index": 1, "end_index": 1,
                "summary": "grids", "nodes": []}],
         pages=[{"page_index": 1, "markdown": "typography and color"}])
    big_pages = Path(store_path) / "docs" / "pi-ru-big" / "pages.json"
    small_pages = Path(store_path) / "docs" / "pi-en" / "pages.json"
    assert small_pages.stat().st_size < big_pages.stat().st_size
    monkeypatch.setattr(local_rank, "_PAGE_JSON_MAX_BYTES",
                        small_pages.stat().st_size)

    def fail_get_pages(doc_id):
        raise AssertionError(f"pages.json should not be parsed for {doc_id}")

    monkeypatch.setattr(client._api._store, "get_pages", fail_get_pages)
    docs = client.list_documents(limit=10)["documents"]
    local_rank.clear_cache()
    ranked, total = rank_documents(client, "кадровая ведомость", docs)
    assert [row["id"] for row in ranked] == ["pi-ru-big"]
    assert total == 1
    sidecar = json.loads(
        big_pages.with_name("page_terms.json").read_text(encoding="utf-8"))
    assert sidecar["version"] == local_rank._PAGE_TERMS_VERSION
    assert "кадровая" in sidecar["terms"]
    assert "ведомость" in sidecar["terms"]


def test_stale_sidecar_from_ascii_tokenizer_is_rebuilt(client, store_path):
    """A sidecar cached by the old ASCII tokenizer must not be reused.

    The reviewer's cached-metadata case: hits stayed missing after the
    tokenizer change until the sidecar version was bumped, because the
    stale term maps held no Cyrillic terms.
    """
    from pageindex import local_rank
    seed(store_path, "pi-ru", "Spisok-studentov.pdf",
         description="Student records",
         tree=[{"title": "Список студентов", "node_id": "0000",
                "start_index": 1, "end_index": 1,
                "summary": "группа", "nodes": []}],
         pages=[{"page_index": 1, "markdown": "список студентов"}])
    store = DocStore(store_path)
    sidecar_path = store._docs / "pi-ru" / "tokens.json"
    # Shape an ASCII-tokenizer cache: the maps are empty because the old
    # pattern dropped every Cyrillic word, and the raw fields kept text.
    sidecar_path.write_text(json.dumps({
        "version": local_rank._SIDECAR_VERSION - 1,
        "src_stamp": 0.0,
        "fields": {"name": {}, "description": {}, "titles": {},
                   "titles_deep": {}, "summaries": {}},
        "raw_name": "spisok-studentov.pdf",
        "raw_blob": "spisok-studentov.pdf student records "
                    "список студентов",
        "raw_titles": ["список студентов"],
        "page_count": 1,
    }), encoding="utf-8")
    docs = client.list_documents(limit=10)["documents"]
    local_rank.clear_cache()
    page, total = rank_documents(client, "список студентов", docs)
    assert total == 1
    assert page[0]["id"] == "pi-ru"
    data = json.loads(sidecar_path.read_text(encoding="utf-8"))
    assert data["version"] == local_rank._SIDECAR_VERSION
    assert "список" in data["fields"]["titles"]
    assert "студентов" in data["fields"]["titles"]


def test_mcp_search_hits_cyrillic(client, store_path, monkeypatch):
    """The MCP search path keeps Cyrillic titles end to end."""
    seed(store_path, "pi-ru", "Kadrovaia-vedomost.pdf",
         description="Payroll records",
         tree=[{"title": "Кадровая ведомость", "node_id": "0000",
                "start_index": 1, "end_index": 1,
                "summary": "оклад", "nodes": []}],
         pages=[{"page_index": 1, "markdown": "ведомость оклад учёта"}])
    import mcp_server
    monkeypatch.setattr(mcp_server, "_client", client)
    hits = mcp_server.search_hits("кадровая ведомость", folder="all")
    assert "error" not in hits
    assert hits["results"][0]["id"] == "pi-ru"
    titles = [row["title"] for row in hits["results"][0]["sections"]]
    assert "Кадровая ведомость" in titles
