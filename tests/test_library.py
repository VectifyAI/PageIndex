"""pageindex.library: the local tools over a PageDB collection kept by something else, such as a
desktop app's library, its documents named by their path and their PageDB outline their structure;
and keyword search widened by an expansion model."""
import json

import pytest

from pageindex import document_tools, local_search
from pageindex.library import Library
from pageindex.local_store import outline_tree


@pytest.fixture
def collection(tmp_path, sample_pdf):
    from pagedb import PageDB
    coll = PageDB(tmp_path / "db").create_collection("library")
    coll.add_document(sample_pdf, id="fruit", path="Research/2024/fruit.pdf",
                      outline=[{"title": "Apples", "page": 1}, {"title": "Bananas", "page": 2}],
                      metadata={"description": "Two pages of fruit", "year": 2024})
    coll.add_document(sample_pdf, id="copy", path="Other/copy.pdf")
    return coll


@pytest.fixture
def library(collection, tmp_path):
    return Library(collection)


def call(library, name, **arguments):
    blocks, is_error = library.call(name, arguments)
    return json.loads(blocks[0]["text"]), is_error, blocks


def test_the_tools_are_the_documented_ones(library):
    assert [(name, list(schema["properties"]), schema["required"]) for name, _, schema in library.tools()] == [
        ("list_documents", ["path", "recursive", "filter", "order_by", "limit", "cursor"], []),
        ("search_documents", ["query", "path", "recursive", "filter", "limit"], ["query"]),
        ("get_outline", ["document_id"], ["document_id"]),
        ("search_pages", ["document_id", "query", "mode", "page_range", "limit"], ["document_id", "query"]),
        ("read_pages", ["document_id", "pages", "mode"], ["document_id", "pages"]),
        ("zoom_in", ["document_id", "page_number", "bbox"], ["document_id", "page_number", "bbox"]),
        ("get_folder_structure", ["path"], []),
        ("get_metadata_schema", [], [])]
    assert library.tools(True)[-1][0] == "remove_document"
    for _, _, schema in library.tools(True):  # what the schemas say left out means
        for spec in schema["properties"].values():
            assert spec["description"]


def test_list_documents(library):
    root, is_error, _ = call(library, "list_documents")
    assert not is_error and root["documents"] == [] and root["total"] == 0
    assert root["folders"] == [{"path": "Other", "documents": 1}, {"path": "Research", "documents": 1}]
    inside, _, _ = call(library, "list_documents", path="Research/2024")
    (doc,) = inside["documents"]
    assert (doc["document_id"], doc["filename"], doc["path"], doc["pages"]) == (
        "fruit", "fruit.pdf", "Research/2024/fruit.pdf", 2)
    assert doc["metadata"]["year"] == 2024 and doc["description"] == "Two pages of fruit"
    assert "apples" in doc["preview"] and "folders" not in inside
    first, _, _ = call(library, "list_documents", recursive=True, order_by="filename", limit=1)
    assert [d["document_id"] for d in first["documents"]] == ["copy"] and first["total"] == 2
    second, _, _ = call(library, "list_documents", recursive=True, order_by="filename", limit=1,
                        cursor=first["next_cursor"])
    assert [d["document_id"] for d in second["documents"]] == ["fruit"] and second["next_cursor"] is None
    by_year, _, _ = call(library, "list_documents", recursive=True, order_by="-year")
    assert [d["document_id"] for d in by_year["documents"]] == ["fruit", "copy"]  # without a year: last
    only, _, _ = call(library, "list_documents", recursive=True, filter={"year": {"$gte": 2024}})
    assert [d["document_id"] for d in only["documents"]] == ["fruit"]
    for wrong in ({"path": "Nowhere"}, {"order_by": "nothing"}, {"limit": 0}, {"cursor": "x"},
                  {"filter": {"year": {"$above": 1}}}, {"folder": "Other"}):
        refused, is_error, _ = call(library, "list_documents", **wrong)
        assert is_error and refused["next_steps"]["options"] is not None, wrong


@pytest.mark.parametrize("where", [
    {}, {"company": "3M"}, {"company": {"$eq": "3M"}}, {"company": {"$ne": "Apple"}}, {"missing": {"$ne": "Apple"}},
    {"company": {"$in": ["3M", "Apple"]}}, {"year": 2020.0}, {"year": {"$gt": 2019.5}}, {"year": {"$gte": 2020}},
    {"year": {"$gte": 2019, "$lt": 2025}}, {"filed": {"$gte": "2020-01-01"}}, {"company": "3M", "year": 2020},
    {"$and": [{"year": {"$gte": 2019}}, {"year": {"$lt": 2025}}]}, {"$or": [{"company": "Apple"}, {"year": 2020}]},
    {"tags": "10-K"}, {"tags": ["10-K", "annual"]}, {"tags": {"$in": ["10-Q", "annual"]}}, {"company": "3m"},
    {"company": {"$ne": "3M"}}, {"missing": None}, {"missing": {"$lt": 5}}, {"year": "2020"}, {"year": {"$gt": 2020}},
    {"year": {"$gt": "2019"}}, {"company": "3M", "$or": [{"year": 1}, {"year": 2}]}, {"tags": {"$ne": "10-K"}},
    {"audited": 1}, {"audited": True}])
def test_filters_mean_what_pagedb_s_do(where, tmp_path, sample_pdf):
    from pagedb import PageDB
    from pageindex.document_tools import matcher
    coll = PageDB(tmp_path / "f").create_collection("f")
    coll.add_document(sample_pdf, metadata={"company": "3M", "year": 2020, "filed": "2020-02-06",
                                            "tags": ["10-K", "annual"], "audited": True})
    (doc,) = coll.list_documents()
    assert matcher(where)(doc.metadata) == bool(coll.list_documents(where))


def test_search_documents(library):
    found, _, _ = call(library, "search_documents", query="bananas")
    assert {d["path"] for d in found["documents"]} == {"Research/2024/fruit.pdf", "Other/copy.pdf"}
    assert all(d["matched_pages"] == [2] and d["preview"] for d in found["documents"])
    named, _, _ = call(library, "search_documents", query="copy bananas")
    assert [d["document_id"] for d in named["documents"]] == ["copy", "fruit"]
    there, _, _ = call(library, "search_documents", query="bananas", path="Other")
    assert [d["path"] for d in there["documents"]] == ["Other/copy.pdf"]
    here, _, _ = call(library, "search_documents", query="bananas", path="Research", recursive=False)
    assert here["documents"] == []
    only, _, _ = call(library, "search_documents", query="bananas", filter={"year": 2024})
    assert [d["document_id"] for d in only["documents"]] == ["fruit"]
    one, _, _ = call(library, "search_documents", query="bananas", limit=1)
    assert len(one["documents"]) == 1
    _, is_error, _ = call(library, "search_documents")
    assert is_error


def test_search_is_pagedb_s_in_any_language(collection, library):
    """Three pages: 公司概况, 数据中心营收, and 風險因素 in traditional characters."""
    from pathlib import Path
    collection.add_document(Path(__file__).parent / "fixtures/chinese.pdf", id="zh", path="年报.pdf")
    found, _, _ = call(library, "search_documents", query="数据中心的营收")
    assert [(d["document_id"], d["matched_pages"]) for d in found["documents"]] == [("zh", [2])]
    named, _, _ = call(library, "search_documents", query="年报")
    assert [d["document_id"] for d in named["documents"]] == ["zh"]
    pages, _, _ = call(library, "search_pages", document_id="zh", query="风险")
    assert [p["page"] for p in pages["pages"]] == [3]


def test_a_document_is_named_by_id_or_path(collection, library, sample_pdf):
    for name in ("fruit", "Research/2024/fruit.pdf", "fruit.pdf"):
        got, is_error, _ = call(library, "get_outline", document_id=name)
        assert not is_error and got["document_id"] == "fruit"
    collection.add_document(sample_pdf, id="fruit2", path="Other/fruit.pdf")
    refused, is_error, _ = call(library, "get_outline", document_id="fruit.pdf")
    assert is_error and {c["document_id"] for c in refused["candidates"]} == {"fruit", "fruit2"}
    missing, is_error, _ = call(library, "get_outline", document_id="frut.pdf")
    assert is_error and missing["errorCode"] == "NOT_FOUND" and "fruit.pdf" in missing["similar"]


def test_get_outline(library, monkeypatch):
    got, is_error, _ = call(library, "get_outline", document_id="fruit")
    assert not is_error and got["outline"] == [{"level": 1, "title": "Apples", "pages": "1"},
                                               {"level": 1, "title": "Bananas", "pages": "2"}]
    none, is_error, _ = call(library, "get_outline", document_id="copy")
    assert not is_error and none["outline"] == []
    # Too long: the summaries go first, then the deepest headings.
    from pageindex import document_tools
    tree = [{"title": f"Part {i}", "start_index": i, "end_index": i, "summary": "s" * 200,
             "nodes": [{"title": f"Section {i}", "start_index": i, "end_index": i}]} for i in (1, 2)]
    monkeypatch.setattr(library._client._api._store, "get_tree", lambda doc_id: tree)
    for room, titles, summaries in ((5000, 4, True), (300, 4, False), (120, 2, False)):
        monkeypatch.setattr(document_tools, "_OUTLINE_CHARS", room)
        cut, _, _ = call(library, "get_outline", document_id="fruit")
        assert len(cut["outline"]) == titles and ("summary" in cut["outline"][0]) == summaries


def test_search_pages(library):
    got, _, _ = call(library, "search_pages", document_id="copy", query="bananas")
    assert got["pages"] == [{"page": 2}] and got["mode"] == "keyword"
    ranged, _, _ = call(library, "search_pages", document_id="copy", query="bananas", page_range="1")
    assert ranged["pages"] == []
    for wrong in ({"page_range": "5-9"}, {"page_range": "2-1"}, {"mode": "psychic"}, {"mode": "visual"}):
        _, is_error, _ = call(library, "search_pages", document_id="copy", query="x", **wrong)
        assert is_error, wrong


def test_visual_search_is_offered_when_there_is_a_model(library):
    modes = lambda: next(s for n, _, s in library.tools() if n == "search_pages")["properties"]["mode"]["enum"]
    assert modes() == ["keyword"]
    asked = []
    library.visual = lambda *args: asked.append(args) or {"pages": [{"page": 2, "relevance": 0.9}]}
    assert modes() == ["keyword", "visual"]
    got, is_error, _ = call(library, "search_pages", document_id="Other/copy.pdf", query="yellow fruit",
                            mode="visual", page_range="2-9", limit=3)
    assert not is_error and got["pages"] == [{"page": 2, "relevance": 0.9}]
    assert asked == [("copy", "yellow fruit", 2, 2, 3)]


def test_read_pages_and_zoom_in(library, monkeypatch):
    seen, is_error, blocks = call(library, "read_pages", document_id="copy", pages="1-2")
    assert not is_error and [b["type"] for b in blocks] == ["text", "text", "image", "text", "image"]
    assert [blocks[1]["text"], blocks[3]["text"]] == ["Page 1:", "Page 2:"] and blocks[2]["data"] != blocks[4]["data"]
    assert seen["path"] == "Other/copy.pdf" and seen["pages"] == [{"page": 1}, {"page": 2}]
    text, _, blocks = call(library, "read_pages", document_id="copy", pages="2,1", mode="text")
    assert [p["page"] for p in text["pages"]] == [1, 2] and "bananas" in text["pages"][1]["text"] and len(blocks) == 1
    for pages in (2, [2], "2", "2-9"):  # 3-9 are not there: what is there comes, and a word on the rest
        got, is_error, _ = call(library, "read_pages", document_id="copy", pages=pages, mode="text")
        assert not is_error and [p["page"] for p in got["pages"]] == [2] and "remaining_pages" not in got
    assert "3-9 out of range" in got["next_steps"]["summary"]
    monkeypatch.setattr(document_tools, "MAX_IMAGES", 1)
    monkeypatch.setattr(document_tools.base, "_CHAR_BUDGET", 60)
    for mode in ("image", "text"):  # what does not fit is named
        got, _, _ = call(library, "read_pages", document_id="copy", pages="1-2", mode=mode)
        assert [p["page"] for p in got["pages"]] == [1] and got["remaining_pages"] == "2"
    part, is_error, zoomed = call(library, "zoom_in", document_id="copy", page_number=1, bbox=[0, 0, 0.5, 0.25])
    assert not is_error and zoomed[2]["type"] == "image" and part["bbox"] == [0, 0, 0.5, 0.25]
    for name, wrong in (("read_pages", {"pages": "9"}), ("read_pages", {"pages": "0"}), ("read_pages", {"pages": "two"}),
                        ("read_pages", {"pages": "1", "mode": "braille"}),
                        ("zoom_in", {"page_number": 1, "bbox": [0.5, 0, 0.4, 1]}),
                        ("zoom_in", {"page_number": 1, "bbox": [0, 0, 100, 100]})):
        _, is_error, _ = call(library, name, document_id="copy", **wrong)
        assert is_error, wrong


def test_the_library_s_layout(library):
    tree, _, _ = call(library, "get_folder_structure")
    assert tree["documents"] == 2 and tree["folders"] == [
        {"path": "Other", "documents": 1},
        {"path": "Research", "documents": 1, "folders": [{"path": "Research/2024", "documents": 1}]}]
    schema, _, _ = call(library, "get_metadata_schema")
    assert schema["properties"]["year"] == {"type": "integer", "documents": 1, "minimum": 2024, "maximum": 2024}
    text = library.overview()
    assert "2 document(s)" in text and "- Research/2024 (1)" in text and '"year" (integer, in 1): 2024 to 2024' in text
    assert "Research" not in library.overview(["copy"])


def test_the_scope_holds(library):
    scope = ["fruit"]
    for name, arguments in (("read_pages", {"document_id": "copy", "pages": "1", "mode": "text"}),
                            ("get_outline", {"document_id": "Other/copy.pdf"}),
                            ("list_documents", {"path": "Other"}), ("remove_document", {"document_id": "copy"})):
        assert library.call(name, arguments, doc_ids=scope)[1], name
    found = json.loads(library.call("search_documents", {"query": "bananas"}, doc_ids=scope)[0][0]["text"])
    assert [d["document_id"] for d in found["documents"]] == ["fruit"]
    listed = json.loads(library.call("list_documents", {}, doc_ids=scope)[0][0]["text"])
    assert [f["path"] for f in listed["folders"]] == ["Research"]


def test_an_expansion_widens_the_search_as_it_comes_back(library):
    asked = []

    def expand(system, prompt):
        asked.append(prompt)
        return json.dumps({"terms": ["bananas"] if local_search.KINDS["terms"] in prompt else []})

    told = []
    blocks, _ = library.call("search_pages", {"document_id": "copy", "query": "zzzz"},
                             progress=told.append)
    assert json.loads(blocks[0]["text"])["pages"] == [] and told == []
    library.expand = expand
    blocks, _ = library.call("search_pages", {"document_id": "copy", "query": "zzzz"},
                             progress=told.append)
    assert json.loads(blocks[0]["text"])["pages"][0] == {"page": 2}
    assert told == [{"question": 0, "pages": [2]}]
    assert len(asked) == len(local_search.KINDS) and all("copy.pdf" in p for p in asked)


def test_an_expansion_that_fails_or_is_slow_is_left_out(library, monkeypatch):
    import time
    monkeypatch.setattr(local_search, "DEADLINE", 0.2)
    monkeypatch.setattr(local_search, "HEDGE", 0.1)

    def expand(system, prompt):
        if local_search.KINDS["terms"] in prompt:
            raise RuntimeError("down")
        time.sleep(0.5)
        return '{"terms": ["bananas"]}'

    library.expand = expand
    start = time.monotonic()
    blocks, is_error = library.call("search_pages", {"document_id": "copy", "query": "zzzz"})
    assert not is_error and time.monotonic() - start < 0.45
    assert json.loads(blocks[0]["text"])["pages"] == []


def test_outline_tree_reads_pagedb_outlines():
    flat = outline_tree([{"title": "A", "page": 1}, {"title": "B", "page": 3}, {"title": "C", "page": 3}], 10)
    assert [(n["title"], n["start_index"], n["end_index"]) for n in flat] == [
        ("A", 1, 2), ("B", 3, 3), ("C", 3, 10)]
    nested = outline_tree([{"title": "Part", "page": 2, "children": [{"title": "x", "page": 2},
                                                                     {"title": "y", "page": 5}]},
                           {"title": "Q", "page": 8}], 9)
    assert [(n["title"], n["end_index"]) for n in nested] == [("Part", 7), ("Q", 9)]
    assert [(n["title"], n["end_index"]) for n in nested[0]["nodes"]] == [("x", 4), ("y", 7)]
    leveled = outline_tree([{"title": "L1", "page": 1, "level": 1}, {"title": "L2", "page": 2, "level": 2},
                            {"title": "L1b", "page": 4, "level": 1}], 6)
    assert [n["title"] for n in leveled] == ["L1", "L1b"] and leveled[0]["nodes"][0]["title"] == "L2"
    tree = [{"title": "Kept", "start_index": 1, "end_index": 2}]
    assert outline_tree(tree, 2) is tree and outline_tree(None, 3) == []
