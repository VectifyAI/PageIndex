"""Local mode's search_documents, search_pages and view_pages (local_tools): keyword search
over the pages' text, and pages seen as pictures from PageDB."""
import base64
import json

import pytest

import pageindex.page_index_classic as page_index_module
from pageindex import PageIndexClient
from pageindex.agent_tools import _tool_specs, call_tool
from conftest import build_pdf
from pageindex.local_search import rank
from pageindex.local_store import DocStore
from test_agent_tools import seed_doc as seed_json_doc

FRUIT = ["Revenue grew on apples and pears", "Bananas and the banana supply chain",
         "Risk factors: weather, pests", "Apples again, in the appendix"]


def seed_doc(store_path, doc_id, name, *, description="A test document", pages):
    """A document in PageDB, its PDF's pages holding these lines."""
    from pathlib import Path
    pdf = Path(store_path).parent / f"{doc_id}.pdf"
    pdf.parent.mkdir(parents=True, exist_ok=True)
    pdf.write_bytes(build_pdf(pages))
    meta = {"id": doc_id, "name": name, "description": description, "status": "completed",
            "createdAt": "2026-08-01T10:00:00", "pageNum": len(pages), "folderId": None,
            "metadata": None, "mode": "standard"}
    tree = [{"title": "Doc", "node_id": "0000", "start_index": 1, "end_index": len(pages), "nodes": []}]
    DocStore(store_path).save_document(doc_id, meta, tree, pdf_path=str(pdf))
    return doc_id


@pytest.fixture
def store_path(tmp_path):
    return str(tmp_path / "store")


@pytest.fixture
def client(store_path):
    return PageIndexClient(storage_path=store_path)


def run(client, name, **arguments):
    text, is_error = call_tool(client, name, arguments)
    return json.loads(text), is_error


@pytest.fixture
def pagedb_doc(client, sample_pdf, monkeypatch):
    """sample.pdf ("Hello page one about apples", "Second page about bananas") in PageDB."""
    monkeypatch.setattr(page_index_module, "page_index_main",
                        lambda doc, opt=None, logger=None, page_list=None: {
                            "doc_description": "A sample.", "structure": [
                                {"title": "All", "start_index": 1, "end_index": 2,
                                 "node_id": "0000", "summary": "s", "nodes": []}]})
    return client.submit_document(sample_pdf, mode="standard")["name"]


def test_search_pages_ranks_by_the_questions_words(client, store_path):
    seed_doc(store_path, "pi-f", "fruit.pdf", pages=FRUIT)
    out, is_error = run(client, "search_pages", doc_name="fruit.pdf",
                        questions=["How did apples do?", "What about bananas?", "zzz"])
    assert not is_error
    apples, bananas, nothing = out["results"]
    assert [p["page"] for p in apples["pages"]] == [4, 1] or [p["page"] for p in apples["pages"]] == [1, 4]
    assert bananas["pages"] == [{"page": 2}] and "more_pages" not in bananas
    assert nothing["pages"] == []
    ranged, _ = run(client, "search_pages", doc_name="fruit.pdf", questions=["apples"], start_page=2)
    assert ranged["results"][0]["pages"] == [{"page": 4}]
    exact, _ = run(client, "search_pages", doc_name="fruit.pdf", questions=["apples"], top_k=1)
    assert len(exact["results"][0]["pages"]) == 1


def test_search_pages_refuses_what_it_cannot_do(client, store_path):
    seed_doc(store_path, "pi-f", "fruit.pdf", pages=FRUIT)
    for arguments, words in (({"questions": []}, "questions"), ({"questions": ["a"], "top_k": 0}, "top_k"),
                             ({"questions": ["a"], "start_page": 9}, "No pages from 9")):
        out, is_error = run(client, "search_pages", doc_name="fruit.pdf", **arguments)
        assert is_error and words in out["error"]
    out, is_error = run(client, "search_pages", doc_name="fruti.pdf", questions=["a"])
    assert is_error and "fruit.pdf" in out["similar_files"]


def test_search_documents_by_pages_and_names(client, store_path):
    seed_doc(store_path, "pi-f", "fruit.pdf", pages=FRUIT)
    seed_doc(store_path, "pi-w", "weather.pdf", description="Rainfall statistics",
             pages=["Monthly rainfall in millimetres"])
    out, is_error = run(client, "search_documents", questions=["bananas", "rainfall", "nothing here zz"])
    assert not is_error
    bananas, rain, nothing = out["results"]
    assert [d["name"] for d in bananas["documents"]] == ["fruit.pdf"]
    assert [d["name"] for d in rain["documents"]] == ["weather.pdf"]
    assert nothing["documents"] == []
    fruit, = bananas["documents"]
    assert fruit["id"] == "pi-f" and fruit["matched_pages"] == [2]
    assert fruit["preview"].endswith("Revenue grew on apples and pears")
    named, _ = run(client, "search_documents", questions=["statistics"])
    assert named["results"][0]["documents"][0]["matched_pages"] == []  # its description only


def test_a_document_ranks_half_by_its_name_and_half_by_its_best_page():
    ranked = lambda names, pages: [(d, found) for d, _, found in rank(names, pages, 10)]
    # Alike in their pages: the name decides; alike in their names: the pages do.
    assert ranked({"y24": 2.0}, [("y23", 1, 5.0), ("y24", 1, 5.0)])[0][0] == "y24"
    assert ranked({"y23": 2.0, "y24": 2.0}, [("y23", 2, 5.0), ("y24", 1, 4.0)])[0][0] == "y23"
    # By the best page, not by how many match; with its best pages, best first.
    many = [("many", p, 3.0) for p in (1, 2, 3, 4)]
    assert ranked({}, [("best", 7, 6.0), *many]) == [("best", (7,)), ("many", (1, 2, 3))]
    # The best of either half is found, a document matched by its name alone with no pages.
    assert {d for d, _ in ranked({"scan": 1.0}, [("y23", 1, 5.0)])} == {"scan", "y23"}
    assert ranked({"scan": 1.0}, []) == [("scan", ())]
    assert ranked({}, []) == []


def test_a_document_far_below_the_first_is_left_out():
    pages = [("right", 1, 10.0)] + [(f"paper{i}", 1, 1.0) for i in range(12)]
    assert [d for d, _, _ in rank({"right": 3.0}, pages, 20)] == ["right"]
    scores = [s for _, s, _ in rank({}, [("a", 1, 4.0), ("b", 1, 1.0), ("c", 1, 0.9)], 20)]
    assert scores == [0.5, 0.125]  # c, below a quarter of the first, is left out


def test_view_pages_gives_pictures_after_their_labels(client, pagedb_doc):
    (_, _, _, invoke), = [s for s in _tool_specs(client) if s[0] == "view_pages"]
    blocks, is_error = invoke({"doc_name": pagedb_doc, "pages": "1-2"})
    assert not is_error
    envelope = json.loads(blocks[0]["text"])
    assert envelope["returned_pages"] == "1-2"
    assert [c["page"] for c in envelope["content"]] == [1, 2]
    assert [b["type"] for b in blocks[1:]] == ["text", "image", "text", "image"]
    assert blocks[1]["text"] == f"Page 1 of {pagedb_doc}:"
    assert base64.b64decode(blocks[2]["data"])[:2] == b"\xff\xd8" and blocks[2]["mimeType"] == "image/jpeg"

    blocks, is_error = invoke({"doc_name": pagedb_doc, "pages": "2",
                               "box": {"x0": 0, "y0": 0, "x1": 0.5, "y1": 0.3}})
    assert not is_error and json.loads(blocks[0]["text"])["returned_pages"] == "2"
    assert blocks[1]["text"].startswith("Page 2 of") and blocks[2]["type"] == "image"


def test_view_pages_refusals(client, store_path, pagedb_doc):
    for arguments, words in (({"pages": "1-2", "box": {"x0": 0, "y0": 0, "x1": 1, "y1": 1}}, "single page"),
                             ({"pages": "1", "box": {"x0": 0.5, "y0": 0, "x1": 0.4, "y1": 1}}, "top left"),
                             ({"pages": "9"}, "out of range")):
        out, is_error = run(client, "view_pages", doc_name=pagedb_doc, **arguments)
        assert is_error and words in out["error"], out
    seed_json_doc(store_path, "pi-old", "old.pdf")  # stored as JSON, before pictures were kept
    out, is_error = run(client, "view_pages", doc_name="old.pdf", pages="1")
    assert is_error and "before page pictures" in out["error"]


def test_documents_kept_as_json_are_not_searched(client, store_path):
    seed_json_doc(store_path, "pi-old", "old.pdf")  # pages about apples and bananas
    out, is_error = run(client, "search_documents", questions=["bananas"])
    assert not is_error and out["results"][0]["documents"] == []
    seed_doc(store_path, "pi-f", "fruit.pdf", pages=FRUIT)
    out, _ = run(client, "search_documents", questions=["bananas"])
    assert [d["name"] for d in out["results"][0]["documents"]] == ["fruit.pdf"]
    out, is_error = run(client, "search_pages", doc_name="old.pdf", questions=["bananas"])
    assert not is_error and out["results"][0]["pages"] == []
