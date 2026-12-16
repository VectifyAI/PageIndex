"""Page pictures in local mode: pageindex[pagedb]."""
import base64
import json
import sys

import pytest

from conftest import build_pdf
from pageindex import PageIndexAPIError, PageIndexClient
from pageindex import agent_tools, local_pages
from pageindex.agent_tools import _tool_specs, call_tool, tool_names
from pageindex.local_api import LocalAPI

TEXT = [(40, 740 - 14 * line, 10, f"Line {line} of this page is plain text about apples.")
        for line in range(40)]


def _indexed(monkeypatch):
    def index(self, file_path):
        return [{"title": "Doc", "node_id": "0000", "start_index": 1,
                 "end_index": 1, "nodes": []}], "A test document."
    monkeypatch.setattr(LocalAPI, "_index_flash", index)


def _invoke(client, name, **arguments):
    invoke = {spec[0]: spec[3] for spec in _tool_specs(client)}[name]
    blocks, is_error = invoke(arguments)
    return json.loads(blocks[0]["text"]), blocks[1:], is_error


@pytest.fixture
def submit(tmp_path, monkeypatch):
    """Submits a PDF of ``pages`` (see build_pdf) and gives (client, doc_id)."""
    _indexed(monkeypatch)
    client = PageIndexClient(storage_path=str(tmp_path / "store"))

    def _submit(pages):
        path = tmp_path / "report.pdf"
        path.write_bytes(build_pdf(pages))
        return client, client.submit_document(str(path))["doc_id"]
    return _submit


def test_without_pagedb_documents_are_text(submit, without_pagedb, tmp_path):
    client, doc_id = submit([TEXT, "A chart"])
    assert not (tmp_path / "store" / "pagedb").exists()
    assert "view_pages" not in tool_names()
    result, pictures, is_error = _invoke(
        client, "get_page_content", doc_name="report.pdf", pages="1-2")
    assert not is_error and not pictures and "picture_pages" not in result
    with pytest.raises(PageIndexAPIError, match=r"pageindex\[pagedb\]"):
        client.page_image(doc_id, 1)
    client.delete_document(doc_id)


def test_a_folder_named_pagedb_is_not_the_package(tmp_path, monkeypatch):
    (tmp_path / "pagedb").mkdir()
    monkeypatch.setattr("sys.path", [str(tmp_path)])
    monkeypatch.delitem(sys.modules, "pagedb", raising=False)
    assert not local_pages.installed()


def test_a_pdf_kept_by_pagedb_is_not_left_behind(submit, monkeypatch, tmp_path):
    pytest.importorskip("pagedb")
    client, doc_id = submit([TEXT])
    with monkeypatch.context() as patch:
        patch.setattr(local_pages, "installed", lambda: False)
        with pytest.raises(PageIndexAPIError, match="only pagedb can open"):
            client.delete_document(doc_id)
        # a document that pagedb holds nothing of does not need it
        client.delete_document(submit([TEXT])[1])
    assert client.get_document(doc_id)["id"] == doc_id
    client.delete_document(doc_id)
    assert not list((tmp_path / "store" / "pagedb").rglob("*.pdf"))


def test_page_image(submit):
    pytest.importorskip("pagedb")
    client, doc_id = submit([TEXT, "A chart"])
    whole, part = client.page_image(doc_id, 1), client.page_image(
        doc_id, 1, box=(0, 0, 1, 0.25))
    assert whole[:2] == part[:2] == b"\xff\xd8" and whole != part
    for page, box in ((0, None), (3, None), ("1", None), (1, (0.5, 0, 0.1, 1)),
                      (1, (0, 0, 1))):
        with pytest.raises(PageIndexAPIError, match="Failed to get page image"):
            client.page_image(doc_id, page, box=box)
    with pytest.raises(PageIndexAPIError, match="not found"):
        client.page_image("pi-none", 1)


def test_a_document_pagedb_cannot_take_is_indexed(submit, monkeypatch):
    pytest.importorskip("pagedb")

    def refuse(self, *args):
        raise OSError("disk full")
    monkeypatch.setattr(local_pages.LocalPages, "add", refuse)
    with pytest.warns(UserWarning, match="report.pdf is indexed without .* disk full"):
        client, doc_id = submit([TEXT])
    assert client.get_document(doc_id)["status"] == "completed"
    result, pictures, is_error = _invoke(
        client, "view_pages", doc_name="report.pdf", pages="1")
    assert is_error and not pictures and "no page pictures" in result["error"]


def test_get_page_content_attaches_picture_pages(submit, monkeypatch):
    pytest.importorskip("pagedb")
    client, _ = submit([TEXT] + ["A chart"] * 6)
    result, pictures, _ = _invoke(
        client, "get_page_content", doc_name="report.pdf", pages="1-7")
    assert result["picture_pages"] == "2-7"
    assert result["attached_picture_pages"] == "2-6"
    assert [block["text"] for block in pictures[::2]] == [
        f"Page {page} of report.pdf:" for page in range(2, 7)]
    assert {block["type"] for block in pictures[1::2]} == {"image"}
    assert [item["page"] for item in result["content"] if "note" in item] == [7]
    assert "See pages 7 with view_pages()" in result["next_steps"]["options"][0]

    # the text does not depend on the pictures
    def fail(*args):
        raise RuntimeError("no picture")
    monkeypatch.setattr(agent_tools, "_draw", fail)
    result, pictures, is_error = _invoke(
        client, "get_page_content", doc_name="report.pdf", pages="1-2")
    assert not is_error and not pictures
    assert result["picture_pages"] == "2" and "attached_picture_pages" not in result
    assert "could not be attached" in result["next_steps"]["options"][0]


def test_pages_have_the_text_pagedb_reads(submit, monkeypatch):
    pytest.importorskip("pagedb")
    add = local_pages.LocalPages.add

    def two_texts(*args):
        assert len(add(*args)) == 2
        return ["|a|b|", None]
    monkeypatch.setattr(local_pages.LocalPages, "add", two_texts)
    client, doc_id = submit([TEXT, "A chart"])
    first, second = client.get_page_content(doc_id, "1-2")
    assert first["text"] == "|a|b|" and second["text"] == "A chart"


def test_a_submission_that_fails_to_save_keeps_no_pdf(submit, monkeypatch, tmp_path):
    pytest.importorskip("pagedb")

    def fail(*args):
        raise OSError("disk full")
    monkeypatch.setattr("pageindex.local_store.DocStore.save_document", fail)
    with pytest.raises(OSError, match="disk full"):
        submit([TEXT])
    assert not list((tmp_path / "store" / "pagedb").rglob("*.pdf"))


def test_only_the_pages_that_are_pictures_are_stored_drawn(submit, tmp_path):
    pytest.importorskip("pagedb")

    def stored():
        files = (tmp_path / "store" / "pagedb").rglob("*")
        return [path for path in files if path.suffix in (".png", ".jpeg", ".jpg")]
    client, doc_id = submit([TEXT, "A chart", TEXT])
    picture, = stored()
    _, pictures, _ = _invoke(client, "view_pages", doc_name="report.pdf", pages="1-3")
    assert base64.b64decode(pictures[3]["data"]) == picture.read_bytes()
    assert stored() == [picture]
    client.delete_document(doc_id)
    assert not stored()


def test_view_pages(submit):
    pytest.importorskip("pagedb")
    client, _ = submit([TEXT, "A chart"])
    assert "view_pages" in tool_names()
    result, pictures, is_error = _invoke(
        client, "view_pages", doc_name="report.pdf", pages="1-2")
    assert not is_error and result["returned_pages"] == "1-2"
    assert "apples" in result["content"][0]["text"]
    assert [block["type"] for block in pictures] == ["text", "image"] * 2

    box = {"x0": 0, "y0": 0.25, "x1": 1, "y1": 0.5}
    result, (label, zoomed), _ = _invoke(
        client, "view_pages", doc_name="report.pdf", pages="1", box=box)
    assert (result["page"], result["box"], result["returned_pages"]) == (1, box, "1")
    assert label["text"] == "Page 1 of report.pdf, x0 0, y0 0.25, x1 1, y1 0.5:"
    assert base64.b64decode(zoomed["data"]) != base64.b64decode(pictures[1]["data"])


@pytest.mark.parametrize("arguments, error", [
    ({"pages": "1-6"}, "at most 5 pages"),
    ({"pages": "9"}, "out of range"),
    ({"pages": "1-2", "box": {"x0": 0, "y0": 0, "x1": 1, "y1": 1}}, "single page"),
    ({"pages": "1", "box": {"x0": 0.5, "y0": 0, "x1": 0.1, "y1": 1}}, "not a part"),
    ({"pages": "1", "box": {"x0": 0}}, "not a part"),
    ({"pages": "1", "box": "top"}, "not a part"),
])
def test_view_pages_refuses(submit, arguments, error):
    pytest.importorskip("pagedb")
    client, _ = submit([TEXT, "A chart"])
    text, is_error = call_tool(client, "view_pages",
                               {"doc_name": "report.pdf", **arguments})
    assert is_error and error in json.loads(text)["error"]


def test_view_pages_keeps_to_the_chats_documents(submit):
    pytest.importorskip("pagedb")
    client, _ = submit([TEXT])
    text, is_error = call_tool(client, "view_pages", {
        "doc_name": "report.pdf", "pages": "1"}, doc_ids=["pi-other"])
    assert is_error and "not found" in json.loads(text)["error"].lower()


def test_plain_functions_give_a_picture_as_its_size(submit):
    pytest.importorskip("pagedb")
    client, _ = submit([TEXT])
    view_pages, = (tool for tool in client.agent_tools()
                   if tool.__name__ == "view_pages")
    assert "content omitted: ~" in view_pages("report.pdf", "1")
