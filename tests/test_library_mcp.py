"""The library tools, and `pageindex mcp`, which serves them over stdio."""
import json
import subprocess
import sys

import pytest

from conftest import build_pdf
from pageindex import PageIndexAPIError, PageIndexClient, cli
from pageindex.library import TOOLS, Library
from pageindex.local_api import LocalAPI
from pageindex.local_pages import library_path

pagedb = pytest.importorskip("pagedb")

TREE = [{"title": "Fruit", "node_id": "0000", "start_index": 1, "end_index": 2,
         "summary": "About fruit.",
         "nodes": [{"title": "Pears", "node_id": "0001", "start_index": 2,
                    "end_index": 2}]}]
LINES = [(40, 740 - 14 * line, 10, f"Line {line}: the harvest costs of apples.")
         for line in range(40)]


@pytest.fixture
def collection(tmp_path):
    """A library that another program keeps, with a document in each state."""
    library = pagedb.PageDB(tmp_path / "lib").create_collection("library")

    def add(path, **options):
        # A comment makes each a file of its own.
        data = build_pdf([LINES, "A chart of pears"]) + b"\n% " + path.encode()
        return library.add_document(data, path=path, **options)
    add("Research/2024/outlined.pdf", outline=TREE)
    add("Research/building.pdf").set_stage("outline", "pending")
    add("Research/plain.pdf").set_stage("outline", "skipped")
    failed = add("failed.pdf", process=False)
    failed.file_path.unlink()
    with pytest.raises(Exception):
        failed.process()
    add("queued.pdf", process=False)
    library.create_folder("Empty")
    return library


@pytest.fixture
def call(collection):
    library = Library.open(collection.path)

    def _call(name, **arguments):
        (first, *pictures), is_error = library.call(name, arguments)
        answer = json.loads(first["text"])
        assert is_error == ("error_code" in answer)
        return (answer, pictures) if name == "view_pages" else answer
    return _call


def _paths(answer):
    return [document["path"] for document in answer["documents"]]


def test_browse_documents(call):
    top = call("browse_documents")
    assert top["path"] == "" and top["folders"] == ["Empty", "Research"]
    assert _paths(top) == ["queued.pdf", "failed.pdf"]  # newest first
    assert [d["status"] for d in top["documents"]] == ["queued", "failed"]
    assert top["documents"][1]["error"]
    inner = call("browse_documents", path="/Research/")
    assert inner["path"] == "Research" and inner["folders"] == ["Research/2024"]
    assert _paths(inner) == ["Research/plain.pdf", "Research/building.pdf"]
    everything = call("browse_documents", recursive=True)
    assert len(_paths(everything)) == 5 and "folders" not in everything
    assert call("browse_documents", path="Empty") == {
        "path": "Empty", "folders": [], "documents": []}


def test_search(call):
    found = call("search_documents", questions=["cost", "zebra"], path="Research/2024")
    assert found == {"results": [
        {"question": "cost", "documents": [
            {"path": "Research/2024/outlined.pdf", "page_count": 2, "pages": [1]}]},
        {"question": "zebra", "documents": []}]}
    assert "next_steps" in call("search_documents", questions=["zebra"])
    pages = call("search_pages", path="Research/plain.pdf", questions=["pear"])
    assert pages["results"][0]["pages"] == [{"page": 2, "passage": "A chart of pears"}]


def test_get_document_and_its_outline(call):
    for path, status, outline in (
            ("Research/2024/outlined.pdf", "ready", "Fruit p.1\n    Pears p.2"),
            ("Research/building.pdf", "building", ""),
            ("Research/plain.pdf", "none", "")):
        assert call("get_document", path=path)["outline_status"] == status
        answer = call("get_document_structure", path=path)
        assert answer["structure"] == outline
        assert ("next_steps" in answer) == (not outline)
    failed = call("get_document", path="failed.pdf")
    assert failed["error"] and "outline_status" not in failed


def test_get_page_content(call):
    answer = call("get_page_content", path="Research/plain.pdf", pages="2, 1-2")
    assert [page["page"] for page in answer["pages"]] == [1, 2]
    assert "apples" in answer["pages"][0]["text"]


def test_view_pages(call):
    answer, pictures = call("view_pages", path="Research/plain.pdf", pages="1-2")
    assert [page["page"] for page in answer["pages"]] == [1, 2]
    assert [block["type"] for block in pictures] == ["text", "image"] * 2
    box = {"x0": 0, "y0": 0, "x1": 1, "y1": 0.3}
    answer, (label, zoomed) = call(
        "view_pages", path="Research/plain.pdf", pages="1", box=box)
    assert (answer["page"], answer["box"]) == (1, box)
    assert "Research/plain.pdf" in label["text"] and zoomed["data"] != pictures[1]["data"]


def test_picture_pages_come_with_their_pictures(collection):
    collection.add_document(build_pdf([LINES] + ["A chart of pears"] * 6), path="charts.pdf")
    library = Library.open(collection.path)

    def read(pages):
        (first, *pictures), _ = library.call(
            "get_page_content", {"path": "charts.pdf", "pages": pages})
        return json.loads(first["text"]), pictures
    answer, pictures = read("1-7")
    assert answer["picture_pages"] == "2-7" and "view_pages" in answer["next_steps"]
    assert [block["text"] for block in pictures[::2]] == [
        f"Page {page} of charts.pdf:" for page in range(2, 7)]
    assert ["note" in page for page in answer["pages"]] == [False] * 6 + [True]
    answer, pictures = read("1")
    assert "picture_pages" not in answer and not pictures


@pytest.mark.parametrize("name, arguments, code", [
    ("browse_documents", {"path": "Nowhere"}, "NOT_FOUND"),
    ("browse_documents", {"recursive": "yes"}, "INVALID_INPUT"),
    ("search_documents", {"questions": ["cost"], "path": "Nowhere"}, "NOT_FOUND"),
    ("search_documents", {"questions": [" "]}, "INVALID_INPUT"),
    ("search_documents", {"questions": list("abcdef")}, "INVALID_INPUT"),
    ("search_documents", {"questions": "cost"}, "INVALID_INPUT"),
    ("search_pages", {"path": "queued.pdf", "questions": ["cost"]}, "NOT_READY"),
    ("get_document", {}, "INVALID_INPUT"),
    ("get_document", {"path": "outlined.pdf"}, "NOT_FOUND"),
    ("get_document_structure", {"path": "failed.pdf"}, "NOT_READY"),
    ("get_page_content", {"path": "failed.pdf", "pages": "1"}, "NOT_READY"),
    *(("get_page_content", {"path": "Research/plain.pdf", "pages": pages}, "INVALID_INPUT")
      for pages in ("0", "1-99", "2-1", "one", "", "1-", "-1")),
    ("remove_document", {"path": "queued.pdf"}, "INVALID_INPUT"),
])
def test_mistakes_are_answers(call, name, arguments, code):
    answer = call(name, **arguments)
    assert answer["error"] and answer["error_code"] == code


@pytest.mark.parametrize("pages, box", [
    ("1-2", {"x0": 0, "y0": 0, "x1": 1, "y1": 1}),
    ("1", {"x0": 0.5, "y0": 0, "x1": 0.1, "y1": 1}), ("1", {"x0": 0}), ("1", "top")])
def test_a_box_that_is_not_part_of_a_page(call, pages, box):
    answer, pictures = call("view_pages", path="Research/plain.pdf", pages=pages, box=box)
    assert answer["error_code"] == "INVALID_INPUT" and not pictures


def test_at_most_twenty_pages_of_text_and_five_pictures(collection):
    collection.add_document(build_pdf([LINES] * 21), path="long.pdf")
    library = Library.open(collection.path)
    for name, most in (("get_page_content", 20), ("view_pages", 5)):
        for last, refused in ((most, False), (most + 1, True)):
            assert library.call(name, {"path": "long.pdf",
                                       "pages": f"1-{last}"})[1] == refused


def test_a_library_that_is_not_there_is_not_made(tmp_path, capsys):
    with pytest.raises(PageIndexAPIError, match="No library at"):
        Library.open(tmp_path / "lib" / "library")
    assert cli.main(["mcp", "--storage-path", str(tmp_path / "store")]) == 1
    assert "Submit a document" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(LocalAPI, "_index_flash",
                        lambda self, file_path: (TREE, "A test document."))
    return PageIndexClient(storage_path=str(tmp_path / "store"))


def _submit(client, tmp_path, note=""):
    path = tmp_path / "report.pdf"
    path.write_bytes(build_pdf([LINES, "A chart of pears"]) + note.encode())
    return client.submit_document(str(path))["doc_id"]


def test_submitted_documents_are_a_library(client, tmp_path):
    first = _submit(client, tmp_path)
    with pytest.warns(UserWarning, match="report_1.pdf"):
        second = _submit(client, tmp_path, "\n% another")
    library = Library.open(library_path(tmp_path / "store"))

    def listed():
        (block,), _ = library.call("browse_documents", {})
        return _paths(json.loads(block["text"]))
    assert listed() == ["report_1.pdf", "report.pdf"]
    assert client.page_image(first, 1) and client.page_image(second, 1)
    (block,), _ = library.call("get_document_structure", {"path": "report.pdf"})
    assert json.loads(block["text"])["structure"] == "Fruit p.1\n    Pears p.2"
    client.delete_document(first)
    assert listed() == ["report_1.pdf"]
    # The name is free again.
    _submit(client, tmp_path)
    assert listed() == ["report.pdf", "report_1.pdf"]


def test_a_document_whose_name_the_library_has_is_still_indexed(client, tmp_path):
    pagedb.PageDB(tmp_path / "store" / "pagedb").create_collection(
        "documents").add_document(build_pdf(["Another file"]), path="report.pdf")
    with pytest.warns(UserWarning, match="keeps its id"):
        doc_id = _submit(client, tmp_path)
    assert client.get_document(doc_id)["status"] == "completed"
    assert client.page_image(doc_id, 1)


def test_pageindex_mcp_over_stdio(collection):
    import anyio
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    async def talk():
        command = StdioServerParameters(command=sys.executable, args=[
            "-m", "pageindex", "mcp", "--library", str(collection.path)])
        async with stdio_client(command) as (read, write):
            async with ClientSession(read, write) as session:
                about = (await session.initialize()).model_dump(by_alias=True)
                tools = (await session.list_tools()).model_dump(by_alias=True)["tools"]
                path = "Research/plain.pdf"
                seen = await session.call_tool("view_pages", {"path": path, "pages": "1"})
                wrong = await session.call_tool("get_document", {"path": 5})
                return about, tools, seen.model_dump(by_alias=True), wrong.model_dump(
                    by_alias=True)
    about, tools, seen, wrong = anyio.run(talk)
    assert about["serverInfo"]["name"] == "pageindex" and about["instructions"]
    assert [tool["name"] for tool in tools] == [tool["name"] for tool in TOOLS]
    assert all(tool["annotations"]["readOnlyHint"] for tool in tools)
    assert [block["type"] for block in seen["content"]] == ["text", "text", "image"]
    assert wrong["isError"] and "INVALID_INPUT" in wrong["content"][0]["text"]


def test_serving_a_library_loads_no_llm_client():
    probe = ("import sys, pageindex.cli, pageindex.library, pageindex.library_mcp as m; "
             "m.server(object()); "
             "print([n for n in ('openai', 'litellm', 'agents', 'anthropic', 'PyPDF2', "
             "'pageindex.utils') if n in sys.modules])")
    out = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True,
                         check=True)
    assert out.stdout.strip() == "[]"
