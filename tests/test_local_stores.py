"""Local mode over its store, PageDB: documents, places, search, pictures and outlines."""
import base64
import functools
import json
import shutil
import sqlite3
import sys
import threading
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest
from PyPDF2 import PdfReader, PdfWriter

from conftest import build_pdf, exit_code_in_forked_child
from pageindex import (PageIndexAPIError, PageIndexClient, PageOutlineClient,
                       agent_tools, cli, local_api)
from pageindex.agent_tools import _tool_specs, call_tool
from pageindex.flash import page_index_flash
from pageindex.flash.api import PDFIUM_LOCK
from pageindex.local_api import LocalAPI
from pageindex.local_relevance_search import listed
from pageindex.local_search import passages

TEXT = [(40, 740 - 14 * line, 10, f"Line {line}: the harvest costs of apples.")
        for line in range(40)]
CHART = "A chart of pears"
TREE = [{"title": "Fruit", "node_id": "0000", "start_index": 1, "end_index": 2,
         "summary": "About fruit.",
         "nodes": [{"title": "Pears", "node_id": "0001", "start_index": 2,
                    "end_index": 2, "nodes": []}]}]
_INDEX_FLASH = LocalAPI._index_flash


def _folder_ids(client):
    return {row["path"]: row["id"] for row in client.list_folders()["folders"]}


@pytest.fixture(autouse=True)
def _outline(monkeypatch):
    """Documents are given TREE for an outline, and a description."""
    monkeypatch.setattr(LocalAPI, "_index_flash", lambda self, path: (
        json.loads(json.dumps(TREE)), "A test document."))


@pytest.fixture
def client(tmp_path):
    return PageIndexClient(storage_path=str(tmp_path / "store"))


@pytest.fixture
def submit(client, tmp_path):
    def _submit(name="report.pdf", pages=(TEXT, CHART), **options):
        path = tmp_path / name
        # A file of another name is another file, with the same pages too.
        path.write_bytes(build_pdf(pages) + f"\n% {name}".encode())
        return client.submit_document(str(path), **options)["doc_id"]
    return _submit


def _run(client, name, collection_id=None, **arguments):
    text, is_error = call_tool(client, collection_id, name, arguments)
    assert is_error == ("errorCode" in json.loads(text))
    return json.loads(text)


def _pictures(client, name, collection_id=None, **arguments):
    invoke = {spec[0]: spec[3] for spec in _tool_specs(client, collection=collection_id)}[name]
    blocks, _ = invoke(arguments)
    return json.loads(blocks[0]["text"]), blocks[1:]


def _paths(answer):
    return [document["path"] for document in answer["documents"]]


# ── the store ──

def test_a_machine_without_pagedb(tmp_path, monkeypatch):
    monkeypatch.setattr(local_api, "installed", lambda: False)
    with pytest.raises(PageIndexAPIError, match="pip install pagedb"):
        PageIndexClient(storage_path=str(tmp_path / "store"))


def test_a_folder_named_pagedb_is_not_the_package(tmp_path, monkeypatch):
    (tmp_path / "pagedb").mkdir()
    monkeypatch.setattr("sys.path", [str(tmp_path)])
    monkeypatch.delitem(sys.modules, "pagedb", raising=False)
    assert not local_api.installed()


def test_a_projects_own_docs_folder_is_no_library(client, submit, tmp_path):
    """Where storage_path is the project's folder."""
    (tmp_path / "store" / "docs" / "guide").mkdir(parents=True)
    assert client.list_documents()["total"] == 0
    submit()
    assert client.list_documents()["total"] == 1


def test_a_library_in_json_files_is_refused(tmp_path, capsys):
    """Not a new, empty library beside the documents that are there."""
    store = tmp_path / "store"
    (store / "docs" / "pi-1").mkdir(parents=True)
    (store / "docs" / "pi-1" / "doc.json").write_text("{}")
    with pytest.raises(PageIndexAPIError, match="0.8.13 or earlier.*Submit their PDFs again"):
        PageIndexClient(storage_path=str(store))
    assert cli.main(["mcp", "--storage-path", str(store)]) == 1
    assert "Submit their PDFs again" in capsys.readouterr().err
    (store / "docs").rename(tmp_path / "aside")
    assert PageIndexClient(storage_path=str(store)).list_documents()["total"] == 0


# ── submitting ──

def test_a_submission_that_fails_leaves_nothing(client, submit, tmp_path, monkeypatch):
    def fail(*args, **options):
        raise OSError("disk full")
    import pagedb
    for owner, method in ((pagedb.Collection, "add_document"), (LocalAPI, "_index_flash"),
                          (pagedb.Document, "set_outline"),
                          (pagedb.Document, "update_metadata")):
        with monkeypatch.context() as patch:
            patch.setattr(owner, method, fail)
            with pytest.raises((OSError, PageIndexAPIError), match="disk full"):
                submit()
        assert client.list_documents()["total"] == 0
        assert not list((tmp_path / "store").rglob("*.pdf"))
    submit()
    assert client.list_documents()["total"] == 1


def test_a_submission_that_was_killed_is_finished_by_the_next(client, submit, tmp_path):
    first = submit()
    client.delete_document(first)
    client._api._own().add_document(
        str(tmp_path / "report.pdf"), path="/", metadata={"pageindex": {}})
    assert client.list_documents()["total"] == 0
    doc_id = submit()
    assert [d["id"] for d in client.list_documents()["documents"]] == [doc_id]
    assert client._api.get_tree(doc_id)


@pytest.mark.xfail(strict=True, reason="PageDB 0.1.0a7 gives each page the next one's text")
def test_the_pages_after_one_that_is_not_marked_as_a_page_keep_their_text(client, tmp_path):
    path = tmp_path / "report.pdf"
    path.write_bytes(build_pdf(["One", "Two", "Three"]).replace(
        b"/Type /Page /Parent", b"/Tipe /Page /Parent", 1))
    client.submit_document(str(path))
    answer = _run(client, "read_pages", mode="text", path="report.pdf", pages="2-3")
    assert [page["text"] for page in answer["content"]] == ["Two", "Three"]


def test_a_pdf_that_counts_too_many_pages_has_its_picture_pages(client, tmp_path):
    path = tmp_path / "report.pdf"
    path.write_bytes(build_pdf([TEXT, CHART]).replace(b"/Count 2", b"/Count 5"))
    doc_id = client.submit_document(str(path))["doc_id"]
    assert client._api.picture_pages(doc_id) == [2]


def test_a_pdf_that_counts_its_pages_wrong_is_kept(client, tmp_path):
    path = tmp_path / "report.pdf"
    path.write_bytes(build_pdf([TEXT, CHART]).replace(b"/Count 2", b"/Count 5"))
    client.submit_document(str(path))
    answer = _run(client, "read_pages", mode="text", path="report.pdf", pages="1-5")
    assert answer["returned_pages"] == "1-2" and CHART in answer["content"][1]["text"]


def test_a_document_is_not_listed_until_it_is_indexed(client, submit, monkeypatch):
    seen = []

    def index(self, path):
        seen.append((client.list_documents()["total"],
                     len(_run(client, "list_documents")["documents"])))
        return json.loads(json.dumps(TREE)), None
    monkeypatch.setattr(LocalAPI, "_index_flash", index)
    submit()
    assert seen == [(0, 0)] and client.list_documents()["total"] == 1


def test_a_file_sent_twice_at_once_is_submitted_one_after_the_other(
        client, submit, monkeypatch):
    both, indexed, came = threading.Barrier(2), [], []

    def index(self, *args):
        indexed.append(None)
        fails = len(indexed) == 1
        try:
            both.wait(timeout=1)  # for the other to be here too, which it is not to be
        except threading.BrokenBarrierError:
            pass
        if fails:
            raise RuntimeError("no outline")
        return json.loads(json.dumps(TREE)), None
    monkeypatch.setattr(LocalAPI, "_index_flash", index)

    def send():
        try:
            came.append(submit("a.pdf"))
        except PageIndexAPIError as e:
            came.append(str(e))
    threads = [threading.Thread(target=send) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    failed, doc_id = came
    assert failed.endswith("no outline")
    assert [d["id"] for d in client.list_documents()["documents"]] == [doc_id]
    assert submit("a.pdf") == doc_id and len(indexed) == 2


def test_what_is_kept_of_a_document(client, submit):
    doc_id = submit(metadata={"year": 2026, "bad": "a\udcffb"})
    document = client.get_document(doc_id)
    assert (document["name"], document["description"], document["status"],
            document["pageNum"], document["metadata"]["year"]) == (
        "report.pdf", "A test document.", "completed", 2, 2026)
    root, = client._api.get_tree(doc_id)
    assert (root["title"], root["summary"], root["nodes"][0]["title"]) == (
        "Fruit", "About fruit.", "Pears")
    assert [page["page"] for page in client.get_page_content(doc_id, "1-2")] == [1, 2]
    client.delete_document(doc_id)
    with pytest.raises(PageIndexAPIError, match="not found"):
        client.get_document(doc_id)


# ── folders ──

def test_folders(client, submit):
    research = client.create_folder("Research")["folder"]["id"]
    inner = client.create_folder("2024", parent_folder_id=research)["folder"]
    assert (inner["name"], inner["parent_folder_id"]) == ("2024", research)
    other = client.create_folder("Research 2")["folder"]["id"]
    assert len({research, inner["id"], other}) == 3
    for name, options, said in (("2024", {"parent_folder_id": research}, "already exists"),
                                ("x", {"parent_folder_id": "Nowhere"}, "Folder not found"),
                                ("root", {}, "library root")):
        with pytest.raises(PageIndexAPIError, match=said):
            client.create_folder(name, **options)

    top, deep = submit("top.pdf"), submit("deep.pdf", folder_id=inner["id"])
    beside = submit("beside.pdf", folder_id=other)
    assert client.get_document(deep)["folderId"] == inner["id"]
    assert client.get_document(deep)["path"] == "Research/2024/deep.pdf"
    assert _folder_ids(client)["Research/2024"] == inner["id"]

    def listed(**scope):
        return {row["id"] for row in client.list_documents(**scope)["documents"]}
    assert listed() == {top, deep, beside}
    assert listed(folder_id="root") == {top}
    assert listed(folder_id=research) == set()
    assert listed(folder_id=research, recursive=True) == {deep}
    assert {row["id"]: (row["file_count"], row["children_count"])
            for row in client.list_folders()["folders"]} == {
        research: (0, 1), inner["id"]: (1, 0), other: (1, 0)}
    assert [row["id"] for row in client.list_folders(research)["folders"]] == [
        inner["id"]]

    assert client.update_document(top, folder_id=research)["folderId"] == research
    assert client.get_document(top)["path"] == "Research/top.pdf"
    assert client.delete_folder(research) == {
        "folder_id": research, "deleted": True, "deleted_documents": 2,
        "deleted_folders": 2, "surviving_folders": 0}
    assert listed() == {beside}
    with pytest.raises(PageIndexAPIError, match="Folder not found"):
        client.delete_folder(research)


def test_a_folder_is_renamed_and_moved_with_what_is_in_it(client, submit, tmp_path):
    year = client.create_folder("Research/2024", "This year's")["folder"]
    inner = client.create_folder("Research/2024/Q1", "The first")["folder"]
    for path in ("Research 2", "Archive", "Research/2024 b"):
        client.create_folder(path)
    deep, beside = submit("deep.pdf", path="Research/2024/Q1/"), submit("b.pdf", path="Research 2/")

    def folders():
        return {row["path"]: (row["id"], row["description"], row["document_count"])
                for row in client.list_folders()["folders"]
                if row["id"] in (year["id"], inner["id"])}

    renamed = client.update_folder(path="Research/2024", new_path="Research/2023")
    assert renamed == {"folder": {
        "id": year["id"], "name": "2023", "description": "This year's",
        "parent_folder_id": year["parent_folder_id"]}}
    client.update_folder(year["id"], new_path="/Archive/2023/", description="Last year's")
    client = PageIndexClient(storage_path=str(tmp_path / "store"))
    assert folders() == {"Archive/2023": (year["id"], "Last year's", 1),
                         "Archive/2023/Q1": (inner["id"], "The first", 1)}
    assert client.get_document(deep)["folderId"] == inner["id"]
    assert client.get_document(deep)["path"] == "Archive/2023/Q1/deep.pdf"
    assert client.get_document_id("Archive/2023/Q1/deep.pdf") == deep
    assert client.get_document(beside)["path"] == "Research 2/b.pdf"
    assert client.update_folder(year["id"], description="")["folder"]["description"] == ""
    client.update_folder(path="Archive", new_path="Archive")  # where it is

    before = client.list_folders()
    for place, status, said in (
            ({"path": "Archive/2023", "new_path": "Research 2"}, 409, "'Research 2' already"),
            ({"path": "Archive", "new_path": "Archive/2023/Archive"}, 400, "into itself"),
            ({"path": "Archive/2023", "new_path": "Nowhere/2023"}, 404, "No folder at path"),
            ({"path": "Nowhere", "new_path": "Here"}, 404, "No folder at path"),
            ({"path": "Archive", "new_path": "root"}, None, "library root"),
            ({"path": "/", "new_path": "Here"}, 400, "the library itself")):
        with pytest.raises(PageIndexAPIError, match=said) as raised:
            client.update_folder(**place)
        assert raised.value.status_code == status
    for call in (lambda: client.update_folder("root", description="x"),
                 lambda: client.delete_folder("root")):
        with pytest.raises(PageIndexAPIError, match="root is not a folder") as raised:
            call()
        assert raised.value.status_code == 404
    assert client.list_folders() == before

    # What is made where it was is another folder.
    assert client.create_folder("Research/2024")["folder"]["id"] != year["id"]


def test_a_folder_of_a_collection_is_renamed_and_moved(client, submit):
    papers = client.create_collection("Papers")["collection"]["id"]
    others = client.create_collection("Others")["collection"]["id"]
    client.create_folder("2024")
    moved, beside, other = (
        submit(collection_id=papers, path="2024/Q1/a.pdf"),
        submit(collection_id=papers, path="2024 b/a.pdf"),
        submit(collection_id=others, path="2024/Q1/a.pdf"))

    def move(path, new_path):
        return client.update_folder(path=path, new_path=new_path, collection_id=papers)
    assert move("2024", "Reports/2023/") == {
        "collection_id": papers, "path": "Reports/2023", "document_count": 1}
    assert [client.get_document(one)["path"] for one in (moved, beside, other)] == [
        "Reports/2023/Q1/a.pdf", "2024 b/a.pdf", "2024/Q1/a.pdf"]
    move("Reports/2023/Q1", "Q1")
    assert [row["path"] for row in client.list_folders(collection_id=papers)["folders"]] == [
        "2024 b", "Q1"]
    submit(collection_id=papers, path="Reports.pdf")

    for path, new_path, status, said in (
            ("Q1", "2024 b", 409, "already exists"), ("Q1", "Reports.pdf", 409, "a document"),
            ("Q1", "Reports.pdf/in", 409, "cannot hold one"), ("Q1", "Q1/in", 400, "itself"),
            ("Reports", "R", 404, "no folder at path"), ("Q1", "/", 400, "not a folder")):
        with pytest.raises(PageIndexAPIError, match=said) as raised:
            move(path, new_path)
        assert raised.value.status_code == status
    with pytest.raises(PageIndexAPIError, match="has a path and no more"):
        client.update_folder(path="Q1", collection_id=papers, description="x")
    assert client.get_document(moved)["path"] == "Q1/a.pdf"


def test_what_pagedb_has_no_room_for_is_an_error_of_this_package(client, submit):
    client.create_folder("2024")
    client.create_folder("taken.pdf")
    submit("a.pdf", path="2024/")
    moved = submit("b.pdf", path="2024/")
    accent, letters = "Caf\u00e9", "Cafe\u0301"
    client.create_collection(accent)
    papers = client.create_collection("Papers")["collection"]["id"]
    before = client.list_folders(), client.list_collections(), client.list_documents()
    for refused, said in (
            (lambda: client.create_folder("2024/a.pdf"), "2024/a.pdf is a document"),
            (lambda: client.update_folder(path="taken.pdf", new_path="2024/a.pdf"),
             "2024/a.pdf is a document"),
            (lambda: client.create_collection(letters), "a collection named"),
            (lambda: client.update_collection(papers, name=letters), "a collection named")):
        with pytest.raises(PageIndexAPIError, match=said) as raised:
            refused()
        assert raised.value.status_code == 409
    assert before == (
        client.list_folders(), client.list_collections(), client.list_documents())
    assert client.get_document(moved)["path"] == "2024/b.pdf"


def test_the_folders_another_program_made_have_ids(tmp_path):
    import pagedb
    theirs = pagedb.PageDB(tmp_path / "store" / "pagedb" / "documents").create_collection(
        "default", id="default")
    theirs.create_folder("Research/2024")
    client = PageIndexClient(storage_path=str(tmp_path / "store"))
    research, year = map(_folder_ids(client).get, ("Research", "Research/2024"))
    client.update_folder(research, new_path="Archive")
    theirs.create_folder("Research/2024")
    assert _folder_ids(client)["Archive/2024"] == year
    ids = [row["id"] for row in client.list_folders()["folders"]]
    assert len(set(ids)) == 4 and research in ids


def test_the_collections_another_program_made(tmp_path):
    import pagedb
    (tmp_path / "report.pdf").write_bytes(build_pdf([TEXT]))
    library = pagedb.PageDB(tmp_path / "store" / "pagedb" / "documents")
    library.create_collection("Papers", metadata={"owner": "Li"}).add_document(
        tmp_path / "report.pdf", path="2024/report.pdf")
    client = PageIndexClient(storage_path=str(tmp_path / "store"))
    listed, = client.list_collections()["collections"]
    assert (listed["name"], listed["document_count"]) == ("Papers", 1) and listed["created_at"]
    client.update_collection(listed["id"], description="What we read")
    inside = client.get_document_id("2024/report.pdf", collection_id=listed["id"])
    client.update_document(inside, collection_id=listed["id"], path="2025/")
    theirs, = library.list_collections()
    assert theirs.list_documents()[0].path == "2025/report.pdf"
    assert theirs.metadata["owner"] == "Li" and theirs.metadata["description"] == "What we read"


def test_the_default_collection_is_known_wherever_its_folder_is(client, submit, tmp_path):
    """And no other is taken for it, whatever its name."""
    for name in ("default", "Default"):
        with pytest.raises(PageIndexAPIError, match="already exists"):
            client.create_collection(name)
    named = client.create_collection("documents")["collection"]["id"]  # as the folder is
    ours, theirs = submit("a.pdf"), submit("b.pdf", collection_id=named)
    client.create_folder("2024")
    listed, = client.list_collections()["collections"]
    assert (listed["id"], listed["name"], listed["document_count"]) == (named, "documents", 1)
    assert [row["id"] for row in client.list_documents(folder_id="root")["documents"]] == [ours]
    assert [row["id"] for row in client.list_documents(collection_id=named)["documents"]] == [
        theirs]
    copy = LocalAPI("", library=shutil.copytree(client._api._library, tmp_path / "copy"))
    assert [[row["id"] for row in copy.list_documents(collection_id=place)["documents"]]
            for place in (None, named)] == [[ours], [theirs]]
    client.delete_collection(named)
    assert [row["id"] for row in client.list_documents()["documents"]] == [ours]
    assert _folder_ids(client)["2024"]


def test_a_folder_is_found_by_the_name_it_was_created_with(client, submit):
    """A folder's name is kept with its brackets, quotes and spaces in one form."""
    for given, kept in [("合同（2024）", "合同(2024)"), ("Ray’s  notes", "Ray's notes")]:
        assert client.create_folder(given)["folder"]["name"] == kept
        client.create_folder(f"{given}/Q1")
        doc_id = submit("a.pdf", path=f"{given}/Q1/")
        for path in (given, kept):
            listing = client.list_documents(path=f"/{path}/", recursive=True)
            assert [row["id"] for row in listing["documents"]] == [doc_id]
            listing = client.list_documents(path=f"{path}/Q1")
            assert [row["id"] for row in listing["documents"]] == [doc_id]


def test_a_folder_of_the_library_by_its_path(client, submit):
    inner = client.create_folder(" 2024\\Q3/")["folder"]  # its parent too
    year = _folder_ids(client)["2024"]
    assert (_folder_ids(client)["2024/Q3"], year) == (inner["id"], inner["parent_folder_id"])
    october = client.create_folder("Q4/Oct", parent_folder_id=year)["folder"]["id"]
    assert _folder_ids(client)["2024/Q4/Oct"] == october
    with pytest.raises(PageIndexAPIError, match="already exists"):
        client.create_folder("2024/Q3")

    top = submit("top.pdf", path="/")
    year = submit("year.pdf", path="2024/")
    q3 = submit("q3.pdf", path="/2024//Q3/")
    assert [client.get_document(one)["path"] for one in (top, year, q3)] == [
        "top.pdf", "2024/year.pdf", "2024/Q3/q3.pdf"]

    def listed(**scope):
        return {row["id"] for row in client.list_documents(**scope)["documents"]}
    assert listed(path="/") == {top}
    assert listed(path="2024") == {year} and listed(path="2024", recursive=True) == {year, q3}
    assert listed(path="/", recursive=True) == {top, year, q3}
    assert {row["path"]: (row["document_count"], row["file_count"])
            for row in client.list_folders()["folders"]} == {
        "2024": (2, 1), "2024/Q3": (1, 1), "2024/Q4": (0, 0), "2024/Q4/Oct": (0, 0)}
    assert [(row["path"], row["document_count"])
            for row in client.list_folders(_folder_ids(client)["2024"])["folders"]] == [
        ("2024/Q3", 1), ("2024/Q4", 0)]

    for call, status, said in (
            (lambda: submit("a.pdf", path="2024"), 400, 'ends in "/": "2024/"'),
            (lambda: submit("a.pdf", path="2024/b.pdf"), 400, 'ends in "/"'),
            (lambda: submit("a.pdf", path="2025/"), 404, "No folder at path '2025'"),
            (lambda: client.list_documents(path="2025"), 404, "No folder at path '2025'"),
            (lambda: client.list_documents(path="2024", folder_id="2024"), 400, "one of them"),
            (lambda: client.delete_folder(path="/"), 400, "the library itself"),
            (lambda: client.delete_folder(), 400, "the library itself")):
        with pytest.raises(PageIndexAPIError, match=said) as raised:
            call()
        assert raised.value.status_code == status
    assert client.delete_folder(path="2024/")["deleted_documents"] == 2
    assert listed() == {top}


def test_a_file_that_is_there_already_is_not_stored_again(client, submit):
    papers = client.create_collection("Papers")["collection"]["id"]
    client.create_folder("2024")
    same = ("the same", CHART)
    for name, scope in (("a.pdf", {}), ("b.pdf", {"path": "2024/"}),
                        ("c.pdf", {"collection_id": papers}),
                        ("d.pdf", {"collection_id": papers, "path": "2024/"}),
                        ("e.pdf", {"collection_id": papers, "path": "2024/named.pdf"})):
        first = submit(name, same, **scope)
        before = client.get_document(first)
        assert submit(name, same, metadata={"year": 2024}, **scope) == first
        assert submit(name, same, **scope) == first
        assert client.get_document(first) == {**before, "metadata": {"year": 2024}}
    assert client.list_documents()["total"] == 2
    assert client.list_documents(collection_id=papers)["total"] == 3

    # In another place it is another document, and so is another file of its name.
    elsewhere = submit("a.pdf", same, path="2024/")
    with pytest.warns(UserWarning, match='stored as "a_1.pdf"'):
        other = submit("a.pdf", ("another", CHART))
    assert client.list_documents()["total"] == 4
    with pytest.warns(UserWarning, match='stored as "a_1.pdf"'):
        assert submit("a.pdf", ("another", CHART)) == other != elsewhere


def test_documents_of_one_name_in_two_folders(client, submit):
    ids = {}
    for folder in ("2024", "2025"):
        client.create_folder(folder)
        ids[folder] = submit("a.pdf", (f"In {folder}", CHART), path=f"{folder}/")
        assert client.get_document(ids[folder])["path"] == f"{folder}/a.pdf"
    for folder, doc_id in ids.items():
        assert client.get_document_id(f"{folder}/a.pdf") == doc_id
        page, = _run(client, "read_pages", mode="text", path=f"{folder}/a.pdf",
                     pages="1")["content"]
        assert page["text"] == f"In {folder}"
        citation, = client.get_citations(f"So it says <doc={folder}/a.pdf;page=1>.")
        assert citation["doc_id"] == doc_id
    with pytest.raises(PageIndexAPIError, match="names 2 documents"):
        client.get_document_id("a.pdf")
    assert all(f"{folder}/a.pdf" in client.document_context(list(ids.values()))
               for folder in ids)


def test_the_folders_of_a_collection(client, submit):
    papers = client.create_collection("Papers")["collection"]["id"]
    assert client.list_folders(collection_id=papers) == {"folders": [], "total": 0}
    ids = {path: submit(path.rpartition("/")[2], (path, CHART), collection_id=papers, path=path)
           for path in ("top.pdf", "2024/a.pdf", "2024/Q3/a.pdf", "2024/Q3/b.pdf")}

    def paths(**scope):
        return sorted(d["path"] for d in client.list_documents(
            collection_id=papers, **scope)["documents"])
    assert paths() == paths(path="/", recursive=True) == sorted(ids)
    assert paths(path="/") == ["top.pdf"]
    assert paths(path="2024") == ["2024/a.pdf"]
    assert paths(path="2024", recursive=True) == ["2024/Q3/a.pdf", "2024/Q3/b.pdf", "2024/a.pdf"]
    assert client.list_folders(collection_id=papers) == {"folders": [
        {"path": "2024", "document_count": 3}, {"path": "2024/Q3", "document_count": 2}],
        "total": 2}

    other = client.create_collection("Other")["collection"]["id"]
    there = submit("a.pdf", ("elsewhere", CHART), collection_id=other, path="2024/a.pdf")
    with pytest.raises(PageIndexAPIError, match="No document named"):
        client.get_document_id("2024/a.pdf")
    assert client.get_document_id("2024/a.pdf", collection_id=other) == there
    assert client.get_document_id("2024/a.pdf", collection_id=papers) == ids["2024/a.pdf"]

    for call, status in ((lambda: client.list_folders("root", papers), 400),
                         (lambda: client.delete_folder(path="/", collection_id=papers), 400),
                         (lambda: client.delete_folder(collection_id=papers), 400),
                         (lambda: client.delete_folder(path="top.pdf", collection_id=papers), 404),
                         (lambda: client.delete_folder(path="2023", collection_id=papers), 404)):
        with pytest.raises(PageIndexAPIError) as raised:
            call()
        assert raised.value.status_code == status
    assert client.delete_folder(path="2024/Q3", collection_id=papers) == {
        "collection_id": papers, "path": "2024/Q3", "deleted": True, "deleted_documents": 2}
    assert paths() == ["2024/a.pdf", "top.pdf"]
    assert client.get_document_id("2024/a.pdf", collection_id=other) == there


def test_a_chat_is_told_of_its_folder(client, submit):
    from pageindex.agent_tools import targeting_block
    papers = client.create_collection("Papers")["collection"]["id"]
    submit("a.pdf", collection_id=papers, path="2024/a.pdf")
    text, held_to = targeting_block(client, None, None, papers, "2024/")
    assert held_to == papers and "folder: 2024, in collection: Papers" in text
    assert ('list_documents(path="2024", recursive=true) or '
            'search_documents(questions, path="2024")') in text
    with pytest.raises(PageIndexAPIError, match="Folder not found in this collection"):
        targeting_block(client, None, None, papers, "2025")


def test_collections(client, submit):
    filings = client.create_collection(" 年报 2024 ", "Annual reports")["collection"]
    assert (filings["name"], filings["description"]) == ("年报 2024", "Annual reports")
    papers = client.create_collection("Papers")["collection"]["id"]
    with pytest.raises(PageIndexAPIError, match="already exists") as raised:
        client.create_collection("PAPERS")
    assert raised.value.status_code == 409
    research = client.create_folder("Research")["folder"]["id"]
    outside = submit("outside.pdf", path="Research/")
    inside = submit("inside.pdf", collection_id=filings["id"], metadata={"year": 2024})

    # Beside the folders: in neither the root nor a listing of every folder.
    assert client.get_document(inside)["collectionId"] == filings["id"]
    for scope in ({"folder_id": "root"}, {"folder_id": "root", "recursive": True}):
        assert inside not in {d["id"] for d in client.list_documents(**scope)["documents"]}
    listed, = client.list_documents(collection_id=filings["id"])["documents"]
    assert (listed["id"], listed["path"], listed["folderId"]) == (inside, "inside.pdf", None)
    assert [d["id"] for d in client.list_documents()["documents"]] == [outside]
    assert client.get_document_id("inside.pdf", collection_id=filings["id"]) == inside
    assert client._api.get_tree(inside) and client.get_page_image(inside, 1)

    assert [(c["name"], c["document_count"]) for c in client.list_collections()[
        "collections"]] == [("Papers", 0), ("年报 2024", 1)]  # newest first
    assert client.get_collection_id("papers") == papers
    assert client.get_collection(filings["id"])["metadata_schema"] == {
        "fields": {"year": {"type": "number"}}, "learned": True}

    for call in (lambda: submit(folder_id=research, collection_id=papers),
                 lambda: client.list_documents(folder_id="root", collection_id=papers)):
        with pytest.raises(PageIndexAPIError, match="cannot be combined") as raised:
            call()
        assert raised.value.status_code == 400
    for call in (lambda: submit(collection_id="col-none"),
                 lambda: client.list_documents(collection_id="col-none"),
                 lambda: client.get_metadata_schema(collection_id="col-none"),
                 lambda: client.delete_collection("col-none")):
        with pytest.raises(PageIndexAPIError, match="Collection not found") as raised:
            call()
        assert raised.value.status_code == 404

    assert client.delete_collection(filings["id"]) == {
        "collection_id": filings["id"], "deleted": True, "deleted_documents": 1}
    assert [d["id"] for d in client.list_documents()["documents"]] == [outside]
    assert [c["id"] for c in client.list_collections()["collections"]] == [papers]


def test_a_path_that_ends_in_a_separator_is_a_folder_the_file_goes_in(client, submit):
    filings = client.create_collection("Filings")["collection"]["id"]

    def placed(name, path):
        doc_id = submit(name, pages=(name, CHART), collection_id=filings, path=path)
        assert client.get_document(doc_id)["name"] == name
        return client.get_document(doc_id)["path"]

    assert placed("report.pdf", "2025/Q1/") == "2025/Q1/report.pdf"
    assert placed("other.pdf", " \\2025//Q1\\ ") == "2025/Q1/other.pdf"
    assert placed("top.pdf", "/") == "top.pdf"


def test_a_file_put_in_a_folder_is_numbered_when_its_name_is_taken_there(client, submit):
    filings = client.create_collection("Filings")["collection"]["id"]

    def add(text, path, name="report.pdf"):
        return submit(name, pages=(text, CHART), collection_id=filings, path=path)

    def place(doc_id):
        return client.get_document(doc_id)["path"], client.get_document(doc_id)["name"]

    add("first", "2025/Q1/report.pdf")
    with pytest.warns(UserWarning, match='stored as "report_1.pdf"'):
        second = add("second", "2025/Q1/")
    assert place(second) == ("2025/Q1/report_1.pdf", "report_1.pdf")
    # Only the names in that folder count.
    assert place(add("second", "2025/")) == ("2025/report.pdf", "report.pdf")
    assert place(add("second", "/")) == ("report.pdf", "report.pdf")
    with pytest.warns(UserWarning, match='stored as "report_1.pdf"'):
        assert place(add("third", "/")) == ("report_1.pdf", "report_1.pdf")
    # A folder has its name in the folder it is in.
    add("part", "2025/Q2/bundle.pdf/part.pdf")
    with pytest.warns(UserWarning, match='stored as "bundle_1.pdf"'):
        assert place(add("whole", "2025/Q2/", "bundle.pdf"))[0] == "2025/Q2/bundle_1.pdf"
    # The path written out is the caller's own, and so is a folder that is a document.
    for path, why in (("2025/Q1/report.pdf", "already another file"),
                      ("2025/Q1/report.pdf/", "is a document")):
        with pytest.raises(PageIndexAPIError, match=why) as raised:
            add("fourth", path)
        assert raised.value.status_code == 409


def test_a_document_has_a_path_in_its_collection(client, submit):
    filings = client.create_collection("Filings")["collection"]["id"]
    other = client.create_collection("Other")["collection"]["id"]

    def add(text, name="a.pdf", collection_id=filings, **options):
        return submit(name, pages=(text, CHART), collection_id=collection_id, **options)

    def paths(**scope):
        listing = client.list_documents(collection_id=filings, **scope)
        return sorted(document["path"] for document in listing["documents"])

    def refused(status, match, **options):
        with pytest.raises(PageIndexAPIError, match=match) as raised:
            add("another file", **options)
        assert raised.value.status_code == status

    # Its file name unless a path is given, which is kept in one form however written.
    plain = add("plain", "plain.pdf")
    q3 = add("q3", path=" \\2024//Q3/ report.pdf")
    assert client.get_document(q3)["name"] == "report.pdf"
    assert client.get_document(q3)["folderId"] is None
    assert client.get_document(q3)["path"] == "2024/Q3/report.pdf"
    assert client.get_document(plain)["path"] == "plain.pdf"
    assert client._api.get_tree(q3) and client.get_page_image(q3, 1)
    for path in ("2024/../x.pdf", "./x.pdf", "a\tb.pdf", "../", " ", ""):
        refused(400, "path", path=path)

    q4 = add("q3", path="2024/Q4/report.pdf")
    assert q4 != q3 and client.get_document(q4)["name"] == "report.pdf"
    assert add("q3", collection_id=other, path="2024/Q3/report.pdf") not in (q3, q4)

    # A path is one file's, and a folder or a document, not both.
    refused(409, "already another file", path="2024/Q3/report.pdf")
    add("a folder named as a file", path="2024/set.pdf/part.pdf")
    refused(409, "is a folder", path="2024/set.pdf")
    refused(400, 'write path="2025/"', path="2025")  # a folder, by what it looks like
    refused(409, "is a document", path="plain.pdf/inside.pdf")
    # Without a path a file takes no name a folder has.
    add("in a folder named as a file", path="bundle.pdf/part.pdf")
    assert client.get_document(add("named as the folder", "bundle.pdf"))["path"] == "bundle_1.pdf"

    old = add("old", path="2024-old/report.pdf")
    assert paths() == ["2024-old/report.pdf", "2024/Q3/report.pdf", "2024/Q4/report.pdf",
                       "2024/set.pdf/part.pdf", "bundle.pdf/part.pdf", "bundle_1.pdf",
                       "plain.pdf"]
    # A folder's documents, by whole parts as written, or one document.
    assert paths(path="2024", recursive=True) == [
        "2024/Q3/report.pdf", "2024/Q4/report.pdf", "2024/set.pdf/part.pdf"]
    assert paths(path="/2024/Q3/") == paths(path="2024/Q3/report.pdf") == [
        "2024/Q3/report.pdf"]
    assert paths(path="2024/q3") == paths(path="202") == []
    assert paths(path="", recursive=True) == paths()

    # A folder is there while a document is in it: once empty, its path is free.
    client.delete_document(old)
    client.delete_document(client.get_document_id(
        "bundle.pdf/part.pdf", collection_id=filings))
    assert client.get_document(add("new", path="bundle.pdf"))["path"] == "bundle.pdf"
    assert client.delete_collection(filings)["deleted_documents"] == 6
    assert client.list_documents(collection_id=other)["total"] == 1


def test_a_document_is_moved_to_any_place(client, submit):
    papers, filings = (client.create_collection(name)["collection"]["id"]
                       for name in ("Papers", "Filings"))
    year = client.create_folder("Research/2024")["folder"]
    moved = submit("a.pdf", metadata={"year": 2024})

    def move(doc_id=moved, **place):
        client.update_document(doc_id, **place)
        document = client.get_document(doc_id)
        assert document["path"].endswith(document["name"])
        return document["collectionId"], document["folderId"], document["path"]

    def folders():
        return [row["path"] for row in client.list_folders(collection_id=papers)["folders"]]

    # In the library, and into a collection and about it.
    assert move(path="Research/2024/") == (None, year["id"], "Research/2024/a.pdf")
    assert move(path="/") == (None, None, "a.pdf")
    assert move(collection_id=papers) == (papers, None, "a.pdf")
    assert move(collection_id=papers, path="2024/Q1/") == (papers, None, "2024/Q1/a.pdf")
    assert move(collection_id=papers, path="2024/Q2/b.pdf") == (papers, None, "2024/Q2/b.pdf")
    assert folders() == ["2024", "2024/Q2"]
    assert move(collection_id=papers) == (papers, None, "2024/Q2/b.pdf")  # there already
    assert move(collection_id=papers, path="2024/Q2/") == (papers, None, "2024/Q2/b.pdf")
    assert client.get_document_id("2024/Q2/b.pdf", collection_id=papers) == moved
    assert client._api.get_tree(moved) and client.get_page_image(moved, 1)

    # To another collection, and out of it.
    assert move(collection_id=filings, path="/") == (filings, None, "b.pdf")
    assert folders() == []
    assert client.update_document(moved, path="Research/") == {
        "doc_id": moved, "metadata": {"year": 2024}, "folderId": year["parent_folder_id"],
        "collectionId": None, "path": "Research/b.pdf"}
    assert client.list_documents(collection_id=filings)["total"] == 0
    assert [d["id"] for d in client.list_documents(path="Research")["documents"]] == [moved]


def test_a_document_is_not_moved_onto_another(client, submit):
    papers = client.create_collection("Papers")["collection"]["id"]
    submit("a.pdf", collection_id=papers, path="2024/a.pdf")
    moved = submit("a.pdf", collection_id=papers, path="2025/a.pdf")
    before = client.get_document(moved)
    for place, status in (({"path": "2024/a.pdf"}, 409), ({"path": "2024/a.pdf/b.pdf"}, 409),
                          ({"path": "2025/a.pdf/b.pdf"}, 409), ({"path": "2024"}, 400),
                          ({"path": "../a.pdf"}, 400),
                          ({"path": "2024/", "folder_id": "root"}, 400)):
        with pytest.raises(PageIndexAPIError, match="^Failed to ") as raised:
            client.update_document(moved, collection_id=papers, **place)
        assert raised.value.status_code == status
    for place, status in (({"path": "2024/b.pdf"}, 400), ({"path": "none/"}, 404),
                          ({"collection_id": "col-none"}, 404), ({"folder_id": "none"}, 404)):
        with pytest.raises(PageIndexAPIError) as raised:
            client.update_document(moved, **place)
        assert raised.value.status_code == status
    assert client.get_document(moved) == before

    # A name it brings along is numbered, as an upload's is.
    assert client.update_document(moved, collection_id=papers, path="2024/")["path"] == (
        "2024/a_1.pdf")
    other = submit("b.pdf", collection_id=papers, path="2025/a_1.pdf")
    assert client.update_document(other, path="/")["path"] == "a_1.pdf"


def test_a_moved_documents_metadata_fits_the_place_it_goes_to(client, submit):
    papers = client.create_collection("Papers", metadata_schema={
        "fields": {"year": {"type": "number"}}})["collection"]["id"]
    moved = submit("a.pdf", metadata={"period": "Q1"})
    with pytest.raises(PageIndexAPIError, match="unknown metadata field 'period'") as raised:
        client.update_document(moved, collection_id=papers)
    assert raised.value.status_code == 400
    assert client.get_document(moved)["collectionId"] is None
    assert client.update_document(
        moved, collection_id=papers, metadata={"period": None, "year": 2024}) == {
        "doc_id": moved, "metadata": {"year": 2024}, "folderId": None,
        "collectionId": papers, "path": "a.pdf"}


def test_a_collection_is_renamed(client, submit):
    papers = client.create_collection("Papers", "What we read")["collection"]["id"]
    client.create_collection("Filings")
    inside = submit("a.pdf", collection_id=papers, metadata={"year": 2024})
    before = client.get_collection(papers)
    assert client.update_collection(papers, name=" 论文 ") == {
        "collection": {"id": papers, "name": "论文", "description": "What we read"}}
    client.update_collection(papers, description="On rice")
    assert client.get_collection(papers) == {**before, "name": "论文", "description": "On rice"}
    assert client.get_collection_id("论文") == papers
    assert client.get_document(inside)["collectionId"] == papers
    for collection_id, name, status in ((papers, "filings", 409), (papers, " ", 400),
                                        ("col-none", "x", 404)):
        with pytest.raises(PageIndexAPIError, match="Failed to update coll") as raised:
            client.update_collection(collection_id, name=name)
        assert raised.value.status_code == status
    client.update_collection(papers, name="papers")
    client.update_collection(papers, name="Papers")  # its own name, in another case


def test_a_folder_keeps_its_description(client):
    created = client.create_folder("Research", "Papers to read")["folder"]
    client.create_folder("Research/2024", "This year's")
    client.create_folder("Old")
    assert created["description"] == "Papers to read"
    assert {row["path"]: row["description"] for row in client.list_folders()["folders"]} == {
        "Research": "Papers to read", "Research/2024": "This year's", "Old": None}
    client.delete_folder(path="Research")
    client.create_folder("Research")
    client.create_folder("Research/2024")
    assert {row["description"] for row in client.list_folders()["folders"]} == {None}


YEAR = {"year": {"type": "number", "description": "Fiscal year"}, "by": {"type": "string"}}


def test_a_collection_takes_only_the_fields_declared_for_it(client, submit, tmp_path):
    papers = client.create_collection(
        "Papers", metadata_schema={"fields": YEAR})["collection"]["id"]
    first = submit("1.pdf", collection_id=papers, metadata={"year": 2023})
    submit("2.pdf", collection_id=papers)
    outside = submit("3.pdf", metadata={"yaer": 2023})
    again = PageIndexClient(storage_path=str(tmp_path / "store"))
    assert again.get_metadata_schema(collection_id=papers) == {
        "collection_id": papers, "documents": 2, "schema": {"fields": {
            "year": {**YEAR["year"], "documents": 1, "min": 2023, "max": 2023},
            "by": {"type": "string", "documents": 0, "values": []}}}}
    assert again.get_collection(papers)["metadata_schema"] == {"fields": YEAR}
    for refused, said in (({"yaer": 2024}, "unknown metadata field 'yaer'"),
                          ({"year": "2024"}, "expected number, got str")):
        for call in (lambda: submit("4.pdf", collection_id=papers, metadata=refused),
                     lambda: client.update_document(first, metadata=refused)):
            with pytest.raises(PageIndexAPIError, match=said) as raised:
                call()
            assert raised.value.status_code == 400
    assert client.update_document(first, metadata={"by": "Li"})["metadata"] == {
        "year": 2023, "by": "Li"}
    # Documents in no collection take any.
    assert client.get_document(outside)["metadata"] == {"yaer": 2023}
    assert client.get_metadata_schema() == {
        "collection_id": None, "documents": 1, "schema": {"learned": True, "fields": {
            "yaer": {"type": "number", "documents": 1, "min": 2023, "max": 2023}}}}
    for ask in ({"folder_id": "root"}, {"folder_id": "root", "collection_id": papers}):
        with pytest.raises(PageIndexAPIError, match="not folders"):
            client.get_metadata_schema(**ask)


def test_a_collection_takes_the_fields_another_one_learned(client, submit):
    papers = client.create_collection("Papers")["collection"]["id"]
    submit("1.pdf", collection_id=papers, metadata={"year": 2023, "by": "Li"})
    learned = client.get_collection(papers)["metadata_schema"]
    copy = client.create_collection("Copy", metadata_schema=learned)["collection"]["id"]
    assert client.get_collection(copy)["metadata_schema"] == {"fields": learned["fields"]}
    with pytest.raises(PageIndexAPIError, match="unknown metadata field 'other'"):
        submit("2.pdf", collection_id=copy, metadata={"other": 1})
    nothing = client.create_collection(
        "None", metadata_schema={"fields": {}})["collection"]["id"]
    with pytest.raises(PageIndexAPIError, match="unknown metadata field 'year'"):
        submit("3.pdf", collection_id=nothing, metadata={"year": 2023})


@pytest.mark.parametrize("schema, said", [
    ({"year": {"type": "number"}}, "metadata_schema must be"),
    ({"fields": ["year"]}, "metadata_schema must be"),
    ("year", "metadata_schema must be"),
    ({"fields": {"year": "number"}}, "'year'"),
    ({"fields": {"year": {"type": "date"}}}, "'year'"),
    ({"fields": {"year": {"type": "number", "min": 1}}}, "'year'"),
    ({"fields": {"year": {"type": "number", "description": 1}}}, "'year'"),
])
def test_a_schema_that_declares_no_fields_makes_no_collection(client, schema, said):
    with pytest.raises(PageIndexAPIError, match=said):
        client.create_collection("Papers", metadata_schema=schema)
    assert client.list_collections()["total"] == 0


def test_fields_are_declared_only_when_a_collection_is_made(client):
    papers = client.create_collection("Papers")["collection"]["id"]
    for call in (lambda: client.create_metadata_schema(collection_id=papers, fields=YEAR),
                 lambda: client.create_metadata_schema("root", YEAR),
                 lambda: client.delete_metadata_schema(collection_id=papers)):
        with pytest.raises(PageIndexAPIError, match="cloud-only"):
            call()


def test_the_metadata_of_a_document_another_program_added(tmp_path):
    import pagedb
    path = tmp_path / "theirs.pdf"
    path.write_bytes(build_pdf([TEXT]))
    library = pagedb.PageDB(tmp_path / "store" / "pagedb" / "documents")
    library.create_collection("default", id="default").add_document(
        path, metadata={"team": "x", "size": 3}).set_outline(
            [{"title": "Fruit", "level": 1, "page": 1}, {"title": "Pears", "level": 2, "page": 1}])
    client = PageIndexClient(storage_path=str(tmp_path / "store"))
    theirs = client.get_document_id("theirs.pdf")
    outline = client._api.get_tree(theirs)
    assert [node["title"] for node in outline[0]["nodes"]] == ["Pears"]
    assert client.update_document(theirs, metadata={"size": None, "year": 2024})[
        "metadata"] == {"team": "x", "year": 2024}
    assert client._api.get_tree(theirs) == outline


def test_the_model_is_told_what_fields_and_folders_hold(client, submit):
    client.create_folder("Research", "Papers to read")
    client.create_folder("Old")
    deals = client.create_collection("Deals", metadata_schema={"fields": {
        "year": {"type": "number", "description": "Fiscal year"},
        "day": {"type": "string", "description": "Signed on"}}})["collection"]["id"]
    papers = client.create_collection("Papers", metadata_schema={"fields": {
        "day": {"type": "string", "description": "Expires on"},
        "by": {"type": "string"}}})["collection"]["id"]
    submit("a.pdf", collection_id=deals, metadata={"year": 2024, "day": "3 May"})
    submit("r.pdf", path="Research/")
    submit("b.pdf", collection_id=papers, metadata={"day": "4 May", "by": "Li"})

    def told(collection_id=None):
        return {key: field.get("description") for key, field in
                _run(client, "get_metadata_schema", collection_id)["fields"].items()}
    assert told() == {}
    assert told(papers) == {"day": "Expires on", "by": None}
    assert '- "year" (number, in 1; Fiscal year): 2024\n' in (
        client.collection_context(deals))
    assert "Papers to read" in agent_tools.folder_targeting_block(
        client, _folder_ids(client)["Research"])
    assert "metadata" not in agent_tools.folder_targeting_block(
        client, _folder_ids(client)["Old"])


def test_a_library_may_begin_with_a_collection(client, tmp_path):
    client.create_collection("Papers")
    again = PageIndexClient(storage_path=str(tmp_path / "store"))
    assert again.list_collections()["total"] == 1


def test_a_collections_document_is_found_by_its_path(client, submit):
    collection, other = (client.create_collection(name)["collection"]["id"]
                         for name in ("Filings", "Papers"))
    top, q3, q4 = ids = [
        submit(f"{number}.pdf", [f"quarter {number}", CHART], collection_id=collection,
               path=path)
        for number, path in enumerate(
            ("report.pdf", "2024/Q3/report.pdf", "2024/Q4/report.pdf"))]
    alone = submit("alone.pdf", ["alone", CHART], collection_id=collection,
                   path="2024/alone.pdf")

    def cited(path, **scope):
        citation, = client.get_citations(f'It rose <cite doc="{path}" page="1"/>.', **scope)
        return citation["doc_id"]
    for doc_id, path in zip(ids, ("report.pdf", "2024/Q3/report.pdf", "2024/Q4/report.pdf")):
        assert client.get_document_id(path, collection) == doc_id
        assert cited(path, collection_id=collection) == cited(path, doc_id=ids) == doc_id
    assert client.get_document_id("alone.pdf", collection) == alone
    assert cited("alone.pdf", collection_id=collection) == alone
    for path in ("2023/alone.pdf", "2023/report.pdf"):
        with pytest.raises(PageIndexAPIError, match="No document") as raised:
            client.get_document_id(path, collection)
        assert raised.value.status_code == 404

    client.delete_document(top)
    with pytest.raises(PageIndexAPIError, match="names 2 documents"):
        client.get_document_id("report.pdf", collection)
    again = submit("again.pdf", ["again", CHART], collection_id=other,
                   path="2024/Q3/report.pdf")
    assert client.get_document_id("2024/Q3/report.pdf", other) == again
    assert cited("2024/Q3/report.pdf", collection_id=other) == again
    assert cited("2024/Q3/report.pdf", doc_id=[q4, again]) == again


def test_a_collection_deleted_meanwhile_takes_no_document(client, submit, monkeypatch):
    papers = client.create_collection("Papers")["collection"]["id"]

    def index(self, path):
        client.delete_collection(papers)
        return json.loads(json.dumps(TREE)), None
    monkeypatch.setattr(LocalAPI, "_index_flash", index)
    with pytest.raises(PageIndexAPIError, match="Collection not found"):
        submit(collection_id=papers)
    assert client.list_documents()["total"] == 0


def test_a_collection_keeps_a_metadata_key_to_one_type(client, submit):
    papers = client.create_collection("Papers")["collection"]["id"]
    assert client.get_metadata_schema(collection_id=papers) == {
        "collection_id": papers, "documents": 0, "schema": None}
    first = submit("1.pdf", collection_id=papers, metadata={"year": 2023, "by": "Li"})
    submit("2.pdf", ("2", CHART), collection_id=papers,
           metadata={"year": 2024.5, "by": "Li"})
    submit("3.pdf", ("3", CHART), collection_id=papers,
           metadata={"by": "Ada", "open": True})
    schema = client.get_metadata_schema(collection_id=papers)
    assert schema["documents"] == 3 and schema["schema"]["learned"] is True
    assert schema["schema"]["fields"] == {
        "year": {"type": "number", "documents": 2, "min": 2023, "max": 2024.5},
        "by": {"type": "string", "documents": 3, "values": [
            {"value": "Li", "documents": 2}, {"value": "Ada", "documents": 1}]},
        "open": {"type": "boolean", "documents": 1}}
    for refused in ({"year": "2023"}, {"year": True}, {"tags": ["a"]}):
        for call in (lambda: submit("4.pdf", ("4", CHART), collection_id=papers,
                                    metadata=refused),
                     lambda: client.update_document(first, metadata=refused)):
            with pytest.raises(PageIndexAPIError, match="expected") as raised:
                call()
            assert raised.value.status_code == 400
    assert client.update_document(first, metadata={"year": None, "open": False})[
        "metadata"] == {"by": "Li", "open": False}
    # A key that only this document has.
    client.update_document(first, metadata={"part": "7"})
    with pytest.raises(PageIndexAPIError, match="expected string, got int"):
        client.update_document(first, metadata={"part": 7})
    client.update_document(first, metadata={"part": None})
    assert client.update_document(first, metadata={"part": 7})["metadata"]["part"] == 7


def test_documents_by_metadata(client, submit):
    client.create_folder("Old")
    submit("a.pdf", metadata={"year": 2024, "by": "Li", "open": True, "tags": ["x", "y"]})
    submit("b.pdf", path="Old/", metadata={"year": 2019, "by": "Ada"})
    submit("c.pdf")
    papers = client.create_collection("Papers")["collection"]["id"]
    submit("d.pdf", collection_id=papers, metadata={"year": 2024})

    def found(filter, **scope):
        listing = client.list_documents(filter=filter, **scope)
        assert listing["total"] == len(listing["documents"])
        return "".join(sorted(d["name"][0] for d in listing["documents"]))
    for filter, names in (
            ({}, "abc"), ({"year": 2024}, "a"), ({"year": 2024.0, "by": "Li"}, "a"),
            ({"year": {"$gte": 2019}}, "ab"), ({"year": {"$gt": 2019}}, "a"),
            ({"year": {"$lt": 2024}}, "b"), ({"by": {"$lte": "Ada"}}, "b"),
            ({"year": {"$gte": "2019"}}, ""),  # a text is no year
            ({"by": {"$in": ["Li", "Ada"]}}, "ab"),
            ({"year": {"$ne": 2024}}, "bc"),  # one without the key too
            ({"open": True}, "a"), ({"open": 1}, ""),
            ({"year": {"$gte": 2019, "$lt": 2024}}, "b"),
            ({"year": {"$gte": 2019, "$ne": 2019}}, "a"),
            # A list meets a condition when one of its items does.
            ({"tags": "x"}, "a"), ({"tags": "z"}, ""), ({"tags": {"$in": ["z", "y"]}}, "a"),
            ({"tags": {"$ne": "x"}}, "bc"), ({"tags": {"$gt": "x"}}, "a"),
            ({"$or": [{"by": "Ada"}, {"open": True}]}, "ab"),
            ({"$and": [{"year": {"$gte": 2019}}, {"year": {"$lt": 2024}}]}, "b")):
        assert found(filter) == names, filter
    assert found({"year": 2024}, collection_id=papers) == "d"
    assert found({"year": {"$gte": 2000}}, folder_id="root", recursive=True) == "ab"
    for wrong in ([], {"$or": []}, {"$gte": 3}, {"year": None}, {"year": {}},
                  {"year": {"$gte": 1, "$near": 9}}, {"year": {"$in": []}},
                  {"year": {"$gte": True}}, {"year": {"$near": 3}},
                  {"$or": [{"year": 2024}, {"year": {"$near": 3}}]}):
        with pytest.raises(PageIndexAPIError) as raised:
            client.list_documents(filter=wrong)
        assert raised.value.status_code == 400, wrong


def test_the_tools_pick_documents_by_metadata(client, submit):
    client.create_folder("Old")
    submit("b.pdf", metadata={"company": "3M", "year": 2024, "tags": ["x", "y", "x"]})
    submit("A.pdf", [TEXT, CHART, TEXT], metadata={"company": "3M", "year": "2021"})
    submit("c.pdf", path="Old/", metadata={"company": "Apple", "year": 2019})
    submit("d.pdf", metadata={"note": "n" * 200})
    papers = client.create_collection("Papers")["collection"]["id"]
    submit("e.pdf", collection_id=papers, metadata={"topic": "rice"})

    schema = _run(client, "get_metadata_schema")
    assert schema["document_count"] == 4 and "topic" not in schema["fields"]
    assert schema["fields"]["tags"] == {
        "type": "array", "items": {"type": "string"}, "document_count": 1,
        "values": {"x": 1, "y": 1}}
    assert schema["fields"]["year"] == {"type": "number", "document_count": 2,
                                        "min": 2019, "max": 2024}
    assert schema["fields"]["company"]["values"] == {"3M": 2, "Apple": 1}
    assert schema["fields"]["note"] == {"type": "string", "document_count": 1,
                                        "examples": ["n" * 100 + "…"]}
    assert _run(client, "get_metadata_schema", papers)["fields"]["topic"]["values"] == {
        "rice": 1}

    def listed(**arguments):
        return _paths(_run(client, "list_documents", **arguments))
    assert listed(filter='{"company": "3M"}') == ["A.pdf", "b.pdf"]
    page = _run(client, "list_documents", filter={"company": "3M"}, limit=1, offset=1)
    assert (_paths(page), page["total"]) == (["b.pdf"], 2)
    assert page["documents"][0]["metadata"]["tags"] == ["x", "y", "x"]
    assert _run(client, "list_documents", recursive=True, order_by="year",
                limit=1)["total"] == 4
    assert listed(filter='{"year": {"$gte": 2000}}', recursive=True) == ["Old/c.pdf", "b.pdf"]
    assert listed(collection_id=papers, filter='{"topic": "rice"}') == ["e.pdf"]
    for collection_id, wanted, path in ((None, {"company": "Apple"}, "Old/c.pdf"),
                                        (papers, {"topic": "rice"}, "e.pdf")):
        found, = _run(client, "search_documents", collection_id, questions=["apples"],
                      filter=json.dumps(wanted))["results"]
        assert _paths(found) == [path]
    for tool, more in (("list_documents", {}), ("list_documents", {"recursive": True}),
                       ("search_documents", {"questions": ["apples"]})):
        none = _run(client, tool, filter='{"company": "Sony"}', **more)
        assert "get_metadata_schema()" in json.dumps(none["next_steps"]), (tool, more)

    assert listed(recursive=True, order_by="name") == [
        "A.pdf", "b.pdf", "Old/c.pdf", "d.pdf"]
    assert listed(recursive=True, order_by="-year") == [
        "A.pdf", "b.pdf", "Old/c.pdf", "d.pdf"]
    assert listed(recursive=True, order_by="year") == [
        "Old/c.pdf", "b.pdf", "A.pdf", "d.pdf"]
    assert listed(order_by="-page_count", limit=1) == ["A.pdf"]
    # A field that only documents elsewhere have.
    submit("f.pdf", path="Old/", metadata={"topic": "rice"})
    top = _run(client, "list_documents", order_by="topic")
    assert _paths(top) == ["d.pdf", "A.pdf", "b.pdf"]
    assert [folder["path"] for folder in top["folders"]] == ["Old"]
    assert listed(recursive=True, order_by="created_at", limit=1, offset=2) == ["Old/c.pdf"]
    for wrong in ({"filter": "year > 2020"}, {"filter": '{"year": {"$near": 1}}'},
                  {"order_by": "price"}, {"order_by": "tags"}):
        refused = _run(client, "list_documents", **wrong)
        assert refused["errorCode"] == "INVALID_INPUT", wrong
    # A field no document has is a mistake too, and not a filter that all or none meet.
    for tool, more in (("list_documents", {}), ("search_documents", {"questions": ["3M"]})):
        for wrong in ({"fiscal_year": {"$ne": 2023}}, {"fiscal_year": 2024},
                      {"$or": [{"company": "3M"}, {"$and": [{"fiscal_year": 2024}]}]}):
            refused = _run(client, tool, filter=json.dumps(wrong), **more)
            assert refused.get("errorCode") == "INVALID_INPUT", (tool, wrong)
            assert '"fiscal_year"' in refused["error"], (tool, wrong)
            assert '"company"' in refused["error"], (tool, wrong)
        # In a collection, one its documents have.
        refused = _run(client, tool, papers, filter='{"company": "3M"}', **more)
        assert refused["error"].endswith('"topic"'), tool
    # No filter lists every document; an empty one of another kind is a mistake.
    for tool, more in (("list_documents", {}), ("search_documents", {"questions": ["3M"]})):
        everything = _run(client, tool, **more)
        for none in (None, "", "{}", {}):
            assert _run(client, tool, filter=none, **more) == everything, (tool, none)
        for wrong in ([], "[]", False, 0, "null"):
            refused = _run(client, tool, filter=wrong, **more)
            assert refused.get("errorCode") == "INVALID_INPUT", (tool, wrong)


def test_a_field_whose_lists_are_all_empty_is_one_to_filter_by(client, submit):
    submit("a.pdf", metadata={"tags": []})
    without = _run(client, "list_documents", filter='{"tags": {"$ne": "archived"}}')
    assert _paths(without) == ["a.pdf"]


def test_a_document_of_a_collection_is_in_no_folder_of_the_library(client, submit):
    folder = client.create_folder("Research")["folder"]["id"]
    papers = client.create_collection("Papers")["collection"]["id"]
    inside = submit("a.pdf", collection_id=papers, path="Research/")
    assert client.get_document(inside)["folderId"] is None
    assert [(d["path"], d["folderId"]) for d in client.list_documents(
        collection_id=papers)["documents"]] == [("Research/a.pdf", None)]
    assert client.get_document(submit("b.pdf", folder_id=folder))["folderId"] == folder


def test_folder_context_takes_a_folder_as_chat_does(client, submit):
    folder = client.create_folder("Research/2024")["folder"]["id"]
    papers = client.create_collection("Papers")["collection"]["id"]
    submit("a.pdf", collection_id=papers, path="2024/a.pdf")
    by_id = client.folder_context(folder)
    assert by_id.startswith("The user has specified folder: Research/2024\n")
    assert client.folder_context(path="Research/2024/") == by_id
    assert client.folder_context(path="/") == ""
    inside = client.folder_context(path="2024/", collection_id=papers)
    assert inside.startswith("The user has specified folder: 2024, in collection: Papers\n")
    assert 'list_documents(path="2024", recursive=true)' in inside
    for wrong, said in (({}, "path or folder_id"),
                        ({"folder_id": folder, "path": "Research"}, "pass one of them"),
                        ({"collection_id": papers}, "named by its path"),
                        ({"collection_id": papers, "folder_id": folder}, "named by its path"),
                        ({"path": "2023"}, "No folder at path"),
                        ({"collection_id": papers, "path": "2023"}, "not found in this")):
        with pytest.raises(PageIndexAPIError, match=said):
            client.folder_context(**wrong)


def test_the_context_of_the_default_collection(client, submit):
    assert client.get_metadata_schema() == {"collection_id": None, "documents": 0, "schema": None}
    papers = client.create_collection("Papers")["collection"]["id"]
    submit("theirs.pdf", collection_id=papers, path="Asia/", metadata={"topic": "rice"})
    client.create_folder("2024")
    submit("ours.pdf", path="2024/", metadata={"year": 2024})
    assert client.collection_context() == """\
The user has a library of documents.
Discover its documents with list_documents() or search_documents(questions).
It holds 1 document(s).
Its folders, each with how many documents are in it and under it:
- 2024 (1)
The metadata of its documents, for `filter` and `order_by`:
- "year" (number, in 1): 2024"""


def test_collection_context(client, submit):
    papers = client.create_collection("Papers", "On rice")["collection"]["id"]
    said = f"""\
The user has specified collection: Papers
Collection info: {{"id": "{papers}", "name": "Papers", "description": "On rice"}}
Discover its documents with list_documents() or search_documents(questions).
"""
    assert client.collection_context(papers) == said + "It holds 0 document(s)."
    submit("a.pdf", collection_id=papers, path="Asia/2024/",
           metadata={"company": "3M", "year": 2024})
    submit("b.pdf", collection_id=papers, metadata={
        "company": "Apple", "year": 2019, "draft": True})
    client.create_folder("Outside")
    submit("c.pdf", metadata={"topic": "wheat"})
    head, _, fields = client.collection_context(papers).partition(
        "The metadata of its documents, for `filter` and `order_by`:\n")
    assert head == said + """\
It holds 2 document(s).
Its folders, each with how many documents are in it and under it:
- Asia (1)
- Asia/2024 (1)
"""
    assert sorted(fields.splitlines()) == [
        '- "company" (string, in 2): "3M", "Apple"', '- "draft" (boolean, in 1)',
        '- "year" (number, in 2): 2019 to 2024']


def test_no_collection_is_the_default_one(client, submit):
    papers = client.create_collection("Papers")["collection"]["id"]
    client.create_folder("2024")
    ours = submit("a.pdf", path="2024/")
    theirs = submit("a.pdf", collection_id=papers, path="2024/a.pdf")
    only = submit("only.pdf", collection_id=papers)
    assert [row["id"] for row in client.list_documents()["documents"]] == [ours]
    assert client.list_documents(collection_id=papers)["total"] == 2
    assert client.get_document_id("2024/a.pdf") == ours
    assert client.get_document_id("2024/a.pdf", collection_id=papers) == theirs
    with pytest.raises(PageIndexAPIError, match="No document named"):
        client.get_document_id("only.pdf")
    for path, collection_id, doc_id in (
            ("2024/a.pdf", None, ours), ("2024/a.pdf", papers, theirs),
            ("only.pdf", None, None), ("only.pdf", papers, only)):
        answer = f'Rice.<cite doc="{path}" page="1"/>'
        citation, = client.get_citations(answer, collection_id=collection_id)
        assert citation["doc_id"] == doc_id
        assert client.resolve_citations(answer, collection_id=collection_id)[
            "citations"][0]["doc_id"] == doc_id
    with pytest.raises(PageIndexAPIError, match="pass one of them"):
        client.get_citations(answer, doc_id=only, collection_id=papers)
    with pytest.raises(PageIndexAPIError, match="Collection not found"):
        client.get_citations(answer, collection_id="col-none")


def test_the_tools_in_a_collection(client, submit):
    """They read the collection that what gives them to the agent names, by default the
    documents submitted without one, and tell of no other."""
    submit("outside.pdf")
    filings = client.create_collection("年报 2024", "Annual reports")["collection"]["id"]
    papers = client.create_collection("Papers")["collection"]["id"]
    submit("harvest.pdf", collection_id=filings, metadata={"year": 2024})
    submit("other.pdf", collection_id=papers)

    for collection_id, path in ((None, "outside.pdf"), (filings, "harvest.pdf"),
                                (papers, "other.pdf")):
        for scope in ({}, {"recursive": True}):
            listing = _run(client, "list_documents", collection_id, **scope)
            assert _paths(listing) == [path] and listing["total"] == 1
            assert "collection" not in json.dumps(listing)
        found, = _run(client, "search_documents", collection_id, questions=["apples"])["results"]
        assert _paths(found) == [path]

    here = {"collection_id": filings, "path": "harvest.pdf"}
    details = _run(client, "get_document", **here)
    assert details["path"] == "harvest.pdf" and "collection" not in json.dumps(details)
    assert 'read_pages(path: "harvest.pdf"' in details["next_steps"]["options"][0]
    assert "Pears" in _run(client, "get_outline", **here)["structure"]
    read = _run(client, "read_pages", mode="text", pages="1", **here)
    assert "apples" in read["content"][0]["text"]
    assert _run(client, "search_pages", questions=["apples"], **here)["results"][0]["pages"]
    _, pictures = _pictures(client, "read_pages", pages="1", **here)
    assert pictures
    result, pictures = _pictures(client, "zoom_in", page_number=1, bbox=[0, 0, 1, 0.5], **here)
    assert result["doc_name"] == "harvest.pdf" and pictures

    # Another collection's document is not there, and the model cannot name another.
    for collection_id in (None, papers):
        assert _run(client, "get_document", collection_id,
                    path="harvest.pdf")["errorCode"] == "NOT_FOUND"
    for name in ("collection", "collection_id"):
        text, is_error = call_tool(client, None, "list_documents", {name: filings})
        assert is_error and json.loads(text)["errorCode"] == "INVALID_INPUT"

    refused = _run(client, "remove_document", paths=["harvest.pdf"])["results"]
    assert [row["status"] for row in refused] == ["not_found"]
    removed = _run(client, "remove_document", filings,
                   paths=["harvest.pdf", "outside.pdf"])["results"]
    assert [row["status"] for row in removed] == ["deleted", "not_found"]
    assert [client.list_documents(collection_id=place)["total"]
            for place in (None, filings, papers)] == [1, 0, 1]


def test_the_tools_in_the_folders_of_a_collection(client, submit):
    filings = client.create_collection("Filings")["collection"]["id"]
    client.create_folder("2024")
    submit("outside.pdf", ("apples outside", CHART), path="2024/")
    for path in ("readme.pdf", "2023/summary.pdf", "2024/Q3/report.pdf",
                 "2024/Q4/report.pdf"):
        submit("a.pdf", (f"apples of {path}", CHART), collection_id=filings, path=path)

    def listed(**scope):
        answer = _run(client, "list_documents", filings, **scope)
        return (sorted(document["path"] for document in answer["documents"]),
                [(folder["path"], folder["document_count"])
                 for folder in answer.get("folders", [])])

    # A folder's own documents with its sub-folders, or every document below it.
    assert listed() == (["readme.pdf"], [("2023", 1), ("2024", 2)])
    assert listed(path="/2024/") == ([], [("2024/Q3", 1), ("2024/Q4", 1)])
    assert listed(path="2024", recursive=True) == (
        ["2024/Q3/report.pdf", "2024/Q4/report.pdf"], [])
    assert listed(recursive=True)[0] == [
        "2023/summary.pdf", "2024/Q3/report.pdf", "2024/Q4/report.pdf", "readme.pdf"]
    mistyped = _run(client, "list_documents", filings, path="2024/q3")
    assert mistyped["similar_folders"][0] == "2024/Q3"
    assert _run(client, "list_documents", filings,
                path="2025")["errorCode"] == "NOT_FOUND"

    # The tree is of the collection's folders, not the library's.
    answer = _run(client, "get_folder_structure", filings)
    year = {"path": "2024", "document_count": 2, "folders": [
        {"path": "2024/Q3", "document_count": 1}, {"path": "2024/Q4", "document_count": 1}]}
    assert (answer["path"], answer["document_count"]) == ("", 4)
    assert answer["folders"] == [{"path": "2023", "document_count": 1}, year]
    assert answer["next_steps"]["summary"] == "4 folder(s), 4 document(s)"
    assert 'list_documents(path=…)' in answer["next_steps"]["options"][0]
    below = _run(client, "get_folder_structure", filings, path="2024")
    assert {key: below[key] for key in year} == year
    assert [folder["path"] for folder in _run(client, "get_folder_structure")["folders"]] == [
        "2024"]

    def found(**scope):
        result, = _run(client, "search_documents", filings, questions=["apples"],
                       **scope)["results"]
        return sorted(_paths(result) + _paths({"documents": result.get("more_documents", [])}))
    assert found(path="2024") == ["2024/Q3/report.pdf", "2024/Q4/report.pdf"]
    assert found(recursive=False) == ["readme.pdf"]

    # A document by its path in the collection, not by its file name alone.
    here = {"collection_id": filings, "path": "2024/Q3/report.pdf"}
    read = _run(client, "read_pages", mode="text", pages="1", **here)
    assert "apples of 2024/Q3/report.pdf" in read["content"][0]["text"]
    several = _run(client, "get_document", filings, path="report.pdf")
    assert several["errorCode"] == "NOT_FOUND" and sorted(several["similar_files"][:2]) == [
        "2024/Q3/report.pdf", "2024/Q4/report.pdf"]
    # A mistyped path, or a file in another folder than the one given: the nearest ones.
    for wrong, meant in (("2023/sumary.pdf", "2023/summary.pdf"),
                         ("2024/readme.pdf", "readme.pdf")):
        missed = _run(client, "get_document", filings, path=wrong)
        assert missed["errorCode"] == "NOT_FOUND"
        assert missed["similar_files"][0] == meant and meant in missed["error"]
    assert not _run(client, "get_document", filings, path="zzz")["similar_files"]
    assert _run(client, "get_document", path="2024/Q3/report.pdf")["errorCode"] == "NOT_FOUND"

    removed = _run(client, "remove_document", filings,
                   paths=["2024/Q4/report.pdf", "2024/outside.pdf"])["results"]
    assert [row["status"] for row in removed] == ["deleted", "not_found"]
    assert listed(path="2024")[1] == [("2024/Q3", 1)]


def test_a_chat_about_documents_of_a_collection(client, submit):
    """Its tools read the collection that the documents are in."""
    from pageindex.agent_tools import targeting_block
    outside = submit("outside.pdf")
    folder = client.create_folder("2024")["folder"]["id"]
    papers, notes = (client.create_collection(name)["collection"]["id"]
                     for name in ("Papers", "Notes"))
    inside = [submit(name, collection_id=papers, path=f"2024/{name}") for name in ("a.pdf", "b.pdf")]
    noted = submit("n.pdf", collection_id=notes)
    text, held_to = targeting_block(client, inside, None)
    assert "The user has specified documents: 2024/a.pdf, 2024/b.pdf" in text
    assert held_to == papers and targeting_block(client, outside, None)[1] is None
    tools = {spec[0]: spec[3] for spec in _tool_specs(
        client, doc_ids=inside[:1], collection=held_to)}
    listing = json.loads(tools["list_documents"]({"recursive": True})[0][0]["text"])
    assert _paths(listing) == ["2024/a.pdf"]
    for mixed in ([inside[0], outside], [inside[0], noted]):
        with pytest.raises(PageIndexAPIError, match="different collections"):
            targeting_block(client, mixed, None)
        with pytest.raises(PageIndexAPIError, match="different collections"):
            client.document_context(mixed)
    # The agent's tools, given apart, would read another document at this path.
    assert client.document_context(inside, collection_id=papers) == text
    for scope, said in (((inside, None), f"pass collection_id='{papers}'"),
                        ((inside, notes), f"pass collection_id='{papers}'"),
                        ((outside, papers), "leave collection_id out")):
        with pytest.raises(PageIndexAPIError, match=said):
            client.document_context(scope[0], collection_id=scope[1])
    with pytest.raises(PageIndexAPIError, match="a folder outside"):
        targeting_block(client, inside, folder)


def test_an_agent_s_tools_are_given_their_collection(client, submit):
    submit("outside.pdf")
    papers = client.create_collection("Papers")["collection"]["id"]
    submit("inside.pdf", collection_id=papers)
    for scope, path in (({}, "outside.pdf"), ({"collection_id": papers}, "inside.pdf")):
        list_documents = {tool.__name__: tool for tool in client.agent_tools(**scope)}[
            "list_documents"]
        assert _paths(json.loads(list_documents())) == [path]
        assert "collection" not in list_documents.__doc__.lower()
    for method in (client.agent_tools, client.as_openai_tools, client.openai_agent_config,
                   client.as_anthropic_tools,
                   functools.partial(client.anthropic_runner_config, model="claude-test"),
                   client.as_claude_mcp, client.claude_agent_config):
        with pytest.raises(PageIndexAPIError, match="Collection not found"):
            method(collection_id="col-0")


def test_get_folder_structure(client, submit, monkeypatch):
    def tree(**arguments):
        answer = _run(client, "get_folder_structure", **arguments)
        return {key: value for key, value in answer.items()
                if key not in ("success", "next_steps")}
    assert tree() == {"path": "", "document_count": 0}
    for path in ("Research/2024/Q1", "Legal"):
        client.create_folder(path)
    submit(path="Research/2024/")
    year = {"path": "Research/2024", "document_count": 1,
            "folders": [{"path": "Research/2024/Q1", "document_count": 0}]}
    assert tree() == {"path": "", "document_count": 1, "folders": [
        {"path": "Legal", "document_count": 0},
        {"path": "Research", "document_count": 1, "folders": [year]}]}
    told = _run(client, "get_folder_structure")["next_steps"]
    assert told["summary"] == "4 folder(s), 1 document(s)" and len(told["options"]) == 1
    assert tree(path="Research/2024") == year
    assert _run(client, "get_folder_structure", path="None")["errorCode"] == "NOT_FOUND"

    # As many levels as asked for: a folder counts and tells of what is below them.
    assert tree(depth=1) == {"path": "", "document_count": 1, "folders": [
        {"path": "Legal", "document_count": 0},
        {"path": "Research", "document_count": 1, "truncated": True}]}
    assert tree(path="Research", depth=1)["folders"] == [
        {"path": "Research/2024", "document_count": 1, "truncated": True}]
    assert tree(depth=3) == tree(depth=30) == tree()

    # Past the most folders one answer shows, the folder that has more says so.
    monkeypatch.setattr("pageindex.agent_tools._MAX_STRUCTURE_FOLDERS", 2)
    assert tree()["folders"] == [
        {"path": "Legal", "document_count": 0},
        {"path": "Research", "document_count": 1, "truncated": True}]
    assert "get_folder_structure(path=…)" in _run(
        client, "get_folder_structure")["next_steps"]["options"][-1]


def test_update_document(client, submit):
    doc_id = submit(metadata={"year": 2025, "draft": True})
    archive = client.create_folder("Archive")["folder"]["id"]
    assert client.update_document(
        doc_id, metadata={"draft": None, "team": "a"}, folder_id=archive) == {
        "doc_id": doc_id, "metadata": {"year": 2025, "team": "a"}, "folderId": archive,
        "collectionId": None, "path": "Archive/report.pdf"}
    document = client.get_document(doc_id)
    assert document["metadata"] == {"year": 2025, "team": "a"}
    assert document["description"] == "A test document."
    client.update_document(doc_id, folder_id="root")
    assert client.get_document(doc_id)["path"] == "report.pdf"
    for change in ({"folder_id": "Nowhere"}, {"metadata": "year"}):
        with pytest.raises(PageIndexAPIError, match="Failed to update document"):
            client.update_document(doc_id, **change)


# ── the tools ──

def test_list_documents(client, submit):
    client.create_folder("Research", description="What we read")
    client.create_folder("Research/2024")
    submit("top.pdf")
    submit("deep.pdf", path="Research/2024/")
    top = _run(client, "list_documents")
    assert _paths(top) == ["top.pdf"]
    assert top["folders"] == [
        {"path": "Research", "description": "What we read", "document_count": 1}]
    assert _run(client, "list_documents", path="Research")["folders"] == [
        {"path": "Research/2024", "document_count": 1}]
    inner = _run(client, "list_documents", path="/Research/2024/")
    assert _paths(inner) == ["Research/2024/deep.pdf"] and inner["folders"] == []
    everything = _run(client, "list_documents", recursive=True)
    assert set(_paths(everything)) == {"top.pdf", "Research/2024/deep.pdf"}
    # Folders come once, with the first page.
    submit("newest.pdf")
    first, second = (_run(client, "list_documents", limit=1, offset=n) for n in (0, 1))
    assert first["folders"]
    assert _paths(second) == ["top.pdf"] and "folders" not in second


def test_a_mistyped_folder_path_is_answered_with_the_nearest_folders(client, submit):
    client.create_folder("Clients")
    client.create_folder("Clients/Acme")
    mine = submit("mine.pdf")
    for name, more in (("list_documents", {}), ("get_folder_structure", {}),
                       ("search_documents", {"questions": ["apple"]})):
        for typed in ("Clinets/Acme", "clients/acme"):
            missed = _run(client, name, path=typed, **more)
            assert missed["errorCode"] == "NOT_FOUND"
            assert missed["similar_folders"] == ["Clients/Acme"]
            assert 'Did you mean "Clients/Acme"?' in missed["error"]
            assert 'path="Clients/Acme"' in missed["next_steps"]["auto_retry"]
    assert "similar_folders" not in _run(client, "list_documents", path="Marketing")
    # A chat held to some documents is not told what other folders there are.
    held = call_tool(client, None, "list_documents", {"path": "Clinets/Acme"}, doc_ids=[mine])[0]
    assert "NOT_FOUND" in held and "Clients/Acme" not in held


def test_a_document_without_a_description_is_listed_with_its_beginning(client, submit,
                                                                       monkeypatch):
    submit("described.pdf")
    monkeypatch.setattr(LocalAPI, "_index_flash", lambda self, path: (TREE, None))
    submit("plain.pdf")
    plain, described = _run(client, "list_documents")["documents"]
    assert plain["preview"].startswith("Line 0: the harvest costs of apples. Line 1")
    assert len(plain["preview"]) == 300 and "description" not in plain
    assert described["description"] and "preview" not in described


def test_a_chat_held_to_some_documents_sees_only_those(client, submit):
    client.create_folder("Research")
    mine = submit("mine.pdf", path="Research/")
    submit("other.pdf")

    def scoped(name, **arguments):
        return json.loads(call_tool(client, None, name, arguments, doc_ids=[mine])[0])
    assert _paths(scoped("list_documents")) == ["Research/mine.pdf"]
    found = scoped("search_documents", questions=["apple"])["results"][0]
    assert _paths(found) == ["Research/mine.pdf"]
    for name, more in (("read_pages", {"pages": "1"}), ("search_pages", {"questions": ["a"]}),
                       ("zoom_in", {"page_number": 1, "bbox": [0, 0, 1, 0.5]})):
        assert scoped(name, path="other.pdf", **more)["errorCode"] == "NOT_FOUND"
    assert "specified document: Research/mine.pdf" in client.document_context(mine)


def test_search_documents(client, submit):
    client.create_folder("Research")
    submit("apples.pdf", [TEXT, CHART], path="Research/", metadata={"year": 2026})
    submit("pears.pdf", [CHART, CHART])
    found = _run(client, "search_documents", questions=["the cost of it", "pear", "zebra"])
    costs, pears, zebra = found["results"]
    assert costs["documents"] == [{"name": "apples.pdf", "path": "Research/apples.pdf",
                                   "page_count": 2,
                                   "created_at": _run(client, "get_document", path=
                                                      "Research/apples.pdf")["created_at"],
                                   "description": "A test document.",
                                   "metadata": {"year": 2026}}]
    said = found["next_steps"]["options"][0]
    assert "get_outline()" in said and "search_pages()" in said
    assert _paths(pears) == ["pears.pdf", "Research/apples.pdf"]
    assert zebra == {"question": "zebra", "documents": []}
    narrowed = _run(client, "search_documents", questions=["pear"], path="Research", top_k=1)
    assert _paths(narrowed["results"][0]) == ["Research/apples.pdf"]
    for arguments, code in (({"questions": ["pear"], "path": "Nowhere"}, "NOT_FOUND"),
                            ({"questions": [" "]}, "INVALID_INPUT"),
                            ({"questions": list("abcdefghijklmnopqrstuvwxyz")}, "INVALID_INPUT"),
                            ({}, "INVALID_INPUT")):
        assert _run(client, "search_documents", **arguments)["errorCode"] == code


def test_search_documents_by_their_names(client, submit):
    submit("Tencent_2024 report.pdf")
    submit("notes.pdf")
    found = _run(client, "search_documents", questions=["Tencent 2024", "costs at Tencent"])
    named, both = found["results"]
    assert _paths(named) == ["Tencent_2024 report.pdf"]
    assert _paths(both) == ["Tencent_2024 report.pdf", "notes.pdf"]


def test_search_documents_leaves_out_those_that_match_far_less(client, submit):
    submit("orchard.pdf", ["Frost damage to the orchard cut the cider yield by half.", CHART])
    submit("visitors.pdf", ["Visitors may walk in the orchard on Sunday.", CHART])
    for name in ("x.pdf", "y.pdf"):
        submit(name)
    question = {"questions": ["frost damage cider yield orchard"]}
    found = _run(client, "search_documents", **question)
    assert _paths(found["results"][0]) == ["orchard.pdf"]
    assert any("top_k" in option for option in found["next_steps"]["options"])
    every = _run(client, "search_documents", top_k=5, **question)
    assert _paths(every["results"][0]) == ["orchard.pdf", "visitors.pdf"]


def test_search_documents_by_their_descriptions(client, submit, monkeypatch):
    monkeypatch.setattr(LocalAPI, "_index_flash", lambda self, path: (
        json.loads(json.dumps(TREE)), "A handbook of photosynthesis."))
    submit("scan.pdf")
    found, = _run(client, "search_documents", questions=["photosynthesis"])["results"]
    assert _paths(found) == ["scan.pdf"]


def test_a_pdfs_own_title_does_not_name_it(client, tmp_path):
    writer = PdfWriter()
    writer.append(BytesIO(build_pdf([TEXT, CHART])))
    writer.add_metadata({"/Title": "Zebra"})
    writer.write(tmp_path / "report.pdf")
    client.submit_document(str(tmp_path / "report.pdf"))
    found = _run(client, "search_documents", questions=["zebra"])
    assert found["results"][0]["documents"] == []


def test_search_pages(client, submit):
    submit(pages=[TEXT, CHART, TEXT])
    found = _run(client, "search_pages", path="report.pdf", questions=["pear", "zebra"])
    pears, zebra = found["results"]
    page, = pears["pages"]
    assert 'read_pages(mode="image")' in page.pop("note")
    assert CHART in page.pop("passage") and page == {"page": 2, "read": "image"}
    assert zebra == {"question": "zebra", "pages": []}
    ranged = _run(client, "search_pages", path="report.pdf", questions=["cost"], start_page=2)
    assert [page["page"] for page in ranged["results"][0]["pages"]] == [3]
    assert _run(client, "search_pages", path="report.pdf", questions=["cost"],
                start_page=3, end_page=2)["errorCode"] == "INVALID_INPUT"
    for part, hinted in (({"start_page": 2}, True), ({}, False)):
        nothing = _run(client, "search_pages", path="report.pdf", questions=["zebra"], **part)
        assert ("Only pages 2-3 of 3 were searched" in str(nothing["next_steps"])) is hinted


def test_an_argument_of_the_wrong_type_is_named_and_not_called_temporary(client, submit):
    submit(pages=[TEXT, CHART, TEXT])
    asked = {"path": "report.pdf", "questions": ["cost"]}
    for tool, wrong, more in (
            ("list_documents", {"recursive": 3}, {}), ("list_documents", {"order_by": ["name"]}, {}),
            ("search_documents", {"recursive": [True]}, {"questions": ["cost"]}),
            ("get_document", {"wait_for_completion": 1}, {"path": "report.pdf"}),
            ("search_pages", {"start_page": "abc"}, asked), ("search_pages", {"end_page": [3]}, asked)):
        refused = _run(client, tool, **wrong, **more)
        assert refused.get("errorCode") == "INVALID_INPUT", (tool, wrong)
        assert next(iter(wrong)) in refused["error"], (tool, wrong)
        assert "auto_retry" not in refused["next_steps"], (tool, wrong)
    # What can be read as the right type is.
    assert _paths(_run(client, "list_documents", recursive="true")) == ["report.pdf"]
    found = _run(client, "search_pages", start_page="2", end_page="", **asked)
    assert [page["page"] for page in found["results"][0]["pages"]] == [3]


def test_a_name_in_capitals_is_no_common_word(client, submit):
    submit("WHO.pdf", [CHART, "Guidelines of the WHO"])
    submit("other.pdf", [CHART, TEXT])
    questions = ["WHO", "World Health Organization (WHO)", "who is it"]
    found = _run(client, "search_pages", path="WHO.pdf", questions=questions)
    assert [[page["page"] for page in result["pages"]] for result in found["results"]] == [
        [2], [2], []]
    found = _run(client, "search_documents", questions=questions)
    assert [_paths(result) for result in found["results"]] == [["WHO.pdf"], ["WHO.pdf"], []]


def test_a_full_list_still_says_weaker_matches_are_left_out(client, submit):
    for number in range(10):
        submit(f"{number}.pdf", ["The force majeure clause of this contract.", CHART])

    def says_so():
        answer = _run(client, "search_documents", questions=["force majeure clause"])
        found, = answer["results"]
        assert len(found["documents"] + found["more_documents"]) == 10
        return "match far less are left out" in str(answer["next_steps"])
    assert not says_so()
    submit("weak.pdf", ["A clause about parking.", CHART])
    assert says_so()


def test_a_list_that_is_cut_says_how_many_are_left_out(client, submit):
    submit("long.pdf", [CHART] * 12)
    for number in range(12):
        submit(f"{number}.pdf", metadata={"company": f"Company {number}"})

    def search(name, **arguments):
        answer = _run(client, name, **arguments)
        result, = answer["results"]
        assert ("`not_listed_count` counts" in str(answer["next_steps"])) is (
            "not_listed_count" in result)
        return result
    documents = search("search_documents", questions=["apples"])
    assert len(documents["documents"] + documents["more_documents"]) == 10
    assert documents["not_listed_count"] == 2
    assert search("search_documents", questions=["apples"], top_k=3)["not_listed_count"] == 9
    assert "not_listed_count" not in search("search_documents", questions=["apples"], top_k=12)
    pages = search("search_pages", path="long.pdf", questions=["pears"])
    assert len(pages["pages"] + pages["more_pages"]) == 10 and pages["not_listed_count"] == 2
    assert "not_listed_count" not in search("search_pages", path="long.pdf", questions=["pears"],
                                      start_page=3)

    schema = _run(client, "get_metadata_schema")
    assert "not_listed_count" not in schema["fields"]["company"]
    for number in range(12, 41):
        submit(f"{number}.pdf", metadata={"company": f"Company {number % 23}"})
    schema = _run(client, "get_metadata_schema")
    assert len(schema["fields"]["company"]["values"]) == 20
    assert schema["fields"]["company"]["not_listed_count"] == 3
    assert "`not_listed_count` counts" in str(schema["next_steps"])


def test_the_schema_tells_what_helps_to_filter(client, submit):
    for number in range(21):
        submit(f"{number}.pdf", metadata={
            "title": f"Report {number:02}", "filed": f"2026-01-{number + 1:02}",
            "period": f"2025 Q{number % 4 + 1}", "essay": f"{number:02}" + "n" * 200,
            "day": "2026-01-01" if number else "soon"})
    schema = _run(client, "get_metadata_schema")
    known = {"type": "string", "document_count": 21}
    assert schema["fields"] == {
        "title": {**known, "mostly_unique": True, "examples": ["Report 00"]},
        "filed": {**known, "min": "2026-01-01", "max": "2026-01-21"},
        "period": {**known, "values": {
            "2025 Q1": 6, "2025 Q2": 5, "2025 Q3": 5, "2025 Q4": 5}},
        "essay": {**known, "mostly_unique": True, "examples": ["00" + "n" * 98 + "…"]},
        "day": {**known, "values": {"2026-01-01": 20, "soon": 1}}}
    assert "`mostly_unique`" in str(schema["next_steps"])
    assert _paths(_run(client, "list_documents", filter={
        "filed": {"$gte": "2026-01-20"}})) == ["20.pdf", "19.pdf"]
    # Every value is listed while the list holds them all.
    client.delete_document(client.list_documents(filter={"title": "Report 20"})[
        "documents"][0]["id"])
    schema = _run(client, "get_metadata_schema")
    assert len(schema["fields"]["title"]["values"]) == 20
    assert "`mostly_unique`" not in str(schema["next_steps"])


@pytest.mark.parametrize("questions, pages, named", [
    (["zebra"], {}, True), (["cost", "zebra"], {}, True), (["cost"], {}, False),
    (["zebra"], {"start_page": 3}, False)])
def test_a_search_that_finds_nothing_names_the_pages_that_are_pictures(
        client, submit, questions, pages, named):
    submit(pages=[TEXT, CHART, TEXT])
    found = _run(client, "search_pages", path="report.pdf", questions=questions, **pages)
    assert ("(a scan, a chart): 2." in str(found["next_steps"]["options"])) is named
    found = _run(client, "search_documents", questions=questions)
    assert ("search_pages() in a likely document names" in str(
        found["next_steps"]["options"])) is ("zebra" in questions)


@pytest.mark.parametrize("question, text", [
    ("去年的净利润是多少", "公司去年的净利润为三亿元"), ("売上", "当期の売上高は増加した"),
    ("Profit", "本页没有数字，但提到了 profits 和利润"), ("A股", "公司A股市场于5月上涨")])
def test_a_passage_is_where_the_words_are(question, text):
    assert text in passages(question, {1: "其他内容。" * 100 + text})[1]


@pytest.mark.parametrize("question", ["significant offices", "signiﬁcant oﬃces"])
def test_a_passage_has_a_ligature_as_its_letters(question):
    # Only ligatures are: 10⁸ is not to be read as 108.
    assert passages(question, {1: "other words " * 50 + "A signiﬁcant lease of oﬃces, 3×10⁸ dollars"})[
        1].endswith("A significant lease of offices, 3×10⁸ dollars")


def test_a_page_found_by_another_form_of_a_word_has_its_beginning_as_passage():
    text = "本季度数据中心营收同比增长\n" + "其他内容" * 100
    assert passages("營收", {7: text})[7].startswith("本季度数据中心营收同比增长 其他")
    assert len(passages("營收", {7: text})[7]) == 200


def test_passages_are_found_with_an_sqlite_before_3_27(monkeypatch):
    class Old(sqlite3.Connection):
        def execute(self, sql, *args):
            if "remove_diacritics 2" in sql:  # as SQLite 3.26 answers
                raise sqlite3.OperationalError("error in tokenizer constructor")
            return super().execute(sql, *args)
    connect = sqlite3.connect
    monkeypatch.setattr(sqlite3, "sqlite_version_info", (3, 26, 0))
    monkeypatch.setattr(sqlite3, "connect", lambda path: connect(path, factory=Old))
    assert "The café opens" in passages("cafe", {1: "other words " * 50 + "The café opens"})[1]


@pytest.mark.parametrize("name, question, page", [
    ("ja_report.pdf", "リスク要因", 3), ("zh_body_en_headings.pdf", "风险 Outlook", 4)])
def test_documents_in_languages_without_spaces_are_searched(client, name, question, page):
    client.submit_document(str(Path(__file__).parent / "data" / "flash" / name))
    found = _run(client, "search_pages", path=name, questions=[question])
    assert found["results"][0]["pages"][0]["page"] == page
    found = _run(client, "search_documents", questions=[question])
    assert _paths(found["results"][0]) == [name]


def test_a_file_name_alone_is_answered_with_the_path_as_in_the_cloud(client, submit):
    client.create_folder("Research")
    submit("mine.pdf", path="Research/")
    for name, more in (("get_document", {}), ("get_outline", {}), ("read_pages", {"pages": "1"}),
                       ("search_pages", {"questions": ["apples"]}),
                       ("zoom_in", {"page_number": 1, "bbox": [0, 0, 1, 0.5]})):
        missed = _run(client, name, path="mine.pdf", **more)
        assert missed["errorCode"] == "NOT_FOUND", name
        assert missed["similar_files"] == ["Research/mine.pdf"], name
    assert "Did you mean" in _run(client, "get_document", path="Papers/mine.pdf")["error"]
    left, = _run(client, "remove_document", paths=["mine.pdf"])["results"]
    assert left["status"] == "not_found"
    gone, = _run(client, "remove_document", paths=["Research/mine.pdf"])["results"]
    assert gone["status"] == "deleted"


def test_get_document_and_its_outline(client, submit):
    submit()
    assert _run(client, "get_document", path="report.pdf")["outline_status"] == "ready"
    outline = _run(client, "get_outline", path="report.pdf")["structure"]
    assert "Fruit" in outline and "Pears" in outline


# ── pictures ──

def test_page_image(client, submit):
    doc_id = submit()
    whole, part = client.get_page_image(doc_id, 1), client.get_page_image(
        doc_id, 1, box=(0, 0, 1, 0.25))
    assert whole[:2] == part[:2] == b"\xff\xd8" and whole != part
    for page, box in ((0, None), (3, None), ("1", None), (1, (0.5, 0, 0.1, 1)),
                      (1, (0, 0, 1))):
        with pytest.raises(PageIndexAPIError, match="Failed to get page image") as raised:
            client.get_page_image(doc_id, page, box=box)
        assert raised.value.status_code == 422
    with pytest.raises(PageIndexAPIError, match="not found"):
        client.get_page_image("pi-none", 1)


def test_a_picture_page_is_shown_as_drawn_when_its_document_was_added(
        client, submit, tmp_path):
    doc_id = submit()
    for pdf in (tmp_path / "store").rglob("*.pdf"):
        pdf.unlink()
    assert client._api.draw(doc_id, 2)[0][:2] == b"\xff\xd8"


def test_a_process_forked_while_a_pdf_is_read_reads_pdfs(sample_pdf):
    def read(pdf):
        return page_index_flash(pdf, summary=False, optimize=False)
    read(sample_pdf)  # macOS ends a child that is the first to load what PDFium uses
    held, done = threading.Event(), threading.Event()

    def reading():
        with PDFIUM_LOCK:
            held.set()
            done.wait()
    thread = threading.Thread(target=reading)
    thread.start()
    held.wait()
    try:
        assert exit_code_in_forked_child(lambda: read(sample_pdf)) == 0
    finally:
        done.set()
        thread.join()


def test_reading_text_attaches_picture_pages(client, submit, monkeypatch):
    submit(pages=[TEXT] + [CHART] * 6)
    result, pictures = _pictures(client, "read_pages", mode="text", path="report.pdf", pages="1-7")
    assert result["picture_pages"] == "2-7"
    assert result["attached_picture_pages"] == "2-6"
    assert [block["text"] for block in pictures[::2]] == [
        f"Page {page} of report.pdf:" for page in range(2, 7)]
    assert {block["type"] for block in pictures[1::2]} == {"image"}
    assert [item["page"] for item in result["content"] if "note" in item] == [7]
    assert "See pages 7 with read_pages(" in result["next_steps"]["options"][0]

    # the text does not depend on the pictures
    def fail(*args):
        raise RuntimeError("no picture")
    monkeypatch.setattr(agent_tools, "_draw", fail)
    result, pictures = _pictures(client, "read_pages", mode="text", path="report.pdf", pages="1-2")
    assert not pictures
    assert result["picture_pages"] == "2" and "attached_picture_pages" not in result
    assert "could not be attached" in result["next_steps"]["options"][0]


@pytest.mark.parametrize("turned, bottom", [(0, 0), (90, 0), (0, -792)])
def test_a_chart_at_the_top_is_seen_however_the_page_lies(client, tmp_path, turned, bottom):
    import pypdfium2 as pdfium
    lines = b" ".join(b"BT /F1 10 Tf 40 %d Td (Line %d: the harvest costs of apples.) Tj ET"
                      % (600 - 14 * line, line) for line in range(20))
    pdf = pdfium.PdfDocument(build_pdf([
        b"1 0 0 1 0 %d cm %s 50 650 m 550 750 l S" % (bottom, lines), TEXT]))
    pdf[0].set_mediabox(0, bottom, 612, bottom + 792)
    pdf[0].set_rotation(turned)
    pdf.save(str(tmp_path / "chart.pdf"))
    client.submit_document(str(tmp_path / "chart.pdf"))
    result, _ = _pictures(client, "read_pages", mode="text", path="chart.pdf", pages="1")
    assert result.get("picture_pages") == "1"


def test_every_agent_tool_has_a_strict_schema(client):
    """What openai-agents' function_tool() makes of a function, and OpenAI's strict mode takes."""
    agents = pytest.importorskip("agents")
    for tool in client.agent_tools():
        agents.function_tool(tool)
    cloud = agent_tools._make_tool_function(
        "view_pages", "", agent_tools.TOOL_CONTRACT["view_pages"]["schema"], None)
    assert '"x0"' in json.dumps(agents.function_tool(cloud).params_json_schema)


def test_reading_pictures(client, submit):
    submit()
    result, pictures = _pictures(client, "read_pages", path="report.pdf", pages="1-2")
    assert result["returned_pages"] == "1-2"
    assert "apples" in result["content"][0]["text"]
    assert [block["type"] for block in pictures] == ["text", "image"] * 2

    # A plain function returns one JSON string.
    read_pages, = (tool for tool in client.agent_tools() if tool.__name__ == "read_pages")
    whole = json.loads(read_pages(path="report.pdf", pages="1-2"))
    stubs = whole.pop("attachments")
    assert whole == result
    assert "Page 2 of report.pdf:\n[image/jpeg content omitted: ~" in stubs
    assert "attachments" not in json.loads(read_pages(
        path="report.pdf", pages="1", mode="text"))
    assert "mode is" in _run(client, "read_pages", path="report.pdf", pages="1",
                             mode="picture")["error"]


def test_text_without_pictures_says_when_to_look_at_them(client, submit):
    submit(pages=[TEXT, CHART])

    def told(**asked):
        result = _run(client, "read_pages", path="report.pdf", **asked)
        return "for just the pages that hold the answer" in json.dumps(result["next_steps"])
    assert told(pages="1", mode="text")
    assert told(pages="1-2", mode="text")
    assert not told(pages="2", mode="text")  # its picture is attached
    assert not told(pages="1")


def test_a_picture_that_cannot_be_drawn_leaves_the_text(client, submit, monkeypatch):
    submit()
    text = _run(client, "read_pages", mode="text", path="report.pdf", pages="1")

    def draw(*args):
        raise OSError("damaged")
    monkeypatch.setattr(client._api, "draw", draw)
    result, pictures = _pictures(client, "read_pages", path="report.pdf", pages="1")
    assert result["content"] == text["content"] and not pictures
    assert "could not be drawn" in result["next_steps"]["options"][0]
    assert "damaged" in _run(client, "zoom_in", path="report.pdf",
                             page_number=1, bbox=[0, 0, 1, 0.3])["error"]


def test_reading_pictures_shows_five_and_names_the_rest(client, submit):
    submit(pages=[TEXT] * 8)
    result, pictures = _pictures(client, "read_pages", path="report.pdf", pages="2-9")
    assert result["returned_pages"] == "2-6"
    assert [item["page"] for item in result["content"]] == [2, 3, 4, 5, 6]
    assert [block["text"] for block in pictures[::2]] == [
        f"Page {page} of report.pdf:" for page in range(2, 7)]
    assert "For remaining pages, request: 7-8" in result["next_steps"]["options"]


def test_zoom_in(client, submit):
    from PIL import Image
    submit()

    def zoom(*bbox):
        result, (label, picture) = _pictures(
            client, "zoom_in", path="report.pdf", page_number=1, bbox=list(bbox))
        steps = result.pop("next_steps")["options"]
        assert result == {  # as the cloud's
            "success": True, "doc_name": "report.pdf", "path": "report.pdf", "page": 1,
            "box": dict(zip(("x0", "y0", "x1", "y1"), bbox)), "returned_pages": "1"}
        assert "fractions of the whole page, as this box is" in steps[1]
        return label["text"], Image.open(BytesIO(base64.b64decode(picture["data"])))
    label, band = zoom(0, 0.25, 1, 0.5)
    assert label == "Page 1 of report.pdf, [0, 0.25, 1, 0.5]:"
    assert max(band.size) == 1568  # a page of 8.5 by 11 inches
    _, corner = zoom(0, 0, 0.1, 0.1)
    assert corner.size == pytest.approx((510, 660), abs=1)  # 600 dpi


@pytest.mark.parametrize("page_number, bbox, error", [
    (9, [0, 0, 1, 1], "out of range"),
    ("1-2", [0, 0, 1, 1], "one page"),
    (1, [0.5, 0, 0.1, 1], "bbox is"),
    (1, [0, 0, 1], "bbox is"),
    (1, "top", "bbox is"),
    (1, {"x0": 0, "y0": 0, "x1": 1, "y1": 1}, "bbox is"),
])
def test_zoom_in_refuses(client, submit, page_number, bbox, error):
    submit()
    assert error in _run(client, "zoom_in", path="report.pdf",
                         page_number=page_number, bbox=bbox)["error"]


# ── Relevance Search ──

@pytest.fixture
def judge(monkeypatch, client):
    """The library with Relevance Search, by an API that finds a page 0.9
    likely when it was sent the question, 0.1 when not. ``sent``: each request's body."""
    import requests
    judge = SimpleNamespace(sent=[], status=200, fails=())

    def post(self, url, headers, data, timeout):
        assert headers["api_key"] == "search-key"
        assert url == "https://api.example/page-search/"
        body = json.loads(data)
        judge.sent.append(body)
        answer = {
            "pages": [{"page": page["page"], "scores": [
                0.9 if question in page["text"] else 0.1 for question in body["questions"]]}
                for page in body["pages"] if page["page"] not in judge.fails],
            "failed_pages": list(judge.fails)}
        return SimpleNamespace(status_code=judge.status, json=lambda: answer,
                               text="Insufficient credits")
    monkeypatch.setattr(requests.Session, "post", post)
    client._api = PageIndexClient("search-key", storage=client.storage_path, search="relevance",
                                  base_url="https://api.example/")._api
    return judge


def test_relevance_search_in_a_document(client, submit, judge):
    submit(pages=[TEXT, CHART, TEXT])
    here = {"path": "report.pdf"}
    found = _run(client, "search_pages", questions=["pears", "zebra"], **here)
    pears, zebra = found["results"]
    note = pears["pages"][0]["note"]
    assert 'read_pages(mode="image")' in note
    assert pears["pages"] == [{"page": 2, "relevance": 0.9, "read": "image", "note": note}]
    assert [page["page"] for page in pears["more_pages"]] == [1, 3]
    assert zebra["pages"] == [] and len(zebra["more_pages"]) == 3
    assert not any("note" in page for page in zebra["more_pages"])
    texts, chart = judge.sent[0]["pages"][::2], judge.sent[0]["pages"][1]
    assert all("harvest costs" in page["text"] and "image" not in page for page in texts)
    assert base64.b64decode(chart["image"]).startswith(b"\xff\xd8")  # a JPEG

    ranged = _run(client, "search_pages", questions=["pears"], start_page=2, end_page=3,
                  top_k=1, **here)
    assert [page["page"] for page in judge.sent[-1]["pages"]] == [2, 3]  # it pays for these
    assert ranged["results"] == [{"question": "pears", "pages": pears["pages"]}]
    nothing = _run(client, "search_pages", questions=["zebra"], start_page=2, **here)
    assert "Only pages 2-3 of 3 were searched" in str(nothing["next_steps"])
    judge.fails = (3,)
    partly = _run(client, "search_pages", questions=["pears"], **here)
    assert partly["failed_pages"] == [3] and partly["results"][0]["pages"] == pears["pages"]


@pytest.mark.parametrize("size, judged_at", [
    ((1020, 1320), (784, 1008)), ((1320, 1020), (1008, 784)),
    ((600, 800), (600, 800)),  # not made larger
    ((300, 1320), (280, 1232)), ((200, 1320), (200, 1320))])  # no side gets too short
def test_a_picture_is_sent_smaller_to_relevance_search(size, judged_at):
    from PIL import Image
    from pageindex.local_api import _judged_picture
    picture = Image.effect_noise(size, 80).convert("RGB")
    drawn = BytesIO()
    picture.save(drawn, "JPEG", quality=90)
    sent = _judged_picture(drawn.getvalue())
    assert Image.open(BytesIO(sent)).size == judged_at
    assert len(sent) < len(drawn.getvalue())


def test_a_picture_that_would_grow_is_sent_as_it_is():
    from PIL import Image
    from pageindex.local_api import _judged_picture
    drawn = BytesIO()
    Image.new("RGB", (1020, 1320), "white").save(drawn, "PNG", optimize=True)
    assert _judged_picture(drawn.getvalue()) == drawn.getvalue()


def test_a_relevance_search_too_big_for_a_request_goes_in_several(
        client, submit, judge, monkeypatch):
    submit(pages=[TEXT, CHART, TEXT])
    monkeypatch.setattr("pageindex.local_relevance_search._MAX_BYTES", 5000)
    found = _run(client, "search_pages", path="report.pdf", questions=["harvest"])
    assert [[page["page"] for page in body["pages"]] for body in judge.sent] == [[1], [2], [3]]
    assert [page["page"] for page in found["results"][0]["pages"]] == [1, 3]


def test_a_refused_relevance_search_says_why_and_what_else_there_is(client, submit, judge):
    submit()
    judge.status = 402
    answer = _run(client, "search_pages", path="report.pdf", questions=["pears"])
    assert "Insufficient credits" in answer["error"]
    assert 'no key or credits: set search="keyword".' in answer["next_steps"]["options"][1]


def test_a_wrong_key_in_the_environment_stops_only_a_search(
        client, submit, judge, monkeypatch):
    submit()
    monkeypatch.setenv("PAGEINDEX_API_KEY", "your key here")
    client = PageIndexClient(storage=client.storage_path)
    assert client.list_documents()["total"] == 1
    assert "error" not in _run(client, "search_documents", questions=["pears"])
    error = _run(client, "search_pages", path="report.pdf", questions=["pears"],
                 mode="relevance")["error"]
    assert "PAGEINDEX_API_KEY is not a PageIndex API key" in error
    assert "your key here" not in error and not judge.sent


def test_pages_that_cannot_be_read_are_not_said_to_be_searched(
        client, submit, judge, monkeypatch):
    submit()
    import pagedb

    def unreadable(self, number):
        raise pagedb.PageDBError("unreadable")
    monkeypatch.setattr(pagedb.Document, "get_page", unreadable)
    found = _run(client, "search_pages", path="report.pdf", questions=["pears"])
    assert "unreadable" in found["error"] and not judge.sent


@pytest.mark.parametrize("relevance, top_k, expected", [
    ([0.1, 0.6, 0.24, 0.3], None, ([1, 3], [2, 0])),
    ([0.1, 0.31, 0.24, 0.0], None, ([1, 2], [0])),  # few, and none clearly likely
    ([0.26, 0.31, 0.24, 0.3], None, ([1, 3, 0], [2])),  # as shown: 0.26 is 0.3
    ([0.1, 0.0, 0.24], 2, ([2, 0], [])),
    ([], None, ([], []))])
def test_what_relevance_search_lists(relevance, top_k, expected):
    assert listed(dict(enumerate(relevance)), top_k) == expected


def test_a_search_is_described_as_it_is_done(client, judge, tmp_path):
    def described(client):
        return {name: description + json.dumps(schema)
                for name, description, schema, _ in _tool_specs(client)}
    by_relevance_search = described(client)
    by_keyword_search = described(PageIndexClient(storage_path=str(tmp_path / "other")))
    name = "search_pages"
    assert "relevance" in by_relevance_search[name] and "not meaning" in by_keyword_search[name]
    assert '"enum": ["keyword"' not in by_relevance_search[name] + by_keyword_search[name]
    picked = described(PageIndexClient("k", storage=str(tmp_path / "other")))
    assert by_keyword_search["search_pages"].split("{")[0][:200] in picked["search_pages"]
    assert '"enum": ["keyword", "relevance"]' in picked["search_pages"]
    for name in by_keyword_search.keys() - {"search_pages"}:
        assert picked[name] == by_relevance_search[name] == by_keyword_search[name]


def test_with_a_key_the_model_picks_the_search_in_a_document(client, submit, judge):
    submit(pages=[TEXT, CHART, TEXT])
    client._api._search = None
    here = {"path": "report.pdf"}
    for chosen in ({}, {"mode": "keyword"}):
        found = _run(client, "search_pages", questions=["harvest"], **here, **chosen)
        assert 'Search with `mode: "relevance"`' in found["next_steps"]["options"][-1]
    none = _run(client, "search_pages", questions=["zebra"], **here)
    assert '`mode: "relevance"`' in none["next_steps"]["options"][0]
    assert not judge.sent  # free, and nothing leaves this machine
    found = _run(client, "search_pages", questions=["harvest"], mode="relevance", **here)
    assert "relevance" in json.dumps(found["results"]) and len(judge.sent) == 1
    refused = _run(client, "search_pages", questions=["harvest"], mode="meaning", **here)
    assert refused["errorCode"] == "INVALID_INPUT"
    judge.status = 402
    answer = _run(client, "search_pages", questions=["pears"], mode="relevance", **here)
    assert '`mode: "keyword"`' in answer["next_steps"]["options"][1]


@pytest.mark.parametrize("search", [None, "auto", "relevance"])
def test_with_a_key_documents_are_found_by_words(client, submit, judge, search):
    submit()
    client._api._search = search
    for question in ("harvest", "zebra"):
        answer = _run(client, "search_documents", questions=[question])
        assert "relevance" not in json.dumps(answer)
    refused = _run(client, "search_documents", questions=["harvest"], mode="relevance")
    assert refused["errorCode"] == "INVALID_INPUT" and not judge.sent


def test_one_search_is_not_changed_by_the_model(client, submit, judge):
    submit()
    more = {"path": "report.pdf", "questions": ["harvest"]}
    assert _run(client, "search_pages", mode="keyword", **more)["errorCode"] == "INVALID_INPUT"
    client._api._search_api = None
    refused = _run(client, "search_pages", mode="relevance", **more)
    assert refused["errorCode"] == "INVALID_INPUT" and not judge.sent


# ── outlines made in the cloud ──

HEADINGS = [{"title": "Fruit", "level": 1, "page": 1},
            {"title": "Pears", "level": 2, "page": 2},
            {"title": "Prices", "level": 1, "page": 3}]


def test_a_locally_made_outline_has_no_levels(monkeypatch, tmp_path):
    monkeypatch.setattr(LocalAPI, "_index_flash", _INDEX_FLASH)
    fruit, pears, prices = ([(40, 740, 20, title), *TEXT[4:]]
                            for title in ("Fruit", "Pears", "Prices"))
    writer = PdfWriter()
    writer.append_pages_from_reader(
        PdfReader(BytesIO(build_pdf([fruit, TEXT, pears, prices]))))
    chapter = writer.add_outline_item("Fruit", 0)
    writer.add_outline_item("Pears", 2, parent=chapter)
    writer.add_outline_item("Prices", 3)
    path = tmp_path / "report.pdf"
    with path.open("wb") as file:
        writer.write(file)
    client = PageIndexClient(storage_path=str(tmp_path / "store"))
    doc_id = client.submit_document(path)["doc_id"]

    assert [(node["title"], node["node_id"], node["start_index"], node["end_index"])
            for node in client._api.get_tree(doc_id)] == [
        ("Fruit", "0000", 1, 2), ("Pears", "0001", 3, 4), ("Prices", "0002", 4, 4)]
    outline = client.get_outline(doc_id, format="json")
    assert outline["outline_structure"] == "flat"
    assert outline["result"]["outline"] == [
        {"title": "Fruit", "page": 1}, {"title": "Pears", "page": 3},
        {"title": "Prices", "page": 4}]
    assert client.get_outline(doc_id)["result"]["outline"] == (
        "p.1 Fruit\np.3 Pears\np.4 Prices")
    # the outline client leaves the bookmarks out, and Flash takes "Fruit" for the document's title
    assert PageOutlineClient(mode="local").outline(path, format="json")["result"] == {
        "pages": 4, "outline": [{"title": "Preface", "page": 1}, {"title": "Pears", "page": 3},
                                {"title": "Prices", "page": 4}]}
    with pytest.raises(PageIndexAPIError, match='outline="cloud"'):
        client.get_outline(doc_id, outline_structure="hierarchical")


@pytest.fixture
def cloud(monkeypatch, tmp_path):
    """The PageIndex API that makes outlines: ``asked``, each request; ``headings``,
    those it finds. ``client()`` is one of the same library."""
    import requests
    monkeypatch.setattr(LocalAPI, "_index_flash", _INDEX_FLASH)
    cloud = SimpleNamespace(asked=[], headings=HEADINGS, client=lambda **options: (
        PageIndexClient("k", storage=str(tmp_path / "store"), search="keyword", **options)))
    job = {"id": "otl_1", "status": "pending", "usage": {"pages": 3, "credits": 0.6}}

    def answer(method, status, body):
        def request(self, url, **sent):
            cloud.asked.append((method, url.removeprefix("https://api.pageindex.ai"),
                                sent.get("data")))
            if method == "POST":
                job.update({"tier": "standard", "outline_structure": "flat"}, **sent["data"])
            return SimpleNamespace(status_code=status, json=body, text="")
        return request
    monkeypatch.setattr(requests.Session, "post", answer("POST", 202, lambda: job))
    monkeypatch.setattr(requests.Session, "get", answer("GET", 200, lambda: {
        **job, "status": "completed", "result": {"pages": 3, "outline": (
            cloud.headings if job["outline_structure"] == "hierarchical" else
            [{"title": h["title"], "page": h["page"]} for h in cloud.headings])}}))
    monkeypatch.setattr(requests.Session, "delete", answer("DELETE", 200, dict))
    monkeypatch.setattr("pageindex.page_outline.time.sleep", lambda s: None)
    return cloud


def test_a_document_is_kept_here_with_the_outline_the_cloud_makes(cloud, tmp_path):
    client = cloud.client(outline="cloud")
    path = tmp_path / "report.pdf"
    path.write_bytes(build_pdf([TEXT, CHART, TEXT]))
    kept = client.submit_document(path, tier="pro", outline_structure="hierarchical",
                                  wait=True)
    assert kept["status"] == "completed"
    assert cloud.asked == [
        ("POST", "/outline/", {"outline_structure": "hierarchical", "tier": "pro"}),
        ("GET", "/outline/otl_1/", None), ("DELETE", "/outline/otl_1/", None)]
    outline = client.get_outline(kept["doc_id"], format="json")
    assert outline["result"] == {"pages": 3, "outline": HEADINGS}
    fruit, prices = client._api.get_tree(kept["doc_id"])
    assert (fruit["start_index"], fruit["end_index"]) == (1, 3)
    assert (fruit["nodes"][0]["title"], fruit["nodes"][0]["start_index"]) == ("Pears", 2)
    assert (prices["start_index"], prices["end_index"]) == (3, 3)
    assert "Pears" in _run(client, "get_outline", path="report.pdf")["structure"]


def test_a_document_or_its_client_says_where_its_outline_is_made(cloud, tmp_path):
    path = tmp_path / "report.pdf"
    path.write_bytes(build_pdf([TEXT, CHART, TEXT]))
    here, there = cloud.client(), cloud.client(outline="cloud")
    here.submit_document(path)
    there.submit_document(path, outline="local", mode="flash")
    assert cloud.asked == []
    here.submit_document(path, outline="cloud")
    assert cloud.asked[0] == ("POST", "/outline/", {})

    # The outline it has is not made again, unless another is asked for.
    del cloud.asked[:]
    here.submit_document(path, outline="cloud")
    there.submit_document(path)
    assert cloud.asked == []
    here.submit_document(path, outline="cloud", tier="pro")
    assert cloud.asked[0] == ("POST", "/outline/", {"tier": "pro"})

    del cloud.asked[:]
    for refused, message in (
            (lambda: here.submit_document(path, tier="pro"), 'pass outline="cloud"'),
            (lambda: there.submit_document(path, mode="flash"), 'pass outline="local"'),
            (lambda: here.submit_document(path, outline="hosted"), '"local" or "cloud"'),
            (lambda: PageIndexClient("k", outline="local"), "made in the cloud"),
            (lambda: PageIndexClient(storage="local", outline="cloud"), "needs a PageIndex"),
            (lambda: PageIndexClient(storage="local").submit_document(path, outline="cloud"),
             "needs a PageIndex")):
        with pytest.raises(PageIndexAPIError, match=message):
            refused()
    assert cloud.asked == [] and len(here.list_documents()["documents"]) == 1


def test_pageindex_add_has_outlines_made_in_the_cloud(cloud, tmp_path, monkeypatch,
                                                      capsys):
    from pageindex import cli
    path = tmp_path / "report.pdf"
    path.write_bytes(build_pdf([TEXT, CHART, TEXT]))
    add = ["add", str(path), "--storage-path", str(tmp_path / "store")]
    monkeypatch.setenv("PAGEINDEX_API_KEY", "")
    assert cli.main([*add, "--outline", "cloud"]) == 1
    assert "PAGEINDEX_API_KEY" in capsys.readouterr().err
    monkeypatch.setenv("PAGEINDEX_API_KEY", "k")
    assert cli.main(add) == 0 and cloud.asked == []
    assert cli.main([*add, "--outline", "cloud"]) == 0
    assert [method for method, *_ in cloud.asked] == ["POST", "GET", "DELETE"]
    outline = cloud.client().get_outline(
        cloud.client().get_document_id("report.pdf"), format="json")
    assert (outline["outline_structure"], outline["tier"]) == ("flat", "standard")
    assert outline["result"]["outline"][1] == {"title": "Pears", "page": 2}


def test_an_outline_made_in_the_cloud_is_summarized_here_as_it_is(cloud, tmp_path,
                                                                  monkeypatch):
    from pageindex import utils
    prompts = []

    async def summarize(model, prompt, **options):
        prompts.append(prompt)
        return "A summary."
    monkeypatch.setattr(utils, "llm_acompletion", summarize)
    monkeypatch.setattr(utils, "llm_completion", lambda *a, **k: "A description.")
    client = cloud.client(outline="cloud", index_model="gpt-4o")
    path = tmp_path / "report.pdf"
    path.write_bytes(build_pdf([TEXT, CHART, TEXT]))
    doc_id = client.submit_document(path, outline_structure="hierarchical")["doc_id"]
    fruit, prices = client._api.get_tree(doc_id)
    assert [fruit["title"], fruit["nodes"][0]["title"], prices["title"]] == [
        "Fruit", "Pears", "Prices"]
    assert fruit["summary"] == prices["summary"] == "A summary."
    assert any("harvest costs" in prompt for prompt in prompts)
    assert client.get_document(doc_id)["description"] == "A description."

    cloud.headings = []  # a letter, say
    path.write_bytes(build_pdf([TEXT, CHART]))
    doc_id = client.submit_document(path)["doc_id"]
    assert client._api.get_tree(doc_id) == []
    assert _run(client, "get_outline", path="report_1.pdf")["outline_status"] == "none"


def test_an_outline_stays_in_the_cloud_until_its_document_is_kept(cloud, tmp_path,
                                                                  monkeypatch):
    client = cloud.client(outline="cloud")
    path = tmp_path / "report.pdf"
    path.write_bytes(build_pdf([TEXT, CHART, TEXT]))
    with monkeypatch.context() as broken:
        broken.setattr("pagedb.Document.set_outline",
                       lambda *a: (_ for _ in ()).throw(OSError("disk full")))
        with pytest.raises(OSError):
            client.submit_document(path)
    assert [method for method, *_ in cloud.asked] == ["POST", "GET"]
    assert client.list_documents()["documents"] == []

    del cloud.asked[:]
    collection = client.create_collection("Fruit")["collection"]["id"]
    client.submit_document(path, collection_id=collection, path="2024/report.pdf")
    # One that has no place here is refused before the cloud makes its outline.
    path.write_bytes(build_pdf([TEXT, CHART]))
    for refused in ({"collection_id": collection, "path": "2024/report.pdf"},
                    {"collection_id": collection, "path": "2024"}, {"path": "2024/"}):
        with pytest.raises(PageIndexAPIError):
            client.submit_document(path, **refused)
    assert [method for method, *_ in cloud.asked] == ["POST", "GET", "DELETE"]


def test_a_file_sent_again_gets_the_outline_asked_for(cloud, tmp_path):
    client = cloud.client()
    path = tmp_path / "report.pdf"
    path.write_bytes(build_pdf([TEXT, CHART, TEXT]))
    client.create_folder("2024")

    def again(**named):
        return client.submit_document(
            path, path="2024/", outline="cloud", wait=True, **named)["doc_id"]
    doc_id = client.submit_document(path, path="2024/", metadata={"year": 2024})["doc_id"]
    before = client.get_document(doc_id)
    assert client.get_outline(doc_id)["tier"] is None and cloud.asked == []
    with pytest.raises(PageIndexAPIError, match='submit its PDF again with outline="cloud"'):
        client.get_outline(doc_id, outline_structure="hierarchical")

    assert again(outline_structure="hierarchical") == doc_id
    assert cloud.asked == [
        ("POST", "/outline/", {"outline_structure": "hierarchical"}),
        ("GET", "/outline/otl_1/", None), ("DELETE", "/outline/otl_1/", None)]
    built = client.get_outline(doc_id, "json")
    assert (built["outline_structure"], built["tier"]) == ("hierarchical", "standard")
    assert built["result"] == {"pages": 3, "outline": HEADINGS}
    assert client.get_document(doc_id) == before
    fruit, prices = client._api.get_tree(doc_id)
    assert (fruit["nodes"][0]["start_index"], prices["start_index"]) == (2, 3)

    # What serves already costs nothing; a higher tier is made.
    del cloud.asked[:]
    for named in ({}, {"outline_structure": "flat"}, {"tier": "lite"},
                  {"tier": "standard", "outline_structure": "hierarchical"}):
        assert again(**named) == doc_id
        assert client.get_outline(doc_id, "json") == built
    assert cloud.asked == []
    cloud.headings = HEADINGS[:1]
    assert again(outline_structure="hierarchical", tier="pro") == doc_id
    assert client.get_outline(doc_id)["tier"] == "pro"
    # One heading has no levels, and is a hierarchical outline all the same.
    assert client.get_outline(doc_id, "json", "hierarchical")["result"]["outline"] == (
        HEADINGS[:1])


def test_a_document_keeps_its_outline_when_the_cloud_makes_none(cloud, tmp_path,
                                                                monkeypatch):
    client = cloud.client()
    path = tmp_path / "report.pdf"
    path.write_bytes(build_pdf([TEXT, CHART, TEXT]))
    doc_id = client.submit_document(path)["doc_id"]
    before = client.get_outline(doc_id)
    with monkeypatch.context() as broken:
        broken.setattr("pagedb.Document.set_outline",
                       lambda *a: (_ for _ in ()).throw(OSError("disk full")))
        with pytest.raises(OSError):
            client.submit_document(path, outline="cloud")
    assert [method for method, *_ in cloud.asked] == ["POST", "GET"]
    assert client.get_outline(doc_id) == before
