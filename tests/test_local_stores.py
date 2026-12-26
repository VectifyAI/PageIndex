"""Local mode's two stores, JSON files and PageDB: what works on one works on the other."""
import base64
import json
import sys
import threading
from io import BytesIO
from pathlib import Path

import pytest
from PyPDF2 import PdfWriter

from conftest import build_pdf, exit_code_in_forked_child
from pageindex import PageIndexAPIError, PageIndexClient, agent_tools, pagedb_store
from pageindex.agent_tools import _tool_specs, call_tool
from pageindex.flash import page_index_flash
from pageindex.local_api import LocalAPI
from pageindex.local_search import passages, search
from pageindex.local_store import DocStore
from pageindex.pdf_pages import PDFIUM_LOCK, draw

TEXT = [(40, 740 - 14 * line, 10, f"Line {line}: the harvest costs of apples.")
        for line in range(40)]
CHART = "A chart of pears"
TREE = [{"title": "Fruit", "node_id": "0000", "start_index": 1, "end_index": 2,
         "summary": "About fruit.",
         "nodes": [{"title": "Pears", "node_id": "0001", "start_index": 2,
                    "end_index": 2, "nodes": []}]}]


@pytest.fixture(params=["json", "pagedb"])
def kind(request, monkeypatch):
    if request.param == "pagedb":
        pytest.importorskip("pagedb")
    monkeypatch.setattr(pagedb_store, "installed", lambda: request.param == "pagedb")
    monkeypatch.setattr(LocalAPI, "_index_flash", lambda self, path: (
        json.loads(json.dumps(TREE)), "A test document."))
    return request.param


@pytest.fixture
def client(kind, tmp_path):
    return PageIndexClient(storage_path=str(tmp_path / "store"))


@pytest.fixture
def submit(client, tmp_path):
    def _submit(name="report.pdf", pages=(TEXT, CHART), **options):
        path = tmp_path / name
        path.write_bytes(build_pdf(pages))
        return client.submit_document(str(path), **options)["doc_id"]
    return _submit


def _run(client, name, **arguments):
    text, is_error = call_tool(client, name, arguments)
    assert is_error == ("errorCode" in json.loads(text))
    return json.loads(text)


def _pictures(client, name, **arguments):
    invoke = {spec[0]: spec[3] for spec in _tool_specs(client)}[name]
    blocks, _ = invoke(arguments)
    return json.loads(blocks[0]["text"]), blocks[1:]


def _paths(answer):
    return [document["path"] for document in answer["documents"]]


# ── which store a storage path has ──

def test_a_library_stays_in_the_store_it_began_in(kind, client, submit, tmp_path, monkeypatch):
    doc_id = submit()
    assert (tmp_path / "store" / "docs").exists() == (kind == "json")
    assert (tmp_path / "store" / "pagedb").exists() == (kind == "pagedb")
    # A project's own docs folder, where storage_path is the project's, is no library.
    (tmp_path / "store" / "docs" / "guide").mkdir(parents=True)
    assert type(PageIndexClient(storage_path=str(tmp_path / "store"))._api._store) is type(
        client._api._store)
    monkeypatch.setattr(pagedb_store, "installed", lambda: kind == "json")
    if kind == "json":
        again = PageIndexClient(storage_path=str(tmp_path / "store"))
        assert again.get_document(doc_id)["name"] == "report.pdf"
    else:
        # Not a new, empty library beside the one that is there.
        with pytest.raises(PageIndexAPIError, match=r"pageindex\[pagedb\]"):
            PageIndexClient(storage_path=str(tmp_path / "store"))


def test_a_folder_named_pagedb_is_not_the_package(tmp_path, monkeypatch):
    (tmp_path / "pagedb").mkdir()
    monkeypatch.setattr("sys.path", [str(tmp_path)])
    monkeypatch.delitem(sys.modules, "pagedb", raising=False)
    assert not pagedb_store.installed()


def test_a_library_from_before_pdfs_were_kept(kind, client, tmp_path):
    """Its documents are searched and put in folders; only their pages' pictures
    take another submission."""
    if kind == "pagedb":
        pytest.skip("such libraries are JSON")
    DocStore(str(tmp_path / "store")).save_document("pi-old", {
        "id": "pi-old", "name": "old.pdf", "description": None, "status": "completed",
        "createdAt": "2026-08-01T10:00:00.123000", "pageNum": 1, "folderId": None,
        "metadata": None, "mode": "flash"}, TREE,
        [{"page_index": 1, "markdown": "The harvest of apples"}])
    client.create_folder("Archive")
    client.update_document("pi-old", folder_id="Archive")
    found = _run(client, "search_documents", questions=["apple"], path="Archive")
    assert _paths(found["results"][0]) == ["Archive/old.pdf"]
    text = _run(client, "get_page_content", path="Archive/old.pdf", pages="1")
    assert text["content"][0]["text"] == "The harvest of apples"
    assert "Submit it again" in _run(
        client, "view_pages", path="Archive/old.pdf", pages="1")["error"]
    with pytest.raises(PageIndexAPIError, match="Submit it again"):
        client.page_image("pi-old", 1)


# ── submitting ──

def test_a_submission_that_fails_leaves_nothing(kind, client, submit, tmp_path, monkeypatch):
    def fail(*args):
        raise OSError("disk full")
    store = type(client._api._store)
    for owner, method in ((store, "save_document"), (store, "add_pdf"),
                          (LocalAPI, "_index_flash")):
        with monkeypatch.context() as patch:
            patch.setattr(owner, method, fail)
            with pytest.raises((OSError, PageIndexAPIError), match="disk full"):
                submit()
        assert client.list_documents()["total"] == 0
        assert not list((tmp_path / "store").rglob("*.pdf"))
    submit()
    assert client.list_documents()["total"] == 1


def test_a_pdf_that_lists_a_page_that_is_none_is_refused(client, tmp_path):
    path = tmp_path / "report.pdf"
    path.write_bytes(build_pdf([TEXT, CHART, TEXT]).replace(
        b"/Type /Page /Parent", b"/Type /Nope /Parent", 1))
    with pytest.raises(PageIndexAPIError, match="2 of the 3 pages"):
        client.submit_document(str(path))
    assert client.list_documents()["total"] == 0


def test_a_pdf_that_counts_too_many_pages_has_its_picture_pages(client, tmp_path):
    path = tmp_path / "report.pdf"
    path.write_bytes(build_pdf([TEXT, CHART]).replace(b"/Count 2", b"/Count 5"))
    doc_id = client.submit_document(str(path))["doc_id"]
    assert client._api._store.picture_pages(doc_id) == [2]


def test_a_pdf_that_counts_its_pages_wrong_is_kept(client, tmp_path):
    path = tmp_path / "report.pdf"
    path.write_bytes(build_pdf([TEXT, CHART]).replace(b"/Count 2", b"/Count 5"))
    client.submit_document(str(path))
    answer = _run(client, "get_page_content", path="report.pdf", pages="1-5")
    assert answer["returned_pages"] == "1-2" and CHART in answer["content"][1]["text"]


def test_a_document_is_not_listed_until_it_is_indexed(client, submit, monkeypatch):
    seen = []

    def index(self, path):
        seen.append((client.list_documents()["total"],
                     len(_run(client, "browse_documents")["documents"])))
        return json.loads(json.dumps(TREE)), None
    monkeypatch.setattr(LocalAPI, "_index_flash", index)
    submit()
    assert seen == [(0, 0)] and client.list_documents()["total"] == 1


def test_what_is_kept_of_a_document(client, submit):
    doc_id = submit(metadata={"year": 2026, "bad": "a\udcffb"})
    document = client.get_document(doc_id)
    assert (document["name"], document["description"], document["status"],
            document["pageNum"], document["metadata"]["year"]) == (
        "report.pdf", "A test document.", "completed", 2, 2026)
    root, = client.get_tree(doc_id, node_summary=True)["result"]
    assert (root["title"], root["summary"], root["nodes"][0]["title"]) == (
        "Fruit", "About fruit.", "Pears")
    assert [page["page"] for page in client.get_page_content(doc_id, "1-2")] == [1, 2]
    client.delete_document(doc_id)
    with pytest.raises(PageIndexAPIError, match="not found"):
        client.get_document(doc_id)


# ── folders ──

def test_folders(client, submit):
    assert client.create_folder("Research")["folder"]["id"] == "Research"
    inner = client.create_folder("2024", parent_folder_id="Research")["folder"]
    assert (inner["id"], inner["name"], inner["parent_folder_id"]) == (
        "Research/2024", "2024", "Research")
    client.create_folder("Research 2")
    for name, options, said in (("2024", {"parent_folder_id": "Research"}, "already exists"),
                                ("x", {"parent_folder_id": "Nowhere"}, "Folder not found"),
                                ("a/b", {}, "Failed to create folder"),
                                ("root", {}, "library root"),
                                ("x", {"description": "d"}, "not supported in local mode")):
        with pytest.raises(PageIndexAPIError, match=said):
            client.create_folder(name, **options)

    top, deep = submit("top.pdf"), submit("deep.pdf", folder_id="Research/2024")
    beside = submit("beside.pdf", folder_id="Research 2")
    assert client.get_document(deep)["folderId"] == "Research/2024"
    assert client.get_document_path(deep) == "Research/2024/deep.pdf"
    assert client.get_folder_id("Research/2024") == "Research/2024"
    assert client.get_folder_path("Research/2024") == "Research/2024"

    def listed(**scope):
        return {row["id"] for row in client.list_documents(**scope)["documents"]}
    assert listed() == {top, deep, beside}
    assert listed(folder_id="root") == {top}
    assert listed(folder_id="Research") == set()
    assert listed(folder_id="Research", recursive=True) == {deep}
    assert {row["id"]: (row["file_count"], row["children_count"])
            for row in client.list_folders()["folders"]} == {
        "Research": (0, 1), "Research/2024": (1, 0), "Research 2": (1, 0)}
    assert [row["id"] for row in client.list_folders("Research")["folders"]] == [
        "Research/2024"]

    client.update_document(top, folder_id="Research")
    assert client.get_document_path(top) == "Research/top.pdf"
    assert client.delete_folder("Research") == {
        "folder_id": "Research", "deleted": True, "deleted_documents": 2,
        "deleted_folders": 2, "surviving_folders": 0}
    assert listed() == {beside}
    with pytest.raises(PageIndexAPIError, match="Folder not found"):
        client.delete_folder("Research")


@pytest.mark.parametrize("damaged", ["", '["Resea', "\udcff"])
def test_a_list_of_folders_that_cannot_be_read_is_not_written_over(
        kind, client, submit, tmp_path, damaged):
    if kind == "pagedb":
        pytest.skip("PageDB keeps its folders itself")
    client.create_folder("Research")
    folders = tmp_path / "store" / "folders.json"
    folders.write_bytes(damaged.encode("utf-8", "surrogateescape"))
    before = folders.read_bytes()
    for change in (lambda: client.create_folder("New"), client.list_folders,
                   lambda: client.delete_folder("Research"),
                   lambda: submit("in.pdf", folder_id="Research")):
        with pytest.raises(PageIndexAPIError, match="folders.json"):
            change()
    assert folders.read_bytes() == before
    # Told only once the document is indexed, it would have cost the model calls.
    assert client.get_document(submit())["folderId"] is None


def test_update_document(client, submit):
    doc_id = submit(metadata={"year": 2025, "draft": True})
    client.create_folder("Archive")
    assert client.update_document(
        doc_id, metadata={"draft": None, "team": "a"}, folder_id="Archive") == {
        "doc_id": doc_id, "metadata": {"year": 2025, "team": "a"}, "folderId": "Archive"}
    document = client.get_document(doc_id)
    assert document["metadata"] == {"year": 2025, "team": "a"}
    assert document["description"] == "A test document."
    client.update_document(doc_id, folder_id="root")
    assert client.get_document_path(doc_id) == "report.pdf"
    for change in ({"folder_id": "Nowhere"}, {"metadata": "year"}):
        with pytest.raises(PageIndexAPIError, match="Failed to update document"):
            client.update_document(doc_id, **change)


# ── the tools ──

def test_browse_documents(client, submit):
    client.create_folder("Research")
    client.create_folder("2024", parent_folder_id="Research")
    submit("top.pdf")
    submit("deep.pdf", folder_id="Research/2024")
    top = _run(client, "browse_documents")
    assert _paths(top) == ["top.pdf"]
    assert top["folders"] == [{"name": "Research", "path": "Research",
                               "children_count": 1, "file_count": 0}]
    inner = _run(client, "browse_documents", path="/Research/2024/")
    assert _paths(inner) == ["Research/2024/deep.pdf"] and inner["folders"] == []
    everything = _run(client, "browse_documents", recursive=True)
    assert set(_paths(everything)) == {"top.pdf", "Research/2024/deep.pdf"}
    # The name alone is not a path: the answer says where such a file is.
    wrong = _run(client, "get_document", path="deep.pdf")
    assert wrong["errorCode"] == "NOT_FOUND" and "Research/2024/deep.pdf" in wrong["error"]


def test_a_document_without_a_description_is_listed_with_its_beginning(client, submit,
                                                                       monkeypatch):
    submit("described.pdf")
    monkeypatch.setattr(LocalAPI, "_index_flash", lambda self, path: (TREE, None))
    submit("plain.pdf")
    plain, described = _run(client, "browse_documents")["documents"]
    assert plain["preview"].startswith("Line 0: the harvest costs of apples. Line 1")
    assert len(plain["preview"]) == 300
    assert "preview" not in described


def test_a_chat_held_to_some_documents_sees_only_those(client, submit):
    client.create_folder("Research")
    mine = submit("mine.pdf", folder_id="Research")
    submit("other.pdf")

    def scoped(name, **arguments):
        return json.loads(call_tool(client, name, arguments, doc_ids=[mine])[0])
    assert _paths(scoped("browse_documents")) == ["Research/mine.pdf"]
    found = scoped("search_documents", questions=["apple"])["results"][0]
    assert _paths(found) == ["Research/mine.pdf"]
    for name, more in (("view_pages", {"pages": "1"}), ("search_pages", {"questions": ["a"]})):
        assert scoped(name, path="other.pdf", **more)["errorCode"] == "NOT_FOUND"
    assert "specified document: Research/mine.pdf" in client.document_context(mine)


def test_search_documents(client, submit):
    client.create_folder("Research")
    submit("apples.pdf", [TEXT, CHART], folder_id="Research", metadata={"year": 2026})
    submit("pears.pdf", [CHART, CHART])
    found = _run(client, "search_documents", questions=["the cost of it", "pear", "zebra"])
    costs, pears, zebra = found["results"]
    assert costs["documents"] == [{"name": "apples.pdf", "path": "Research/apples.pdf",
                                   "pages": 2, "matching_pages": [1],
                                   "metadata": {"year": 2026}}]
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
    assert named["documents"][0]["matching_pages"] == []
    assert _paths(both) == ["Tencent_2024 report.pdf", "notes.pdf"]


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
    assert CHART in page.pop("passage") and page == {"page": 2, "read": "image"}
    assert zebra == {"question": "zebra", "pages": []}
    ranged = _run(client, "search_pages", path="report.pdf", questions=["cost"], start_page=2)
    assert [page["page"] for page in ranged["results"][0]["pages"]] == [3]
    assert _run(client, "search_pages", path="report.pdf", questions=["cost"],
                start_page=3, end_page=2)["errorCode"] == "INVALID_INPUT"


def test_a_name_in_capitals_is_no_common_word(client, submit):
    submit("WHO.pdf", [CHART, "Guidelines of the WHO"])
    submit("other.pdf", [CHART, TEXT])
    questions = ["WHO", "World Health Organization (WHO)", "who is it"]
    found = _run(client, "search_pages", path="WHO.pdf", questions=questions)
    assert [[page["page"] for page in result["pages"]] for result in found["results"]] == [
        [2], [2], []]
    found = _run(client, "search_documents", questions=questions)
    assert [_paths(result) for result in found["results"]] == [["WHO.pdf"], ["WHO.pdf"], []]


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


@pytest.mark.parametrize("question, pages", [
    ("去年的净利润是多少", [1, 2]), ("売上", [3]), ("Profit", [2]), ("汇率", [])])
def test_search_finds_words_of_languages_without_spaces(question, pages):
    texts = ["公司去年的净利润为三亿元", "本页没有数字，但提到了 profits 和利润",
             "当期の売上高は増加した"]
    hits, = search([question], [("d", n, text) for n, text in enumerate(texts, 1)])
    assert [page for _, page, _ in hits] == pages
    found = {page: texts[page - 1] for page in pages}
    assert passages(question, found) == found


@pytest.mark.parametrize("question", ["significant offices", "signiﬁcant oﬃces"])
def test_search_reads_a_ligature_as_its_letters(question):
    text = "A signiﬁcant lease of oﬃces, 3×10⁸ dollars"
    hits, = search([question], [("d", 1, text), ("d", 2, "A lease")])
    assert [page for _, page, _ in hits] == [1]
    # Only ligatures are: 10⁸ is not to be read as 108.
    assert passages(question, {1: text}) == {1: "A significant lease of offices, 3×10⁸ dollars"}


def test_a_page_found_by_another_form_of_a_word_has_its_beginning_as_passage():
    text = "本季度数据中心营收同比增长\n" + "其他内容" * 100
    assert passages("營收", {7: text})[7].startswith("本季度数据中心营收同比增长 其他")
    assert len(passages("營收", {7: text})[7]) == 200


@pytest.mark.parametrize("question, best", [("A股", 1), ("5月", 1), ("ﾃﾞｰﾀ", 3)])
def test_search_keeps_a_word_of_two_scripts_together(question, best):
    texts = ["公司A股市场于5月上涨", "A 5% rise: 股东大会 股份 股权 本月 上月 每月",
             "ﾃﾞｰﾀｾﾝﾀｰ料金"]
    hits, = search([question], [("d", n, text) for n, text in enumerate(texts, 1)])
    assert hits[0][1] == best


@pytest.mark.parametrize("name, question, page", [
    ("ja_report.pdf", "リスク要因", 3), ("zh_body_en_headings.pdf", "风险 Outlook", 4)])
def test_documents_in_languages_without_spaces_are_searched(client, name, question, page):
    client.submit_document(str(Path(__file__).parent / "data" / "flash" / name))
    found = _run(client, "search_pages", path=name, questions=[question])
    assert found["results"][0]["pages"][0]["page"] == page
    found = _run(client, "search_documents", questions=[question])
    assert _paths(found["results"][0]) == [name]


def test_get_document_and_its_outline(client, submit):
    submit()
    assert _run(client, "get_document", path="report.pdf")["outline_status"] == "ready"
    outline = _run(client, "get_document_structure", path="report.pdf")["structure"]
    assert "Fruit" in outline and "Pears" in outline


# ── pictures ──

def test_page_image(client, submit):
    doc_id = submit()
    whole, part = client.page_image(doc_id, 1), client.page_image(
        doc_id, 1, box=(0, 0, 1, 0.25))
    assert whole[:2] == part[:2] == b"\xff\xd8" and whole != part
    for page, box in ((0, None), (3, None), ("1", None), (1, (0.5, 0, 0.1, 1)),
                      (1, (0, 0, 1))):
        with pytest.raises(PageIndexAPIError, match="Failed to get page image"):
            client.page_image(doc_id, page, box=box)
    with pytest.raises(PageIndexAPIError, match="not found"):
        client.page_image("pi-none", 1)


def test_a_picture_page_is_shown_as_drawn_when_its_document_was_added(
        client, submit, tmp_path):
    doc_id = submit()
    for pdf in (tmp_path / "store").rglob("*.pdf"):
        pdf.unlink()
    assert client._api.draw(doc_id, 2)[0][:2] == b"\xff\xd8"


@pytest.mark.parametrize("read", [
    lambda pdf: draw(pdf, 1, 100),
    lambda pdf: page_index_flash(pdf, summary=False, optimize=False)], ids=["draw", "index"])
def test_a_process_forked_while_a_pdf_is_read_reads_pdfs(sample_pdf, read):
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


def test_get_page_content_attaches_picture_pages(client, submit, monkeypatch):
    submit(pages=[TEXT] + [CHART] * 6)
    result, pictures = _pictures(client, "get_page_content", path="report.pdf", pages="1-7")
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
    result, pictures = _pictures(client, "get_page_content", path="report.pdf", pages="1-2")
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
    result, _ = _pictures(client, "get_page_content", path="chart.pdf", pages="1")
    assert result.get("picture_pages") == "1"


def test_every_agent_tool_has_a_strict_schema(client):
    """What openai-agents' function_tool() makes of a function, and OpenAI's strict mode takes."""
    agents = pytest.importorskip("agents")
    tools = {tool.__name__: agents.function_tool(tool) for tool in client.agent_tools()}
    assert '"x0"' in json.dumps(tools["view_pages"].params_json_schema)


def test_view_pages(client, submit):
    submit()
    result, pictures = _pictures(client, "view_pages", path="report.pdf", pages="1-2")
    assert result["returned_pages"] == "1-2"
    assert "apples" in result["content"][0]["text"]
    assert [block["type"] for block in pictures] == ["text", "image"] * 2

    box = {"x0": 0, "y0": 0.25, "x1": 1, "y1": 0.5}
    result, (label, zoomed) = _pictures(
        client, "view_pages", path="report.pdf", pages="1", box=box)
    assert (result["page"], result["box"], result["returned_pages"]) == (1, box, "1")
    assert label["text"] == "Page 1 of report.pdf, x0 0, y0 0.25, x1 1, y1 0.5:"
    assert base64.b64decode(zoomed["data"]) != base64.b64decode(pictures[1]["data"])
    view_pages, = (tool for tool in client.agent_tools() if tool.__name__ == "view_pages")
    assert "content omitted: ~" in view_pages("report.pdf", "1")


@pytest.mark.parametrize("arguments, error", [
    ({"pages": "1-6"}, "at most 5 pages"),
    ({"pages": "9"}, "out of range"),
    ({"pages": "1-2", "box": {"x0": 0, "y0": 0, "x1": 1, "y1": 1}}, "single page"),
    ({"pages": "1", "box": {"x0": 0.5, "y0": 0, "x1": 0.1, "y1": 1}}, "not a part"),
    ({"pages": "1", "box": {"x0": 0}}, "not a part"),
    ({"pages": "1", "box": "top"}, "not a part"),
])
def test_view_pages_refuses(client, submit, arguments, error):
    submit()
    assert error in _run(client, "view_pages", path="report.pdf", **arguments)["error"]
