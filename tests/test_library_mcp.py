"""`pageindex mcp`: a local library's tools over stdio, of either store, and of a
PageDB library that another program keeps."""
import json
import subprocess
import sys
from types import SimpleNamespace

import pytest

from conftest import build_pdf
from pageindex import PageIndexAPIError, PageIndexClient, cli
from pageindex.agent_tools import AGENT_INSTRUCTIONS, call_tool, tool_names
from pageindex.library_mcp import _Reader, definitions, server
from pageindex.local_api import LocalAPI, library_in

TREE = [{"title": "Fruit", "node_id": "0000", "start_index": 1, "end_index": 2,
         "summary": "About fruit.",
         "nodes": [{"title": "Pears", "node_id": "0001", "start_index": 2,
                    "end_index": 2}]}]
LINES = [(40, 740 - 14 * line, 10, f"Line {line}: the harvest costs of apples.")
         for line in range(40)]


@pytest.fixture
def collection(tmp_path):
    """A library that another program keeps, with a document in each state."""
    import pagedb
    library = pagedb.PageDB(tmp_path / "lib" / "library").create_collection("library")

    def add(path, **options):
        # A comment makes each a file of its own.
        data = build_pdf([LINES, "A chart of pears"]) + b"\n% " + path.encode()
        return library.add_document(data, path=path, **options)
    add("Research/2024/outlined.pdf", outline=TREE, metadata={"year": 2024})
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
def call(collection, tmp_path):
    reader = _Reader(library_in(tmp_path / "lib" / "library"))

    def _call(name, **arguments):
        text, is_error = call_tool(reader, collection.id, name, arguments)
        assert is_error == ("errorCode" in json.loads(text))
        return json.loads(text)
    return _call


def _paths(answer):
    return [document["path"] for document in answer["documents"]]


def test_another_programs_library(call):
    top = call("list_documents")
    assert [folder["path"] for folder in top["folders"]] == ["Research"]  # those with documents
    assert [(d["path"], d["status"]) for d in top["documents"]] == [
        ("queued.pdf", "queued"), ("failed.pdf", "failed")]  # newest first
    assert not any("preview" in document for document in top["documents"])
    assert call("get_document", path="failed.pdf")["error"]
    for path, status in (("Research/2024/outlined.pdf", "ready"),
                         ("Research/building.pdf", "building"),
                         ("Research/plain.pdf", "none")):
        document = call("get_document", path=path)
        assert (document["status"], document["outline_status"]) == ("completed", status)
        answer = call("get_outline", path=path)
        assert answer.get("outline_status", "ready") == status
        assert ("Pears" in answer["structure"]) == (status == "ready")
    found = call("search_documents", questions=["cost"])
    assert set(_paths(found["results"][0])) == {
        "Research/2024/outlined.pdf", "Research/building.pdf", "Research/plain.pdf"}
    assert found["documents_still_processing"] == 1
    assert call("get_document", path="Research/2024/outlined.pdf")["metadata"] == {
        "year": 2024}
    for path in ("queued.pdf", "failed.pdf"):
        for name, more in (("search_pages", {"questions": ["cost"]}),
                           ("read_pages", {"pages": "1", "mode": "text"}),
                           ("read_pages", {"pages": "1"}),
                           ("zoom_in", {"page_number": 1, "bbox": [0, 0, 1, 0.5]}),
                           ("get_outline", {})):
            assert "Current status" in call(name, path=path, **more)["error"]


def test_an_outline_may_leave_out_where_a_section_starts(collection, call):
    """As another program's may."""
    collection.add_document(build_pdf([LINES] * 9), path="book.pdf", outline=[
        {"title": "One", "page": 1, "nodes": [{"title": "Part", "page": 2},
                                              {"title": "Unplaced"}]},
        {"title": "Two", "page": 5}])
    assert call("get_outline", path="book.pdf")["structure"] == (
        "One  (p.1)\n\tPart  (p.2)\n\tUnplaced\nTwo  (p.5)")


def test_an_outline_page_that_the_document_does_not_have_is_no_page(collection, tmp_path):
    """As when another program's outline gives the numbers printed on the pages."""
    document = collection.add_document(build_pdf([LINES] * 3), path="book.pdf", outline=[
        {"title": "Cover", "page": 0}, {"title": "One", "page": 1},
        {"title": "Index", "page": 12}])
    tree = LocalAPI("", library=library_in(tmp_path / "lib" / "library")).get_tree(
        document.id)
    assert [(node["title"], node.get("start_index"), node.get("end_index"))
            for node in tree] == [("Cover", None, None), ("One", 1, 3), ("Index", None, None)]


def test_an_outline_is_waited_for(collection, call, monkeypatch):
    building = collection.get_document_at("Research/building.pdf")

    def built(seconds):
        building.set_outline(TREE)
        building.set_stage("outline", "done")
    monkeypatch.setattr("pageindex.agent_tools.time.sleep", built)
    answer = call("get_outline", path="Research/building.pdf", wait_for_completion=True)
    assert "Pears" in answer["structure"]


def test_a_document_and_its_outline_are_waited_for_3_minutes_in_all(collection, call,
                                                                    monkeypatch):
    queued, waited = collection.get_document_at("queued.pdf"), [0.0]

    def sleep(seconds):
        waited[0] += seconds
        if waited[0] == 100:
            queued.process()
            queued.set_stage("outline", "pending")
    monkeypatch.setattr("pageindex.agent_tools.time", SimpleNamespace(
        monotonic=lambda: waited[0], sleep=sleep))
    answer = call("get_outline", path="queued.pdf", wait_for_completion=True)
    assert answer["outline_status"] == "building"
    assert waited[0] == 180


def test_a_document_whose_outline_is_being_built_says_what_to_do_meanwhile(collection, call):
    for path, stage in (("long.pdf", "pending"), ("without.pdf", "skipped")):
        collection.add_document(build_pdf([LINES] * 6) + b"\n% " + path.encode(),
                                path=path).set_stage("outline", stage)
    said = call("get_document", path="long.pdf")["next_steps"]["options"][-1]
    assert "read or search its pages now" in said
    assert 'get_outline(path: "long.pdf", wait_for_completion: true)' in said
    assert "get_outline" not in str(call("get_document", path="without.pdf")["next_steps"])


def test_a_library_without_a_default_collection(tmp_path):
    """Another program's: none is taken for it, not even one of the folder's name."""
    import pagedb
    library = pagedb.PageDB(tmp_path / "lib")
    for name in ("lib", "Notes"):
        library.create_collection(name)
    with pytest.raises(PageIndexAPIError, match="one of its collections: Notes, lib"):
        server(tmp_path / "lib")
    assert server(tmp_path / "lib", collection="Notes")


def test_a_library_that_is_not_there_is_not_made(tmp_path, capsys):
    assert cli.main(["mcp", "--library", str(tmp_path / "lib" / "library")]) == 1
    assert "No library at" in capsys.readouterr().err
    assert cli.main(["mcp", "--storage-path", str(tmp_path / "store")]) == 1
    assert "Submit one first" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


def test_a_folder_that_is_no_library(tmp_path):
    (tmp_path / "collection.db").write_text("not a database")
    with pytest.raises(PageIndexAPIError, match="Cannot open the library"):
        library_in(tmp_path)


def test_relevance_search_needs_a_key(tmp_path, capsys):
    assert cli.main(["mcp", "--search", "relevance", "--storage-path", str(tmp_path)]) == 1
    assert "--search relevance needs a PageIndex API key: set PAGEINDEX_API_KEY." in (
        capsys.readouterr().err)


def test_a_search_that_can_reach_the_api_says_so():
    for searches, reaches in ((None, False), (("keyword", "relevance"), True),
                              (("relevance",), True)):
        hints = {tool["name"]: tool["annotations"]["openWorldHint"]
                 for tool in definitions(searches=searches)}
        assert hints.pop("search_pages") is reaches and not any(hints.values())


def test_which_search_the_command_gets(monkeypatch):
    keys = []
    monkeypatch.setattr("pageindex.local_api.is_library", lambda library: True)
    monkeypatch.setattr("pageindex.library_mcp.serve", lambda library, _manage, key, *more: keys.append((key, more[-1])))
    assert cli.main(["mcp"]) == cli.main(["mcp", "--search", "keyword"]) == 0
    assert keys == [(None, "auto"), (None, "keyword")]
    # Without its newline: requests refuses a header with one, and its error quotes it.
    monkeypatch.setenv("PAGEINDEX_API_KEY", " search-key\n")
    for options in ([], ["--search", "auto"], ["--search", "relevance"], ["--search", "keyword"]):
        assert cli.main(["mcp", *options]) == 0
    assert keys[2:] == [("search-key", "auto"), ("search-key", "auto"), ("search-key", "relevance"), (None, "keyword")]


def test_a_refused_relevance_search_names_the_command_s_way_out(monkeypatch, tmp_path):
    monkeypatch.setattr(LocalAPI, "_index_flash", lambda self, path: (TREE, None))
    client = PageIndexClient(storage_path=str(tmp_path / "store"))
    (tmp_path / "report.pdf").write_bytes(build_pdf([LINES, "A chart of pears"]))
    client.submit_document(str(tmp_path / "report.pdf"))
    reader = _Reader(client._api._library, "not a key", "relevance")
    answer = json.loads(call_tool(
        reader, None, "search_pages", {"path": "report.pdf", "questions": ["pears"]})[0])
    assert "PAGEINDEX_API_KEY is not a PageIndex API key" in answer["error"]
    assert "set --search keyword." in answer["next_steps"]["options"][1]


async def _talk(*options):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    command = StdioServerParameters(
        command=sys.executable, args=["-m", "pageindex", "mcp", *options])
    async with stdio_client(command) as (read, write):
        async with ClientSession(read, write) as session:
            def plain(answer):
                return answer.model_dump(by_alias=True)
            about = plain(await session.initialize())
            tools = plain(await session.list_tools())["tools"]
            path = json.loads(plain(await session.call_tool("list_documents", {
                "recursive": True}))["content"][0]["text"])["documents"][0]["path"]
            seen = plain(await session.call_tool("read_pages", {"path": path, "pages": "1"}))
            wrong = [plain(await session.call_tool(name, arguments)) for name, arguments in (
                ("get_document", {"path": 5}), ("remove_document", {"paths": [path]}))]
            return about, tools, seen, wrong


def test_pageindex_mcp_over_stdio(tmp_path, monkeypatch):
    import anyio
    monkeypatch.setattr(LocalAPI, "_index_flash", lambda self, path: (TREE, None))
    client = PageIndexClient(storage_path=str(tmp_path / "store"))
    client.create_folder("Research")
    (tmp_path / "report.pdf").write_bytes(build_pdf([LINES, "A chart of pears"]))
    client.submit_document(str(tmp_path / "report.pdf"), path="Research/")

    about, tools, seen, wrong = anyio.run(
        _talk, "--storage-path", str(tmp_path / "store"))
    assert about["serverInfo"]["name"] == "pageindex"
    assert about["instructions"] == AGENT_INSTRUCTIONS
    assert [tool["name"] for tool in tools] == list(tool_names())
    assert all(tool["annotations"]["readOnlyHint"] for tool in tools)
    # Or Claude Code shows the model 2KB of a result over 50,000 characters.
    assert {tool["_meta"]["anthropic/maxResultSizeChars"] for tool in tools} == {200_000}
    assert [block["type"] for block in seen["content"]] == ["text", "text", "image"]
    assert all(answer["isError"] for answer in wrong)
    assert client.list_documents()["total"] == 1


async def _prompts(store, asked):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    command = StdioServerParameters(
        command=sys.executable, args=["-m", "pageindex", "mcp", "--storage-path", store])
    async with stdio_client(command) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            prompts, answers = (await session.list_prompts()).model_dump()["prompts"], []
            for name, arguments in asked:
                try:
                    answer = await session.get_prompt(name, arguments)
                    (message,) = answer.model_dump()["messages"]
                    answers.append((message["role"], message["content"]["text"]))
                except Exception as e:
                    answers.append(str(e))
            return prompts, answers


def test_pageindex_mcp_offers_the_cited_answer_prompt(tmp_path):
    import anyio
    client = PageIndexClient(storage_path=str(tmp_path / "store"))
    client.create_folder("Research")
    (prompt,), answers = anyio.run(_prompts, str(tmp_path / "store"), [
        ("cited_answer", None), ("cited_answer", {"format": ""}),
        *(("cited_answer", {"format": name}) for name in ("markdown", "page", "box")),
        ("cited_answer", {"format": "cite"}), ("summary", None)])
    assert prompt["name"] == "cited_answer"
    assert [(a["name"], a["required"]) for a in prompt["arguments"]] == [("format", False)]
    texts = {name: ("user", client.citation_prompt(name)) for name in ("markdown", "page", "box")}
    assert answers[:5] == [texts[name] for name in
                           ("markdown", "markdown", "markdown", "page", "box")]
    assert "format is markdown, page or box, not 'cite'" in answers[5]
    assert "Unknown prompt: summary" in answers[6]


def test_pageindex_mcp_of_one_collection(tmp_path, monkeypatch, capsys):
    import anyio
    monkeypatch.setattr(LocalAPI, "_index_flash", lambda self, path: (TREE, None))
    store = str(tmp_path / "store")
    client = PageIndexClient(storage_path=store)
    papers = client.create_collection("Papers")["collection"]["id"]
    (tmp_path / "report.pdf").write_bytes(build_pdf([LINES, "A chart of pears"]))
    client.submit_document(str(tmp_path / "report.pdf"), collection_id=papers)
    # The first document it lists is read: there is none outside the collection.
    _, _, seen, _ = anyio.run(_talk, "--storage-path", store, "--collection", "papers")
    assert [block["type"] for block in seen["content"]] == ["text", "text", "image"]
    client.update_collection(papers, name="Articles")
    _, _, seen, _ = anyio.run(_talk, "--storage-path", store, "--collection-id", papers)
    assert [block["type"] for block in seen["content"]] == ["text", "text", "image"]
    for option, said in (("--collection", "No collection named 'Notes'"),
                         ("--collection-id", "Collection not found: Notes")):
        assert cli.main(["mcp", "--storage-path", store, option, "Notes"]) == 1
        assert said in capsys.readouterr().err
    with pytest.raises(SystemExit):
        cli.main(["mcp", "--collection", "Articles", "--collection-id", papers])
    assert "not allowed with argument" in capsys.readouterr().err


def test_an_mcp_client_deletes_documents_only_with_manage(tmp_path, monkeypatch):
    import anyio
    monkeypatch.setattr(LocalAPI, "_index_flash", lambda self, path: (TREE, None))
    client = PageIndexClient(storage_path=str(tmp_path / "store"))
    (tmp_path / "report.pdf").write_bytes(build_pdf([LINES, "A chart of pears"]))
    client.submit_document(str(tmp_path / "report.pdf"))
    _, tools, _, (_, removed) = anyio.run(
        _talk, "--manage", "--storage-path", str(tmp_path / "store"))
    assert [tool["name"] for tool in tools] == list(tool_names(include_management=True))
    assert [tool["name"] for tool in tools if tool["annotations"]["destructiveHint"]] == [
        "remove_document"]
    assert json.loads(removed["content"][0]["text"])["results"][0]["status"] == "deleted"
    assert client.list_documents()["total"] == 0


@pytest.mark.parametrize("library", [None, ""])  # "" as from a variable that is not set
def test_manage_is_not_for_another_programs_library(library, collection, tmp_path, capsys):
    if library is None:
        library = str(tmp_path / "lib" / "library")
    assert cli.main(["mcp", "--manage", "--library", library]) == 1
    assert "deleted by the program that keeps it" in capsys.readouterr().err


def test_pageindex_add(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(LocalAPI, "_index_flash", lambda self, path: (TREE, None))
    good, bad = tmp_path / "report.pdf", tmp_path / "notes.txt"
    good.write_bytes(build_pdf([LINES, "A chart of pears"]))
    bad.write_text("notes")
    store = str(tmp_path / "store")
    assert cli.main(["add", str(good), "--storage-path", store]) == 0
    assert capsys.readouterr().out == "report.pdf\n"
    # One that fails is told, and does not keep the others out. One that is there stays.
    assert cli.main(["add", str(tmp_path / "gone.pdf"), str(bad), str(good),
                     "--storage-path", store]) == 1
    out, err = capsys.readouterr()
    assert out == "report.pdf\n"
    assert "gone.pdf" in err and "only PDF, Word" in err
    names = [d["name"] for d in PageIndexClient(storage_path=store).list_documents()["documents"]]
    assert names == ["report.pdf"]


def test_pageindex_add_to_a_collection(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(LocalAPI, "_index_flash", lambda self, path: (TREE, None))
    path, store = tmp_path / "report.pdf", str(tmp_path / "store")
    path.write_bytes(build_pdf([LINES, "A chart of pears"]))
    add = ["add", str(path), "--storage-path", store, "--collection"]
    # Made the first time, and said so: the name may be mistyped.
    assert cli.main([*add, "Papers"]) == 0
    assert capsys.readouterr() == (
        "report.pdf\n", "pageindex add: made the collection 'Papers'\n")
    assert cli.main([*add, "papers"]) == 0
    assert capsys.readouterr() == ("report.pdf\n", "")
    client = PageIndexClient(storage_path=store)
    papers, = client.list_collections()["collections"]
    assert (papers["name"], papers["document_count"]) == ("Papers", 1)
    assert client.list_documents()["total"] == 0
    assert cli.main([*add, ""]) == 1
    assert "name must be 1-255 characters" in capsys.readouterr().err


@pytest.mark.parametrize("first, then", [("Caf\u00e9", "Cafe\u0301"), ("Cafe\u0301", "Caf\u00e9")])
def test_pageindex_add_to_a_collection_in_either_unicode_form(
        first, then, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(LocalAPI, "_index_flash", lambda self, path: (TREE, None))
    path, store = tmp_path / "report.pdf", str(tmp_path / "store")
    path.write_bytes(build_pdf([LINES, "A chart of pears"]))
    add = ["add", str(path), "--storage-path", store, "--collection"]
    assert cli.main([*add, first]) == 0
    capsys.readouterr()
    assert cli.main([*add, then]) == 0
    assert capsys.readouterr() == ("report.pdf\n", "")
    assert len(PageIndexClient(storage_path=store).list_collections()["collections"]) == 1


@pytest.mark.parametrize("command", [["add", "report.pdf"], ["mcp"]])
def test_a_library_that_does_not_open_is_one_line(command, tmp_path, capsys):
    library = tmp_path / "pagedb" / "documents"
    library.mkdir(parents=True)
    (library / "collection.db").write_text("notes")
    assert cli.main([*command, "--storage-path", str(tmp_path), "--collection", "Papers"]) == 1
    out, err = capsys.readouterr()
    assert (out, err.count("\n")) == ("", 1)
    assert err.startswith(f"pageindex {command[0]}: Cannot open the library at {library}: ")


def test_pageindex_add_where_no_folder_can_be_made_is_one_line(tmp_path, capsys):
    taken = tmp_path / "notes.txt"
    taken.write_text("notes")
    assert cli.main(["add", "report.pdf", "--storage-path", str(taken),
                     "--collection", "Papers"]) == 1
    out, err = capsys.readouterr()
    assert (out, err.count("\n")) == ("", 1)
    assert err.startswith("pageindex add: ") and "notes.txt" in err


def test_pageindex_mcp_of_another_programs_library(collection, tmp_path):
    import anyio
    for path in ("queued.pdf", "failed.pdf"):
        collection.delete_document(collection.get_document_at(path).id)
    _, _, seen, _ = anyio.run(_talk, "--library", str(tmp_path / "lib" / "library"),
                               "--collection", "library")
    assert [block["type"] for block in seen["content"]] == ["text", "text", "image"]


def test_serving_a_library_loads_no_llm_client(tmp_path):
    probe = ("import sys, pageindex.cli, pageindex.library_mcp as m; "
             "from pageindex.local_api import library_at; "
             "from pageindex.agent_tools import call_tool; "
             "library = library_at(sys.argv[1]); m.server(library); "
             "call_tool(m._Reader(library), None, 'list_documents', {}); "
             "print([n for n in ('openai', 'litellm', 'agents', 'anthropic', 'PyPDF2', "
             "'pageindex.utils') if n in sys.modules])")
    out = subprocess.run([sys.executable, "-c", probe, str(tmp_path)], capture_output=True,
                         text=True, check=True)
    assert out.stdout.strip() == "[]"
