"""pageindex mcp: the local library over MCP, as an agent sees it through a stdio client."""
import json
import sys

import anyio
import pytest

pytest.importorskip("mcp")

from test_agent_tools import seed_doc  # noqa: E402


def _is_error(result) -> bool:
    return bool(getattr(result, "is_error", None) or getattr(result, "isError", None))  # mcp 2.x, 1.x


async def _session_calls(store_path: str, calls: list[tuple[str, dict]], manage: bool = False):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    args = ["-m", "pageindex", "mcp", "--storage", store_path] + (["--manage"] if manage else [])
    params = StdioServerParameters(command=sys.executable, args=args)
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            init = await session.initialize()
            tools = (await session.list_tools()).tools
            results = [await session.call_tool(name, arguments) for name, arguments in calls]
            return init, tools, results


def test_mcp_server_serves_the_local_library(tmp_path):
    store = str(tmp_path / "store")
    seed_doc(store, "pi-doc1", "apples.pdf")
    init, tools, results = anyio.run(_session_calls, store, [
        ("list_documents", {}),
        ("read_pages", {"document_id": "apples.pdf", "pages": "2", "mode": "text"}),
        ("read_pages", {"document_id": "missing.pdf", "pages": "1"}),
    ])
    assert init.instructions and "PageIndex" in init.instructions
    assert [t.name for t in tools] == ["list_documents", "search_documents", "get_outline",
                                      "search_pages", "read_pages", "zoom_in",
                                      "get_folder_structure", "get_metadata_schema"]
    listed, page, missing = results
    assert not _is_error(listed)
    assert [d["filename"] for d in json.loads(listed.content[0].text)["documents"]] == ["apples.pdf"]
    assert "Page two text about bananas" in page.content[0].text
    assert _is_error(missing)


def test_mcp_server_manage_offers_removal(tmp_path):
    store = str(tmp_path / "store")
    seed_doc(store, "pi-doc1", "apples.pdf")
    _, tools, (removed,) = anyio.run(lambda: _session_calls(
        store, [("remove_document", {"document_id": "apples.pdf"})], manage=True))
    assert "remove_document" in [t.name for t in tools]
    assert not _is_error(removed)


def test_mcp_server_shows_pages_as_images(tmp_path, sample_pdf, monkeypatch):
    import pageindex.page_index_classic as classic
    from pageindex import PageIndexClient

    store = str(tmp_path / "store")
    monkeypatch.setattr(classic, "page_index_main", lambda doc, opt=None, logger=None, page_list=None: {
        "doc_description": "A sample.", "structure": [
            {"title": "All", "start_index": 1, "end_index": 2, "node_id": "0000", "summary": "s",
             "nodes": []}]})
    name = PageIndexClient(storage_path=store).submit_document(sample_pdf, mode="standard")["name"]
    _, _, (seen, found) = anyio.run(_session_calls, store, [
        ("read_pages", {"document_id": name, "pages": "1"}),
        ("search_pages", {"document_id": name, "query": "bananas"})])
    assert not _is_error(seen)
    assert [c.type for c in seen.content] == ["text", "text", "image"]
    assert json.loads(found.content[0].text)["pages"] == [{"page": 2}]
