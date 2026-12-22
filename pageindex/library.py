"""PageIndex's local tools over a PageDB collection you keep yourself, such as a desktop app's
library: the tools `pageindex mcp` serves, run in your own process.

    from pagedb import PageDB
    from pageindex.library import Library

    library = Library(PageDB("~/Library").get_collection("Papers"))
    for name, description, schema in library.tools():
        ...                                    # give them to your model
    blocks, is_error = library.call("search_pages", {"document_id": "a.pdf", "query": "..."})

A document is named by its id, or its path in the collection, its folders and file name.
library.overview() is the library's folders and metadata fields, for your agent's prompt. Documents indexed by PageIndex in the collection keep their own record.
Blocks are MCP content: {"type": "text", "text"} and {"type": "image", "data", "mimeType"}.
"""
from __future__ import annotations

from typing import Any, Callable, Iterable, Optional

from .document_tools import Visual
from .local_search import Expand

Block = dict[str, Any]


def tools(include_management: bool = False, visual: bool = False) -> list[tuple[str, str, dict]]:
    """(name, description, JSON schema) of each tool, as `pageindex mcp` lists them. ``visual``:
    whether search_pages offers that mode."""
    from .document_tools import specs
    return [(name, description, schema) for name, description, schema, _ in specs(include_management, visual)]


class Library:
    def __init__(self, collection, *, expand: Optional[Expand] = None,
                 visual: Optional[Visual] = None):
        """``collection``: an open PageDB collection, searched by PageDB's own index. ``expand``: a quick model that
        widens each search's words, called as expand(system prompt, prompt) -> its reply; without
        it, a search finds pages by the query's own words. ``visual``: judges a document's pages
        by their pictures (document_tools.Visual); with it, search_pages has the visual mode."""
        from .client import PageIndexClient
        from .local_api import LocalAPI
        from .local_store import DocStore

        store = DocStore.over(collection)
        api = LocalAPI.__new__(LocalAPI)  # reads only: no indexing model
        api._store = store
        client = PageIndexClient.__new__(PageIndexClient)
        client.__dict__.update(api_key=None, _api=api, _expand=expand, _visual=visual)
        self.collection = collection
        self._client = client

    @property
    def expand(self) -> Optional[Expand]:
        return self._client._expand

    @expand.setter
    def expand(self, value: Optional[Expand]) -> None:
        self._client._expand = value

    @property
    def visual(self) -> Optional[Visual]:
        return self._client._visual

    @visual.setter
    def visual(self, value: Optional[Visual]) -> None:
        self._client._visual = value

    def tools(self, include_management: bool = False) -> list[tuple[str, str, dict]]:
        """(name, description, JSON schema) of each tool, as `pageindex mcp` lists them."""
        return tools(include_management, self.visual is not None)

    def overview(self, doc_ids: Optional[Iterable[str]] = None) -> str:
        """The library's folders and metadata fields as text, for an agent's prompt: what
        get_folder_structure and get_metadata_schema would tell it."""
        from .document_tools import overview
        return overview(self._client, None if doc_ids is None else frozenset(doc_ids))

    def call(self, name: str, arguments: Any, doc_ids: Optional[Iterable[str]] = None,
             progress: Optional[Callable[[dict], None]] = None) -> tuple[list[Block], bool]:
        """Runs one tool: its content blocks, and whether it failed. Never raises for a tool's
        failure. ``doc_ids``: the only documents it may read, by id; None, all of them.
        ``progress``: told what a search finds as it finds it (see local_tools.progress)."""
        from .document_tools import call
        from .local_tools import progress as told

        token = told.set(progress)
        try:
            return call(self._client, name, arguments, None if doc_ids is None else frozenset(doc_ids))
        finally:
            told.reset(token)

    def instructions(self) -> str:
        """How to use the tools, as the MCP server tells its clients."""
        from .document_tools import INSTRUCTIONS
        return INSTRUCTIONS
