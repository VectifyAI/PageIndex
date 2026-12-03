"""Standalone PageIndex MCP server for Open WebUI.

Exposes PageIndex's LOCAL read tools over the MCP StreamableHTTP transport,
which Open WebUI connects to at http://<host>:<port>/mcp.

Inference for both indexing and answering is routed through a remote model
backend (default: the user's own LLaMA server at
http://192.168.1.114:8082/v1). Documents live in the local store; only the
LLM calls go to that endpoint.

Tools
-----
- list_documents        list documents in the local store
- get_document_structure tree structure (titles, page ranges, summaries)
- get_page_content      text of specific pages (e.g. "5-7") or all pages
- submit_document       index a text-based PDF into the local store
- search                rank documents by query (name, outline, page text)
- chat                  answer a question grounded in the store, optionally
                        scoped to a named folder (see list_folders); returns
                        the answer plus the documents the ranker selected
- list_folders          the folder catalog, counts, and document names

Configuration (environment variables, all optional)
---------------------------------------------------
PAGEINDEX_STORAGE_PATH  local index directory   (default C:\\PageIndex\\.pageindex)
PAGEINDEX_LLM_BASE      remote inference base url (default http://192.168.1.114:8082/v1)
PAGEINDEX_LLM_KEY       inference api key        (default empty; set this)
PAGEINDEX_LLM_MODEL     inference model id       (default 35B-A3B)
PAGEINDEX_HOST          bind host               (default 127.0.0.1)
PAGEINDEX_PORT          bind port               (default 8083)
PAGEINDEX_STREAM_PATH   MCP endpoint path       (default /mcp)
PAGEINDEX_FOLDERS       folder catalog json     (default C:\\PageIndex\\folders.json)

Inner-agent and indexing LLM calls send reasoning_effort=none plus
chat_template_kwargs.enable_thinking=false so Ornith/Qwen does not
think. The llama-server --reasoning flag is left alone for Open WebUI.
"""
from __future__ import annotations

import json
import os
from typing import Optional

import litellm

# A local model ignores params LiteLLM would otherwise reject; drop them
# instead of failing the call.
litellm.drop_params = True

from mcp.server.mcpserver import MCPServer

from pageindex import PageIndexClient
from pageindex.local_rank import rank_documents

STORAGE_PATH = os.environ.get(
    "PAGEINDEX_STORAGE_PATH", os.path.join(os.path.dirname(__file__), ".pageindex"))
LLM_BASE = os.environ.get(
    "PAGEINDEX_LLM_BASE", "http://192.168.1.114:8082/v1")
LLM_KEY = os.environ.get("PAGEINDEX_LLM_KEY", "")
LLM_MODEL = os.environ.get("PAGEINDEX_LLM_MODEL", "35B-A3B")
HOST = os.environ.get("PAGEINDEX_HOST", "0.0.0.0")
PORT = int(os.environ.get("PAGEINDEX_PORT", "8083"))
STREAM_PATH = os.environ.get("PAGEINDEX_STREAM_PATH", "/mcp")
FOLDERS_PATH = os.environ.get(
    "PAGEINDEX_FOLDERS", os.path.join(os.path.dirname(__file__), "folders.json"))

# Constructed lazily so `--list`/health checks work without an LLM key.
_client: Optional[PageIndexClient] = None
_folder_data: Optional[dict] = None

# llama.cpp --reasoning on still thinks unless the request turns it off.
# The Qwen/Ornith template treats reasoning_effort none/off as thinking
# off; chat_template_kwargs.enable_thinking=false is the same switch if
# LiteLLM drops reasoning_effort for an unknown openai/ alias.
THINKING_OFF_BODY = {"chat_template_kwargs": {"enable_thinking": False}}


def _llm_backend() -> dict:
    return {
        "api_key": LLM_KEY,
        "api_base": LLM_BASE,
        "base_url": LLM_BASE,
        "reasoning_effort": "none",
        "extra_body": THINKING_OFF_BODY,
    }


def get_client() -> PageIndexClient:
    """One client, shared across tools. Both lanes route through the LLaMA
    backend: `api_base` for the LiteLLM chat path, `base_url` for the SDK
    path; both point at the same server. Indexing and chat send thinking
    off so SI can keep llama --reasoning on."""
    global _client
    if _client is None:
        backend = _llm_backend()
        _client = PageIndexClient(
            index={"model": f"openai/{LLM_MODEL}",
                   "storage_path": STORAGE_PATH, "backend": backend},
            chat={"model": f"openai/{LLM_MODEL}", "backend": backend})
    return _client


def _to_json(obj) -> str:
    return json.dumps(obj, indent=2, ensure_ascii=False, default=str)


def _load_folders() -> dict:
    """Load the folder catalog once. Missing file -> empty catalog."""
    global _folder_data
    if _folder_data is None:
        try:
            with open(FOLDERS_PATH, encoding="utf-8") as fh:
                _folder_data = json.load(fh)
        except FileNotFoundError:
            _folder_data = {"folders": {}, "counts": {}}
    return _folder_data


def get_folders() -> dict:
    """{folder_name: [doc_id, ...]} from the catalog."""
    return _load_folders().get("folders", {})


def folder_docs(folder: str) -> Optional[list]:
    """doc_id list for a folder, or None if the name is unknown."""
    return get_folders().get(folder)


CHAT_SCOPE = 8


def _unknown_folder(folder: str) -> dict:
    return {"error": f"unknown folder: {folder}",
            "folders": sorted(get_folders().keys())}


def scoped_documents(folder: str) -> tuple[Optional[list], Optional[dict]]:
    """Metas in ``folder`` (or the whole store). Unknown folder → (None, error)."""
    listing = get_client().list_documents(limit=10000, offset=0)
    docs = listing.get("documents") or []
    if folder in ("", "all"):
        return docs, None
    ids = folder_docs(folder)
    if ids is None:
        return None, _unknown_folder(folder)
    allowed = set(ids)
    return [doc for doc in docs if doc.get("id") in allowed], None


def search_hits(query: str, folder: str = "all",
                limit: int = 10, offset: int = 0) -> dict:
    """Rank local documents for ``query``. Error dict if the folder is unknown."""
    docs, error = scoped_documents(folder)
    if error is not None:
        return error
    page, total = rank_documents(
        get_client(), query, docs, offset=offset, limit=limit)
    results = [{
        "id": doc.get("id"),
        "name": doc.get("name"),
        "description": doc.get("description"),
        "pageNum": doc.get("pageNum"),
        "relevance": doc.get("relevance", 0),
    } for doc in page]
    next_offset = offset + len(results)
    return {
        "query": query,
        "folder": folder if folder else "all",
        "results": results,
        "total": total,
        "next_offset": next_offset if next_offset < total else None,
    }


server = MCPServer(
    name="pageindex",
    description=("Vectorless, reasoning-based document retrieval over a local "
                 "PageIndex store, with folder-scoped chat."))


@server.tool()
def list_documents(limit: int = 50, offset: int = 0) -> str:
    """List documents in the local PageIndex store (newest first).

    Args:
        limit: max documents to return (1-10000).
        offset: number of documents to skip.
    """
    result = get_client().list_documents(limit=limit, offset=offset)
    return _to_json(result)


@server.tool()
def get_document_structure(doc_id: str) -> str:
    """Return a document's tree structure: titles, page ranges, and summaries.

    Use this to find which sections/pages answer a question. Pass the doc_id
    from list_documents.
    """
    structure = get_client().get_document_structure(doc_id)
    return _to_json(structure)


@server.tool()
def get_page_content(doc_id: str, pages: Optional[str] = None) -> str:
    """Return the text of specific pages of a document.

    Args:
        doc_id: the document id to read.
        pages: page specifier like "5-7", "3,8", or "12". Omit to return
            every page's text.
    """
    client = get_client()
    if pages:
        return _to_json(client.get_page_content(doc_id, pages))
    # No pages given: return the full page-level text extraction.
    return _to_json(client.get_ocr(doc_id, format="page"))


@server.tool()
def submit_document(file_path: str) -> str:
    """Index a text-based PDF into the local store, returning its doc_id.

    Args:
        file_path: path to the PDF to index.
    """
    result = get_client().submit_document(file_path)
    return _to_json(result)


@server.tool()
def search(query: str, folder: str = "all",
           limit: int = 10, offset: int = 0) -> str:
    """Rank documents for a question without needing the filename.

    Uses the local ranker (name, description, section titles, summaries,
    and page text). Pass folder=all (default) or a name from list_folders.
    Then call get_document_structure / get_page_content on a returned id
    (omit pages for the full PDF text).
    """
    return _to_json(search_hits(query, folder=folder, limit=limit,
                                offset=offset))


@server.tool()
def chat(query: str, folder: str = "all") -> str:
    """Answer a question using PageIndex, grounded in the local store.

    Ranks matching documents first, then runs the chat agent on the top
    hits. Pass folder=all (default) for the whole library, or a folder
    name from list_folders, e.g. folder="Electronics".

    Returns JSON with ``answer`` and ``documents`` (id, name, relevance)
    so the caller can then read the full PDF of a hit.
    """
    hits = search_hits(query, folder=folder, limit=CHAT_SCOPE)
    if "error" in hits:
        return _to_json(hits)
    top_ids = [row["id"] for row in hits["results"] if row.get("id")]
    if folder not in ("", "all"):
        doc_ids = top_ids or folder_docs(folder)
    else:
        doc_ids = top_ids or None
    answer = get_client().chat(
        query, doc_id=doc_ids, reasoning_effort="none",
        extra_body=THINKING_OFF_BODY)
    return _to_json({
        "answer": answer,
        "documents": hits["results"],
        "folder": hits["folder"],
        "query": query,
    })


@server.tool()
def list_folders() -> str:
    """List available folders, counts, and document names/ids."""
    data = _load_folders()
    folders = data.get("folders", {})
    store = get_client()._api._store
    documents = {}
    for name, ids in folders.items():
        entries = []
        for doc_id in ids:
            meta = store.get_meta(doc_id) or {}
            entries.append({
                "id": doc_id,
                "name": meta.get("name"),
                "description": meta.get("description"),
                "pageNum": meta.get("pageNum"),
            })
        documents[name] = entries
    return _to_json({"counts": data.get("counts", {}),
                     "folders": folders,
                     "documents": documents})


async def alist() -> None:
    """Print the tools the server exposes, then exit (useful for checks)."""
    tools = await server.list_tools()
    print(json.dumps([t.get("name") for t in tools], indent=2))


def main() -> None:
    print(f"PageIndex MCP server")
    print(f"  storage : {STORAGE_PATH}")
    print(f"  model   : openai/{LLM_MODEL} via {LLM_BASE}")
    print(f"  thinking: off")
    print(f"  endpoint: http://{HOST}:{PORT}{STREAM_PATH}")
    import anyio
    anyio.run(lambda: server.run_streamable_http_async(
        host=HOST, port=PORT, streamable_http_path=STREAM_PATH))


if __name__ == "__main__":
    main()
