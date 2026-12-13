"""Standalone PageIndex MCP server for Open WebUI.

Exposes PageIndex's LOCAL read tools over the MCP StreamableHTTP transport,
which Open WebUI connects to at http://<host>:<port>/mcp.

Inference for both indexing and answering is routed through a remote model
backend (default: the llama-server on this PC at
http://127.0.0.1:8082/v1, model Qwen4-35B-A3B). Documents live in the local
store; only the LLM calls go to that endpoint. Set PAGEINDEX_LLM_KEY in the
environment. Do not write the key into start_pageindex_mcp.bat.

Tools
-----
- list_documents        list documents in the local store
- get_document_structure tree structure (titles, page ranges, summaries)
- get_page_content      text of specific pages (required, e.g. "5-7")
- submit_document       index a text-based PDF into the local store
- search                rank documents by query (name, outline, page text)
- chat                  answer a question grounded in the store, optionally
                        scoped to a named folder (see list_folders); returns
                        the answer plus the documents the ranker selected
- list_folders          folder names and counts; pass folder= to list that folder

Configuration (environment variables, all optional)
---------------------------------------------------
PAGEINDEX_STORAGE_PATH  local index directory   (default C:\\PageIndex\\.pageindex)
PAGEINDEX_LLM_BASE      remote inference base url (default http://127.0.0.1:8082/v1)
PAGEINDEX_LLM_KEY       inference api key        (required; set in the environment)
PAGEINDEX_LLM_MODEL     inference model id       (default Qwen4-35B-A3B)
PAGEINDEX_HOST          bind host               (default 127.0.0.1)
PAGEINDEX_PORT          bind port               (default 8083)
PAGEINDEX_STREAM_PATH   MCP endpoint path       (default /mcp)
PAGEINDEX_FOLDERS       folder catalog json     (default C:\\PageIndex\\folders.json)
PAGEINDEX_INBOX         directory submit_document may read (required for that tool)
PAGEINDEX_MCP_TOKEN     Bearer token for non-loopback clients; required to bind
                        a non-loopback host. Loopback clients are accepted
                        without it.

Inner-agent and indexing LLM calls send no per-request thinking
override: they follow the llama-server --reasoning default, same as
Open WebUI.
"""
from __future__ import annotations

import functools
import hmac
import json
import os
import re
from pathlib import Path
from typing import Optional

import litellm

# A local model ignores params LiteLLM would otherwise reject; drop them
# instead of failing the call.
litellm.drop_params = True

from mcp.server.mcpserver import MCPServer

from pageindex import PageIndexAPIError, PageIndexClient
from pageindex.agent_tools import (
    TOOL_RESPONSE_CHAR_LIMIT,
    _PageSpecError,
    _expand_pages,
    _serialized_size,
)
from pageindex.local_rank import _fold_plural, rank_documents, tokenize_query

STORAGE_PATH = os.environ.get(
    "PAGEINDEX_STORAGE_PATH", os.path.join(os.path.dirname(__file__), ".pageindex"))
LLM_BASE = os.environ.get(
    "PAGEINDEX_LLM_BASE", "http://127.0.0.1:8082/v1")
LLM_KEY = os.environ.get("PAGEINDEX_LLM_KEY", "")
LLM_MODEL = os.environ.get("PAGEINDEX_LLM_MODEL", "Qwen4-35B-A3B")
HOST = os.environ.get("PAGEINDEX_HOST", "127.0.0.1")
PORT = int(os.environ.get("PAGEINDEX_PORT", "8083"))
STREAM_PATH = os.environ.get("PAGEINDEX_STREAM_PATH", "/mcp")
FOLDERS_PATH = os.environ.get(
    "PAGEINDEX_FOLDERS", os.path.join(os.path.dirname(__file__), "folders.json"))
MCP_TOKEN = os.environ.get("PAGEINDEX_MCP_TOKEN", "").strip()
INBOX = os.environ.get("PAGEINDEX_INBOX", "").strip()

# SI-safe budgets for get_page_content (mirror agent_tools char budget;
# page window is tighter than the SDK expand cap so one tool call cannot
# dump a whole book into Open WebUI context).
_MCP_MAX_PAGES = 40
_MCP_CHAR_BUDGET = int(TOOL_RESPONSE_CHAR_LIMIT * 0.95)

# Constructed lazily so `--list`/health checks work without an LLM key.
_client: Optional[PageIndexClient] = None
_folder_data: Optional[dict] = None
_folder_mtime: Optional[int] = None

def _llm_backend() -> dict:
    return {
        "api_key": LLM_KEY,
        "api_base": LLM_BASE,
        "base_url": LLM_BASE,
    }


def get_client() -> PageIndexClient:
    """One client, shared across tools. Both lanes route through the LLaMA
    backend: `api_base` for the LiteLLM chat path, `base_url` for the SDK
    path; both point at the same server. No per-request thinking override:
    indexing and chat follow the llama-server --reasoning default."""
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


def _json_errors(fn):
    """Return tool failures as JSON instead of a failed MCP invocation."""
    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except (PageIndexAPIError, OSError, ValueError) as exc:
            return _to_json({"error": str(exc)})
    return wrapped


def _load_folders() -> dict:
    """Load the folder catalog, and again when the file's mtime changes."""
    global _folder_data, _folder_mtime
    try:
        mtime = os.stat(FOLDERS_PATH).st_mtime_ns
    except OSError:
        mtime = None
    if _folder_data is not None and _folder_mtime == mtime:
        return _folder_data
    previous = _folder_data
    _folder_mtime = mtime
    if mtime is None:
        _folder_data = {"folders": {}, "counts": {}}
        return _folder_data
    try:
        with open(FOLDERS_PATH, encoding="utf-8") as fh:
            loaded = json.load(fh)
    except (OSError, json.JSONDecodeError):
        _folder_data = previous if previous is not None else {
            "folders": {}, "counts": {}}
        return _folder_data
    if not isinstance(loaded, dict):
        loaded = {"folders": {}, "counts": {}}
    _folder_data = loaded
    return _folder_data


def get_folders() -> dict:
    """{folder_name: [doc_id, ...]} from the catalog."""
    folders = _load_folders().get("folders", {})
    return folders if isinstance(folders, dict) else {}


def _folder_counts(folders: dict) -> dict:
    """Counts from the folder lists. The catalog's counts key is ignored."""
    return {
        name: len(ids) if isinstance(ids, list) else 0
        for name, ids in folders.items()
    }


def folder_docs(folder: str) -> Optional[list]:
    """doc_id list for a folder, or None if the name is unknown."""
    return get_folders().get(folder)


CHAT_SCOPE = 8
# SI context dies if a 2000-node outline is dumped in one tool result.
# Chapter titles only by default; zoom with node_id / query.
STRUCTURE_CHAR_BUDGET = 16_000
_STRUCTURE_KEYS = ("title", "node_id", "start_index", "end_index",
                   "summary", "prefix_summary")


def _node_shell(node: dict) -> dict:
    return {key: node[key] for key in _STRUCTURE_KEYS
            if key in node and node[key] not in (None, "")}


def find_structure_node(nodes, node_id: str):
    """Return the subtree whose node_id matches, or None."""
    for node in nodes or []:
        if str(node.get("node_id")) == str(node_id):
            return node
        hit = find_structure_node(node.get("nodes"), node_id)
        if hit is not None:
            return hit
    return None


def clip_structure(nodes, max_depth: int, depth: int = 0) -> list:
    """Keep titles and page ranges down to max_depth. Deeper children
    become child_count so the caller can zoom with node_id."""
    out = []
    for node in nodes or []:
        item = _node_shell(node)
        kids = node.get("nodes") or []
        if kids and max_depth >= 0 and depth >= max_depth:
            item["child_count"] = len(kids)
        elif kids:
            item["nodes"] = clip_structure(kids, max_depth, depth + 1)
        out.append(item)
    return out


def _title_terms(query: str) -> list[str]:
    """Kept query tokens. CamelCase stays whole, same as the ranker.

    ``asyncio.TaskGroup`` is ``asyncio`` and ``taskgroup``. The pieces
    ``task`` and ``group`` are not terms.
    """
    return [tok for tok in tokenize_query(query or "") if len(tok) >= 4]


def title_matches(title: str, terms: list[str]) -> bool:
    """Match whole tokens, with a short plural suffix.

    'queue' hits Queues and misses kqueue / QueueHandler.
    A kept compound such as taskgroup also hits a heading whose words
    join to that token, such as Task Groups.
    """
    folded = [_fold_plural(tok) for tok in
              re.findall(r"[a-z0-9]+", (title or "").lower())]
    for term in terms:
        term_fold = _fold_plural(term)
        if not term_fold:
            continue
        if any(tok == term_fold for tok in folded):
            return True
        for start in range(len(folded)):
            joined = ""
            for tok in folded[start:]:
                joined += tok
                if joined == term_fold:
                    return True
                if len(joined) >= len(term_fold):
                    break
    return False


def matching_sections(tree, query: str, limit: int = 8) -> list:
    """Outline nodes whose titles match query, with page ranges."""
    terms = _title_terms(query)
    if not terms:
        return []
    hits = []

    def walk(nodes):
        for node in nodes or []:
            if not isinstance(node, dict):
                continue
            title = node.get("title") or ""
            if title_matches(title, terms):
                n_terms = sum(1 for term in terms
                              if title_matches(title, [term]))
                hits.append({
                    "title": title,
                    "node_id": node.get("node_id"),
                    "start_index": node.get("start_index"),
                    "end_index": node.get("end_index"),
                    "_terms": n_terms,
                })
            walk(node.get("nodes"))

    walk(tree if isinstance(tree, list) else [tree])
    hits.sort(key=lambda row: (-row["_terms"], row.get("start_index") or 0))
    out = []
    for row in hits[:limit]:
        row.pop("_terms", None)
        out.append(row)
    return out


def filter_structure(nodes, terms: list[str]) -> list:
    """Keep a node if its title matches any term, or a descendant does."""
    kept = []
    if not terms:
        return list(nodes or [])
    for node in nodes or []:
        kids = filter_structure(node.get("nodes") or [], terms)
        hit = title_matches(node.get("title") or "", terms)
        if not hit and not kids:
            continue
        item = _node_shell(node)
        if kids:
            item["nodes"] = kids
        elif node.get("nodes"):
            item["child_count"] = len(node["nodes"])
        kept.append(item)
    return kept


def outline_structure(tree, *, node_id: Optional[str] = None,
                      query: Optional[str] = None,
                      max_depth: int = 0) -> dict:
    """Clip / filter a full tree into an SI-safe outline."""
    nodes = tree if isinstance(tree, list) else [tree]
    if node_id:
        found = find_structure_node(nodes, node_id)
        if found is None:
            return {"error": f"node_id not found: {node_id}"}
        nodes = [found]
    terms = _title_terms(query or "")
    if terms:
        # Keep matching branches in full so asyncio is not clipped away
        # under a chapter title.
        nodes = filter_structure(nodes, terms)
    else:
        nodes = clip_structure(nodes, max_depth)
    return {"structure": nodes}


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
    store = getattr(getattr(get_client(), "_api", None), "_store", None)
    results = []
    for doc in page:
        desc = doc.get("description") or ""
        if len(desc) > 160:
            desc = desc[:157] + "..."
        row = {
            "id": doc.get("id"),
            "name": doc.get("name"),
            "description": desc,
            "pageNum": doc.get("pageNum"),
            "relevance": doc.get("relevance", 0),
        }
        if store is not None and doc.get("id"):
            sections = matching_sections(store.get_tree(doc["id"]) or [], query)
            if sections:
                row["sections"] = sections
        # Capped "1-3,7" spec of the highest-scoring pages, for restaged hits.
        if doc.get("matched_pages"):
            row["matched_pages"] = doc["matched_pages"]
        # pageNum stays the page count. Without a section or a page spec,
        # point at the outline instead of letting that count be opened.
        if not row.get("sections") and not row.get("matched_pages"):
            row["hint"] = (
                "Call get_document_structure with this query.")
        results.append(row)
    next_offset = offset + len(results)
    has_matched = any(row.get("matched_pages") for row in results)
    return {
        "query": query,
        "folder": folder if folder else "all",
        "results": results,
        "total": total,
        "next_offset": next_offset if next_offset < total else None,
        "hint": (
            "Use the top hit's matched_pages or sections page ranges with "
            "get_page_content (a few pages). Then search again if needed."
            if has_matched else
            "Use the top hit's sections page ranges with get_page_content "
            "(start_index-end_index, a few pages). Then search again if needed."
        ),
    }


def _is_loopback(host: str) -> bool:
    return (host or "").strip().lower() in {"127.0.0.1", "::1", "localhost"}


def _peer_is_loopback(host: str | None) -> bool:
    """True for the TCP peer of a connection made to this machine itself."""
    if not host:
        return False
    peer = host.strip().lower()
    if peer.startswith("::ffff:"):
        peer = peer.removeprefix("::ffff:")
    return peer in {"127.0.0.1", "::1"}


def _presented_token(headers) -> str | None:
    """Credential from Authorization.

    None means the header is absent. A string, possibly empty, means it was
    sent. A leading ``Bearer`` is stripped, including a second one when the
    key field already contained that word.
    """
    for key, value in headers or []:
        if key.lower() != b"authorization":
            continue
        raw = value.decode("latin1").strip().strip('"').strip("'")
        if raw.lower() == "bearer":
            return ""
        for _ in range(2):
            if len(raw) < 7 or raw[:7].lower() != "bearer ":
                break
            raw = raw[7:].strip()
        return raw.strip().strip('"').strip("'")
    return None


def _bearer_matches(headers, token: str) -> bool:
    """True when Authorization carries this exact token, with or without Bearer."""
    if not token:
        return False
    presented = _presented_token(headers)
    if not presented or len(presented) != len(token):
        return False
    return hmac.compare_digest(presented, token)


def _auth_reject_reason(headers, token: str) -> str:
    """Why a LAN request was refused, without the secret itself."""
    presented = _presented_token(headers)
    if presented is None:
        return "no Authorization header"
    if not presented:
        return "Authorization header is empty"
    if len(presented) != len(token):
        return f"Bearer token length {len(presented)}, expected {len(token)}"
    return "Bearer token length matches but the value does not"


class _LanTokenGate:
    """Accept loopback with no token. Every other peer must send the Bearer token.

    The MCP SDK's token verifier applies to every request and advertises OAuth.
    Grok on this PC connects to 127.0.0.1 with no header. Open WebUI on another
    machine connects to the LAN address and sends the shared token.
    """

    def __init__(self, app, token: str) -> None:
        self.app = app
        self.token = token

    async def __call__(self, scope, receive, send) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        client = scope.get("client") or (None,)
        peer = client[0] if client else None
        headers = scope.get("headers")
        if _peer_is_loopback(peer) or _bearer_matches(headers, self.token):
            await self.app(scope, receive, send)
            return
        print(f"auth reject {peer}: {_auth_reject_reason(headers, self.token)}", flush=True)
        body = (
            b'{"error":"invalid_token",'
            b'"error_description":"Authentication required"}'
        )
        await send({
            "type": "http.response.start",
            "status": 401,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode()),
                (b"www-authenticate",
                 b'Bearer error="invalid_token", error_description="Authentication required"'),
            ],
        })
        await send({"type": "http.response.body", "body": body})


def _mcp_server_kwargs() -> dict:
    """The HTTP app stays unauthenticated. LAN requests are gated in main()."""
    return {
        "name": "pageindex",
        "description": (
            "Vectorless, reasoning-based document retrieval over a local "
            "PageIndex store, with folder-scoped chat."),
    }


server = MCPServer(**_mcp_server_kwargs())


@server.tool()
@_json_errors
def list_documents(limit: int = 50, offset: int = 0) -> str:
    """List documents in the local PageIndex store (newest first).

    Prefer search(folder=...) to find a document by topic. This listing
    has no relevance ranking and will fill context if you page through it.

    Args:
        limit: max documents to return (1-10000).
        offset: number of documents to skip.
    """
    result = get_client().list_documents(limit=limit, offset=offset)
    return _to_json(result)


@server.tool()
@_json_errors
def get_document_structure(doc_id: str, node_id: Optional[str] = None,
                           query: Optional[str] = None,
                           max_depth: int = 0, part: int = 1) -> str:
    """Return a short outline (titles and page ranges), not the full tree.

    Default max_depth=0 is chapter titles only. A 2000-node dump will blow
    SI context. Next: pass query (e.g. "asyncio queue json") or node_id of
    one chapter, then get_page_content with a tight page range like "983-990".

    Args:
        doc_id: document id from search or list_folders.
        node_id: expand this one node instead of the document root.
        query: keep titles that contain these words, plus their ancestors.
        max_depth: 0 = this level only; 1 = one child level. Default 0.
        part: 1-based page of the outline if it is still large.
    """
    tree = get_client().get_document_structure(doc_id)
    outline = outline_structure(
        tree, node_id=node_id, query=query, max_depth=max_depth)
    if "error" in outline:
        outline["doc_id"] = doc_id
        return _to_json(outline)

    from pageindex.agent_tools import _split_structure
    chunks = _split_structure(outline["structure"], STRUCTURE_CHAR_BUDGET)
    total_parts = max(1, len(chunks))
    try:
        current = min(max(int(part), 1), total_parts)
    except (TypeError, ValueError):
        current = 1
    payload = {
        "doc_id": doc_id,
        "node_id": node_id,
        "query": query,
        "max_depth": max_depth,
        "structure": chunks[current - 1],
        "hint": (
            "Chapter titles only unless you pass query or node_id. "
            "Then get_page_content with a short page range; do not omit pages."
        ),
    }
    if total_parts > 1:
        payload["pagination"] = {
            "part": current,
            "total_parts": total_parts,
            "has_more": current < total_parts,
        }
    return _to_json(payload)


@server.tool()
@_json_errors
def get_page_content(doc_id: str, pages: str) -> str:
    """Return text for a short page range of a document.

    pages is required (e.g. "1131-1134"). Omitting it or requesting a wide
    range is rejected — never dumps the full OCR into SI context.

    Args:
        doc_id: document id from search.
        pages: "5-7", "3,8", or "12". Required; at most 40 pages per call.
    """
    if not pages or not str(pages).strip():
        return _to_json({
            "error": "pages is required",
            "hint": 'Pass a short range such as "1131-1134" or "5-7".',
        })
    try:
        requested = _expand_pages(str(pages).strip())
    except _PageSpecError as exc:
        return _to_json({"error": str(exc), "pages": pages})
    if len(requested) > _MCP_MAX_PAGES:
        return _to_json({
            "error": (
                f"Page specification spans {len(requested)} pages; "
                f"request at most {_MCP_MAX_PAGES} pages per call"),
            "pages": pages,
            "hint": "Use get_document_structure to pick a tight range.",
        })
    client = get_client()
    entries = client.get_page_content(doc_id, pages)
    # Apply the same style of char budget as agent_tools so one call cannot
    # still flood SI with dense OCR on a 40-page window. Success shape stays
    # a JSON array of page entries (prior MCP contract); truncation adds a
    # trailing hint object rather than dumping the rest.
    kept = []
    omitted = []
    budget = _MCP_CHAR_BUDGET
    for entry in entries:
        size = _serialized_size(entry) + 2
        if not kept or budget - size >= 0:
            kept.append(entry)
            budget -= size
        else:
            omitted.append(entry.get("page_index"))
    if omitted:
        kept.append({
            "omitted_pages": omitted,
            "hint": (
                "Response truncated to the SI char budget; request the "
                "omitted pages in a follow-up call."),
        })
    return _to_json(kept)


def _require_inbox_pdf(file_path: str) -> str:
    """Resolved PDF path that stays inside PAGEINDEX_INBOX."""
    if not INBOX:
        raise ValueError(
            "PAGEINDEX_INBOX is not set. submit_document only indexes "
            "PDFs inside that directory.")
    root = Path(INBOX).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"PAGEINDEX_INBOX is not a directory: {root}")
    try:
        candidate = Path(file_path).expanduser().resolve()
    except OSError as exc:
        raise ValueError(f"Cannot resolve path: {exc}") from exc
    if not candidate.is_file():
        raise ValueError(f"No such file: {candidate}")
    if candidate.suffix.lower() != ".pdf":
        raise ValueError("only PDF files are supported")
    try:
        candidate.relative_to(root)
    except ValueError:
        raise ValueError("path is outside PAGEINDEX_INBOX") from None
    return str(candidate)


@server.tool()
@_json_errors
def submit_document(file_path: str) -> str:
    """Index a text-based PDF from PAGEINDEX_INBOX into the local store.

    Args:
        file_path: path to a PDF inside PAGEINDEX_INBOX.
    """
    allowed = _require_inbox_pdf(file_path)
    result = get_client().submit_document(allowed)
    return _to_json(result)


@server.tool()
@_json_errors
def search(query: str, folder: str = "all",
           limit: int = 10, offset: int = 0) -> str:
    """Rank documents for a question without needing the filename.

    Uses the local ranker (name, description, section titles, summaries,
    and page text). Pass folder=all (default) or a name from list_folders.
    Hits include matching outline sections with page ranges. Next:
    get_page_content on those ranges, or get_document_structure with the
    same query to zoom one id.
    """
    return _to_json(search_hits(query, folder=folder, limit=limit,
                                offset=offset))


@server.tool()
@_json_errors
def chat(query: str, folder: str = "all") -> str:
    """Grounded answer via an inner PageIndex agent (separate LLM loop).

    Do not call this from Open WebUI SI while the same llama-server is
    serving that chat: it nests another model run on the one slot. Prefer
    search, then get_document_structure, then get_page_content.
    """
    hits = search_hits(query, folder=folder, limit=CHAT_SCOPE)
    if "error" in hits:
        return _to_json(hits)
    top_ids = [row["id"] for row in hits["results"] if row.get("id")]
    if not top_ids:
        return _to_json({
            "error": "no ranked hits",
            "folder": folder or "all",
            "query": query,
            "hint": "Nothing ranked. Do not widen the search to every document.",
        })
    answer = get_client().chat(query, doc_id=top_ids)
    return _to_json({
        "answer": answer,
        "documents": hits["results"],
        "folder": hits["folder"],
        "query": query,
    })


def _folder_entries(ids: list) -> list:
    store = get_client()._api._store
    entries = []
    for doc_id in ids:
        meta = store.get_meta(doc_id) or {}
        entries.append({
            "id": doc_id,
            "name": meta.get("name"),
            "pageNum": meta.get("pageNum"),
        })
    return entries


@server.tool()
@_json_errors
def list_folders(folder: Optional[str] = None) -> str:
    """Folder names and counts only. Does not dump every document id.

    Pass folder="Programming" to list that folder's id/name/pageNum.
    Then search or get_document_structure; do not page through every id.
    """
    folders = get_folders()
    counts = _folder_counts(folders)
    if not folder:
        return _to_json({
            "counts": counts,
            "folder_names": sorted(folders.keys()),
            "hint": 'Pass folder="Programming" to list that folder\'s documents.',
        })
    ids = folders.get(folder)
    if ids is None:
        return _to_json(_unknown_folder(folder))
    return _to_json({
        "folder": folder,
        "count": len(ids) if isinstance(ids, list) else 0,
        "documents": _folder_entries(ids),
    })


async def alist() -> None:
    """Print the tools the server exposes, then exit (useful for checks)."""
    tools = await server.list_tools()
    print(json.dumps([t.get("name") for t in tools], indent=2))


def _auth_banner() -> str:
    if MCP_TOKEN:
        return "loopback open; other clients need Bearer"
    return "loopback only (no token)"


def main() -> None:
    if not (LLM_KEY or "").strip():
        raise SystemExit(
            "PAGEINDEX_LLM_KEY is empty. Set it in the environment that "
            "starts the server. Do not write the key into "
            "start_pageindex_mcp.bat.")
    if not _is_loopback(HOST) and not MCP_TOKEN:
        raise SystemExit(
            f"PAGEINDEX_HOST={HOST!r} is not loopback. Set PAGEINDEX_MCP_TOKEN "
            "to a shared Bearer secret (Open WebUI must send it), or bind "
            "PAGEINDEX_HOST=127.0.0.1.")
    print("PageIndex MCP server")
    print(f"  storage : {STORAGE_PATH}")
    print(f"  model   : openai/{LLM_MODEL} via {LLM_BASE}")
    print(f"  inbox   : {INBOX or '(unset — submit_document will refuse)'}")
    print("  thinking: server default")
    print(f"  endpoint: http://{HOST}:{PORT}{STREAM_PATH}")
    print(f"  auth    : {_auth_banner()}")
    import anyio
    import uvicorn

    app = server.streamable_http_app(streamable_http_path=STREAM_PATH, host=HOST)
    if MCP_TOKEN:
        app = _LanTokenGate(app, MCP_TOKEN)

    async def serve() -> None:
        config = uvicorn.Config(app, host=HOST, port=PORT, log_level="info")
        await uvicorn.Server(config).serve()

    try:
        anyio.run(serve)
    except KeyboardInterrupt:
        print("Stopped.")


if __name__ == "__main__":
    main()
