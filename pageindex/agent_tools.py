"""Agent tools: the cloud MCP tool contract, executed against a PageIndexClient.

Tool names and the surviving input-schema structure match the PageIndex
cloud MCP server — the local surface hides the deprecated and the documented
cloud-only parameters and adds what picks documents by their metadata —
but for four tools it names otherwise: list_documents() is the cloud's
browse_documents(), get_outline() its get_document_structure(), read_pages()
its get_page_content() and view_pages(), and zoom_in() the latter's `box`. The
cloud serves these names too, to this SDK from 0.9.0: a release before it, and
any client of a server that does not have them yet, is served the older ones.
`pageindex mcp` serves the local tools too. A local library has no stored
images, and Keyword Search is its own, so the guidance strings (tool
descriptions) adapt to the local surface: they never teach capabilities that
only exist on the cloud.

Tools never raise: every outcome, including errors, is returned as the
same JSON envelope the cloud emits ({"success": true, ...} /
{"error": ...}) — arguments outside a pruned local signature come back as
that envelope too, on the direct and the call_tool path alike. The
exceptions to never-raise, all cloud: a 401/403, a 429/5xx that outlived
the bridge's retries, an unreachable server and a RATE_LIMITED /
USAGE_LIMIT_REACHED tool error re-raise PageIndexAPIError.
"""
from __future__ import annotations

import base64
import copy
import difflib
import html
import inspect
import json
import logging
import math
import re
import threading
import time
import weakref
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Callable, Optional

import requests

from .errors import PageIndexAPIError
from .mcp_bridge import render_prompt_text, render_text

logger = logging.getLogger(__name__)

TOOL_RESPONSE_CHAR_LIMIT = 100_000

_CHAR_BUDGET = int(TOOL_RESPONSE_CHAR_LIMIT * 0.95)
_MAX_REQUESTED_PAGES = 10_000
_SIMILAR_NAMES_LIMIT = 3
_TOOL_WAIT_TIMEOUT = 180.0  # "up to 3 minutes", per the wait_for_completion schema
_TOOL_WAIT_INTERVAL = 5.0

#: The cloud MCP server as scripts/sync_cloud_mcp.py last copied it: its
#: tools' names, descriptions and parameter schemas, its instructions and
#: its cited_answer prompts. The local surface rewrites what a local
#: library does not have.
_CLOUD = json.loads(
    (Path(__file__).parent / "cloud_mcp.json").read_text(encoding="utf-8"))
TOOL_CONTRACT: dict[str, dict[str, Any]] = _CLOUD["tools"]

_READ_TOOLS = ("list_documents", "list_collections", "search_documents",
               "get_folder_structure", "get_metadata_schema", "get_document",
               "get_outline", "search_pages", "read_pages", "zoom_in")
_MANAGEMENT_TOOLS = ("remove_document",)
#: Those that show where documents are: not for a chat held to some of them.
_WHOLE_LIBRARY_TOOLS = ("list_collections", "get_folder_structure")

_MAX_PAGES_VIEWED = 5
_MAX_QUESTIONS = TOOL_CONTRACT["search_pages"]["schema"]["properties"][
    "questions"]["maxItems"]
_MAX_TOP_K = 50
_SEARCH_RESULTS = 5  # a question's, and as many more named after them
_MATCHES_NOT_LISTED = (
    "`not_listed_count` counts the other matches, so what is listed is not all there is: "
    f"see more with a higher `top_k` ({_MAX_TOP_K} at most)")
_SCHEMA_VALUES = 20
_PREVIEW_CHARACTERS = 300
_MAX_STRUCTURE_FOLDERS = 500
#: Any one word is a match, so a document whose name and best page score under this
#: share of the best one's is left out. Over 80 questions about 39 10-Ks the right
#: document never had under 0.79.
_LEAST_SHARE = 0.5
_VALUE_CHARACTERS = 100  # a longer metadata value is a text, not one to filter by
_LONG_EXAMPLES = 3  # of such texts, how they begin
_CONTEXT_ROWS = 200

# What only the local tools have, apart from the copy of the cloud's. The filter is JSON
# text because OpenAI's strict function calling takes no object whose keys are not known.
_LOCAL_PARAMS: dict[str, dict[str, Any]] = {
    "list_documents": {
        "filter": {"type": "string", "description": (
            "Only the documents whose metadata meets this, as JSON: "
            '`{"company": "3M", "year": {"$gte": 2020}}`. A field takes a value, or '
            "$eq, $ne, $in (a list), $gt, $gte, $lt and $lte; $and and $or take a list "
            "of filters. get_metadata_schema() gives the fields.")},
        "order_by": {"type": "string", "description": (
            'What to sort by in place of newest first: "name", "created_at", '
            '"page_count" or a metadata field, with "-" before it from the highest: '
            '"-year". Documents without the field come last.')},
    },
    "get_folder_structure": {
        "depth": {"default": None, "maximum": None, "description": (
            "How many levels of folders to show: 1 for those directly in the folder. "
            "Left out, all of them.")},
    },
}
_LOCAL_PARAMS["search_documents"] = {"filter": _LOCAL_PARAMS["list_documents"]["filter"]}
# How a document is named, in the cloud's texts and in the local: a local collection's
# documents have paths.
_CLOUD_NAMED_BY = (
    "Name the document by its `path`, copied from a listing or a search result; a "
    "collection document, which has no path, by `collection` and `doc_name`.")
_NAMED_BY = (
    "Name the document by its `path`, copied from a listing or a search result, and by "
    "its `collection` too when it is listed with one.")
_LOCAL_TOOLS: dict[str, dict[str, Any]] = {
    "get_metadata_schema": {
        "description": (
            "The metadata fields of your documents, each with its type, how many "
            "documents have it, and its range or commonest values, or, of long ones, "
            "`examples` of how they begin. Free. Use it when "
            "the question picks documents by such a field (a company, a year, a type "
            "of report), then pass a `filter` to `list_documents()` or "
            "`search_documents()`."),
        "schema": {"type": "object", "properties": {
            "collection": {"type": "string", "description": (
                "A collection's `name`, from a list_collections() response, for the "
                "fields of its documents. Left out, those of every document.")}}},
        "annotations": {"readOnlyHint": True, "openWorldHint": False},
    },
    "list_documents": TOOL_CONTRACT["browse_documents"],
    "get_outline": TOOL_CONTRACT["get_document_structure"],
    "read_pages": {
        "description": (
            "Read pages of a document. `mode` \"image\" gives each page's picture, with its "
            f"layout, tables and charts, and its text, at most {_MAX_PAGES_VIEWED} pages a "
            "call. `mode` \"text\" gives the text alone, which costs far fewer tokens, and "
            "a picture only of a page that is one (a scan or a chart, whose text may be "
            f"incomplete), at most {_MAX_PAGES_VIEWED} a call: the response names the "
            "others. Free. It reads pages in order: use it for "
            "the parts `get_outline()` shows should hold the answer, for questions about "
            "order or position (the first figure, page 5, the last section), and for the "
            "pages `search_pages()` found or the pages around one, such as where a table "
            "goes on. Use tight, targeted page ranges, never the whole document at once. If "
            "small print or figures are hard to read in a page's picture, see that part "
            f"larger with `zoom_in()`. {_NAMED_BY}"),
        "schema": {"type": "object", "properties": {
            **{param: spec for param, spec in
               TOOL_CONTRACT["get_page_content"]["schema"]["properties"].items()
               if param != "folder_id"},
            "mode": {"type": "string", "enum": ["image", "text"], "default": "image",
                     "description": 'How to read them: "image" (default) or "text".'},
        }, "required": ["pages"]},
        "annotations": {"readOnlyHint": True, "openWorldHint": False},
    },
    "zoom_in": {
        "description": (
            "See part of a page at a higher resolution: for small print, a dense table or "
            "a chart that is hard to read in the page's picture. Free. If what is asked is "
            "not there, zoom in on another part before concluding it is not on the page. "
            + _NAMED_BY),
        "schema": {"type": "object", "properties": {
            **{param: TOOL_CONTRACT["view_pages"]["schema"]["properties"][param]
               for param in ("path", "doc_name")},
            "page_number": {"type": "integer", "minimum": 1,
                            "description": "The page, from 1."},
            "bbox": {
                "type": "array", "items": {"type": "number", "minimum": 0, "maximum": 1},
                "minItems": 4, "maxItems": 4, "description": (
                    "The part to see: [x_min, y_min, x_max, y_max], each from 0 to 1, from "
                    "the page's top left corner. [0, 0.3, 1, 0.6] is the band from 30% to "
                    "60% of the way down. No larger than about a third of the page. On a "
                    "large page with small print, such as a map or a drawing, take parts "
                    "at most a fifth of the page wide and high, one after another.")},
            "collection": TOOL_CONTRACT["view_pages"]["schema"]["properties"]["collection"],
        }, "required": ["page_number", "bbox"]},
        "annotations": {"readOnlyHint": True, "openWorldHint": False},
    },
}


def _contract(name: str) -> dict[str, Any]:
    return _LOCAL_TOOLS.get(name) or TOOL_CONTRACT[name]


def _rewrite(text: str, rewrites: "tuple[tuple[str, str], ...]") -> str:
    """The cloud's text with each (cloud, local) replacement made. A cloud
    sentence the copy no longer holds raises: after a sync changed it, the
    local rewrite has to change too."""
    for cloud, local in rewrites:
        if cloud not in text:
            raise ValueError(f"cloud_mcp.json no longer holds {cloud!r}")
        text = text.replace(cloud, local)
    return text


# ── response envelopes ──

_ToolResult = tuple[dict, bool]


def _success(data: dict[str, Any], next_steps: dict[str, Any]) -> tuple[dict, bool]:
    return {"success": True, **data, "next_steps": next_steps}, False


def _failure(error: str, details: Optional[dict[str, Any]],
             next_steps: dict[str, Any], error_code: Optional[str] = None,
             ) -> tuple[dict, bool]:
    payload: dict[str, Any] = {"error": error}
    if error_code:
        payload["errorCode"] = error_code
    if details:
        payload.update(details)
    payload["next_steps"] = next_steps
    return payload, True


def _dumps(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False)


# ── document listing / name resolution ──

def _all_documents(client, **scope) -> list[dict[str, Any]]:
    """Every document the client can list, or lists in ``scope``, newest first
    (both modes list newest-first; paging preserves that order)."""
    documents: list[dict[str, Any]] = []
    offset = 0
    # A local page costs a read of the whole library, whatever its size.
    limit = 100 if getattr(client, "api_key", None) else 10_000
    while True:
        page = client.list_documents(limit=limit, offset=offset, **scope)
        batch = page.get("documents") or []
        documents.extend(batch)
        # Advance by what actually arrived — stepping by the requested
        # limit skips documents whenever a server caps its page size.
        offset += len(batch)
        total = page.get("total")
        # An empty page is the reliable terminator; `total` (absent or
        # None on some backends) only saves the final empty-page request.
        if not batch or (isinstance(total, int) and offset >= total):
            return documents


def _normalize_created_at(value: Any) -> str:
    """Emit the cloud tool format (ISO-8601 UTC with 'Z', millisecond
    precision) from either mode's createdAt string."""
    if not isinstance(value, str) or not value:
        return ""
    try:
        from datetime import datetime, timezone
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        parsed = parsed.astimezone(timezone.utc)
        return parsed.isoformat(timespec="milliseconds").replace("+00:00", "Z")
    except ValueError:
        return value


def _flat_metadata(value: Any) -> Optional[dict[str, Any]]:
    """User-facing string|number|boolean metadata fields, and lists of these, or None."""
    if not isinstance(value, dict):
        return None
    flat = {key: val for key, val in value.items()
            if all(isinstance(item, (str, int, float, bool))
                   for item in (val if isinstance(val, list) else [val]))}
    return flat or None


def _scope_documents(documents: list[dict[str, Any]],
                     allowed_ids: Optional[frozenset]) -> list[dict[str, Any]]:
    if allowed_ids is None:
        return documents
    return [doc for doc in documents if doc.get("id") in allowed_ids]


def _similar_paths(documents: list[dict[str, Any]], path: str) -> list[str]:
    """The files with path's name in another folder first, then whatever reads alike."""
    name = str(path).rsplit("/", 1)[-1]
    return list(dict.fromkeys(
        [doc["path"] for doc in documents if doc.get("name") == name]
        + difflib.get_close_matches(str(path), [doc["path"] for doc in documents],
                                    n=_SIMILAR_NAMES_LIMIT, cutoff=0.5)
    ))[:_SIMILAR_NAMES_LIMIT]


def _did_you_mean(similar: list[str]) -> str:
    return "Did you mean: " + ", ".join(f'"{name}"' for name in similar) + "?"


def _resolve_document(
    client, path: str,
    documents: Optional[list[dict[str, Any]]] = None,
    allowed_ids: Optional[frozenset] = None,
    collection: Optional[str] = None,
) -> "tuple[Optional[dict[str, Any]], Optional[_ToolResult]]":
    """Resolve path, the one in the collection when one is given, to a list entry.
    Same-path duplicates resolve to the newest match, and a file name alone to
    the one document in a folder, or in the collection, that has it. Returns
    (entry, None) or (None, error_payload_pair)."""
    if documents is None:
        scope, error = _resolve_scope(client, "", True, collection)
        if error is not None:
            return None, error
        documents = _all_documents(client, **scope)
    documents = _scope_documents(documents, allowed_ids)
    if collection is not None:
        from .local_api import _collection_path
        try:
            path = _collection_path(path, "path")
        except PageIndexAPIError:
            pass  # no document has such a path
        found = ([doc for doc in documents if doc["path"] == path]
                 or [doc for doc in documents if doc["name"] == path])
        if len(found) == 1:
            return found[0], None
        similar = [doc["path"] for doc in found] or _similar_paths(documents, path)
        return None, _failure(
            f'{len(found)} documents in collection "{collection}" are named "{path}"'
            if found else f'Document not found in collection "{collection}": "{path}"'
            + (f". {_did_you_mean(similar)}" if similar else ""),
            {"collection": collection, "doc_name": path,
             **({"similar_files": similar} if similar else {})},
            {
                "summary": ("Several documents of this collection have this file name."
                            if found else
                            "This collection holds no document at this path."),
                "options": [
                    "Pass the whole `path` of the one you mean" if found else
                    f'See what it holds with list_documents(collection="{collection}", '
                    "recursive=true), then copy a document's `path`"],
            },
            "NOT_FOUND",
        )
    documents = [doc for doc in documents if not doc.get("collectionId")]
    matches = [doc for doc in documents if doc["path"] == path]
    if matches:
        return max(matches, key=lambda d: d.get("createdAt") or ""), None
    named = [doc for doc in documents if doc.get("name") == path]
    if len(named) == 1:
        return named[0], None
    similar = _similar_paths(documents, path)
    message = (
        f"Document not found. {_did_you_mean(similar)}"
        if similar else "Document not found or you do not have access to it"
    )
    return None, _failure(
        message,
        {"doc_name": path, "similar_files": similar},
        {
            "summary": "The requested document does not exist or is not accessible",
            "options": [
                "Verify the document path is correct",
                "Use list_documents() to see your recent documents",
                "Check if the document was deleted",
            ],
        },
        "NOT_FOUND",
    )


def _resolve_folder(client, path, allowed_ids: Optional[frozenset] = None,
                    collection: Optional[str] = None,
                    scope: Optional[dict[str, Any]] = None,
                    ) -> "tuple[str, Optional[_ToolResult]]":
    """The folder at path, "" for the library root, or an error naming the folders
    nearest to it, which a chat held to some documents is not told of. With
    ``collection``, the folder of the collection that list_documents takes ``scope``
    for, "" for its top."""
    if collection is None:
        folder = str(path).strip("/")
        if folder in ("", "root"):
            return "", None
        paths = [row["id"] for row in client.list_folders()["folders"]]
    else:
        from .local_api import _collection_path
        folder = _collection_path(path, "path")
        if not folder:
            return "", None
        paths = [row["id"] for row in _folders(
            client, _all_documents(client, **(scope or {})))]
    if folder in paths:
        return folder, None
    inside = f'collection="{collection}"' if collection is not None else ""
    lowered = {one.lower(): one for one in paths} if allowed_ids is None else {}
    near = [lowered[one] for one in difflib.get_close_matches(
        folder.lower(), lowered, n=_SIMILAR_NAMES_LIMIT, cutoff=0.8)]
    if near:
        return "", _failure(
            f'Folder not found at path "{path}". Did you mean "{near[0]}"?',
            {"path": path, "similar_folders": near},
            {
                "summary": "No folder has this path. It was most likely mistyped: "
                           f'"{near[0]}" is the closest folder.',
                "options": [
                    f'Retry now with path="{near[0]}". Reading a folder changes '
                    "nothing, so do not ask the user first",
                    "If what you find there does not fit the request, use "
                    f"get_folder_structure({inside}) to see the folder hierarchy",
                ],
                "auto_retry": f'Retry the same call with path="{near[0]}"',
            },
            "NOT_FOUND",
        )
    return "", _failure(
        f'Folder not found at path "{path}"', {"path": path},
        {
            "summary": "No folder has this path.",
            "options": [f"Copy a folder's `path` from a list_documents({inside}) "
                        "response: without a path, it lists the "
                        + ("collection's top" if inside else "library root"),
                        "A document's path names a file, not a folder"],
        },
        "NOT_FOUND",
    )


def _resolve_scope(client, path: str, recursive: bool, collection: Optional[str] = None,
                   allowed_ids: Optional[frozenset] = None,
                   ) -> "tuple[dict[str, Any], Optional[_ToolResult]]":
    """What list_documents takes for a folder, for a collection by its name or for a
    folder of one, or for the whole library, collections included, or an error."""
    if collection is not None:
        collection_id = next(
            (one_id for one_id, name in client._api.collection_names().items()
             if name.casefold() == collection.casefold()), None)
        if collection_id is None:
            return {}, _failure(
                f'Collection not found: "{collection}"', {"collection": collection},
                {
                    "summary": "No collection has this name.",
                    "options": ["Copy `collection` verbatim from the `collections` a "
                                "list_collections() call returns"],
                },
                "NOT_FOUND",
            )
        scope = {"collection_id": collection_id}
        folder, error = _resolve_folder(client, path, allowed_ids, collection, scope)
        return {**scope, **({"path": folder} if folder else {})}, error
    folder, error = _resolve_folder(client, path, allowed_ids)
    if not folder and (recursive or allowed_ids is not None):
        return {}, error
    return {"folder_id": folder or "root", "recursive": recursive}, error


def _as_filter(client, text: Any, collection: Optional[str],
               allowed_ids: Optional[frozenset]) -> Any:
    """A filter from its JSON; what is none is left for list_documents to refuse. One on
    a field get_metadata_schema() does not give is refused here: no document would meet
    it, or with $ne every one, as if the values were wrong and not the field."""
    from .local_api import _fields
    try:
        wanted = json.loads(text) if isinstance(text, str) else text
    except ValueError:
        return text
    scope, _ = _resolve_scope(client, "", True, collection, allowed_ids)
    documents = _scope_documents(_all_documents(client, **scope), allowed_ids)
    fields = _fields(documents)
    for field in _filter_fields(wanted):
        if documents and field not in fields:
            raise PageIndexAPIError(
                f'filter: no document here has a "{field}". ' + (
                    "The metadata fields are " + ", ".join(f'"{name}"' for name in fields)
                    if fields else "None has metadata"), status_code=400)
    return wanted


def _filter_fields(wanted: Any) -> Iterator[str]:
    if isinstance(wanted, list):
        for one in wanted:
            yield from _filter_fields(one)
    elif isinstance(wanted, dict):
        for key, condition in wanted.items():
            if key in ("$and", "$or"):
                yield from _filter_fields(condition)
            elif not str(key).startswith("$"):
                yield key


def _no_match_option(collection: Optional[str]) -> str:
    return ("No document here meets the filter. See the fields and their values with "
            "get_metadata_schema("
            + (f'collection="{collection}")' if collection is not None else ")"))


def _ordered(client, documents: list[dict[str, Any]], order_by: str,
             allowed_ids: Optional[frozenset]) -> list[dict[str, Any]]:
    """Documents by one of their fields, those without it last: all of them, where
    only documents elsewhere in the library have it."""
    from .local_api import _type
    field = order_by.removeprefix("-")
    own = {"name": "name", "created_at": "createdAt", "page_count": "pageNum"}

    def key(doc: dict[str, Any]) -> tuple:
        value = (doc[own[field]] if field in own
                 else (doc.get("metadata") or {}).get(field))
        return _type(value), value.casefold() if isinstance(value, str) else value
    having = [doc for doc in documents if key(doc)[0]]
    if documents and not having and not any(
            key(doc)[0] for doc in _scope_documents(_all_documents(client), allowed_ids)):
        raise PageIndexAPIError(
            f'order_by: no document has a "{field}" to sort by: it is "name", '
            '"created_at", "page_count" or a field get_metadata_schema() gives',
            status_code=400)
    return (sorted(having, key=key, reverse=field != order_by)
            + [doc for doc in documents if not key(doc)[0]])


def _beginning(client, doc: dict[str, Any]) -> dict[str, str]:
    """How a document that has no description begins. Not in the cloud's answers: it
    describes every document."""
    text = "" if doc.get("description") or doc["status"] != "completed" else (
        client._api.beginning(doc["id"])[:_PREVIEW_CHARACTERS])
    return {"preview": text} if text else {}


def _folders(client, documents: Optional[list[dict[str, Any]]] = None,
             ) -> list[dict[str, Any]]:
    """Every folder, with how many documents are in it and under it as `file_count`: by
    those directly in it alone, one that only holds folders would seem empty. Of a
    collection's ``documents``, the folders their paths name."""
    if documents is None:
        rows = client.list_folders()["folders"]
    else:
        files = Counter(doc["path"].rpartition("/")[0] for doc in documents)
        paths = set()
        for path in files:
            while path:
                paths.add(path)
                path = path.rpartition("/")[0]
        rows = [{"id": path, "parent_folder_id": path.rpartition("/")[0] or None,
                 "file_count": files[path]} for path in sorted(paths)]
    counts: Counter = Counter()
    for row in rows:
        path = row["id"]
        while path:
            counts[path] += row["file_count"]
            path = path.rpartition("/")[0]
    return [{**row, "file_count": counts[row["id"]]} for row in rows]


def _place(client, doc: dict[str, Any]) -> dict[str, str]:
    """What the tools take a listed document by: its path, and in a collection the
    collection's name with it."""
    if not doc.get("collectionId"):
        return {"path": doc["path"]}
    return {"collection": client._api.collection_names()[doc["collectionId"]],
            "path": doc["path"]}


def _level(documents: list[dict[str, Any]], scope: dict[str, Any]) -> list[dict[str, Any]]:
    """Those of a collection's documents that are in the scope's folder itself."""
    return [doc for doc in documents
            if doc["path"].rpartition("/")[0] == scope.get("path", "")]


def _reference(path: str, collection: Optional[str]) -> dict[str, str]:
    """The fields that name a document in the answer about it."""
    return {"doc_name": path, "path": path,
            **({} if collection is None else {"collection": collection})}


def _collections(client) -> list[dict[str, Any]]:
    return sorted(({"name": row["name"], "description": row["description"],
                    "document_count": row["document_count"]}
                   for row in client.list_collections()["collections"]),
                  key=lambda row: row["name"].casefold())


def _collection_option(collection: str) -> str:
    return (f"A `path` here is one inside the collection: read a document by this "
            f'collection and its `path`, e.g. get_document(collection: "{collection}", '
            "path: <its path>), and the same two parameters with the other "
            "document tools")


def _refetch_entry(client, doc_id: str) -> Optional[dict[str, Any]]:
    try:
        return client.get_document(doc_id)
    except PageIndexAPIError:
        return None


def _await_completion(client, entry: dict[str, Any], wait: bool) -> dict[str, Any]:
    """Re-poll a processing document for up to 3 minutes when wait is set.
    The SDK's own local documents are stored already terminal; another
    program's PageDB library may hold ones still processing."""
    doc_id = entry.get("id")
    if not wait or not doc_id or entry.get("status") in ("completed", "failed"):
        return entry
    deadline = time.monotonic() + _TOOL_WAIT_TIMEOUT
    current = entry
    while time.monotonic() < deadline:
        time.sleep(_TOOL_WAIT_INTERVAL)
        refreshed = _refetch_entry(client, doc_id)
        if refreshed is None:
            continue  # transient refetch failure: poll on to the deadline
        if refreshed.get("metadata") is None:
            # Status refetches omit (or null out) custom metadata; keep the
            # listing's copy.
            refreshed["metadata"] = current.get("metadata")
        current = {**current, **refreshed}
        if current.get("status") in ("completed", "failed"):
            return current
    return current


def _not_ready_error(path: str, status: Any, operation: str,
                     timed_out: bool) -> tuple[dict, bool]:
    if status == "failed":
        return _failure(
            f"Document processing failed. Current status: {status}",
            {"doc_name": path},
            {
                "summary": "Document processing has failed",
                "options": [
                    "See why with get_document(). To be read, the document has to "
                    "be processed again, in the program that added it",
                    "Use list_documents() to work with other documents",
                ],
            },
            "INVALID_INPUT",
        )
    if timed_out:
        return _failure(
            f"Document is still processing. Current status: {status}",
            {"doc_name": path},
            {
                "summary": "Document processing timeout",
                "options": [
                    "Try again later when processing is complete",
                    "Check status with get_document()",
                ],
            },
            "INVALID_INPUT",
        )
    return _failure(
        f"Document is not ready for {operation}. Current status: {status}",
        {"doc_name": path},
        {
            "summary": "Document is still processing",
            "options": [
                "Wait for document processing to complete",
                "Check status with list_documents() or get_document()",
            ],
        },
        "INVALID_INPUT",
    )


# ── page spec handling ──

class _PageSpecError(ValueError):
    """Shared page-spec rejection; ``code`` picks the caller's rendering."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


# re.ASCII mirrors the ECMA regex semantics the contract's pattern carries
_PAGE_SPEC_RE = re.compile(
    TOOL_CONTRACT["get_page_content"]["schema"]["properties"]["pages"]["pattern"],
    re.ASCII)


def _expand_pages(pages) -> list[int]:
    """Expand '1-3,7' into sorted distinct pages — the one parser for the
    SDK surface and the tool layer, holding both to the contract's pages
    pattern. Raises _PageSpecError with code 'invalid', 'too_many', or
    'nonpositive'."""
    if not isinstance(pages, str):
        raise _PageSpecError("invalid",
                             f"Invalid page specification: {pages!r}")
    if not _PAGE_SPEC_RE.fullmatch(pages):
        raise _PageSpecError(
            "invalid", f"Invalid page specification '{pages}'")
    too_many = (f"Page specification '{pages}' spans more than "
                f"{_MAX_REQUESTED_PAGES} pages; request a narrower range")
    expanded: set[int] = set()
    for part in pages.split(","):
        part = part.strip()
        try:
            if "-" in part:
                start, end = (int(x) for x in part.split("-", 1))
                if start > end:
                    raise _PageSpecError(
                        "invalid",
                        f"Invalid range '{part}': start must be <= end")
            else:
                start = end = int(part)
        except _PageSpecError:
            raise
        except ValueError as exc:
            raise _PageSpecError(
                "invalid", f"Invalid page specification '{pages}'") from exc
        # Bound each part arithmetically before materializing it: a spec like
        # "1-1000000000" would otherwise expand to billions of integers
        # inside the caller's process. The cap is on distinct pages, so
        # overlapping parts (a parent section plus its children) don't
        # double-count.
        if end - start + 1 > _MAX_REQUESTED_PAGES:
            raise _PageSpecError("too_many", too_many)
        expanded.update(range(start, end + 1))
        if len(expanded) > _MAX_REQUESTED_PAGES:
            raise _PageSpecError("too_many", too_many)
    if min(expanded) < 1:
        raise _PageSpecError(
            "nonpositive",
            "Invalid page numbers. Page numbers must be positive integers")
    return sorted(expanded)


def _parse_page_spec(
    pages: str, path: str,
) -> "tuple[Optional[list[int]], Optional[_ToolResult]]":
    """Expand '1-3,7' into a sorted, deduplicated page list, or an error."""
    try:
        return _expand_pages(pages), None
    except _PageSpecError as exc:
        if exc.code == "too_many":
            return None, _failure(
                f"Too many pages requested (over {_MAX_REQUESTED_PAGES})",
                {"doc_name": path},
                {
                    "summary": "The page specification spans too many pages",
                    "options": [
                        "Request a narrower page range",
                        "The response holds only a few pages per call - page through with several smaller requests",
                    ],
                },
                "INVALID_INPUT",
            )
        if exc.code == "nonpositive":
            return None, _failure(
                "Invalid page numbers. Page numbers must be positive integers",
                {"doc_name": path},
                {
                    "summary": "Invalid page numbers provided",
                    "options": [
                        "Page numbers must be positive integers (>= 1)",
                        "Check the page specification format",
                    ],
                },
                "INVALID_INPUT",
            )
        return None, _failure(
            "Invalid page specification format",
            {"doc_name": path},
            {
                "summary": "Failed to parse the pages parameter",
                "options": [
                    'Use valid formats: "5", "3,7,10", "5-10", or "1-3,7,9-12"',
                    "Ensure page numbers are positive integers",
                ],
            },
            "INVALID_INPUT",
        )


def _format_page_spec(pages: list[int]) -> str:
    """Compress [1,2,3,5] into '1-3,5'."""
    if not pages:
        return ""
    ordered = sorted(set(pages))
    ranges = []
    start = prev = ordered[0]
    for page in ordered[1:]:
        if page == prev + 1:
            prev = page
            continue
        ranges.append(f"{start}" if start == prev else f"{start}-{prev}")
        start = prev = page
    ranges.append(f"{start}" if start == prev else f"{start}-{prev}")
    return ",".join(ranges)


# ── outline text ──
# A stored tree as the cloud renders it: one line per heading, indented one tab
# per level, "Title  (p.N) — summary"; an outline whose headings are all at the
# top level, each with a page and no summary, one line per page instead,
# "p.N Title|Title". Only here, a title is followed by the "[titles; …]" of the
# sections folded into it, which the cloud does not name.

def _serialized_size(value: Any) -> int:
    return len(json.dumps(value, ensure_ascii=False))


def _one_line(text: str) -> str:
    return " ".join(text.split())


def _headings(tree: Any, level: int = 1,
              found: Optional[list] = None) -> "list[tuple[str, Optional[int], int, Optional[str]]]":
    """(title, first page, level, summary) per titled node, in order."""
    found = [] if found is None else found
    for node in tree if isinstance(tree, list) else [tree]:
        if not isinstance(node, dict):
            continue
        title = _one_line(node["title"]) if isinstance(node.get("title"), str) else ""
        if title:
            # The sections that tree_optimize folded into this one, less the
            # titles it made by joining others of them with "; ".
            items = dict.fromkeys(map(_one_line, node.get("key_items") or []))
            folded = [item for item in items if item not in title and not (
                          "; " in item and all(part in items for part in item.split("; ")))]
            if folded:
                title += f" [{'; '.join(folded)}]"
            page = next((node[key] for key in ("start_index", "page", "page_index")
                         if type(node.get(key)) is int), None)
            summary = node.get("summary")
            found.append((title, page, level,
                          _one_line(summary) if isinstance(summary, str)
                          and summary.strip() else None))
        # An untitled node's children keep their place rather than vanish.
        _headings(node.get("nodes"), level + 1 if title else level, found)
    return found


def _outline_parts(tree: Any, budget: int) -> list[str]:
    """The tree's outline text in parts of at most ``budget`` characters, cut
    at line boundaries (a line longer than that gets a part to itself). A
    part after the first begins with the headings that contain its first
    one, when they fit. A tree without headings has no parts."""
    headings = _headings(tree)
    if any(level > 1 or page is None or summary
           for _, page, level, summary in headings):
        lines = [(level, "\t" * (level - 1) + title
                  + (f"  (p.{page})" if page is not None else "")
                  + (f" — {summary}" if page is not None and summary else ""))
                 for title, page, level, summary in headings]
    else:
        by_page: dict[int, list[str]] = {}
        for title, page, _, _ in headings:
            by_page.setdefault(page, []).append(title.replace("|", "\\|"))
        lines = [(1, f"p.{page} {'|'.join(titles)}")
                 for page, titles in sorted(by_page.items())]
    parts: list[list[str]] = []
    size = 0
    ancestors: list[tuple[int, str]] = []
    for level, line in lines:
        while ancestors and ancestors[-1][0] >= level:
            ancestors.pop()
        if parts and size + 1 + len(line) <= budget:
            parts[-1].append(line)
            size += 1 + len(line)
        else:
            with_context = [ancestor for _, ancestor in ancestors] + [line]
            part = (with_context if len("\n".join(with_context)) <= budget
                    else [line])
            parts.append(part)
            size = len("\n".join(part))
        ancestors.append((level, line))
    return ["\n".join(part) for part in parts]


# ── tool implementations (client-backed; mode-blind) ──

def _list_documents(client, path: str = "", folder_id: str = "root",
                    recursive: bool = False, sort: str = "time",
                    offset: int = 0, limit: int = 10,
                    collection: Optional[str] = None,
                    filter: Any = None, order_by: str = "",
                    _allowed_ids: Optional[frozenset] = None) -> tuple[dict, bool]:
    if _allowed_ids is not None:
        recursive = True  # a chat held to some documents lists them flat
    scope, error = _resolve_scope(
        client, path if collection is not None else path or folder_id, recursive,
        collection, _allowed_ids)
    if error is not None:
        return error
    if sort != "time":
        return _failure(
            'Invalid sort mode — documents are always listed newest first '
            '("time").', None,
            {"summary": "Invalid sort mode", "options": ["Omit sort"]},
            "INVALID_INPUT",
        )
    try:
        offset = max(int(offset), 0)
        limit = min(max(int(limit), 1), 50)
    except (TypeError, ValueError):
        return _failure("offset and limit must be numbers", None,
                        {"summary": "Invalid pagination parameters",
                         "options": ["Pass integer offset and limit values"]},
                        "INVALID_INPUT")

    folders, collections = [], []
    if filter not in (None, ""):
        scope["filter"] = _as_filter(client, filter, collection, _allowed_ids)
    level = collection is not None and not recursive  # list_documents() gives all below
    if _allowed_ids is None and not order_by and not level:
        listing = client.list_documents(limit=limit, offset=offset, **scope)
        window, total = listing["documents"], listing["total"]
    else:
        documents = _scope_documents(_all_documents(client, **scope), _allowed_ids)
        if level:
            documents = _level(documents, scope)
        if order_by:
            documents = _ordered(client, documents, order_by, _allowed_ids)
        window, total = documents[offset:offset + limit], len(documents)
    if not recursive and not offset:  # the cloud gives them with every page
        here = (scope.get("path", "") if collection is not None
                else "" if scope["folder_id"] == "root" else scope["folder_id"])
        folders = [{"path": row["id"], "document_count": row["file_count"]}
                   for row in (_folders(client) if collection is None else _folders(
                       client, _all_documents(client, collection_id=scope["collection_id"])))
                   if (row["parent_folder_id"] or "") == here]
        if collection is None and not here:
            collections = _collections(client)
    window_end = offset + len(window)
    has_more = bool(window) and window_end < total
    next_offset = window_end if has_more else None

    items = []
    for doc in window:
        status = doc.get("status") or "unknown"
        item = {
            "name": doc.get("name") or "Unknown Document",
            **_place(client, doc),
            **({"description": doc["description"]} if doc.get("description") else {}),
            **({"status": status} if status != "completed" else {}),
            "created_at": _normalize_created_at(doc.get("createdAt")),
            # Not in the cloud's listing: it saves a get_document() call.
            "page_count": doc.get("pageNum") or None,
            **_beginning(client, doc),
        }
        metadata = _flat_metadata(doc.get("metadata"))
        if metadata is not None:
            item["metadata"] = metadata
        items.append(item)

    data: dict[str, Any] = {
        **({"collection": collection} if collection is not None else {}),
        "documents": items,
        "total": total,
        "sort": order_by or sort,
        "next_offset": next_offset,
        "has_more": has_more,
    }
    if not recursive and not offset:
        data["folders"] = folders
    if collections:
        data["collections"] = collections

    if not items and not folders and not collections and offset == 0:
        if filter:
            empty = _no_match_option(collection)
        elif collection is not None:
            empty = ("This collection is empty. See the other collections with "
                     "list_collections(), or the folder tree with list_documents()"
                     if "path" not in scope else
                     "No document is in this folder of the collection. List the "
                     f'collection\'s top with list_documents(collection="{collection}")')
        elif scope.get("folder_id", "root") != "root":
            empty = ("This folder is empty. List another folder, or the library "
                     "root with list_documents()")
        else:
            empty = "The library is empty: no document has been added to it yet."
        return _success(data, {"summary": "Nothing to show", "options": [empty]})

    options = []
    if filter and not items and not offset:
        options.append(_no_match_option(collection) + ", or look in the folders below "
                       "this one too with recursive: true")
    if items and collection is not None:
        options.append(_collection_option(collection))
    if folders:
        options.append("Documents inside the sub-folders are not listed here: "
                       "list a sub-folder with list_documents("
                       + (f'collection="{collection}", ' if collection is not None else "")
                       + "path=…), or every document under this folder with "
                       "recursive=true")
    if collections:
        options.append("The documents of the collections are not listed here: list a "
                       'collection with list_documents(collection="<name>"), or every '
                       "document of the library with recursive=true")
    if has_more:
        options.append("Repeat this call with the same arguments and "
                       "`offset: next_offset` to load more documents")
    summary = ("Showing "
               + "".join(f"{len(rows)} {kind}(s) and " for kind, rows in
                         (("folder", folders), ("collection", collections))
                         if rows)
               + f"{len(items)} document(s)"
               + (f' in collection "{collection}"' if collection is not None else "")
               + (" (more available)" if has_more else "")
               if items or folders or collections else "Nothing to show")
    return _success(data, {"summary": summary, "options": options})


def _list_collections(client) -> tuple[dict, bool]:
    collections = _collections(client)
    if not collections:
        return _success({"collections": []}, {
            "summary": "No collections to show",
            "options": ["Documents outside collections are in the folder tree: browse "
                        "it with list_documents()"]})
    return _success({"collections": collections}, {
        "summary": f"{len(collections)} collection(s)",
        "options": ['List a collection\'s documents with '
                    'list_documents(collection="<name>")',
                    "Find the documents that answer a question with "
                    'search_documents(questions=[…], collection="<name>")']})


def _get_folder_structure(client, path: str = "", depth: Optional[int] = None,
                          collection: Optional[str] = None) -> tuple[dict, bool]:
    """The library's folders, or those the paths of a collection's documents name: the
    folder as its `path` ("" for the top) and `document_count`, its count at any depth,
    with its `folders` nested the same way, ``depth`` levels of them or all. A folder is
    `truncated` when not all of its folders are shown."""
    try:
        levels = math.inf if depth is None else max(int(depth), 1)
    except (TypeError, ValueError):
        levels = math.inf
    scope: dict[str, Any] = {}
    if collection is None:
        folder, error = _resolve_folder(client, path)
    else:
        scope, error = _resolve_scope(client, path, True, collection)
        folder = scope.get("path", "")
    if error is not None:
        return error
    inside = None if collection is None else _all_documents(  # a collection's documents
        client, collection_id=scope["collection_id"])
    children: dict[str, list] = {}
    for row in _folders(client, inside):
        children.setdefault(row["parent_folder_id"] or "", []).append(row)
    shown: list[dict] = []
    truncated = False

    def node(path: str, documents: int, levels: float) -> dict:
        nonlocal truncated
        out: dict[str, Any] = {"path": path, "document_count": documents}
        folders = []
        for row in children.get(path, []):
            if not levels or len(shown) == _MAX_STRUCTURE_FOLDERS:
                out["truncated"] = truncated = True
                break
            shown.append(row)
            folders.append(node(row["id"], row["file_count"], levels - 1))
        if folders:
            out["folders"] = folders
        return out

    files = client.list_documents(limit=1, **(scope or {
        "folder_id": folder or "root", "recursive": True}))["total"]
    tree = node(folder, files, levels)
    # What a call that looks into one of these folders takes.
    place = ("" if collection is None else f'collection="{collection}", ') + "path=…"
    options = [f"List a folder's documents with list_documents({place}), or search them "
               f"with search_documents(questions=…, {place})"]
    if truncated:
        options.append(
            "A folder marked `truncated` has folders not shown here, below `depth` or "
            f"past the {_MAX_STRUCTURE_FOLDERS} one answer shows: see them with "
            f"get_folder_structure({place}) on that folder.")
    if not folder and collection is None:
        # Unsaid, the tree's counts are taken for the whole library's.
        filled = [row["document_count"] for row in _collections(client)
                  if row["document_count"]]
        if filled:
            options.append(
                f"The library holds {files + sum(filled)} document(s): {files} in this "
                f"tree, and {sum(filled)} in {len(filled)} collection(s), which it does "
                "not show. See those with list_collections(), and a collection's own "
                "folders with get_folder_structure(collection=…).")
    return _success({**({} if collection is None else {"collection": collection}), **tree},
                    {"summary": f"{len(shown)} folder(s), {files} document(s)",
                     "options": options})


def _get_metadata_schema(client, collection: Optional[str] = None,
                         _allowed_ids: Optional[frozenset] = None) -> tuple[dict, bool]:
    from .local_api import _fields
    scope, error = _resolve_scope(client, "", True, collection, _allowed_ids)
    if error is not None:
        return error
    documents = _scope_documents(_all_documents(client, **scope), _allowed_ids)
    fields = _fields(documents, None, "document_count")
    for field in fields.values():
        if "values" in field:
            every = field["values"]
            values = every[:_SCHEMA_VALUES]
            if len(every) > len(values):
                field["not_listed_count"] = len(every) - len(values)
            field["values"] = [row for row in values
                               if len(row["value"]) <= _VALUE_CHARACTERS]
            if len(field["values"]) < len(values):
                field["examples"] = [
                    row["value"][:_VALUE_CHARACTERS] + "…" for row in values
                    if len(row["value"]) > _VALUE_CHARACTERS][:_LONG_EXAMPLES]
    options = ["Pick documents by these with the `filter` of list_documents() or "
               "search_documents()"] if fields else [
               "Find documents by their words with search_documents(), or by their "
               "names with list_documents()"]
    if any("not_listed_count" in field for field in fields.values()):
        options.append("`not_listed_count` counts a field's other values: a `filter` finds the "
                       "documents of those too")
    return _success({
        **({"collection": collection} if collection is not None else {}),
        "document_count": len(documents), "fields": fields,
    }, {"summary": f"{len(fields)} metadata field(s) in {len(documents)} document(s)",
        "options": options})


_WIDER = ("Widen the scope: drop `path` to search the whole library, or the whole "
          "collection when `collection` is passed")
_IN_COLLECTION_OPTION = (
    "The `path` of a document with a `collection` is one inside that collection: read "
    "it by this `collection` and its `path`, with every document tool")


def _parse_questions(questions, top_k) -> "tuple[list[str], int, Optional[_ToolResult]]":
    """The questions, and how many results each gets."""
    if isinstance(questions, str):
        questions = [questions]
    asked = [question.strip() for question in questions
             if isinstance(question, str) and question.strip()
             ] if isinstance(questions, list) else []
    try:
        wanted = _SEARCH_RESULTS if top_k is None else min(max(int(top_k), 1), _MAX_TOP_K)
    except (TypeError, ValueError):
        wanted = 0
    if wanted and 1 <= len(asked) <= _MAX_QUESTIONS and len(asked) == len(questions):
        return asked, wanted, None
    return [], 0, _failure(
        f"questions must be from 1 to {_MAX_QUESTIONS} non-empty strings, and "
        "top_k, if given, a number", None,
        {"summary": "Invalid questions or top_k",
         "options": ['Pass the questions as an array, e.g. questions: ["What was '
                     'the net income in 2023?"]']},
        "INVALID_INPUT")


def _search_documents(client, questions: list[str], top_k: Optional[int] = None,
                      path: str = "", folder_id: str = "root", recursive: bool = True,
                      collection: Optional[str] = None, filter: Any = None,
                      _allowed_ids: Optional[frozenset] = None) -> tuple[dict, bool]:
    asked, wanted, error = _parse_questions(questions, top_k)
    if error is not None:
        return error
    scope, error = _resolve_scope(
        client, path if collection is not None else path or folder_id, recursive,
        collection, _allowed_ids)
    if error is not None:
        return error
    if filter not in (None, ""):
        scope["filter"] = _as_filter(client, filter, collection, _allowed_ids)
    documents = _scope_documents(_all_documents(client, **scope), _allowed_ids)
    if collection is not None and not recursive:
        documents = _level(documents, scope)
    ready = {doc["id"]: doc for doc in documents if doc["status"] == "completed"}
    processing = sum(doc["status"] not in ("completed", "failed") for doc in documents)
    if client._api.relevance_search and ready:
        return _judged_documents(client, asked, None if top_k is None else wanted, ready,
                                     processing, scope, collection)

    def listed(doc_id: str, hits: list, about: bool) -> dict[str, Any]:
        doc = ready[doc_id]
        metadata = _flat_metadata(doc.get("metadata"))
        described = {"description": doc["description"]} if doc.get("description") else {}
        return {"name": doc["name"], **_place(client, doc), "page_count": doc["pageNum"],
                # Not in the cloud's results, these two: where this search found the
                # words, and when the document was added.
                "matching_pages": [page for page, _ in hits[:_SEARCH_RESULTS]],
                "created_at": _normalize_created_at(doc.get("createdAt")),
                # What it is about, as in a listing.
                **({**described, **_beginning(client, doc)} if about else {}),
                **({"metadata": metadata} if metadata is not None else {})}

    results = []
    left_out = False
    for question, hits, named in zip(asked, client._api.search(asked, list(ready)),
                                     client._api.search_names(asked, list(ready))):
        found: dict[str, list] = {doc_id: [] for doc_id in named}
        for doc_id, page, score in hits:
            found.setdefault(doc_id, []).append((page, score))
        # By its name and its best pages: not all, or a long document wins by its length.
        # The scores are added as they are. As shares of the best one, a name that has
        # no more of the question than "report" would count as much as the best page.
        scores = {doc_id: named.get(doc_id, 0) + sum(score for _, score in pages[:3]) / 3
                  for doc_id, pages in found.items()}
        ranked = sorted(scores, key=lambda doc_id: -scores[doc_id])
        if top_k is None:
            # By its best page alone, or one page with the answer would lose to three
            # that touch on it.
            best = {doc_id: named.get(doc_id, 0) + (pages[0][1] if pages else 0)
                    for doc_id, pages in found.items()}
            least = _LEAST_SHARE * max(best.values(), default=0)
            alike = [doc_id for doc_id in ranked if best[doc_id] >= least]
            left_out |= len(alike) < len(ranked)
            ranked = alike
        rows = [listed(doc_id, found[doc_id], place < wanted)
                for place, doc_id in enumerate(ranked[:wanted + _SEARCH_RESULTS])]
        listing = wanted + (_SEARCH_RESULTS if top_k is None else 0)
        more = rows[wanted:listing]
        results.append({"question": question, "documents": rows[:wanted],
                        **({"more_documents": more} if more else {}),
                        **({"not_listed_count": len(ranked) - listing}
                           if len(ranked) > listing else {})})

    options = []
    if any(result["documents"] for result in results):
        if collection is not None:
            options.append(_collection_option(collection))
        elif any("collection" in row for result in results for row in result["documents"]):
            options.append(_IN_COLLECTION_OPTION)
        options.append("Read the matching pages of the best documents with "
                       "read_pages(), or search inside one with search_pages()")
        if any("more_documents" in result for result in results):
            options.append("If those listed do not answer, read the more_documents "
                           "before searching again")
        if any("not_listed_count" in result for result in results):
            options.append(_MATCHES_NOT_LISTED)
        if left_out:
            options.append("Documents that match far less are left out: pass `top_k` to "
                           "list them too")
        summary = f"Searched {len(ready)} document(s)."
    elif ready:
        options += ["Ask in other words: the ones a document would use, as this search "
                    "matches words, not meaning",
                    *([_WIDER] if scope.get("path")
                      or scope.get("folder_id", "root") != "root" else []),
                    "List what is here with list_documents("
                    + (f'collection="{collection}")' if collection is not None else ")")]
        summary = (f"Searched {len(ready)} document(s): none has these words in its text, "
                   "file name or description.")
    else:
        options.append(_no_match_option(collection) if filter and not documents else
                       "List the library with list_documents()")
        summary = "There are no documents here to search."
    if ready and not all(result["documents"] for result in results):
        options.append("Words in a page's picture (a scan, a chart) may be missing from "
                       "this search: search_pages() in a likely document names its pages "
                       "that are pictures")
    if processing:
        options.append("documents_still_processing were not searched: search again "
                       "once they are ready")
    return _success(
        {"results": results,
         **({"documents_still_processing": processing} if processing else {})},
        {"summary": summary, "options": options})


def _judged_documents(client, asked: list[str], top_k: Optional[int],
                          ready: dict[str, dict[str, Any]], processing: int,
                          scope: dict[str, Any], collection: Optional[str]) -> _ToolResult:
    """What the cloud's search_documents answers, over the local documents ``ready``."""
    from .local_relevance_search import MAX_DOCUMENTS, listed
    if len(ready) > MAX_DOCUMENTS:
        message = (f"This search covers {len(ready)} documents, and one search looks at "
                   f"{MAX_DOCUMENTS} at most.")
        return _failure(message, None, {"summary": message, "options": [
            "Narrow it with `path` to one folder, `collection`, `filter`, or "
            "`recursive=false` to the documents at the library root",
            "When a listing alone picks the documents, list them with list_documents(), "
            "which has no such limit"]}, "INVALID_INPUT")
    try:
        scores, failed = client._api.judge_documents(list(ready.values()), asked)
    except (PageIndexAPIError, OSError) as exc:
        return _search_failure(client, exc,
                               "Pick documents by their names with list_documents()")

    def row(doc_id: str, relevance: float) -> dict[str, Any]:
        doc = ready[doc_id]
        metadata = _flat_metadata(doc.get("metadata"))
        return {"name": doc["name"], **_place(client, doc), "page_count": doc["pageNum"],
                **({"metadata": metadata} if metadata is not None else {}),
                "relevance": round(relevance, 1)}

    results = []
    for k, question in enumerate(asked):
        relevance = {doc_id: each[k] for doc_id, each in scores.items()}
        likely, more = listed(relevance, top_k)
        results.append({
            "question": question,
            "documents": [row(doc_id, relevance[doc_id]) for doc_id in likely],
            **({"more_documents": [row(doc_id, relevance[doc_id]) for doc_id in more]}
               if more else {})})

    options = []
    if any(result["documents"] for result in results):
        summary = f"Searched {len(ready)} document(s)."
        if collection is not None:
            options.append(_collection_option(collection))
        elif any("collection" in found for result in results
                 for found in result["documents"] + result.get("more_documents", [])):
            options.append(_IN_COLLECTION_OPTION)
        if any("more_documents" in result for result in results):
            options.append("If those listed do not answer, read the more_documents before "
                           "searching again")
    else:
        summary = f"Searched {len(ready)} document(s): none looks likely to answer."
        if scope.get("path") or scope.get("folder_id", "root") != "root":
            options.append(_WIDER)
        options.append("Ask in other words, or list what is here with list_documents()")
    if processing:
        options.append("documents_still_processing were not searched: search again "
                       "once they are ready")
    if failed:
        options.append("documents_not_judged could not be judged just now: search again "
                       "if they may matter")
    return _success(
        {"results": results,
         **({"documents_still_processing": processing} if processing else {}),
         **({"documents_not_judged": len(failed)} if failed else {})},
        {"summary": summary, "options": options})


def _search_failure(client, exc: Exception, instead: str) -> _ToolResult:
    return _failure(str(exc), None, {
        "summary": "The search could not be done",
        "options": [f"{instead}, and tell the user what the error says",
                    "Tell the user too: Keyword Search runs on this machine, with no key "
                    f"or credits: set {client._keyword_search}.",
                    "Search again only if the error looks temporary"]}, "INTERNAL_ERROR")


def _search_pages(client, path: str, questions: list[str], top_k: Optional[int] = None,
                  start_page: Optional[int] = None, end_page: Optional[int] = None,
                  collection: Optional[str] = None,
                  _allowed_ids: Optional[frozenset] = None) -> tuple[dict, bool]:
    asked, wanted, error = _parse_questions(questions, top_k)
    if error is not None:
        return error
    entry, error = _resolve_document(client, path, allowed_ids=_allowed_ids,
                                     collection=collection)
    if error is not None:
        return error
    assert entry is not None
    path = entry["path"] or path
    if entry.get("status") != "completed":
        return _not_ready_error(path, entry.get("status"), "search", False)
    first = max(int(start_page or 1), 1)
    last = min(int(end_page or entry["pageNum"]), entry["pageNum"])
    if first > last:
        return _failure(
            "start_page comes after end_page, or after the last page",
            {"doc_name": path},
            {"summary": "Invalid page range",
             "options": [f"The document has {entry['pageNum']} pages: pass a start_page "
                         "no greater than end_page, or leave both out"]},
            "INVALID_INPUT")

    pictured = set(client._api.picture_pages(entry["id"]))
    if client._api.relevance_search:
        return _judged_pages(client, entry, asked, None if top_k is None else wanted,
                                 first, last, pictured, _reference(path, collection))
    results = []
    for question, hits in zip(asked, client._api.search(asked, [entry["id"]])):
        found = [page for _, page, _ in hits if first <= page <= last]
        listing = wanted + (_SEARCH_RESULTS if top_k is None else 0)
        more = found[wanted:listing]
        passages = client._api.passages(entry["id"], question, found[:wanted])
        results.append({
            "question": question,
            "pages": [{"page": page, "passage": passages[page],
                       **({"read": "image"} if page in pictured else {})}
                      for page in found[:wanted]],
            **({"more_pages": more} if more else {}),
            **({"not_listed_count": len(found) - listing} if len(found) > listing else {})})

    summary = f'Searched {last - first + 1} page(s) of "{path}"'
    if any(result["pages"] for result in results):
        summary += "."
        options = ["Read the best pages with read_pages(), as pictures where you "
                   "will cite one. If they hold the answer, stop searching; if not, read "
                   "the more_pages, if any, before searching again"]
        if any("not_listed_count" in result for result in results):
            options.append(_MATCHES_NOT_LISTED)
    else:
        summary += ": none has these words in its text."
        options = ["Ask in other words: the ones the document would use, as this "
                   "search matches words, not meaning",
                   "Read the document's outline with get_outline()"]
    unsearched = sorted(page for page in pictured if first <= page <= last)
    if unsearched and not all(result["pages"] for result in results):
        options.append("Words may be missing from this search on the pages that are "
                       f"pictures (a scan, a chart): {_format_page_spec(unsearched)}. "
                       "Look at the likely ones with read_pages() before you say that "
                       "the document does not have something")
    return _success(
        {**_reference(path, collection), "doc_name": entry["name"], "results": results},
        {"summary": summary, "options": options})


def _judged_pages(client, entry: dict[str, Any], asked: list[str],
                      top_k: Optional[int], first: int, last: int, pictured: set[int],
                      reference: dict[str, str]) -> _ToolResult:
    """What the cloud's search_pages answers, over a local document."""
    from .local_relevance_search import listed
    try:
        scores, failed = client._api.judge_pages(entry["id"], asked, first, last)
    except (PageIndexAPIError, OSError) as exc:
        return _search_failure(client, exc, "Find the part to read with get_outline(), "
                                            "then read it with read_pages()")
    results = []
    for k, question in enumerate(asked):
        relevance = {page: each[k] for page, each in scores.items()}

        def rows(pages: list[int]) -> list[dict[str, Any]]:
            return [{"page": page, "relevance": round(relevance[page], 1),
                     **({"read": "image"} if page in pictured else {})} for page in pages]
        likely, more = map(rows, listed(relevance, top_k))
        results.append({"question": question, "pages": likely,
                        **({"more_pages": more} if more else {})})
    found = any(result["pages"] for result in results)
    return _success(
        {**reference, "doc_name": entry["name"], "results": results,
         **({"failed_pages": failed} if failed else {})},
        {"summary": f'Searched {last - first + 1} page(s) of "{entry["name"]}"'
                    + ("." if found else ": none looks likely to help."),
         "options": [
             *(["failed_pages could not be judged: read them with read_pages() if "
                "they may matter"] if failed else []),
             "Read the most relevant pages with read_pages(), as pictures where you will "
             "cite one. If they hold the answer, stop searching; if not, read the more_pages before "
             "searching again" if found else
             "Ask in other words, or read the document's outline with "
             "get_outline()"]})


def _get_document(client, path: str, wait_for_completion: bool = False,
                  collection: Optional[str] = None,
                  _allowed_ids: Optional[frozenset] = None) -> tuple[dict, bool]:
    entry, error = _resolve_document(client, path, allowed_ids=_allowed_ids,
                                     collection=collection)
    if error is not None:
        return error
    assert entry is not None
    path = entry["path"] or path
    entry = _await_completion(client, entry, wait_for_completion)

    status = entry.get("status") or "unknown"
    is_processing = status not in ("completed", "failed")
    is_ready = status == "completed"
    page_num = entry.get("pageNum") or 0
    outline = None
    if is_ready:
        tree = client.get_tree(entry["id"], include_text=False).get("result")
        outline = ("ready" if _headings(tree) else
                   "building" if client._api.outline_building(entry["id"]) else "none")
    address = (f'path: "{path}"' if collection is None else
               f'collection: "{collection}", path: "{path}"')

    suggestions: list[str] = []
    if is_processing:
        suggestions.append("Document is still processing. Processing status "
                           "can be checked later.")
    elif is_ready and page_num > 0:
        if page_num <= 5:
            suggestions.append(
                f"This is a short document with {page_num} pages: read it whole "
                f'with read_pages({address}, pages: "1-{page_num}")')
        else:
            if outline == "ready":
                suggestions.append("See how it is organised: "
                                   f"get_outline({address})")
            suggestions.append("Find the pages that answer a question: "
                               f"search_pages({address}, questions: […])")
            suggestions.append(
                f'Read pages in order: read_pages({address}, pages: "1-3")')
    elif not is_ready:
        suggestions.append("Document processing failed. To be read, the document has "
                           "to be processed again, in the program that added it.")

    data: dict[str, Any] = {
        "name": entry.get("name") or "Unknown Document",
        **({} if collection is None else {"collection": collection}), "path": path,
        **({"description": entry["description"]} if entry.get("description") else {}),
        "status": status,
        **({"error": entry["error"]} if entry.get("error") else {}),
        **({"outline_status": outline} if outline else {}),
        "created_at": _normalize_created_at(entry.get("createdAt")),
        "page_count": page_num or None,
        "folder_id": entry.get("folderId"),
    }
    metadata = _flat_metadata(entry.get("metadata"))
    if metadata is not None:
        data["metadata"] = metadata

    return _success(data, {
        "summary": ("Document is ready for analysis and querying." if is_ready
                    else "Document is still being processed." if is_processing
                    else "Document processing has failed."),
        "options": suggestions,
        **({"auto_retry": "Document processing status can be monitored periodically"}
           if is_processing else {}),
    })


def _get_outline(client, path: str, part: int = 1, wait_for_completion: bool = False,
                 collection: Optional[str] = None,
                 _allowed_ids: Optional[frozenset] = None) -> tuple[dict, bool]:
    entry, error = _resolve_document(client, path, allowed_ids=_allowed_ids,
                                     collection=collection)
    if error is not None:
        return error
    assert entry is not None
    path = entry["path"] or path
    waited = wait_for_completion and entry.get("status") not in ("completed", "failed")
    deadline = time.monotonic() + _TOOL_WAIT_TIMEOUT  # for the document and its outline
    entry = _await_completion(client, entry, wait_for_completion)
    if entry.get("status") != "completed":
        return _not_ready_error(path, entry.get("status"),
                                "outline retrieval",
                                waited and entry.get("status") != "failed")

    try:
        while True:
            # Asked before the outline is read: one finished in between is read.
            building = client._api.outline_building(entry["id"])
            parts = _outline_parts(client.get_tree(
                entry["id"], node_summary=True, include_text=False).get("result"),
                _CHAR_BUDGET)
            if (parts or not (building and wait_for_completion)
                    or time.monotonic() >= deadline):
                break
            time.sleep(_TOOL_WAIT_INTERVAL)
    except PageIndexAPIError as exc:
        return _failure(
            f"Failed to retrieve the document's outline: {exc}",
            {"doc_name": path},
            {
                "summary": "Failed to retrieve the document's outline due to an error",
                "options": [
                    "The document may not exist or is not accessible",
                    "Check if the document path is correct",
                    "Try again in a few moments",
                ],
            },
            "INTERNAL_ERROR",
        )
    data = {**_reference(path, collection), "page_count": entry.get("pageNum")}
    if not parts:
        return _success(
            {**data, "structure": "", "outline_status": "building" if building else "none"},
            {"summary": "This document's outline is still being built." if building
                        else "This document has no outline.",
             "options": ["Read it directly with read_pages(), starting "
                         "from the first pages",
                         "Find the pages that answer a question with search_pages()",
                         *(["If you still need the outline, ask again with "
                            "wait_for_completion=true, which waits for it"]
                           if building else [])]},
        )
    total_parts = len(parts)
    if total_parts == 1:
        return _success({**data, "structure": parts[0]},
                        {"summary": "Document outline retrieved successfully.", "options": []})
    try:
        part = min(max(int(part), 1), total_parts)
    except (TypeError, ValueError):
        part = 1
    has_more = part < total_parts
    return _success(
        {**data, "total_parts": total_parts, "structure": parts[part - 1],
         "pagination": {"part": part, "total_parts": total_parts, "has_more": has_more}},
        {"summary": f"Showing part {part} of {total_parts}.",
         "options": [f"Request next part with part: {part + 1}",
                     f"Jump to last part with part: {total_parts}",
                     "Proceed to read_pages() for specific sections"]} if has_more else
        {"summary": "All parts retrieved for current pagination.", "options": []},
    )


def _read_text(client, path: str, pages: str, wait_for_completion: bool = False,
               collection: Optional[str] = None,
               _allowed_ids: Optional[frozenset] = None,
               _pictures: bool = True) -> tuple[dict, bool]:
    entry, error = _resolve_document(client, path, allowed_ids=_allowed_ids,
                                     collection=collection)
    if error is not None:
        return error
    assert entry is not None
    path = entry["path"] or path
    waited = wait_for_completion and entry.get("status") not in ("completed", "failed")
    entry = _await_completion(client, entry, wait_for_completion)
    if entry.get("status") != "completed":
        return _not_ready_error(path, entry.get("status"),
                                "page content retrieval",
                                waited and entry.get("status") != "failed")

    requested, error = _parse_page_spec(pages, path)
    if error is not None:
        return error
    assert requested is not None

    doc_id = entry["id"]
    try:
        page_data = client.get_ocr(doc_id, format="page").get("result") or []
    except PageIndexAPIError as exc:
        return _failure(
            f"Failed to retrieve page content: {exc}",
            {"doc_name": path},
            {
                "summary": "Unable to retrieve page content due to a service issue.",
                "options": [
                    "Verify the document path is correct using list_documents()",
                    "Check if the document processing is complete with get_document()",
                    "Ensure the requested page numbers are valid",
                ],
                "auto_retry": "This may be a temporary issue - you can try "
                              "the request again",
            },
            "INTERNAL_ERROR",
        )

    by_index = {item["page"]: item for item in page_data
                if isinstance(item, dict)
                and isinstance(item.get("page"), int)}
    max_page = max(by_index, default=0)

    out_of_range = [page for page in requested if page > max_page]
    valid_pages = [page for page in requested if page <= max_page]
    if out_of_range and not valid_pages:
        return _failure(
            f"All requested pages are out of range. Document has {max_page} "
            f"pages, but you requested pages: {_format_page_spec(out_of_range)}",
            {
                "doc_name": path,
                "max_pages": max_page,
                "requested_pages": _format_page_spec(out_of_range),
            },
            {
                "summary": "All requested pages are out of range for this document",
                "options": [
                    f"Request pages between 1 and {max_page}",
                    "Use get_document() to check document page count",
                ],
            },
            "INVALID_INPUT",
        )

    content = []
    included: list[int] = []
    # _read_pictures() draws every page it gets here.
    shown = valid_pages if _pictures else valid_pages[:_MAX_PAGES_VIEWED]
    remaining = valid_pages[len(shown):]
    budget = _CHAR_BUDGET
    for page in shown:
        item = by_index.get(page)
        text = item.get("text") if item else None
        if not isinstance(text, str):
            text = f"Page {page} content not available"
        entry = {"page": page, "text": text}
        size = _serialized_size(entry) + 2  # +2: json ", " item separator
        if not included or budget - size >= 0:
            content.append(entry)
            included.append(page)
            budget -= size
        else:
            remaining.append(page)

    options = [
        "Use get_outline() to understand document organization",
        "Request additional pages as needed",
    ]
    extra: dict[str, Any] = {}
    if _pictures:
        picture_pages, attached, pictures = _picture_pages(
            client, doc_id, path, included)
        if picture_pages:
            unattached = [page for page in picture_pages if page not in attached]
            for item in content:
                if item["page"] in unattached:
                    item["note"] = _PICTURE_NOT_SEEN_NOTE
            options.insert(0, _picture_option(picture_pages, attached, unattached))
            extra = {"picture_pages": _format_page_spec(picture_pages),
                     "_pictures": pictures}
            if attached:
                extra["attached_picture_pages"] = _format_page_spec(attached)
    if remaining:
        options.insert(0, f"For remaining pages, request: {_format_page_spec(remaining)}")
    if out_of_range:
        options.insert(0, f"Document has {max_page} pages total - request "
                          f"pages 1-{max_page}")
    if remaining or out_of_range:
        parts = [f"Retrieved {len(included)} of {len(requested)} "
                 "requested pages."]
        if remaining:
            parts.append(f"Pages {_format_page_spec(remaining)} were "
                         "omitted due to response size limits.")
        if out_of_range:
            parts.append(f"Pages {_format_page_spec(out_of_range)} "
                         "were out of range.")
        summary = " ".join(parts)
    else:
        summary = (f"Successfully retrieved content for {len(content)} "
                   f"page{'' if len(content) == 1 else 's'}.")
    return _success(
        {
            **_reference(path, collection),
            "total_pages": max_page,
            "requested_pages": _format_page_spec(requested),
            "returned_pages": _format_page_spec(included),
            **extra,
            "content": content,
        },
        {"summary": summary, "options": options},
    )


_PICTURE_NOT_SEEN_NOTE = (
    "A picture: its text may be incomplete or wrong. See it with "
    'read_pages(mode="image") before answering from it.')


def _draw(client, doc_id: str, path: str, page: int, box=None) -> list:
    """A label and the picture of a page or, with ``box``, of that part."""
    part = "" if box is None else ", [{:g}, {:g}, {:g}, {:g}]".format(*box)
    data, media_type = client._api.draw(doc_id, page, box)
    return [{"type": "text", "text": f"Page {page} of {path}{part}:"},
            {"type": "image", "mimeType": media_type,
             "data": base64.b64encode(data).decode("ascii")}]


def _picture_pages(client, doc_id: str, path: str, pages: list[int],
                   ) -> "tuple[list[int], list[int], list]":
    """Those of ``pages`` that are pictures, those whose pictures are attached,
    and the pictures. A failure here must not cost the caller the text."""
    pictured: list[int] = []
    try:
        pictured = sorted(set(pages) & set(client._api.picture_pages(doc_id)))
        attached = pictured[:_MAX_PAGES_VIEWED]
        return pictured, attached, [block for page in attached
                                    for block in _draw(client, doc_id, path, page)]
    except Exception:
        logger.warning("Page pictures failed for %s", doc_id, exc_info=True)
        return pictured, [], []


def _picture_option(pictured: list[int], attached: list[int],
                    unattached: list[int]) -> str:
    option = (f"Picture pages (scans or charts): {_format_page_spec(pictured)}. "
              "The text of a picture page may be incomplete or wrong")
    if not attached:
        return (f"{option}, and the pictures could not be attached just now: see "
                'them with read_pages(mode="image") before answering from them.')
    read_them = ("read what you need from them, with zoom_in() where the print is "
                 "small.")
    if not unattached:
        return f"{option}. The pictures follow: {read_them}"
    return (f"{option}. A call attaches at most {_MAX_PAGES_VIEWED} pictures, so "
            f"only the pictures of pages {_format_page_spec(attached)} follow: "
            f"{read_them} See pages {_format_page_spec(unattached)} with "
            'read_pages(mode="image") before answering from them.')


def _read_pictures(client, path: str, pages: str, wait_for_completion: bool = False,
                   collection: Optional[str] = None,
                   _allowed_ids: Optional[frozenset] = None,
                   _region: Optional[tuple] = None) -> tuple[dict, bool]:
    payload, is_error = _read_text(
        client, path, pages, wait_for_completion=wait_for_completion,
        collection=collection, _pictures=False, _allowed_ids=_allowed_ids)
    if is_error:
        return payload, is_error
    entry, error = _resolve_document(client, path, allowed_ids=_allowed_ids,
                                     collection=collection)
    if error is not None:
        return error
    assert entry is not None
    path = entry["path"] or path
    try:
        payload["_pictures"] = [
            block for page in _expand_pages(payload["returned_pages"])
            for block in _draw(client, entry["id"], path, page, _region)]
    except Exception as exc:
        if _region is None:  # a failure here must not cost the caller the text
            if isinstance(exc, PageIndexAPIError):  # a document without pictures
                payload, is_error = _read_text(
                    client, path, pages, collection=collection, _allowed_ids=_allowed_ids)
                if is_error:
                    return payload, is_error
            else:
                logger.warning("Page pictures failed for %s", entry["id"], exc_info=True)
            payload["next_steps"]["options"].insert(
                0, f"This is the text alone, as the pages could not be drawn: {exc}")
            return payload, False
        if not isinstance(exc, PageIndexAPIError):
            raise
        return _failure(
            f"The pages could not be drawn: {exc}", {"doc_name": path},
            {"summary": "No pictures for this document",
             "options": ['Read its text with read_pages(mode="text")']},
            "NOT_FOUND")
    return payload, False


def _read_pages(client, path: str, pages: str, mode: str = "image",
                wait_for_completion: bool = False, collection: Optional[str] = None,
                _allowed_ids: Optional[frozenset] = None) -> tuple[dict, bool]:
    read = {"image": _read_pictures, "text": _read_text}.get(str(mode))
    if read is None:
        return _failure(
            'mode is "image" or "text"', {"doc_name": path, "mode": mode},
            {"summary": "Invalid mode",
             "options": ['Pass mode: "text" for the text alone, or "image" for the '
                         "pages' pictures too"]},
            "INVALID_INPUT")
    return read(client, path, pages, wait_for_completion=wait_for_completion,
                collection=collection, _allowed_ids=_allowed_ids)


def _zoom_in(client, path: str, page_number: int, bbox: list,
             collection: Optional[str] = None,
             _allowed_ids: Optional[frozenset] = None) -> tuple[dict, bool]:
    if not str(page_number).isdecimal():
        return _failure(
            "page_number is one page, from 1",
            {"doc_name": path, "page_number": page_number},
            {"summary": "Invalid page_number",
             "options": ["Pass one page, e.g. page_number: 5",
                         "To see several whole pages, use read_pages()"]},
            "INVALID_INPUT")
    try:
        x0, y0, x1, y1 = region = tuple(map(float, bbox))
    except (TypeError, ValueError):
        x0 = y0 = x1 = y1 = 0.0
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
        return _failure(
            "bbox is [x_min, y_min, x_max, y_max], each from 0 to 1, x_min < x_max "
            "and y_min < y_max",
            {"doc_name": path, "page_number": page_number, "bbox": bbox},
            {"summary": "Invalid bbox", "options": ["e.g. [0, 0.3, 1, 0.6]"]},
            "INVALID_INPUT")
    payload, is_error = _read_pictures(
        client, path, str(page_number), collection=collection,
        _allowed_ids=_allowed_ids, _region=region)
    if is_error:
        return payload, is_error
    return _success(
        {**_reference(payload["doc_name"], collection), "page_number": int(page_number),
         "bbox": list(region), "_pictures": payload["_pictures"]},
        {"summary": f"Part of page {page_number}.",
         "options": ["If what you need is not in this picture, zoom in on another "
                     "part of the page"]})


def _remove_document(client, paths: list[str], collection: Optional[str] = None,
                     _allowed_ids: Optional[frozenset] = None) -> tuple[dict, bool]:
    if not isinstance(paths, list) or not paths:
        return _failure("At least one document path is required", None,
                        {"summary": "No document paths provided",
                         "options": ["Pass paths as a non-empty array"]},
                        "INVALID_INPUT")
    # Validate every element before deleting anything: a rejection envelope
    # must mean nothing was destroyed.
    if not all(isinstance(path, str) and path.strip() for path in paths):
        return _failure(
            "paths must be an array of non-empty document path strings",
            None,
            {"summary": "Invalid document paths",
             "options": ["Copy each path verbatim from a list_documents() "
                         "response"]},
            "INVALID_INPUT")
    paths = list(dict.fromkeys(paths))
    if len(paths) > 10:
        return _failure("Maximum 10 documents can be deleted at once", None,
                        {"summary": "Too many documents in one call",
                         "options": ["Delete at most 10 documents per call"]},
                        "INVALID_INPUT")
    scope, error = _resolve_scope(client, "", True, collection)
    if error is not None:
        return error
    documents = _all_documents(client, **scope)
    results = []
    for path in paths:
        entry, error = _resolve_document(client, path, documents=documents,
                                         allowed_ids=_allowed_ids, collection=collection)
        named = _reference(path, collection)
        # Only by the full path: once a.pdf is deleted, its name alone would name
        # the a.pdf of a folder.
        if error is not None or entry is None or (entry["path"] or path) != path:
            results.append({**named, "status": "not_found"})
            continue
        try:
            client.delete_document(entry["id"])
            results.append({**named, "status": "deleted"})
        except Exception as exc:
            # Any escape here (OSError, transport errors) would discard the
            # entries for documents already irreversibly deleted.
            results.append({**named, "status": "failed", "error": str(exc)})
    deleted = sum(1 for item in results if item["status"] == "deleted")
    return _success(
        {"results": results},
        {
            "summary": f"Deleted {deleted} of {len(paths)} document(s).",
            "options": ["Use list_documents() to review the remaining library"],
        },
    )


_IMPLEMENTATIONS: dict[str, Callable[..., tuple[dict, bool]]] = {
    "list_documents": _list_documents,
    "list_collections": _list_collections,
    "search_documents": _search_documents,
    "get_folder_structure": _get_folder_structure,
    "get_metadata_schema": _get_metadata_schema,
    "get_document": _get_document,
    "get_outline": _get_outline,
    "search_pages": _search_pages,
    "read_pages": _read_pages,
    "zoom_in": _zoom_in,
    "remove_document": _remove_document,
}


def tool_names(include_management: bool = False) -> tuple[str, ...]:
    return _READ_TOOLS + (_MANAGEMENT_TOOLS if include_management else ())


def _coerce_bool_args(schema: dict, kwargs: dict[str, Any]) -> None:
    """Models routinely send booleans as JSON strings ("false"); the bare
    truthiness tests downstream would read those as True. Runs on both
    dispatch paths — call_tool and the cloud bridge invoker."""
    properties = (schema or {}).get("properties", {})
    for key, spec in properties.items():
        value = kwargs.get(key)
        if spec.get("type") == "boolean" and isinstance(value, str):
            kwargs[key] = value.strip().lower() not in ("false", "no", "0", "")


def _name_in_collection(name: str, kwargs: dict[str, Any]) -> Optional[_ToolResult]:
    """Puts the `doc_name` the cloud's tools name a document in a collection by where
    the tool takes its path. The error, when the call names the document by two that
    differ or by neither."""
    properties = _contract(name)["schema"]["properties"]
    place, named = (("paths", "doc_names") if "doc_names" in properties
                    else ("path", "doc_name"))
    if named not in properties:
        return None  # of a tool that takes a folder
    by_name = kwargs.pop(named, None)
    path = kwargs.setdefault(place, by_name)
    if path and by_name in (None, path):
        return None
    return _failure(
        f"With `collection`, name the document by its `{place}` in the collection", None,
        {"summary": "Invalid tool arguments",
         "options": [f"Copy `{place}` from the `path` that "
                     "list_documents(collection=…) or search_documents() gives"]},
        "INVALID_INPUT")


def call_tool(client, name: str, arguments: dict[str, Any],
              doc_ids=None, pictures: Optional[list] = None) -> tuple[str, bool]:
    """Run one contract tool; returns (envelope_json, is_error). Never raises
    for tool-level failures — unexpected exceptions become error envelopes.
    ``pictures`` receives the content blocks that follow the envelope.
    ``doc_ids`` restricts every document lookup to that allowlist (the local
    chat surfaces' doc_id scope)."""
    implementation = _IMPLEMENTATIONS.get(name)
    if implementation is None:
        available = tool_names(include_management=True)
        payload, _ = _failure(
            f"Unknown tool: {name}",
            {"tool_name": name, "available_tools": list(available)},
            {"summary": "Tool not found",
             "options": [f"Available tools: {', '.join(available)}"]},
            "INVALID_INPUT",
        )
        return _dumps(payload), True
    if arguments is not None and not isinstance(arguments, dict):
        payload, is_error = _failure(
            f"Invalid arguments for {name}: expected a JSON object, got "
            f"{type(arguments).__name__}", None,
            {"summary": "Invalid tool arguments",
             "options": [f"Pass {name}() arguments as a JSON object of its "
                         "parameters"]},
            "INVALID_INPUT",
        )
        return _dumps(payload), is_error
    # Underscore-prefixed keys are the SDK's private channel (the scope
    # below), never model arguments. None ≡ omitted (the contract's
    # "omit if ..." semantics, same as the cloud bridge invoker).
    kwargs = {key: value for key, value in (arguments or {}).items()
              if not key.startswith("_") and value is not None}
    if "collection" in kwargs:
        error = _name_in_collection(name, kwargs)
        if error is not None:
            return _dumps(error[0]), True
    # Refused, not passed over: it may be what the answer was to be held to.
    unknown = kwargs.keys() - inspect.signature(implementation).parameters.keys()
    if unknown:
        payload, is_error = _failure(
            f"{name}() does not take {', '.join(sorted(unknown))}"
            + (" without collection" if unknown <= {"doc_name", "doc_names"} else ""), None,
            {"summary": "Invalid tool arguments",
             "options": [f"Its parameters: {', '.join(_local_schema(name)['properties'])}"]},
            "INVALID_INPUT",
        )
        return _dumps(payload), is_error
    _coerce_bool_args(_contract(name)["schema"], kwargs)
    try:
        if doc_ids is not None:
            ids = [doc_ids] if isinstance(doc_ids, str) else doc_ids
            kwargs["_allowed_ids"] = frozenset(str(one_id) for one_id in ids)
        bound = inspect.signature(implementation).bind(client, **kwargs)
    except TypeError as exc:
        payload, is_error = _failure(
            f"Invalid arguments for {name}: {exc}", None,
            {"summary": "Invalid tool arguments",
             "options": [f"Check the {name}() parameter names and types"]},
            "INVALID_INPUT",
        )
        return _dumps(payload), is_error
    try:
        payload, is_error = implementation(*bound.args, **bound.kwargs)
    except Exception as exc:  # tool calls must never raise into the agent loop
        if isinstance(exc, PageIndexAPIError) and exc.status_code == 400:
            payload, is_error = _failure(
                str(exc), None,
                {"summary": "Invalid tool arguments",
                 "options": ["Correct the argument the error names, then retry"]},
                "INVALID_INPUT",
            )
        else:
            payload, is_error = _failure(
                f"{name} failed: {exc}", None,
                {"summary": "Unexpected error while running the tool",
                 "options": ["Try the request again"],
                 "auto_retry": "This is likely a temporary issue - you can try "
                               "the request again"},
                "INTERNAL_ERROR",
            )
    drawn = payload.pop("_pictures", [])
    if pictures is not None:
        pictures += drawn
    return _dumps(payload), is_error


# ── plain-function materialization (the `client.agent_tools()` surface) ──

def _tool_docstring(description: str, properties: dict[str, Any]) -> str:
    lines = [description, "", "Args:"]
    for param, spec in properties.items():
        lines.append(f"    {param}: {spec.get('description', '')}")
    return "\n".join(lines)


_DOCUMENT_TOOLS = ("get_document", "get_outline", "search_pages", "read_pages",
                   "zoom_in")
_LOCAL_HIDDEN_PARAMS: dict[str, tuple[str, ...]] = {
    "list_documents": ("folder_id", "sort"),
    "search_documents": ("query", "limit", "folder_id"),
    "get_folder_structure": ("folder_id", "include_counts"),
    # doc_name(s): the cloud names a collection's document by it, having no path for one.
    "remove_document": ("folder_id", "doc_names"),
    **{tool: ("folder_id", "doc_name") for tool in _DOCUMENT_TOOLS},
}
# A local collection's documents have paths, and so folders, which the cloud's do not.
_LOCAL_PARAMS.update({tool: {**_LOCAL_PARAMS.get(tool, {}), "collection": {
    "type": "string", "minLength": 1, "description": (
        "A collection's `name`, copied verbatim from a list_collections() response. A "
        "collection is a set of documents beside the folder tree, with folders of its "
        "own, which get_folder_structure(collection=…) shows. With it, `path` is a "
        "folder inside the collection, and left out the collection's top.")}}
    for tool in ("list_documents", "search_documents", "get_folder_structure")})
_LOCAL_PARAMS.update({tool: {"collection": {
    "description": (
        "The collection the document is in: the `collection` a listing or a search "
        "result gives beside the document's `path`. With it, `path` is the document's "
        "path inside that collection.")}} for tool in _DOCUMENT_TOOLS})
_LOCAL_PARAMS["remove_document"] = {"collection": {
    "description": (
        "The collection the documents are in, by its `name` from list_collections(). "
        "With it, `paths` are their paths inside that collection.")}}
# The cloud requires none because its deprecated `query` stands for them.
_LOCAL_REQUIRED: dict[str, list[str]] = {"search_documents": ["questions"]}

# The cloud's search reads with a model; a local one matches words, unless the client
# has an api_key: it is then the cloud's, and described and priced as there.
_KEYWORD_SEARCH = (
    "It matches words and their forms (`cost` finds `costs`), not meaning, so ask "
    "with the words the {0} would use (names, terms, figures), in the language of the "
    "{0}, which may not be the user's: a question in Chinese about a report in English "
    "is asked in English.")
_LOCAL_DESCRIPTIONS: dict[str, str] = {
    "search_documents": (
        "Find which documents likely answer each question, best match first, by the "
        "words of their file names, descriptions and pages. Free. "
        f"{_KEYWORD_SEARCH.format('documents')} Each document "
        "comes with its page count, when it was added, its metadata, what it is about "
        "and its `matching_pages`, best first (none when only its name or description "
        "matched): read them with "
        "`read_pages()`, or search further inside the document with "
        "`search_pages()`. `more_documents` lists the next best: read them only when "
        "the first did not answer. It looks in the whole library, collections included. "
        "When a folder narrows the documents, pass it here as `path`, and a collection "
        "as `collection`; when a folder listing alone picks them, "
        "use `list_documents()`."
    ),
    "search_pages": (
        "Find the pages of one document that help answer each question, best match "
        f"first, each with the passage that matched. Free. {_KEYWORD_SEARCH.format('document')} "
        "Any one word is a match, so add other words for the same thing: `revenue net "
        "sales turnover`. "
        "A passage is not the whole answer: read the pages with `read_pages()`. It "
        "cannot tell where a page is, so for questions about order or position (the "
        "first figure, page 5, the last section) read the pages in order with "
        "`read_pages()` instead. A page whose `read` is \"image\" is a picture, "
        "such as a scan or a chart: its text may be incomplete or empty, so look at "
        "it with `read_pages(mode=\"image\")`. If the pages found do not hold the answer, "
        f"`more_pages` lists the next best: read those before searching again. {_NAMED_BY}"
    ),
}

# (cloud text, local text) pairs: the cloud's sentences about prices and
# get_document_image(), which a local library does not have.
_LOCAL_REWRITES: dict[str, tuple[tuple[str, str], ...]] = {
    "list_documents": ((
        "the bare call lists the library root,",
        "the bare call lists the library root, with its collections beside its folders,"),),
    "search_pages": ((
        "A document listed with `page_search: false` has no page records to search: read "
        "it with `get_document_structure()` and `get_page_content()` instead. ", ""), (
        "`view_pages()` (their picture and text, what a page you cite needs) or "
        "`get_page_content()`", "`read_pages()`"),
        ("look at it with `view_pages()`", "look at it with `read_pages(mode=\"image\")`"),
        (_CLOUD_NAMED_BY, _NAMED_BY)),
    "list_collections": ((
        "flat sets of documents kept beside the folder tree.",
        "sets of documents kept beside the folder tree, each with folders of its own."), (
        "The folder listing of `browse_documents()` and `get_folder_structure()` never "
        "show a collection or its documents, so when the question names a collection, "
        "find it here, then pass its",
        "When the question names a collection, pass its"), (
        "Its documents have no `path`: read one with the document tools by `collection` "
        "and the document's `name` as `doc_name`.",
        "`get_folder_structure(collection=…)` shows its folders. Read one of its "
        "documents with the document tools by `collection` and the document's `path`.")),
    "get_document": ((_CLOUD_NAMED_BY, _NAMED_BY),),
    "get_folder_structure": ((
        "each folder with its `path`.",
        "each folder with its `path` and `document_count`, which counts the documents of "
        "the folders under it too."), (
        "for a folder path, returns that subtree only.",
        "for a folder path, returns that subtree only. With `collection`, the tree is of "
        "the folders inside that collection: pass one's `path` with the `collection`."),),
    "get_outline": ((_CLOUD_NAMED_BY, _NAMED_BY),),
    "remove_document": ((
        " A document still processing (e.g. just uploaded) cannot be deleted until "
        "processing finishes.", ""),),
}
# The tools that have another name here, in the cloud's texts and in the local.
_LOCAL_NAMES = {
    "browse_documents(": "list_documents(",
    "get_document_structure(": "get_outline(",
    "get_page_content()": "read_pages()",
}

_FOLDER_TOOLS = ("list_documents", "search_documents", "get_folder_structure")
_LOCAL_PARAM_REWRITES: dict[tuple[str, str], tuple[tuple[str, str], ...]] = {
    **{(tool, "path"): ((
        ', and "Shared with me" / "Following" are the read-only shared folders '
        "there. Takes precedence over folder_id.", "."),) for tool in _FOLDER_TOOLS},
    **{(tool, "path"): ((
        "A document at the library root is just its file name.",
        "A document at the library root is just its file name. One listed with a "
        "`collection` is named by its `path` and that `collection`."),)
       for tool in _DOCUMENT_TOOLS},
    ("list_documents", "recursive"): ((
        "omits sub-folders.",
        "omits sub-folders; at the library root these are all its documents, those in "
        "collections too."),),
    ("search_documents", "recursive"): (
        ("the whole library", "the whole library, its collections too"),
        (', including the read-only "Shared with me" and "Following" folders', ""),
        (", directly-shared documents for the read-only folders", "")),
}
# For Keyword Search, which is free.
_KEYWORD_SEARCH_REWRITES: dict[str, tuple[tuple[str, str], ...]] = {
    "list_documents": ((
        "use `search_documents()`, which is priced, only when a listing",
        "use `search_documents()` when a listing"),),
}
_KEYWORD_SEARCH_PARAM_REWRITES: dict[tuple[str, str], tuple[tuple[str, str], ...]] = {
    ("search_pages", "end_page"): (
        (" A part of the document costs only its pages.", ""),),
    **{(tool, "questions"): ((
        "as a person would ask them: several at once cost much less than one at a "
        f"time, so ask together the questions you have of the same {asked}.",
        f"one for each thing to find out, in the words the {asked} would use."),)
       for tool, asked in (("search_documents", "documents"),
                           ("search_pages", "document"))},
}


def _named_locally(text: str) -> str:
    for cloud, local in _LOCAL_NAMES.items():
        text = text.replace(cloud, local)
    return text


def _local_description(name: str, relevance_search: bool = False) -> str:
    if not relevance_search and name in _LOCAL_DESCRIPTIONS:
        return _LOCAL_DESCRIPTIONS[name]
    return _named_locally(_rewrite(
        _contract(name)["description"], _LOCAL_REWRITES.get(name, ()) + (
            () if relevance_search else _KEYWORD_SEARCH_REWRITES.get(name, ()))))


def _local_schema(name: str, relevance_search: bool = False) -> dict[str, Any]:
    schema = copy.deepcopy(_contract(name)["schema"])
    for param, spec in copy.deepcopy(_LOCAL_PARAMS.get(name, {})).items():
        # Over the cloud's, when it has the parameter: only what is said here changes,
        # and what is None here is left out.
        spec = {**schema["properties"].get(param, {}), **spec}
        schema["properties"][param] = {
            key: value for key, value in spec.items() if value is not None}
    for param in _LOCAL_HIDDEN_PARAMS.get(name, ()):
        schema["properties"].pop(param, None)
    for (tool_name, param), rewrites in (*_LOCAL_PARAM_REWRITES.items(), *(
            () if relevance_search else _KEYWORD_SEARCH_PARAM_REWRITES.items())):
        if tool_name == name:
            spec = schema["properties"][param]
            spec["description"] = _rewrite(spec["description"], rewrites)
    for spec in schema["properties"].values():
        spec["description"] = _named_locally(spec["description"])
    if name in _LOCAL_REQUIRED:
        schema["required"] = list(_LOCAL_REQUIRED[name])
    return schema


_SCHEMA_TYPE_MAP = {"string": str, "integer": int, "number": float,
                    "boolean": bool, "array": list, "object": dict}


def _annotation_for(spec: dict) -> Any:
    schema_type = spec.get("type")
    if schema_type is None and isinstance(spec.get("anyOf"), list):
        # Nullable unions arrive as anyOf: [{type: string}, {type: null}].
        options = [option for option in spec["anyOf"]
                   if isinstance(option, dict) and option.get("type")]
        schema_type = [option["type"] for option in options]
        # `items` lives on the array option, not the union shell.
        spec = next((option for option in options
                     if option["type"] == "array"), spec)
    nullable = False
    if isinstance(schema_type, list):
        nullable = "null" in schema_type
        bases = [t for t in schema_type if t != "null"]
        schema_type = bases[0] if bases else None
    base = _SCHEMA_TYPE_MAP.get(schema_type or "", Any)
    if base is list:
        # Strict function calling rejects arrays whose item type was lost
        # in the annotation round-trip; parameterize when it is known.
        item_type = (spec["items"].get("type")
                     if isinstance(spec.get("items"), dict) else None)
        element = (_SCHEMA_TYPE_MAP.get(item_type)
                   if isinstance(item_type, str) else None)
        if element is not None:
            base = list[element]
    elif base is dict and spec.get("properties") and (
            spec["properties"].keys() == set(spec.get("required", ()))):
        # It rejects objects whose keys were lost too: view_pages' box.
        # typing's own TypedDict will not do: pydantic refuses it before Python 3.12.
        from typing_extensions import TypedDict
        base = TypedDict("Object", {key: _annotation_for(value)
                                    for key, value in spec["properties"].items()})
    return Optional[base] if nullable else base


_ACCOUNT_LIMITS = {"RATE_LIMITED": 429, "USAGE_LIMIT_REACHED": 402}


def _raise_account_limit(blocks: list) -> None:
    """The cloud's account-level tool errors (retried server-side already;
    the model can act on neither) re-raise as the status they stand for."""
    try:
        payload = json.loads(blocks[0]["text"])
        status = _ACCOUNT_LIMITS[payload["errorCode"]]
    except (LookupError, TypeError, ValueError):
        return
    message = str(payload.get("error") or payload["errorCode"])
    for key in ("retry_after_seconds", "open_url"):
        if key in payload:
            message += f" ({key}: {payload[key]})"
    raise PageIndexAPIError(message, status_code=status)


# The cloud tools whose results attach page pictures. The last three are the
# older names, which a server serves to a release before 0.9.0, and to every
# client where it does not have the new ones yet.
_PICTURE_TOOLS = {"read_pages", "zoom_in",
                  "view_pages", "get_page_content", "zoom_page"}
_CITE_OPEN_RE = re.compile(r"<cite\s[^<>]*>")
_TAG_ATTR_RE = re.compile(r"""\b(\w+)\s*=\s*(["'])(.*?)\2""", re.S)
_BOX_ATTR_RE = re.compile(r"""\s+box\s*=\s*("[^"]*"|'[^']*')""")


class _SeenPages:
    """The pages one chat call's tools pictured; strip() drops boxes elsewhere."""

    def __init__(self):
        self.pages: set = set()

    def record(self, name: str, blocks: list) -> None:
        if name not in _PICTURE_TOOLS or not any(isinstance(block, dict)
                                                 and block.get("type") == "image"
                                                 for block in blocks):
            return
        try:
            result = json.loads(blocks[0]["text"])
            # Pages read as text name the pictured ones among them.
            pictured = (result.get("picture_pages") or result.get("returned_pages")
                        or result["page"])
            pages = ([pictured] if isinstance(pictured, int)
                     else _expand_pages(pictured))
        except (AttributeError, LookupError, TypeError, ValueError):
            return
        for ref in (result.get("path"), result.get("doc_name")):
            if isinstance(ref, str) and ref:
                for doc in (ref, ref.rsplit("/", 1)[-1]):
                    self.pages.update((doc, page) for page in pages)

    def strip(self, text: str) -> str:
        return _CITE_OPEN_RE.sub(self._tag, text) if "box" in text else text

    def _tag(self, match: re.Match) -> str:
        tag = match.group(0)
        attrs = {name: value for name, _, value in _TAG_ATTR_RE.findall(tag)}
        try:
            page = int(attrs.get("page", "").split("-")[0])
        except ValueError:
            return tag
        doc = attrs.get("doc", "").strip()
        if "box" not in attrs or (doc, page) in self.pages \
                or (html.unescape(doc), page) in self.pages:
            return tag
        return _BOX_ATTR_RE.sub("", tag, count=1)

    def stream(self) -> "_HeldTags":
        return _HeldTags(self)


class _HeldTags:
    """strip() over a text's pieces: a tag open at a piece's end waits."""

    def __init__(self, seen: _SeenPages):
        self.seen, self.held = seen, ""

    def feed(self, piece: str) -> str:
        text = self.held + piece
        start = text.rfind("<")
        tail = text[start:] if start >= 0 else ""
        opening = ">" not in tail and (
            "<cite".startswith(tail) if len(tail) <= 5
            else tail.startswith("<cite") and tail[5].isspace())
        cut = start if start >= 0 and opening else len(text)
        self.held = text[cut:]
        return self.seen.strip(text[:cut])

    def flush(self) -> str:
        """The text's end: a tag never closed goes out as written."""
        rest, self.held = self.held, ""
        return rest


def _bridge_invoker(bridge, name: str, schema: dict,
                    collection: Optional[str] = None,
                    seen: Optional[_SeenPages] = None,
                    ) -> "Callable[[dict], tuple[list, bool]]":
    """One cloud tool call proxied over MCP: string booleans are coerced
    (same as call_tool), None-valued arguments are dropped (None ≡ omitted,
    matching the contract's "omit if ..." semantics), a tool that takes a
    ``collection`` is held to the given one, and failures are
    contained in the error envelope — except auth failures, what
    survived the bridge's own retries (401/403/429/5xx), an unreachable
    server and the cloud's RATE_LIMITED / USAGE_LIMIT_REACHED tool errors
    (429 / 402), which re-raise: the model can act on none of them. Returns
    (content blocks, is_error), like the bridge."""
    def _invoke(arguments: dict[str, Any]) -> tuple[list, bool]:
        try:
            arguments = {key: value for key, value in arguments.items()
                         if value is not None}
            if collection is not None and "collection" in (
                    schema.get("properties") or {}):
                arguments["collection"] = collection
            _coerce_bool_args(schema, arguments)
            blocks, is_error = bridge.call_tool(name, arguments)
        except Exception as exc:
            if isinstance(exc, PageIndexAPIError) and (
                    exc.status_code in (401, 403, 429)
                    or (exc.status_code or 0) >= 500
                    or (exc.status_code is None and isinstance(
                        exc.__cause__, requests.RequestException))):
                raise
            payload, _ = _failure(
                f"{name} failed: {exc}", None,
                {"summary": "Unexpected error while running the tool",
                 "options": ["Try the request again"],
                 "auto_retry": "This is likely a temporary issue - you can "
                               "try the request again"},
                "INTERNAL_ERROR",
            )
            return [{"type": "text", "text": _dumps(payload)}], True
        if is_error:
            _raise_account_limit(blocks)
        elif seen is not None:
            seen.record(name, blocks)
        return blocks, is_error
    return _invoke


def _render_as_one(blocks: list) -> str:
    """A result as one JSON string: what follows the envelope, such as page pictures,
    is described in its ``attachments``."""
    text = render_text(blocks[:1])
    if len(blocks) < 2:
        return text
    try:
        envelope = json.loads(text)
    except ValueError:
        envelope = None
    if not isinstance(envelope, dict):
        return render_text(blocks)
    return _dumps({**envelope, "attachments": (
        "This function returns text only, so what is omitted here cannot be seen:\n"
        + render_text(blocks[1:]))})


def _make_tool_function(name: str, description: str, schema: dict,
                        invoke: "Callable[[dict], tuple[list, bool]]",
                        ) -> Callable[..., str]:
    """One plain function for a tool: real signature and docstring from the
    schema, the result rendered as text, errors contained by the invoker;
    arguments the signature rejects come back as the guided envelope
    instead of raising."""
    import keyword

    properties: dict[str, Any] = schema.get("properties") or {}
    required = set(schema.get("required") or [])
    _invoke = invoke

    params_usable = all(param.isidentifier() and not keyword.iskeyword(param)
                        and param not in ("_invoke", "_render")
                        for param in properties)
    if not params_usable:
        def inner(**kwargs: Any) -> str:
            return _render_as_one(_invoke(kwargs)[0])
    else:
        ordered = ([p for p in properties if p in required]
                   + [p for p in properties if p not in required])
        rendered = ", ".join(
            p if p in required else f"{p}={properties[p].get('default')!r}"
            for p in ordered
        )
        args_literal = "{" + ", ".join(f"'{p}': {p}" for p in ordered) + "}"
        namespace: dict[str, Any] = {"_invoke": _invoke,
                                     "_render": _render_as_one}
        exec(f"def _synthesized({rendered}):\n"
             f"    return _render(_invoke({args_literal})[0])", namespace)
        inner = namespace["_synthesized"]
        # binding TypeErrors quote __qualname__, not __name__
        inner.__name__ = inner.__qualname__ = name or "tool"
        annotations: dict[str, Any] = {}
        for p in ordered:
            annotation = _annotation_for(properties[p])
            if p not in required and "default" not in properties[p]:
                # Absent-but-non-nullable params must admit None, or strict
                # schemas force the model to always send a value.
                annotation = Optional[annotation]
            annotations[p] = annotation
        annotations["return"] = str
        inner.__annotations__ = annotations

    def proxy(*args: Any, **kwargs: Any) -> str:
        # The invoker lets only PageIndexAPIError through, so a TypeError
        # here is the binding rejecting the arguments.
        try:
            return inner(*args, **kwargs)
        except TypeError as exc:
            payload, _ = _failure(
                f"Invalid arguments for {name}: {exc}", None,
                {"summary": "Invalid tool arguments",
                 "options": [f"Check the {name}() parameter names "
                             "and types"]},
                "INVALID_INPUT",
            )
            return _dumps(payload)
    proxy.__signature__ = inspect.signature(inner)  # type: ignore[attr-defined]
    proxy.__annotations__ = dict(inner.__annotations__)
    proxy.__name__ = proxy.__qualname__ = name or "tool"
    proxy.__doc__ = _tool_docstring(description or "", properties)
    return proxy


_BRIDGES: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()
_BRIDGES_LOCK = threading.Lock()


def _cloud_bridge(client, gated: bool = False):
    """One bridge per client and endpoint gate (``gated`` = the read-only
    ?tools=read endpoint); tool discovery and instructions share a session
    per gate. Weak-keyed off the instance so clients stay picklable; the
    lock closes the check-then-set race under concurrent first calls."""
    with _BRIDGES_LOCK:
        # A rotated api_key or moved BASE_URL rebuilds the bridges.
        auth = (client.BASE_URL, client.api_key)
        bridges, seen = _BRIDGES.get(client) or ({}, None)
        if seen != auth:
            bridges = {}
        bridge = bridges.get(gated)
        if bridge is None:
            from .mcp_bridge import McpBridge
            bridge = McpBridge(
                f"{auth[0]}/mcp" + ("?tools=read" if gated else ""),
                {"Authorization": f"Bearer {auth[1]}"},
            )
            bridges[gated] = bridge
            _BRIDGES[client] = (bridges, auth)
        return bridge


def _require_doc_selection(doc_ids) -> None:
    """An empty selection fails loud: washed to None it would mean
    "everything", while the tool-layer allowlist would mean "nothing"."""
    if doc_ids is not None and not doc_ids:
        raise PageIndexAPIError(
            "doc_id is empty. Pass one or more document IDs, or omit "
            "doc_id to give the agent the whole library.")


def _tool_specs(client, include_management: bool = False, doc_ids=None,
                annotations: Optional[dict] = None,
                collection: Optional[str] = None,
                seen: Optional[_SeenPages] = None,
                ) -> "list[tuple[str, str, dict, Callable[[dict], tuple[list, bool]]]]":
    """(name, description, schema, invoke) per tool, for adapters that take
    the wire schema verbatim. ``invoke`` returns (content blocks, is_error):
    the MCP content as the server sent it, or the local tools' text block
    and page pictures. Schemas are copies (frameworks keep the dict by
    reference).
    ``doc_ids`` is the local chat scope, already validated and dropped on
    cloud by ``_local_doc_scope``. A dict passed as ``annotations``
    receives each annotated tool's MCP annotations by name: the server's
    on cloud, the contract's locally. ``collection`` is the chat's
    collection, by name: every tool that takes one is held to it, and the
    others that show where documents are are left out: on cloud the
    folder-tree tools, locally list_collections. ``seen`` records the pages
    the cloud tools picture."""
    if getattr(client, "api_key", None):
        bridge = _cloud_bridge(client, gated=not include_management)
        tools_meta = bridge.list_tools()
        if collection is not None:
            tools_meta = [meta for meta in tools_meta if meta.get("name") not in
                          ("browse_documents", "get_folder_structure")]
        if not tools_meta:
            raise PageIndexAPIError(
                "The MCP server returned no tools — a zero-tool agent would "
                "answer from the model's own knowledge, not the documents, "
                "with nothing to signal it."
            )
        if annotations is not None:
            annotations.update({str(meta.get("name") or "tool"): meta["annotations"]
                                for meta in tools_meta if meta.get("annotations")})
        return [(str(meta.get("name") or "tool"),
                 meta.get("description") or "",
                 copy.deepcopy(meta.get("inputSchema"))
                 or {"type": "object", "properties": {}},
                 _bridge_invoker(bridge, str(meta.get("name") or "tool"),
                                 meta.get("inputSchema") or {}, collection,
                                 seen))
                for meta in tools_meta]

    # A collection's chat keeps get_folder_structure(), held to the collection's folders.
    names = [name for name in tool_names(include_management) if not (
        name in _WHOLE_LIBRARY_TOOLS and (
            doc_ids or collection and name != "get_folder_structure"))]

    def local_invoke(name: str) -> "Callable[[dict], tuple[list, bool]]":
        def invoke(arguments: dict) -> tuple[list, bool]:
            pictures: list = []
            if collection is not None:
                arguments = {**arguments, "collection": collection}
            text, is_error = call_tool(client, name, arguments,
                                       doc_ids=doc_ids, pictures=pictures)
            return [{"type": "text", "text": text}, *pictures], is_error
        return invoke

    if annotations is not None:
        annotations.update({name: _contract(name)["annotations"] for name in names
                            if _contract(name).get("annotations")})
    relevance_search = client is not None and client._api.relevance_search
    return [(name, _local_description(name, relevance_search),
             _local_schema(name, relevance_search),
             local_invoke(name)) for name in names]


def build_agent_tools(client, include_management: bool = False,
                      ) -> list[Callable[..., str]]:
    """Plain synchronous functions bound to `client`.

    Cloud: one function per tool of the live cloud MCP tool set, signatures
    synthesized from the server's schemas, calls proxied over MCP. Local:
    the built-in contract tools over the local store. Every function returns
    the JSON envelope as a string (binary content, such as a page
    image, as a size stub) and never raises for arguments its
    signature accepts — except a cloud 401/403, a 429/5xx that outlived
    the bridge's retries, an unreachable server or a RATE_LIMITED /
    USAGE_LIMIT_REACHED tool error, which re-raise
    PageIndexAPIError (cloud-only parameters are absent from the local
    signatures; the call_tool path answers them with the guided envelope).
    """
    return [_make_tool_function(name, description, schema, invoke)
            for name, description, schema, invoke
            in _tool_specs(client, include_management)]


# ── agent instructions ──

#: The cloud server's instructions, all of which hold for a local library.
AGENT_INSTRUCTIONS: str = _CLOUD["instructions"]

#: The cloud server's ``cited_answer`` prompts, minus the bullet naming the
#: cloud-only get_document_image(). Local page content carries no block_id,
#: so the block rules stay dormant and citations resolve to pages.
LOCAL_CITATION_PROMPTS: dict[str, str] = {
    format: _rewrite(text, (("(get_page_content() or view_pages())", "(read_pages())"), (
        "\n- Facts read from an image via get_document_image() are cited with "
        "that image block's block_id, listed next to img_path in the page "
        "content.", ""),))
    for format, text in _CLOUD["citation_prompts"].items()}

# The SDK's names for formats the server names otherwise; any other format
# goes by the server's name.
_SERVER_CITATION_FORMATS = {"page": "cite", "box": "cite_with_boxes"}


def fetch_citation_prompt(client, format: str) -> str:
    """The MCP server's ``cited_answer`` prompt as system-prompt text;
    ``format`` rides as its one argument, by the server's name: a frozen
    format, or another the server completes. Local: the frozen copy,
    page-level."""
    served = _SERVER_CITATION_FORMATS.get(format, format)
    known = list(LOCAL_CITATION_PROMPTS)
    bridge = None
    if getattr(client, "api_key", None):
        bridge = _cloud_bridge(client, gated=True)
        if served not in known:
            known = (bridge.prompt_argument_values("cited_answer", "format")
                     or known)
    if served not in known:
        ours = {v: k for k, v in _SERVER_CITATION_FORMATS.items()}
        raise PageIndexAPIError(
            f"citations format {format!r} is not one of "
            f"{', '.join(ours.get(k, k) for k in known)}.")
    if bridge is None:
        return LOCAL_CITATION_PROMPTS[served]
    _, messages = bridge.get_prompt("cited_answer", {"format": served})
    text = render_prompt_text(messages)
    if not text.strip():
        raise PageIndexAPIError(
            "The MCP server returned an empty cited_answer prompt.")
    return text


def _base_instructions(client, include_management: bool = False) -> str:
    """Cloud: the live instructions the MCP server serves for the tool set
    actually shipped. Local: the built-in subset instructions."""
    if not getattr(client, "api_key", None):
        base = AGENT_INSTRUCTIONS
    else:
        base = _cloud_bridge(
            client, gated=not include_management).instructions()
        if not isinstance(base, str) or not base.strip():
            raise PageIndexAPIError(
                "The MCP server returned no agent instructions — refusing "
                "to substitute the SDK's local-subset guidance, which does "
                "not cover the cloud tool set."
            )
    own = getattr(client, "instructions", None)
    return f"{base}\n\n{own}" if own else base


def doc_targeting_block(client, doc_id) -> Optional[str]:
    """The doc_id targeting text, rendered as the cloud's managed chat
    renders its own: the documents' metadata rows and the directive to
    work within them. Conversation content, never system prompt: the chat
    lanes prepend it as the first user message, and document_context()
    hands it to callers who own the conversation."""
    if doc_id is None:
        return None
    if not isinstance(doc_id, (str, list)):
        raise PageIndexAPIError("doc_id must be a string or a list of "
                                "strings.")
    doc_ids = [doc_id] if isinstance(doc_id, str) else list(doc_id)
    _require_doc_selection(doc_ids)
    details = []
    missing = []
    for one_id in doc_ids:
        try:
            details.append(client.get_document(one_id))
        except PageIndexAPIError as exc:
            # Batch only a definite not-found/denied, or a raise that carries
            # no status; a cloud transport failure (429/5xx) propagates raw.
            if exc.status_code not in (None, 403, 404):
                raise
            missing.append(str(one_id))
    if missing:
        raise PageIndexAPIError(
            "Documents not found or access denied: " + ", ".join(missing))
    # The local tools find a document by its path, in a collection with the
    # collection's name.
    # The cloud's text names no tool: a server may serve the older names.
    one, many, readers = "name", "names", ""
    names = ", ".join(str(item.get("name")) for item in details)
    if not getattr(client, "api_key", None):
        readers = " with get_outline() and read_pages()"
        inside = sum(bool(item.get("collectionId")) for item in details)
        collections = client._api.collection_names() if inside else {}
        names = ", ".join(
            item["path"] + (f' (collection "{collections[item["collectionId"]]}")'
                            if item.get("collectionId") else "")
            for item in details)
        one, many = (
            ("path", "paths") if not inside else ("collection and path",) * 2
            if inside == len(details) else ("", "paths, with its collection for one in a "
                                                "collection,"))
    if len(details) == 1:
        return (
            f"The user has specified document: {names}\n"
            f"Document metadata: {json.dumps(details[0], ensure_ascii=False)}\n"
            f"Use this document's {one} to retrieve its content{readers}."
        )
    return (
        f"The user has specified documents: {names}\n"
        f"Documents metadata: {json.dumps(details, ensure_ascii=False)}\n"
        f"Use these documents' {many} to retrieve their content{readers}."
    )


def library_block(client) -> str:
    """What get_folder_structure(), list_collections() and get_metadata_schema() tell
    of a local library, as text for an agent's prompt."""
    from .local_api import _fields
    documents = _all_documents(client)
    folders = _folders(client)
    lines = [f"The library holds {len(documents)} document(s)."]

    def section(title: str, rows: list[str]) -> None:
        if rows:
            lines.extend([title, *rows[:_CONTEXT_ROWS]])
        if len(rows) > _CONTEXT_ROWS:
            lines.append(f"- and {len(rows) - _CONTEXT_ROWS} more")

    section("Its folders, each with how many documents are in it and under it:",
            [f"- {row['id']} ({row['file_count']})" for row in folders])
    section("Its collections, each with how many documents it has:",
            [f"- {row['name']} ({row['document_count']})"
             + (f": {row['description']}" if row["description"] else "")
             for row in _collections(client)])
    rows = []
    for key, field in _fields(documents).items():
        known = [json.dumps(row["value"], ensure_ascii=False)
                 for row in field.get("values", ())
                 if len(row["value"]) <= _VALUE_CHARACTERS]
        kind = f"list of {field['items']['type']}" if "items" in field else field["type"]
        rows.append(
            f"- {json.dumps(key, ensure_ascii=False)} ({kind}, in {field['documents']})"
            + (f": {field['min']} to {field['max']}" if "min" in field else
               f": {', '.join(known[:5])}{', …' if len(known) > 5 else ''}" if known
               else ""))
    section("The metadata of its documents, for `filter` and `order_by`:", rows)
    return "\n".join(lines)


def folder_targeting_block(client, folder_id) -> Optional[str]:
    """The folder_id targeting text, rendered as the cloud's managed chat
    renders its own: the folder's name and metadata and the directive to
    discover its documents there. None for no folder — None, "", and
    "root", the library itself, which the managed chat leaves untargeted."""
    if folder_id is None:
        return None
    if not isinstance(folder_id, str):
        raise PageIndexAPIError("folder_id must be a string.")
    if folder_id in ("", "root"):
        return None
    folders = client.list_folders().get("folders") or []
    folder = next((f for f in folders if f.get("id") == folder_id), None)
    if folder is None:
        raise PageIndexAPIError(
            f"Folder not found or access denied: {folder_id}")
    if not getattr(client, "api_key", None):
        path = json.dumps(folder_id, ensure_ascii=False)  # a local id is the path
        return (
            f"The user has specified folder: {folder_id}\n"
            f"Discover its documents with list_documents(path={path}, "
            f"recursive=true) or search_documents(questions, path={path})."
        )
    metadata = {key: folder[key] for key in ("id", "name", "description")
                if folder.get(key)}
    return (
        f"The user has specified folder: {folder.get('name')}\n"
        f"Folder metadata: {json.dumps(metadata, ensure_ascii=False)}\n"
        "Discover its documents by listing or searching with "
        f'folder_id="{folder_id}", recursive=true.'
    )


def collection_targeting_block(client, collection_id,
                               ) -> tuple[Optional[str], Optional[str]]:
    """The collection_id targeting text, in the folder block's shape, and
    the collection's name, which the tools address it by."""
    if collection_id is None:
        return None, None
    if not isinstance(collection_id, str) or not collection_id:
        raise PageIndexAPIError("collection_id must be a non-empty string.")
    collections = client.list_collections().get("collections") or []
    collection = next(
        (c for c in collections if c.get("id") == collection_id), None)
    if collection is None:
        raise PageIndexAPIError(
            f"Collection not found or access denied: {collection_id}")
    metadata = {key: collection[key] for key in ("id", "name", "description")
                if collection.get(key)}
    name = json.dumps(collection.get("name"), ensure_ascii=False)
    return (
        f"The user has specified collection: {collection.get('name')}\n"
        f"Collection metadata: {json.dumps(metadata, ensure_ascii=False)}\n"
        f"Discover its documents with list_documents(collection={name}) "
        f"or search_documents(questions, collection={name})."
    ), collection.get("name")


def targeting_block(client, doc_id, folder_id=None, collection_id=None,
                    ) -> tuple[Optional[str], Optional[str]]:
    """The chat lanes' leading user message: the folder or collection
    block, then the document block, joined as the managed chat joins them,
    None when there is nothing to place; and the collection's name, for
    the tools to be held to."""
    if collection_id is not None and (
            doc_id is not None or folder_id not in (None, "", "root")):
        raise PageIndexAPIError(
            "collection_id scopes the chat to one collection — pass it "
            "without doc_id and folder_id.")
    collection_block, collection = collection_targeting_block(
        client, collection_id)
    blocks = [folder_targeting_block(client, folder_id), collection_block,
              doc_targeting_block(client, doc_id)]
    return "\n\n".join(block for block in blocks if block) or None, collection
