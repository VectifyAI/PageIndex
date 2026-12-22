"""PageIndex's agent tools over a local library, as `pageindex mcp` and pageindex.library give them:

    list_documents, search_documents     find documents
    get_outline                          find sections in one
    search_pages                         find pages in one: by keyword, or visually given a model
    read_pages, zoom_in                  read pages, as text or as pictures
    get_folder_structure, get_metadata_schema
                                         how the library is laid out: also overview(), to put in an
                                         agent's prompt so that it need not call them

A document is named by its id, or by its path, its folders and file name. Results are MCP content:
a JSON envelope, and after it the pages' pictures, each after its label. (client.agent_tools() keeps the cloud server's
tool names: agent_tools.py.)
"""
from __future__ import annotations

import base64
import difflib
import json
import re
from typing import Any, Callable, Optional

from . import agent_tools as base
from .local_tools import _rank, _search, _store

Visual = Callable[[str, str, int, int, Optional[int]], dict]
"""Judges pages by their pictures: (document id, query, first page, last page, limit or None) to
{"pages": [{"page": n, "relevance": r}, ...]}, most relevant first, with anything else to tell."""

Block = dict[str, Any]
MAX_LIMIT = 50
KEYWORD_PAGES = 10  # search_pages' pages when no limit is given
MAX_IMAGES = 5  # read_pages' pictures in one call
ZOOM_DPI = 600
MAX_SCHEMA_VALUES = 12
MAX_OVERVIEW_FOLDERS = 200
_OUTLINE_CHARS = base._CHAR_BUDGET
_PAGE_RANGE = re.compile(r"\s*(\d+)\s*(?:-\s*(\d+)\s*)?")


class _Refused(Exception):
    """A tool's failure, worded for the model."""

    def __init__(self, message: str, *options: str, code: str = "INVALID_INPUT", **details: Any):
        super().__init__(message)
        self.options, self.code, self.details = list(options), code, details


# ── the contract ──

_PATH = {"type": "string", "description": (
    'A folder\'s path, e.g. "Research/2024". Left out, the whole library, from its top.')}
_DOCUMENT_ID = {"type": "string", "description": (
    "The document's `document_id`, copied from list_documents() or search_documents(). Its `path` "
    'works too, e.g. "Research/2024/Q3 Report.pdf".')}
_FILTER = {"type": "object", "description": (
    "Only documents whose metadata meets it. A field takes a value, or $eq, $ne, $in, $gt, $gte, $lt, "
    '$lte; $and and $or take a list of filters. e.g. {"company": "3M", "year": {"$gte": 2020}}. '
    "get_metadata_schema() gives the fields.")}
_PAGE_NUMBER = {"type": "integer", "minimum": 1, "description": "The page, from 1."}


def _limit(default: int) -> dict:
    return {"type": "integer", "minimum": 1, "maximum": MAX_LIMIT, "default": default,
            "description": f"At most how many (1-{MAX_LIMIT}, default {default})."}


_KEYWORD = ("`keyword` matches the query's words in each page's text (BM25): write the words the "
            "document would use. A page without text, such as a scan, is not found")


def _query_param(what: str, whose: str) -> dict:
    return {"type": "string", "description": (
        f"Keywords for BM25, in the language {what} written in, which may not be the question's: "
        "a question in Chinese about filings in English is searched in English. BM25 matches "
        "words, not meaning: any one word is a match, and pages with more of them, and rarer "
        "ones, rank higher. So write one query with several words for the same thing: "
        f"{whose} own terms, synonyms, abbreviations and full names, e.g. "
        '"revenue net sales turnover fiscal 2025". Leave out words almost every page has, such as '
        '"company" or "report", and do not write a sentence.')}
CONTRACT: dict[str, dict[str, Any]] = {
    "list_documents": {
        "description": (
            "List the documents in a folder, with their metadata, page count and a preview of their "
            "first page, and the folders in it. Newest first, or as `order_by` says. When "
            "`next_cursor` is not null there are more: pass it as `cursor`, the rest unchanged."),
        "properties": {
            "path": _PATH,
            "recursive": {"type": "boolean", "default": False, "description": (
                "Also the documents in its folders, at any depth (default false).")},
            "filter": _FILTER,
            "order_by": {"type": "string", "description": (
                'What to sort by: "filename", "created_at", "pages" or a metadata field; with "-" '
                'before it, from the highest, e.g. "-year". Default "-created_at".')},
            "limit": _limit(20),
            "cursor": {"type": "string", "description": "The `next_cursor` of the page before."},
        }, "required": []},
    "search_documents": {
        "description": (
            "Search for documents by matching keywords against filenames and page content (BM25), "
            "each counting for half, most relevant first. Gives their metadata, a preview of their "
            "first page, and `matched_pages`, the pages that matched best: read those first. It "
            "matches words, not meaning: if nothing fits, search again in other words. A document "
            "without text, such as a scan, is found only by its filename and description."),
        "properties": {
            "query": _query_param("the documents are", "the documents'"),
            "path": _PATH,
            "recursive": {"type": "boolean", "default": True, "description": (
                "Also the documents in its folders, at any depth (default true).")},
            "filter": _FILTER,
            "limit": _limit(20),
        }, "required": ["query"]},
    "get_outline": {
        "description": (
            "Get a document's table of contents: each section's title, level and pages. Use it to "
            "choose the pages to read when the question says what part of the document it is about."),
        "properties": {"document_id": _DOCUMENT_ID}, "required": ["document_id"]},
    "search_pages": {
        "description": (
            "Find the pages of one document that are relevant to a query, most relevant first. Use it "
            "for what the outline does not place, such as a figure in a note or a mention under "
            "another heading. It gives page numbers: read the pages with read_pages(). " + _KEYWORD + "."),
        "properties": {
            "document_id": _DOCUMENT_ID,
            "query": _query_param("the document is", "the document's"),
            "mode": {"type": "string", "enum": ["keyword"], "default": "keyword",
                     "description": "How to search (default keyword)."},
            "page_range": {"type": "string", "description": (
                'Only these pages, e.g. "20-45". Left out, the whole document.')},
            "limit": {"type": "integer", "minimum": 1, "maximum": MAX_LIMIT, "description": (
                "At most how many pages. Left out, those likely to help.")},
        }, "required": ["document_id", "query"]},
    "read_pages": {
        "description": (
            "Read one or more pages of a document: as pictures (`image`), which keep their layout, "
            "tables and charts, or as their `text`, which costs less. A scanned page may have no text: "
            f"read its image. At most {MAX_IMAGES} images, or as much text as fits, come at once; "
            "`remaining_pages` names the pages left out."),
        "properties": {
            "document_id": _DOCUMENT_ID,
            "pages": {"type": "string", "description": (
                'The pages, from 1: "5", "3,7,10" or "5-8". Ask for all you need in one call.')},
            "mode": {"type": "string", "enum": ["text", "image"], "default": "image",
                     "description": "How to read them (default image)."},
        }, "required": ["document_id", "pages"]},
    "zoom_in": {
        "description": (
            "See part of a page at a higher resolution: for small print, a dense table or a chart "
            "that is hard to read in the page's image. If what is asked is not there, zoom in on "
            "another part before concluding it is not on the page."),
        "properties": {
            "document_id": _DOCUMENT_ID,
            "page_number": _PAGE_NUMBER,
            "bbox": {"type": "array", "items": {"type": "number", "minimum": 0, "maximum": 1},
                     "minItems": 4, "maxItems": 4, "description": (
                "The part to see: [x_min, y_min, x_max, y_max], each from 0 to 1, from the page's top "
                "left corner. [0, 0.3, 1, 0.6] is the band from 30% to 60% of the way down.")},
        }, "required": ["document_id", "page_number", "bbox"]},
    "get_folder_structure": {
        "description": "Get the library's folders as a tree, each with its path and document count.",
        "properties": {"path": _PATH}, "required": []},
    "get_metadata_schema": {
        "description": (
            "Get the documents' metadata fields, with their types and values: what `filter` and "
            "`order_by` can use."),
        "properties": {}, "required": []},
}
CORE = ("list_documents", "search_documents", "get_outline", "search_pages", "read_pages", "zoom_in")
REMOVE = {
    "description": "Permanently delete a document from the library. Only when the user asks for it.",
    "properties": {"document_id": _DOCUMENT_ID}, "required": ["document_id"]}
_READ_ONLY = {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False}
_DELETES = {"readOnlyHint": False, "destructiveHint": True, "idempotentHint": True, "openWorldHint": False}

INSTRUCTIONS = """\
PageIndex holds the user's documents, such as reports, papers and filings, for you to find and read.

- Find the document: get_folder_structure() shows the library's folders, list_documents() what is in one, and search_documents() finds documents by their words.
- Find the page. When the question says what part of the document it is about, choose from get_outline(). When it only says what to look for, use search_pages(). They complete each other: the outline misses what its headings do not name, and a search does not know where in the document a page is.
- Read the pages with read_pages() before answering from it, and zoom_in() where it is hard to read. A search result or an outline is not something read.
- Before you say the library does not have something, search again in other words and look through the folders. Answer from the pages, not from general knowledge.
- When a tool returns an error, follow its next_steps."""


def specs(include_management: bool = False, visual: bool = False) -> list[tuple[str, str, dict, dict]]:
    """(name, description, JSON schema, MCP annotations) of each tool. ``visual``: whether
    search_pages offers that mode."""
    contract = {**CONTRACT, **({"remove_document": REMOVE} if include_management else {})}
    out = []
    for name, spec in contract.items():
        description, properties = spec["description"], json.loads(json.dumps(spec["properties"]))
        if name == "search_pages" and visual:
            properties["mode"]["enum"].append("visual")
            description += (
                " `visual` has a model look at every page's image and judge whether it is relevant to the "
                "query, asked as a question: it finds pages by meaning, and scans and charts too, but "
                "costs money for each page. Use it when keywords do not find the page, or the page has "
                "no text.")
        out.append((name, description, {"type": "object", "properties": properties,
                                        "required": list(spec["required"])},
                    dict(_DELETES if name == "remove_document" else _READ_ONLY)))
    return out


# ── arguments ──

def _documents(client, allowed: Optional[frozenset]) -> list[dict]:
    return base._scope_documents(base._all_documents(client), allowed)


def _document(client, document_id: Any, allowed: Optional[frozenset], ready: bool = True) -> dict:
    documents = _documents(client, allowed)
    wanted = str(document_id).strip()
    found = ([d for d in documents if d.get("id") == wanted]
             or [d for d in documents if base._doc_path(d) == wanted.strip("/")][:1])  # newest first
    if not found:  # its file name alone, if only one has it
        found = [d for d in documents if d.get("name") == wanted]
    if len(found) > 1:
        raise _Refused(f'More than one document is named "{wanted}"', "Pass the document_id of the one meant",
                       candidates=[{"document_id": d["id"], "path": base._doc_path(d)} for d in found[:10]])
    if not found:
        names = [str(d.get("name")) for d in documents if d.get("name")]
        close = difflib.get_close_matches(wanted.rsplit("/", 1)[-1], names, n=3, cutoff=0.5)
        raise _Refused(f'No document "{wanted}"', "Copy a document_id from list_documents() or search_documents()",
                       code="NOT_FOUND", **({"similar": close} if close else {}))
    if ready and found[0].get("status") != "completed":
        raise _Refused(f'"{found[0].get("name")}" cannot be read: its status is {found[0].get("status")}',
                       "Use another document")
    return found[0]


def _folder(documents: list[dict], path: Any, recursive: bool) -> tuple[str, list[dict]]:
    if path is not None and not isinstance(path, str):
        raise _Refused("path is a string", 'e.g. "Research/2024"')
    folder = base._folder_path(path)
    inside = [d for d in documents if not folder or base._folder_of(d) == folder
              or base._folder_of(d).startswith(folder + "/")]
    if folder and not inside:
        raise _Refused(f'No folder "{folder}"', "See the folders with get_folder_structure()",
                       "Leave path out for the whole library", code="NOT_FOUND")
    return folder, inside if recursive else [d for d in inside if base._folder_of(d) == folder]


def _number(name: str, value: Any, low: int, high: Optional[int] = None) -> int:
    if isinstance(value, str) and value.strip().isdigit():
        value = int(value)
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if isinstance(value, bool) or not isinstance(value, int) or value < low or (high and value > high):
        raise _Refused(f"{name} is a whole number " + (f"from {low} to {high}" if high else f"from {low}"))
    return value


def _query(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise _Refused("query is the words to look for", 'e.g. "data center revenue 2025"')
    return value.strip()[:2000]


def _page(entry: dict, page_number: Any) -> int:
    page, count = _number("page_number", page_number, 1), int(entry.get("pageNum") or 0)
    if page > count:
        raise _Refused(f"Page {page} is out of range: the document has {count} pages", f"Read a page from 1 to {count}")
    return page


# ── metadata filters: PageDB's (its list_documents(where)), over every local document's metadata ──

_ORDERS = {"$gt": lambda c: c > 0, "$gte": lambda c: c >= 0, "$lt": lambda c: c < 0, "$lte": lambda c: c <= 0}


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _compare(a: Any, b: Any) -> Optional[int]:
    """Numbers with numbers and strings with strings; nothing else has an order."""
    if (_is_number(a) and _is_number(b)) or (isinstance(a, str) and isinstance(b, str)):
        return (a > b) - (a < b)
    return None


def _equal(a: Any, b: Any) -> bool:
    return _compare(a, b) == 0 or (type(a) is type(b) and a == b)


def matcher(where: Any) -> Callable[[dict], bool]:
    """Whether metadata meets a filter. A field that is missing meets only $ne; a list meets a
    condition when it or any of its items does."""
    if not isinstance(where, dict):
        raise _Refused("filter is an object", 'e.g. {"year": {"$gte": 2020}}')
    tests: list[Callable[[dict], bool]] = []

    def any_of(key: str, test: Callable[[Any], bool]) -> Callable[[dict], bool]:
        def holds(metadata: dict) -> bool:
            if key not in metadata:
                return False
            value = metadata[key]
            return test(value) or (isinstance(value, list) and any(test(v) for v in value))
        return holds

    for key, value in where.items():
        if key in ("$and", "$or"):
            if not isinstance(value, list) or not value:
                raise _Refused(f"{key} takes a list of filters")
            parts = [matcher(v) for v in value]
            every = all if key == "$and" else any
            tests.append(lambda m, parts=parts, every=every: every(p(m) for p in parts))
        elif key.startswith("$"):
            raise _Refused(f"{key} goes under a field; only $and and $or stand here", 'e.g. {"year": {"$gte": 2020}}')
        elif isinstance(value, dict) and any(str(k).startswith("$") for k in value):
            for op, bound in value.items():
                if op == "$eq":
                    tests.append(any_of(key, lambda v, b=bound: _equal(v, b)))
                elif op == "$ne":
                    same = any_of(key, lambda v, b=bound: _equal(v, b))
                    tests.append(lambda m, same=same: not same(m))
                elif op == "$in":
                    if not isinstance(bound, list):
                        raise _Refused("$in takes a list")
                    tests.append(any_of(key, lambda v, b=bound: any(_equal(v, x) for x in b)))
                elif op in _ORDERS:
                    if not _is_number(bound) and not isinstance(bound, str):
                        raise _Refused(f"{op} takes a number or a string")
                    tests.append(any_of(key, lambda v, b=bound, o=_ORDERS[op]:
                                        (c := _compare(v, b)) is not None and o(c)))
                else:
                    raise _Refused(f"Unknown operator {op}", "A field takes $eq, $ne, $in, $gt, $gte, $lt and $lte")
        else:
            tests.append(any_of(key, lambda v, b=value: _equal(v, b)))
    return lambda metadata: all(test(metadata) for test in tests)


def _filtered(documents: list[dict], where: Any) -> list[dict]:
    if where is None:
        return documents
    if isinstance(where, str):  # some models send an object as its JSON
        try:
            where = json.loads(where)
        except ValueError:
            pass
    meets = matcher(where)
    return [d for d in documents if meets(d.get("metadata") or {})]


def _ordered(documents: list[dict], order_by: Any, everything: list[dict]) -> list[dict]:
    if order_by is None:
        return documents  # newest first, as they come
    if not isinstance(order_by, str) or not order_by.strip("- "):
        raise _Refused("order_by is a field's name", 'e.g. "filename" or "-year"')
    field, descending = order_by.strip().removeprefix("-"), order_by.strip().startswith("-")
    own = {"filename": "name", "created_at": "createdAt", "pages": "pageNum"}

    def value(d: dict) -> Any:
        return d.get(own[field]) if field in own else (d.get("metadata") or {}).get(field)

    sortable = lambda d: _is_number(value(d)) or isinstance(value(d), (str, bool))
    has = [d for d in documents if sortable(d)]
    if field not in own and not any(map(sortable, everything)):
        raise _Refused(f'No document has "{field}" to sort by',
                       "Sort by filename, created_at, pages or a field get_metadata_schema() gives")
    kept = {id(d) for d in has}
    has.sort(key=lambda d: (isinstance(value(d), str), value(d)), reverse=descending)
    return has + [d for d in documents if id(d) not in kept]  # those without it, last


# ── the tools: each returns (what it found, a line saying so, what to do next[, labelled pictures]) ──

def _row(client, doc: dict) -> dict:
    out = {"document_id": doc["id"], "filename": doc.get("name"), "path": base._doc_path(doc),
           "pages": doc.get("pageNum") or None, "created_at": base._normalize_created_at(doc.get("createdAt"))}
    if doc.get("description"):
        out["description"] = doc["description"]
    if doc.get("metadata"):
        out["metadata"] = {k: v for k, v in doc["metadata"].items() if k != "description"}
    if doc.get("status") != "completed":
        out["status"] = doc.get("status")
    elif text := _search(client).preview(doc["id"]):
        out["preview"] = text
    return out


def list_documents(client, allowed, path=None, recursive=False, filter=None, order_by=None, limit=20, cursor=None):
    everything = _documents(client, allowed)
    folder, inside = _folder(everything, path, recursive)
    found = _ordered(_filtered(inside, filter), order_by, everything)
    limit = _number("limit", limit, 1, MAX_LIMIT)
    start = _number("cursor", cursor, 0) if cursor not in (None, "") else 0
    window = found[start:start + limit]
    more = start + len(window) < len(found)
    data: dict[str, Any] = {"total": len(found), "documents": [_row(client, d) for d in window],
                            "next_cursor": str(start + len(window)) if more else None}
    folders = [] if recursive or start else [
        {"path": f["path"], "documents": f["file_count"]} for f in base._subfolders(everything, folder)]
    if folders:
        data["folders"] = folders
    options = []
    if folders:
        options.append("List one of the folders with its path, or everything under here with recursive: true")
    if more:
        options.append("There are more: pass next_cursor as cursor")
    if not found and filter is not None:
        options.append("See the metadata fields and their values with get_metadata_schema()")
    return data, f"{len(window)} of {len(found)} document(s)" + (f" and {len(folders)} folder(s)" if folders else ""), options


def search_documents(client, allowed, query=None, path=None, recursive=True, filter=None, limit=20):
    query = _query(query)
    everything = _documents(client, allowed)
    _, inside = _folder(everything, path, recursive)
    documents = {d["id"]: d for d in _filtered(inside, filter) if d.get("status") == "completed"}
    limit = _number("limit", limit, 1, MAX_LIMIT)
    if not documents:
        return ({"documents": []}, "There are no documents to search here",
                ["Search without the filter or path"] if filter is not None or path else [])
    index = _search(client)
    (order,) = _rank(client, [query], None, lambda terms: index.documents(list(documents), terms, limit),
                     limit, "documents", lambda match: documents[match[0]].get("name"), lambda match: match[0])
    rows = [{**_row(client, documents[i]), "matched_pages": list(pages)} for i, pages in order]
    return ({"documents": rows}, f"{len(rows)} of {len(documents)} document(s) searched match",
            ["Read the matched_pages of the most relevant, or look in it with get_outline() and search_pages()"]
            if rows else ["Search again in other words", "Look through the folders with list_documents()"])


def get_outline(client, allowed, document_id=None):
    doc = _document(client, document_id, allowed)
    sections: list[dict] = []

    def walk(nodes: Any, level: int) -> None:
        for node in nodes if isinstance(nodes, list) else []:
            first, last = node.get("start_index"), node.get("end_index")
            item = {"level": level, "title": node.get("title"),
                    "pages": str(first) if last in (None, first) else f"{first}-{last}"}
            summary = node.get("summary") or node.get("prefix_summary")
            if summary:
                item["summary"] = summary
            sections.append(item)
            walk(node.get("nodes"), level + 1)

    walk(client.get_tree(doc["id"], node_summary=True, include_text=False).get("result"), 1)
    data = {"document_id": doc["id"], "path": base._doc_path(doc), "pages": doc.get("pageNum"), "outline": sections}
    if not sections:
        return data, "This document has no outline", [
            "Read its first pages for a table of contents", "Find pages with search_pages()"]
    note = ""
    if base._serialized_size(sections) > _OUTLINE_CHARS:  # too long: without the summaries, then the deepest
        sections = [{k: v for k, v in s.items() if k != "summary"} for s in sections]
        note = ", without its summaries"
        depth = max(s["level"] for s in sections)
        while depth > 1 and base._serialized_size(sections) > _OUTLINE_CHARS:
            depth -= 1
            sections = [s for s in sections if s["level"] <= depth]
            note = f", to {depth} level(s): the deeper ones are left out"
        kept, size = [], 0
        for s in sections:
            size += base._serialized_size(s) + 2
            if size > _OUTLINE_CHARS:
                note += f", to page {kept[-1]['pages'].split('-')[0]}"
                break
            kept.append(s)
        data["outline"] = sections = kept
    return data, f"{len(sections)} section(s){note}", ["Read the pages of the sections that should hold the answer"]


def search_pages(client, allowed, document_id=None, query=None, mode="keyword", page_range=None, limit=None):
    query = _query(query)
    doc = _document(client, document_id, allowed)
    visual: Optional[Visual] = getattr(client, "_visual", None)
    if mode not in ("keyword", "visual"):
        raise _Refused('mode is "keyword" or "visual"')
    if mode == "visual" and visual is None:
        raise _Refused("Visual search is not set up here", 'Use mode "keyword"',
                       "Look at the pages the outline points to with read_pages()")
    count = int(doc.get("pageNum") or 0)
    first, last = 1, count
    if page_range not in (None, ""):
        if isinstance(page_range, list):
            page_range = "-".join(map(str, page_range))
        m = _PAGE_RANGE.fullmatch(str(page_range))
        if not m or int(m[1]) < 1 or int(m[2] or m[1]) < int(m[1]):
            raise _Refused("page_range is the first and last page", 'e.g. "20-45"')
        first, last = int(m[1]), min(int(m[2] or m[1]), count)
        if first > count:
            raise _Refused(f"No pages from {first}: the document has {count}", f"Search within 1-{count}")
    if limit is not None:
        limit = _number("limit", limit, 1, MAX_LIMIT)
    data = {"document_id": doc["id"], "path": base._doc_path(doc), "mode": mode}
    if mode == "visual":
        data.update(visual(doc["id"], query, first, last, limit))
    else:
        index, shown = _search(client), limit or KEYWORD_PAGES
        (order,) = _rank(client, [query], doc.get("name"),
                         lambda terms: index.pages(doc["id"], terms, first, last, shown), shown, "pages")
        data["pages"] = [{"page": n} for n in order]
    if data["pages"]:
        options = ["Read the most relevant first, with read_pages(), and stop once they hold the answer"]
    else:
        options = ["Search again in the words the document would use", "Choose pages from get_outline()"]
        if mode == "keyword" and visual is not None:
            options.append('Search the page images with mode "visual"')
    return data, f"{len(data['pages'])} of {last - first + 1} page(s) searched", options


def _pictured(client, doc: dict):
    """The PageDB collection, when it has the document's pages to draw."""
    from pagedb import NotFoundError
    coll = _store(client).collection()
    try:
        if coll is not None:
            coll.get_document(doc["id"])
            return coll
    except NotFoundError:
        pass
    raise _Refused("This document was stored before page images were kept", 'Read it with mode "text"',
                   "Add the PDF again to see its pages", code="NOT_FOUND")


def _wanted(entry: dict, pages: Any) -> tuple[list[int], list[int]]:
    """The pages a spec names, in order: those the document has, and those it has not."""
    if isinstance(pages, (list, tuple)):  # some models send a list, or a number
        pages = ",".join(map(str, pages))
    try:
        wanted = base._expand_pages(str(pages))
    except base._PageSpecError as exc:
        raise _Refused(str(exc), 'pages is e.g. "5", "3,7,10" or "5-8"')
    count = int(entry.get("pageNum") or 0)
    inside = [n for n in wanted if n <= count]
    if not inside:
        raise _Refused(f"Pages {base._format_page_spec(wanted)} are out of range: the document has {count} pages",
                       f"Read pages from 1 to {count}")
    return inside, wanted[len(inside):]


def read_pages(client, allowed, document_id=None, pages=None, mode="image"):
    doc = _document(client, document_id, allowed)
    if mode not in ("text", "image"):
        raise _Refused('mode is "text" or "image"')
    wanted, outside = _wanted(doc, pages)
    images, options = [], []
    if mode == "image":
        given = wanted[:MAX_IMAGES]
        content: list[dict] = [{"page": n} for n in given]
        images = [(f"Page {n}:", image) for n, image in
                  zip(given, _pictured(client, doc).read_page(doc["id"], given, "image"))]
        options.append("zoom_in() on a part that is hard to read")
    else:
        texts = {p.get("page"): p.get("text") or "" for p in
                 client.get_ocr(doc["id"], format="page").get("result") or []}
        content, room = [], base._CHAR_BUDGET
        for n in wanted:
            item = {"page": n, "text": texts.get(n, "")[:base._CHAR_BUDGET]}
            room -= base._serialized_size(item) + 2
            if content and room < 0:
                break
            content.append(item)
        given = [c["page"] for c in content]
        empty = [c["page"] for c in content if not c["text"].strip()]
        if empty:
            options.append(f"Pages {base._format_page_spec(empty)} have no text and may be scans or pictures: "
                           'read them with mode "image"')
        options.append('Read a page with mode "image" where its layout matters, such as a table or a chart')
    summary, rest = f"Page(s) {base._format_page_spec(given)}", wanted[len(given):]
    data = {"document_id": doc["id"], "path": base._doc_path(doc), "total_pages": doc.get("pageNum"),
            "mode": mode, "pages": content}
    if rest:
        data["remaining_pages"] = base._format_page_spec(rest)
        summary += f"; {data['remaining_pages']} did not fit"
        options.insert(0, f'If you still need them, read pages "{data["remaining_pages"]}" next')
    if outside:
        summary += f"; {base._format_page_spec(outside)} out of range: the document has {doc.get('pageNum')} pages"
    return data, summary, options, images


def zoom_in(client, allowed, document_id=None, page_number=None, bbox=None):
    doc = _document(client, document_id, allowed)
    page = _page(doc, page_number)
    if (not isinstance(bbox, (list, tuple)) or len(bbox) != 4
            or not all(_is_number(v) and 0 <= v <= 1 for v in bbox) or bbox[0] >= bbox[2] or bbox[1] >= bbox[3]):
        raise _Refused("bbox is [x_min, y_min, x_max, y_max], each from 0 to 1, x_min < x_max and y_min < y_max",
                       "e.g. [0, 0.3, 1, 0.6]")
    coll = _pictured(client, doc)
    settings = coll.settings
    image = coll.render_page(doc["id"], page, dpi=ZOOM_DPI, region=tuple(map(float, bbox)),
                             max_pixels=settings["max_pixels"], max_side=settings["max_side"])
    return ({"document_id": doc["id"], "path": base._doc_path(doc), "page_number": page, "bbox": list(bbox)},
            f"Part of page {page}", ["If it is not here, zoom in on another part of the page",
                                     "A box you cite is in fractions of the whole page, as bbox is, not of this image"],
            [(f"Part of page {page}:", image)])


def get_folder_structure(client, allowed, path=None):
    everything = _documents(client, allowed)
    folder, _ = _folder(everything, path, True)
    counts, shown = base._folder_counts(everything), 0

    def node(key: str) -> dict:
        nonlocal shown
        out: dict[str, Any] = {"path": key, "documents": counts[key]}
        children = []
        for kid in base._children(counts, key):
            if shown >= base._MAX_STRUCTURE_FOLDERS:
                out["truncated"] = True
                break
            shown += 1
            children.append(node(kid))
        if children:
            out["folders"] = children
        return out

    tree = node(folder)
    return tree, f"{shown} folder(s), {counts[folder]} document(s)", [
        "List a folder's documents with list_documents(path), or search them with search_documents(query, path)"]


def _fields(documents: list[dict]) -> dict[str, dict]:
    """Each metadata field as JSON Schema: its type, how many documents have it, and its values,
    when they are few and short, or their range."""
    values: dict[str, list] = {}
    for doc in documents:
        for key, value in (doc.get("metadata") or {}).items():
            values.setdefault(key, []).append(value)
    out = {}
    for key in sorted(values):
        flat = [v for value in values[key] for v in (value if isinstance(value, list) else [value])]
        kinds = sorted({"boolean" if isinstance(v, bool) else "integer" if isinstance(v, int) else
                        "number" if isinstance(v, float) else "string" if isinstance(v, str) else
                        "null" if v is None else "object" for v in flat})
        if kinds == ["integer", "number"]:
            kinds = ["number"]
        kind: Any = kinds[0] if len(kinds) == 1 else kinds
        if any(isinstance(v, list) for v in values[key]):
            field = {"type": "array", "items": {"type": kind}}
        else:
            field = {"type": kind}
        field["documents"] = len(values[key])
        if flat and all(map(_is_number, flat)):
            field.update(minimum=min(flat), maximum=max(flat))
        elif flat and all(isinstance(v, str) for v in flat):
            distinct = sorted(set(flat))
            if len(distinct) <= MAX_SCHEMA_VALUES and all(len(v) <= 40 for v in distinct):
                field["values"] = distinct
            else:
                field["examples"] = [v[:80] for v in distinct[:3]]
        out[key] = field
    return out


def get_metadata_schema(client, allowed):
    fields = _fields(_documents(client, allowed))
    return ({"type": "object", "properties": fields}, f"{len(fields)} metadata field(s)",
            ["Use them in list_documents() and search_documents(), as filter and order_by"] if fields else [])


def remove_document(client, allowed, document_id=None):
    if not isinstance(document_id, str) or not document_id.strip():
        raise _Refused("document_id is required")
    doc = _document(client, document_id, allowed, ready=False)
    client.delete_document(doc["id"])
    return {"document_id": doc["id"], "path": base._doc_path(doc), "deleted": True}, f'Deleted "{doc.get("name")}"', []


_TOOLS = {f.__name__: f for f in (list_documents, search_documents, get_outline, search_pages, read_pages, zoom_in,
                                  get_folder_structure, get_metadata_schema, remove_document)}


# ── running them ──

def call(client, name: str, arguments: Any, doc_ids=None) -> tuple[list[Block], bool]:
    """Runs one tool: its content blocks, and whether it failed. Never raises for a tool's failure.
    ``doc_ids``: the only documents it may see, by id; None, all of them."""
    images: list = []
    try:
        tool = _TOOLS.get(name)
        if tool is None:
            raise _Refused(f"Unknown tool: {name}", f"The tools are {', '.join(CONTRACT)}")
        if arguments is not None and not isinstance(arguments, dict):
            raise _Refused(f"{name} takes a JSON object of its parameters")
        spec = REMOVE if name == "remove_document" else CONTRACT[name]
        given = {k: v for k, v in (arguments or {}).items() if v is not None}
        unknown = [k for k in given if k not in spec["properties"]]
        missing = [k for k in spec["required"] if k not in given]
        if unknown or missing:
            raise _Refused(f"{name}: " + "; ".join(
                ([f"no parameter {', '.join(unknown)}"] if unknown else [])
                + ([f"{', '.join(missing)} is required"] if missing else [])),
                f"{name} takes {', '.join(spec['properties']) or 'no parameters'}")
        base._coerce_bool_args({"properties": spec["properties"]}, given)
        ids = None if doc_ids is None else frozenset(
            map(str, [doc_ids] if isinstance(doc_ids, str) else doc_ids))
        data, summary, options, *rest = tool(client, ids, **given)
        payload, is_error = base._success(data, {"summary": summary, "options": options})
        images = rest[0] if rest else []
    except _Refused as refused:
        payload, is_error = base._failure(str(refused), refused.details or None,
                                          {"summary": str(refused), "options": refused.options}, refused.code)
    except Exception as exc:  # tools never raise into the agent loop
        payload, is_error = base._failure(f"{name} failed: {exc}", None, {
            "summary": "Unexpected error while running the tool", "options": ["Try again"]}, "INTERNAL_ERROR")
    blocks: list[Block] = [{"type": "text", "text": base._dumps(payload)}]
    for label, image in images:
        blocks.append({"type": "text", "text": label})
        blocks.append({"type": "image", "data": base64.b64encode(image.data).decode(), "mimeType": image.media_type})
    return blocks, is_error


def overview(client, doc_ids=None) -> str:
    """get_folder_structure and get_metadata_schema as text for an agent's prompt."""
    documents = _documents(client, None if doc_ids is None else frozenset(doc_ids))
    counts = base._folder_counts(documents)
    lines = [f"The library holds {len(documents)} document(s)."]
    folders = sorted((k for k in counts if k), key=lambda k: k.split("/"))
    if folders:
        lines.append("Its folders, each with how many documents are in it and under it:")
        lines += [f"{'  ' * k.count('/')}- {k} ({counts[k]})" for k in folders[:MAX_OVERVIEW_FOLDERS]]
        if len(folders) > MAX_OVERVIEW_FOLDERS:
            lines.append(f"- and {len(folders) - MAX_OVERVIEW_FOLDERS} more: list_documents(path) gives a folder's own")
    fields = _fields(documents)
    if fields:
        lines.append("The documents' metadata, for filter and order_by:")
        for key, field in fields.items():
            kind = field["type"] if field["type"] != "array" else f"list of {field['items']['type']}"
            known = (": " + ", ".join(json.dumps(v, ensure_ascii=False) for v in field["values"]) if "values" in field
                     else f": {field['minimum']} to {field['maximum']}" if "minimum" in field else "")
            lines.append(f"- {json.dumps(key, ensure_ascii=False)} "
                         f"({kind if isinstance(kind, str) else ' or '.join(kind)}, in {field['documents']}){known}")
    return "\n".join(lines)
