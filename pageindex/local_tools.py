"""The tools local mode has beyond the contract's five, now that the store is PageDB: keyword
search of pages and documents, and pages seen as pictures. Named and shaped as the cloud MCP
server's search_pages, search_documents and view_pages, so agent prompts port; what differs is
said in their descriptions: search here is by the pages' words (BM25), and free.

Registered by agent_tools beside the contract's tools, in local mode only.
"""
from __future__ import annotations

import base64
from contextvars import ContextVar
from typing import Any, Callable, Optional

MAX_PAGES_VIEWED = 5
MAX_QUESTIONS = 10
MAX_QUESTION_CHARS = 2000
TOP_PAGES, MORE_PAGES = 5, 10
TOP_DOCUMENTS, MORE_DOCUMENTS = 3, 10
ZOOM_DPI = 600

_FRACTION = {"type": "number", "minimum": 0, "maximum": 1}
_PAGE_BOX = (
    'Fractions of the page: x from 0 at its left edge to 1 at its right, y from 0 at its top to 1 '
    'at its bottom; x0, y0 the top left corner, x1, y1 the bottom right. {"x0": 0, "y0": 0.3, '
    '"x1": 1, "y1": 0.6} is the band from 30% to 60% of the way down, full width. No larger than '
    "about a third of the page. On a large page with small print, such as a map or a drawing, zoom "
    "on boxes at most a fifth of the page wide and high, one part after another, until you find "
    "what is asked, before concluding it is not there.")
_DOC_NAME = {"type": "string", "description": (
    "Deprecated: pass `path` instead. The document's file name, copied from a browse_documents() "
    'or search_documents() response (case-sensitive, include extension), e.g. "Q3 Report.pdf"; '
    "a name more than one folder holds is refused.")}
_DOC_PATH = {"type": "string", "description": (
    "The document's path: its folders and file name, copied verbatim from a browse_documents() or "
    'search_documents() response, e.g. "Research/2024/Q3 Report.pdf"; a document at the root is '
    'its file name, e.g. "Q3 Report.pdf".')}
_FOLDER_PATH = {"type": "string", "description": (
    'A folder\'s path, e.g. "Research/2024", copied from get_folder_structure() or '
    "browse_documents(); left out, the whole library.")}


def _questions(what: str) -> dict:
    return {"type": "array", "minItems": 1, "maxItems": MAX_QUESTIONS,
            "items": {"type": "string", "minLength": 1, "maxLength": MAX_QUESTION_CHARS},
            "description": "The questions, as a person would ask them, in the language of the "
                           f"{what}, which may not be the user's: they are matched by their words. Ask together the questions you have of the same "
                           f"{what}."}


_READ_ONLY = {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True,
              "openWorldHint": False}

CONTRACT: dict[str, dict[str, Any]] = {
    "get_folder_structure": {
        "description": (
            "Show the folder hierarchy as a tree (like `tree -d`), each folder with its `path`. Free. "
            "Use it to see how the library is organised and which folder a question is about, then "
            "pass that folder's `path` to `browse_documents()` to list it, or to `search_documents()` "
            "to search only there. Without a path, returns the entire folder tree; for a folder path, "
            "returns that subtree only."),
        "schema": {"type": "object", "properties": {
            "path": {"type": "string", "description": (
                'A folder\'s path, e.g. "Research/2024": only its subtree. Left out, the whole tree.')},
            "depth": {"type": "integer", "minimum": 1, "maximum": 10, "default": 10,
                      "description": "How many levels of folders to show (1-10, default 10)."},
            "include_counts": {"type": "boolean", "default": True,
                               "description": "Whether to give each folder's file_count and children_count."},
        }},
        "annotations": _READ_ONLY,
    },
    "search_documents": {
        "description": (
            "Find which documents likely answer each question, most likely first, with each one's "
            "id, name, description, page count and metadata, a `preview` of its first page, and "
            "`matched_pages`, the pages that matched best: read those first. By the words of the "
            "question (keyword search, BM25), half in the file name and half in the pages and "
            "description. Free. When the names and descriptions from "
            "browse_documents() already pick the documents, read those instead. `more_documents` "
            "lists the next most likely, to read only if one plausibly answers. A document whose "
            "pages have no text, such as a scan, is found only by its name and description."),
        "schema": {"type": "object", "properties": {
            "questions": _questions("documents"),
            "top_k": {"type": "integer", "minimum": 1, "maximum": 50, "description": (
                "Leave it out (usually best): the documents likely to help. A number: exactly that "
                "many a question, most likely first, only when that did not find enough.")},
            "path": {"type": "string", "description": (
                'A folder\'s path, e.g. "Research/2024": search only the documents in it. Left out, '
                "the whole library.")},
            "recursive": {"type": "boolean", "default": True, "description": (
                "With `path`: whether its folders' documents are searched too (default true).")},
        }, "required": ["questions"]},
        "annotations": _READ_ONLY,
    },
    "search_pages": {
        "description": (
            "Find the pages of one document that help answer each question, most likely first, by "
            "their words: the question's, matched in each page's text (keyword search, BM25). It "
            "returns page numbers, not their text: read the pages with `view_pages()` (their "
            "picture and text, what a page you cite needs) or `get_page_content()`. It finds what "
            "the outline does not place: mentions scattered under headings that do not name the "
            "topic, such as a figure repeated in another section, a note or a table's footnote; "
            "when the question asks for every item of a kind, use it beside "
            "`get_document_structure()`. It matches words, not meaning: if the first pages do not "
            "help, ask again in the words the document would use (its terms, line items and "
            "headings). It cannot tell where a page is, so for questions about order or position "
            "read the pages in order with `get_page_content()`. Pages without text, such as scans, "
            "are not found. Free. The most likely pages usually hold the answer: once they do, "
            "stop searching. If they do not, `more_pages` lists the next: read those before "
            "searching again."),
        "schema": {"type": "object", "properties": {
            "questions": _questions("document"),
            "path": _DOC_PATH,
            "doc_name": _DOC_NAME,
            "top_k": {"type": "integer", "minimum": 1, "maximum": 50, "description": (
                "Leave it out (usually best): the pages likely to help. A number: exactly that "
                "many, most likely first, only when that did not find enough.")},
            "start_page": {"type": "integer", "minimum": 1,
                           "description": "Search from this page (from 1); without it, from the first."},
            "end_page": {"type": "integer", "minimum": 1,
                         "description": "Search to this page, included; without it, to the last."},
        }, "required": ["questions"]},
        "annotations": _READ_ONLY,
    },
    "view_pages": {
        "description": (
            f"See pages of a document as pictures, with their text: at most {MAX_PAGES_VIEWED} "
            "pages at a time. Use it where how a page looks matters, such as a table's layout or a "
            "chart, and before citing a part of a page with a box. Pictures cost many tokens: view "
            "only the pages you need. If small print or figures are hard to read in a page's "
            "picture, zoom in: call it again with that one page and a `box`, the part of the page "
            "to see, drawn again sharper."),
        "schema": {"type": "object", "properties": {
            "pages": {"type": "string", "description": (
                f'The pages to view, at most {MAX_PAGES_VIEWED}: "5", "3,7,10" or "5-7". With '
                '`box`, one page: "5".')},
            "path": _DOC_PATH,
            "doc_name": _DOC_NAME,
            "box": {"type": "object", "properties": {k: _FRACTION for k in ("x0", "y0", "x1", "y1")},
                    "required": ["x0", "y0", "x1", "y1"], "description": (
                "Leave it out to see whole pages. To zoom in, the part of the one page in `pages` "
                "to see, drawn again sharper: for small print, a dense table's figures or map "
                f"labels that are hard to read in the whole page's picture. {_PAGE_BOX}")},
        }, "required": ["pages"]},
        "annotations": _READ_ONLY,
    },
}
NAMES = tuple(CONTRACT)

# Told what a search finds as it finds it, the question's words first and then each expansion:
# {"question": i, "pages": [n, ...]} or {"question": i, "documents": [name, ...]}, each found for
# the first time. Set around one call; calls run at once each with their own.
progress: ContextVar[Optional[Callable[[dict], None]]] = ContextVar("pageindex_search_progress",
                                                                   default=None)


def _tools():
    from . import agent_tools
    return agent_tools


def _store(client):
    return client._api._store


def _bad_input(message: str, details: Optional[dict], options: list[str]):
    return _tools()._failure(message, details, {"summary": "Invalid input", "options": options},
                             "INVALID_INPUT")


def _check_questions(questions: Any):
    if isinstance(questions, str):
        questions = [questions]
    if (not isinstance(questions, list) or not questions
            or not all(isinstance(q, str) and q.strip() for q in questions)):
        return None, _bad_input("questions is a list of 1 to 10 questions", None,
                                ['Pass questions as a list, e.g. ["What was revenue in 2024?"]'])
    if len(questions) > MAX_QUESTIONS:
        return None, _bad_input(f"at most {MAX_QUESTIONS} questions at once", None,
                                ["Split the questions over several calls"])
    return [q.strip()[:MAX_QUESTION_CHARS] for q in questions], None


def _check_top_k(top_k: Any):
    if top_k is None:
        return None, None
    if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= 50:
        return None, _bad_input("top_k is a number from 1 to 50", None,
                                ["Leave top_k out for the pages likely to help"])
    return top_k, None


def _ready(client, doc_name: Optional[str], allowed_ids, operation: str,
           path: Optional[str] = None, folder_id: Optional[str] = None):
    tools = _tools()
    entry, error = tools._resolve_document(client, doc_name, allowed_ids=allowed_ids,
                                           path=path, folder_id=folder_id)
    if error is not None:
        return None, error
    doc_name = entry.get("name") or doc_name
    if entry.get("status") != "completed":
        return None, tools._not_ready_error(doc_name, entry.get("status"), operation, False)
    return entry, None


def _search(client):
    """Keyword search of the client's library."""
    from .local_search import Search
    return Search(_store(client).collection())


def _rank(client, questions: list[str], document: Optional[str], rank, shown: int, key: str,
          label=lambda found: found, same=lambda found: found) -> list[list]:
    """For each question, what ``rank(terms)`` puts first: by the question's words (counted
    twice), then again as each expansion comes back, with the client's expansion model if it has
    one. Tells ``progress`` what comes among the first ``shown`` for the first time, two results
    being one when ``same`` gives them one value."""
    from .local_search import expanding, words
    terms = [words(q) * 2 for q in questions]
    order: list[list] = [[] for _ in questions]
    told: set = set()
    report = progress.get()

    def run(i: int) -> None:
        order[i] = rank(terms[i])
        new = [x for x in order[i][:shown] if same(x) not in told]
        told.update(map(same, new))
        if new and report is not None:
            report({"question": i, key: [label(x) for x in new]})

    for i in range(len(questions)):
        run(i)
    ask = getattr(client, "_expand", None)
    if ask is not None:
        def back(i: int, phrases: list[str]) -> None:
            added = words(" ".join(phrases))
            if added:
                terms[i] += added
                run(i)
        expanding(ask, questions, document, back)
    return order


# ── search_pages ──

def search_pages(client, doc_name: Optional[str] = None, questions: Optional[list] = None,
                 top_k: Optional[int] = None,
                 start_page: Optional[int] = None, end_page: Optional[int] = None,
                 folder_id: Optional[str] = None, path: Optional[str] = None,
                 _allowed_ids: Optional[frozenset] = None) -> tuple[dict, bool]:
    tools = _tools()
    questions, error = _check_questions(questions)
    if error:
        return error
    top_k, error = _check_top_k(top_k)
    if error:
        return error
    entry, error = _ready(client, doc_name, _allowed_ids, "page search", path, folder_id)
    if error:
        return error
    doc_name = entry.get("name") or doc_name
    count = int(entry.get("pageNum") or 0)
    for name, value in (("start_page", start_page), ("end_page", end_page)):
        if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 1):
            return _bad_input(f"{name} is a page number, from 1", {"doc_name": doc_name},
                              ["Leave it out to search the whole document"])
    first, last = start_page or 1, min(end_page or count, count)
    if first > last:
        return _bad_input(f"No pages from {first} to {end_page or count}: the document has {count}",
                          {"doc_name": doc_name, "total_pages": count},
                          [f"Search pages within 1-{count}"])
    index = _search(client)
    shown = top_k or TOP_PAGES
    limit = shown + (0 if top_k else MORE_PAGES)
    orders = _rank(client, questions, entry.get("name"),
                   lambda terms: index.pages(entry["id"], terms, first, last, limit), shown, "pages")
    results = []
    for question, order in zip(questions, orders):
        answer: dict[str, Any] = {"question": question, "pages": [{"page": n} for n in order[:shown]]}
        if not top_k and order[shown:]:
            answer["more_pages"] = [{"page": n} for n in order[shown:]]
        results.append(answer)
    found = any(r["pages"] for r in results)
    return tools._success(
        {"doc_name": doc_name, "path": tools._doc_path(entry), "results": results},
        {"summary": (f'Searched {last - first + 1} page(s) of "{doc_name}".' if found else
                     f'Searched {last - first + 1} page(s) of "{doc_name}": no page has the '
                     "question's words."),
         "options": ["Read the most likely pages, with view_pages() for a page you will cite. If they "
                     "hold the answer, stop searching; if not, read the more_pages, or ask again in "
                     "the words the document would use" if found else
                     "Ask again in the words the document would use, or read the document's "
                     "outline with get_document_structure()"]})


# ── search_documents ──

def search_documents(client, questions: Optional[list] = None, top_k: Optional[int] = None,
                     folder_id: Optional[str] = None, path: Optional[str] = None,
                     recursive: bool = True,
                     _allowed_ids: Optional[frozenset] = None) -> tuple[dict, bool]:
    tools = _tools()
    folder = tools._folder_path(path if path is not None else folder_id)
    questions, error = _check_questions(questions)
    if error:
        return error
    top_k, error = _check_top_k(top_k)
    if error:
        return error
    everything = [d for d in tools._scope_documents(tools._all_documents(client), _allowed_ids)
                  if d.get("status") == "completed"]
    documents = [d for d in everything if not folder or tools._folder_of(d) == folder
                 or (recursive and tools._folder_of(d).startswith(folder + "/"))]
    if not documents and folder:
        return tools._failure(
            f'No documents to search in "{folder}"', {"path": folder},
            {"summary": "The folder does not exist or holds nothing you can read",
             "options": ["See the folders with get_folder_structure()",
                         "Search the whole library: leave `path` out"]},
            "NOT_FOUND")
    if not documents:
        return tools._success({"results": [{"question": q, "documents": []} for q in questions]},
                              {"summary": "The library has no documents to search.",
                               "options": ["Add documents with submit_document()"]})
    index = _search(client)
    by_id = {d["id"]: d for d in documents}
    shown = top_k or TOP_DOCUMENTS

    def row(match: tuple, preview: bool = False) -> dict:
        doc_id, matched = match
        d = by_id[doc_id]
        out = {"id": doc_id, "name": d.get("name"), "description": d.get("description"),
               "pages": d.get("pageNum"), "metadata": d.get("metadata")}
        if tools._folder_of(d):
            out.update(folder_id=tools._folder_of(d), path=tools._doc_path(d))
        out["matched_pages"] = list(matched)
        if preview and (text := index.preview(doc_id)):
            out["preview"] = text
        return out

    limit = shown + (0 if top_k else MORE_DOCUMENTS)
    orders = _rank(client, questions, None, lambda terms: index.documents(list(by_id), terms, limit),
                   shown, "documents", lambda match: by_id[match[0]].get("name"), lambda match: match[0])
    results = []
    for question, order in zip(questions, orders):
        answer: dict[str, Any] = {"question": question, "documents": [row(d, preview=True) for d in order[:shown]]}
        if not top_k and order[shown:]:
            answer["more_documents"] = [row(d) for d in order[shown:]]
        results.append(answer)
    found = any(r["documents"] for r in results)
    return tools._success(
        {"results": results},
        {"summary": (f"Searched {len(documents)} document(s)." if found else
                     f"Searched {len(documents)} document(s): none has the question's words."),
         "options": ["Read the matched_pages of the most likely, search the rest of its pages with "
                     "search_pages(), or read its outline "
                     "with get_document_structure()" if found else
                     "Ask again in other words, or list the documents with browse_documents()"]})


# ── view_pages ──

def _view(client, doc_name: Optional[str] = None, pages: Optional[str] = None,
          box: Optional[dict] = None, folder_id: Optional[str] = None,
          path: Optional[str] = None, _allowed_ids: Optional[frozenset] = None,
          _pictures: Optional[list] = None) -> tuple[dict, bool]:
    tools = _tools()
    entry, error = _ready(client, doc_name, _allowed_ids, "viewing pages", path, folder_id)
    if error:
        return error
    doc_name = entry.get("name") or doc_name
    requested, error = tools._parse_page_spec(pages, doc_name)
    if error is not None:
        return error
    count = int(entry.get("pageNum") or 0)
    wanted = [n for n in requested if n <= count]
    if not wanted:
        return tools._failure(
            f"All requested pages are out of range. Document has {count} pages",
            {"doc_name": doc_name, "max_pages": count}, {
                "summary": "All requested pages are out of range for this document",
                "options": [f"Request pages between 1 and {count}"]}, "INVALID_INPUT")
    if box is not None:
        keys = ("x0", "y0", "x1", "y1")
        if not isinstance(box, dict) or not all(
                isinstance(box.get(k), (int, float)) and not isinstance(box.get(k), bool)
                and 0 <= box[k] <= 1 for k in keys):
            return _bad_input('box is {"x0", "y0", "x1", "y1"}, each a fraction of the page from 0 to 1',
                              {"doc_name": doc_name}, ['e.g. {"x0": 0, "y0": 0.3, "x1": 1, "y1": 0.6}'])
        if box["x0"] >= box["x1"] or box["y0"] >= box["y1"]:
            return _bad_input("box's top left corner must be above and left of its bottom right corner",
                              {"doc_name": doc_name, "box": box},
                              ['Use fractions of the page with x0 < x1 and y0 < y1, e.g. '
                               '{"x0": 0, "y0": 0.3, "x1": 1, "y1": 0.6}'])
        if len(requested) != 1:
            return _bad_input("A `box` is part of one page, so `pages` must name a single page",
                              {"doc_name": doc_name, "pages": pages},
                              ['Pass one page with the box, e.g. pages: "5"',
                               "To see several whole pages, leave the box out"])
    elif len(wanted) > MAX_PAGES_VIEWED:
        return _bad_input(f"At most {MAX_PAGES_VIEWED} pages at a time",
                          {"doc_name": doc_name, "requested_pages": tools._format_page_spec(wanted)},
                          [f"View {tools._format_page_spec(wanted[:MAX_PAGES_VIEWED])} first"])

    coll = _store(client).collection()
    from pagedb import NotFoundError
    try:
        if coll is None:
            raise NotFoundError("no PageDB store")
        coll.get_document(entry["id"])
    except NotFoundError:
        return tools._failure(
            "This document was stored before page pictures were kept, so its pages cannot be seen",
            {"doc_name": doc_name}, {
                "summary": "No page pictures for this document",
                "options": ["Read its pages' text with get_page_content()",
                            "Submit the PDF again to see its pages"]}, "NOT_FOUND")

    texts = {p["page"]: p.get("text") or "" for p in
             client.get_ocr(entry["id"], format="page").get("result") or []}
    if box is not None:
        page = wanted[0]
        settings = coll.settings
        image = coll.render_page(entry["id"], page, dpi=ZOOM_DPI,
                                 region=tuple(float(box[k]) for k in ("x0", "y0", "x1", "y1")),
                                 max_pixels=settings["max_pixels"], max_side=settings["max_side"])
        if _pictures is not None:
            _pictures.append((f"Page {page} of {doc_name}, x0 {box['x0']}, y0 {box['y0']}, "
                              f"x1 {box['x1']}, y1 {box['y1']}:", image))
        return tools._success(
            {"doc_name": doc_name, "path": tools._doc_path(entry), "page": page, "box": box, "returned_pages": str(page)},
            {"summary": f"Zoomed in on page {page}.",
             "options": ["If what you need is not in this picture, zoom on another part of the page",
                         "A box you cite is in fractions of the whole page, as this box is, not of "
                         "this picture"]})
    images = coll.read_page(entry["id"], wanted, "image")
    if _pictures is not None:
        _pictures.extend((f"Page {n} of {doc_name}:", image) for n, image in zip(wanted, images))
    out_of_range = [n for n in requested if n > count]
    return tools._success(
        {"doc_name": doc_name, "path": tools._doc_path(entry), "total_pages": count,
         "returned_pages": tools._format_page_spec(wanted),
         "content": [{"page": n, "text": texts.get(n, "")} for n in wanted]},
        {"summary": f"Pictures of {len(wanted)} page(s) follow, each after its label."
                    + (f" Pages {tools._format_page_spec(out_of_range)} were out of range."
                       if out_of_range else ""),
         "options": ["To read small print, call view_pages again with one page and a box"]})


def view_pages(client, doc_name: Optional[str] = None, pages: Optional[str] = None,
               box: Optional[dict] = None, folder_id: Optional[str] = None,
               path: Optional[str] = None,
               _allowed_ids: Optional[frozenset] = None) -> tuple[dict, bool]:
    """view_pages through call_tool: the envelope, whose pictures only view_pages_blocks gives."""
    return _view(client, doc_name, pages, box, folder_id, path, _allowed_ids)


def get_folder_structure(client, path: Optional[str] = None, depth: int = 10,
                         include_counts: bool = True, folder_id: str = "root",
                         _allowed_ids: Optional[frozenset] = None) -> tuple[dict, bool]:
    return _tools()._get_folder_structure(client, folder_id=folder_id, path=path, depth=depth,
                                          include_counts=include_counts, _allowed_ids=_allowed_ids)


def view_pages_blocks(client, arguments: dict, doc_ids=None) -> tuple[list, bool]:
    """view_pages as MCP content: the envelope, then each picture after its label."""
    tools = _tools()
    kwargs = {k: v for k, v in (arguments or {}).items() if not k.startswith("_") and v is not None}
    pictures: list = []
    try:
        if doc_ids is not None:
            ids = [doc_ids] if isinstance(doc_ids, str) else doc_ids
            kwargs["_allowed_ids"] = frozenset(str(i) for i in ids)
        payload, is_error = _view(client, _pictures=pictures, **kwargs)
    except TypeError:  # arguments that are not view_pages': call_tool words the error
        text, is_error = tools.call_tool(client, "view_pages", arguments, doc_ids=doc_ids)
        return [{"type": "text", "text": text}], is_error
    except Exception as exc:  # tools never raise into the agent loop
        payload, is_error = tools._failure(
            f"view_pages failed: {exc}", None,
            {"summary": "Unexpected error while running the tool", "options": ["Try the request again"]},
            "INTERNAL_ERROR")
    blocks: list = [{"type": "text", "text": tools._dumps(payload)}]
    for label, image in pictures:
        blocks += [{"type": "text", "text": label},
                   {"type": "image", "data": base64.b64encode(image.data).decode(),
                    "mimeType": image.media_type}]
    return blocks, is_error


IMPLEMENTATIONS = {"get_folder_structure": get_folder_structure,
                   "search_documents": search_documents, "search_pages": search_pages,
                   "view_pages": view_pages}
