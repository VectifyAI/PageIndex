"""The tools that read a library: a PageDB collection of PDFs, whoever keeps it.

Local mode keeps one beside its document store (see local_pages); another program
may keep its own, with folders. A document is addressed by its ``path`` in the
library, folders and name, as on the cloud's MCP server. The tools only read, and
need no LLM: search is by words, and an outline is one stored with the document.

``agent_tools`` is the other set of local tools, which a chat in this process calls
on a PageIndexClient, by ``doc_name``.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Callable

from .agent_tools import (_MAX_PAGES_VIEWED, _PICTURE_NOT_SEEN_NOTE, _VIEW_PAGES,
                          _format_page_spec, _picture_option)
from .errors import PageIndexAPIError
from .local_pages import draw

_MAX_PAGES = 20
_MAX_QUESTIONS = 5
_HITS_PER_QUESTION = 5
#: The stage in which a program that builds outlines records how far it is.
_OUTLINE_STAGE = "outline"

_DOCUMENT_PATH = {
    "type": "string",
    "description": "The document's path in the library, such as "
                   "`Research/2024/Q3 Report.pdf`.",
}


def _questions(document: str) -> dict[str, Any]:
    return {
        "type": "array",
        "items": {"type": "string"},
        "description": "What the user wants to know, one question each, at most "
                       f"{_MAX_QUESTIONS}. Use the words the {document} would use: "
                       "names, terms, figures.",
    }


def _tool(name: str, description: str, required: "tuple[str, ...]",
          **properties: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": name,
        "description": description,
        "inputSchema": {"type": "object", "properties": properties,
                        "required": list(required)},
        "annotations": {"readOnlyHint": True, "openWorldHint": False},
    }


#: The tools as MCP's tools/list gives them. Reading them needs no library.
TOOLS: "list[dict[str, Any]]" = [
    _tool(
        "browse_documents",
        "List a folder of the user's local PDF library: its subfolders and its "
        "documents, newest first. Start here to see what the library holds. Each "
        "document has its `path`, its page count and its status; only a `ready` "
        "document can be read. With `recursive`, list every document under the "
        "folder instead.",
        (),
        path={"type": "string",
              "description": "The folder to list, such as `Research/2024`. Leave it "
                             "out for the top of the library."},
        recursive={"type": "boolean",
                   "description": "List every document under the folder, in its "
                                  "subfolders too, instead of one level."},
    ),
    _tool(
        "search_documents",
        "Find the documents in the user's local PDF library likely to answer "
        "questions, by the words of their pages. It matches words and their forms "
        "(`cost` finds `costs`), not meaning, so ask with the words a document would "
        "use. Each document comes with its best-matching pages: read them with "
        "get_page_content, or search inside one document with search_pages. "
        "Documents not yet processed are not searched.",
        ("questions",),
        questions=_questions("documents"),
        path={"type": "string",
              "description": "The folder to search in, such as `Research/2024`. "
                             "Leave it out for the whole library."},
    ),
    _tool(
        "search_pages",
        "Find the pages of one document that answer questions, by their words: the "
        "page numbers, best first, each with the passage that matched. It matches "
        "words and their forms, not meaning, so ask with the words the document "
        "would use. Read the pages with get_page_content before you answer from them.",
        ("path", "questions"),
        path=_DOCUMENT_PATH, questions=_questions("document"),
    ),
    _tool(
        "get_document",
        "A document's details: its path, page count, processing status and, if "
        "processing failed, why. Once it is ready, `outline_status` says whether "
        "get_document_structure has an outline to give: `ready`, `building` or "
        "`none`.",
        ("path",),
        path=_DOCUMENT_PATH,
    ),
    _tool(
        "get_document_structure",
        "A document's outline: its sections and the pages they start on. Read it "
        "before the pages, to find which pages answer the question. A document "
        "without an outline answers with an empty `structure`.",
        ("path",),
        path=_DOCUMENT_PATH,
    ),
    _tool(
        "get_page_content",
        f"The text of some pages of a document, at most {_MAX_PAGES} pages a call. "
        "A page that is a picture (a scan or a chart, whose text may be incomplete) "
        f"comes with its picture, at most {_MAX_PAGES_VIEWED} pictures a call: the "
        "answer names any further picture pages for view_pages. Cite what you use by "
        "the document's path and the page number.",
        ("path", "pages"),
        path=_DOCUMENT_PATH,
        pages={"type": "string",
               "description": "Pages to read, from 1: `5`, `3-7` or `1,4,9-10`. At "
                              f"most {_MAX_PAGES} pages."},
    ),
    _tool(
        "view_pages", _VIEW_PAGES["description"], ("path", "pages"),
        path=_DOCUMENT_PATH,
        **{name: _VIEW_PAGES["schema"]["properties"][name] for name in ("pages", "box")},
    ),
]
_SCHEMAS = {tool["name"]: tool["inputSchema"] for tool in TOOLS}


class ToolError(Exception):
    """A mistake or a state the model is told of, with a code to act on."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


class Library:
    """A library to call the tools on. One instance can serve many threads."""

    def __init__(self, collection):
        self._documents = collection

    @classmethod
    def open(cls, path: "str | Path") -> "Library":
        """The library in a collection's folder, which must be there: a mistyped
        path is an error, never a new, empty library."""
        folder = Path(path).expanduser().absolute()
        if not (folder / "collection.db").is_file():
            raise PageIndexAPIError(f"No library at {folder}")
        try:
            import pagedb
        except ImportError as e:
            raise PageIndexAPIError(
                'Reading a library needs PageDB: pip install "pageindex[pagedb]"') from e
        try:
            return cls(pagedb.PageDB(folder.parent).get_collection(folder.name))
        except (pagedb.PageDBError, ValueError) as e:
            raise PageIndexAPIError(f"Cannot open the library at {folder}: {e}") from e

    def call(self, name: str, arguments: "dict[str, Any] | None") -> "tuple[list, bool]":
        """A tool's answer as MCP content blocks, JSON first and then any pictures,
        and whether it is an error. Never raises."""
        answer, is_error = self._answer(name, arguments)
        pictures = answer.pop("_pictures", [])
        text = json.dumps(answer, ensure_ascii=False)
        return [{"type": "text", "text": text}, *pictures], is_error

    def _answer(self, name: str, arguments: "dict[str, Any] | None") -> "tuple[dict, bool]":
        import pagedb
        try:
            tool: "Callable[..., dict] | None" = (
                getattr(self, f"_{name}") if name in _SCHEMAS else None)
            if tool is None:
                raise ToolError("INVALID_INPUT", f"There is no tool named {name}")
            return tool(**_checked(_SCHEMAS[name], arguments or {})), False
        except ToolError as e:
            code, message = e.code, str(e)
        except pagedb.NotFoundError as e:
            # Deleted or moved between two reads.
            code, message = "NOT_FOUND", str(e)
        except pagedb.NotReadyError as e:
            code, message = "NOT_READY", str(e)
        except ValueError as e:
            code, message = "INVALID_INPUT", str(e)
        except Exception as e:
            code, message = "INTERNAL_ERROR", str(e) or type(e).__name__
        return {"error": message, "error_code": code}, True

    # ── the tools, each named as in TOOLS ──

    def _browse_documents(self, path: str = "", recursive: bool = False) -> dict:
        folder = self._folder(path)
        found = self._documents.list_documents(folder=folder, recursive=recursive)
        # PageDB lists the oldest first.
        documents = [_listed(document) for document in reversed(found)]
        if recursive:
            return {"path": folder, "documents": documents}
        folders = [f"{folder}/{name}" if folder else name
                   for name in self._documents.list_folders(folder)]
        result = {"path": folder, "folders": folders, "documents": documents}
        if not (folder or folders or documents):
            result["next_steps"] = "The library is empty: the user has added no PDF yet."
        return result

    def _search_documents(self, questions: "list[str]", path: str = "") -> dict:
        questions, folder = _asked(questions), self._folder(path)
        results = [{
            "question": question,
            "documents": [
                {"path": hit.document.path, "page_count": hit.document.page_count,
                 "pages": hit.pages}
                for hit in self._documents.search_documents(
                    question, folder=folder, limit=_HITS_PER_QUESTION)],
        } for question in questions]
        result: dict = {"results": results}
        if not any(one["documents"] for one in results):
            result["next_steps"] = (
                "No page has these words. Try the words a document would use, or list "
                "the library with browse_documents.")
        return result

    def _search_pages(self, path: str, questions: "list[str]") -> dict:
        questions, document = _asked(questions), self._readable(path)
        results = [{
            "question": question,
            "pages": [{"page": hit.page_number, "passage": _plain(hit.snippet)}
                      for hit in document.search_pages(
                          question, limit=_HITS_PER_QUESTION)],
        } for question in questions]
        result = {"path": document.path, "results": results}
        if not any(one["pages"] for one in results):
            result["next_steps"] = (
                "No page of this document has these words. Try the words it would "
                "use, or read its outline with get_document_structure.")
        return result

    def _get_document(self, path: str) -> dict:
        document = self._document(path)
        result = {"path": document.path, "name": document.filename,
                  "page_count": document.page_count, "status": document.status,
                  "added_at": document.created_at, "updated_at": document.updated_at}
        if document.error:
            result["error"] = document.error
        if document.status == "ready":
            result["outline_status"] = _outline_status(document)
        else:
            result["next_steps"] = _not_ready(document.status)
        return result

    def _get_document_structure(self, path: str) -> dict:
        document = self._readable(path)
        outline = _outline(document)
        result = {"path": document.path, "page_count": document.page_count,
                  "structure": outline}
        if not outline:
            result["next_steps"] = (
                "The outline is being built. Call this again in a few seconds, or find "
                "pages now with search_pages."
                if _outline_status(document) == "building" else
                "This document has no outline. Find its pages with search_pages.")
        return result

    def _get_page_content(self, path: str, pages: str) -> dict:
        document = self._readable(path)
        numbers = _page_numbers(pages, document.page_count, _MAX_PAGES)
        result = _texts(document, numbers)
        pictured = [page.number for page in document.get_page(numbers)
                    if page.read_as == "image"]
        if not pictured:
            return result
        attached, unattached = pictured[:_MAX_PAGES_VIEWED], pictured[_MAX_PAGES_VIEWED:]
        for page in result["pages"]:
            if page["page"] in unattached:
                page["note"] = _PICTURE_NOT_SEEN_NOTE
        return {**result, "picture_pages": _format_page_spec(pictured),
                "next_steps": _picture_option(pictured, attached, unattached),
                "_pictures": [block for page in attached
                              for block in draw(document, document.path, page)]}

    def _view_pages(self, path: str, pages: str, box: "dict | None" = None) -> dict:
        document = self._readable(path)
        numbers = _page_numbers(pages, document.page_count, _MAX_PAGES_VIEWED)
        if box is None:
            return {**_texts(document, numbers), "_pictures": [
                block for page in numbers for block in draw(document, document.path, page)]}
        if len(numbers) != 1:
            raise ToolError("INVALID_INPUT",
                            "A `box` is part of one page, so `pages` must name one page")
        return {"path": document.path, "page_count": document.page_count,
                "page": numbers[0], "box": box,
                "_pictures": draw(document, document.path, numbers[0], _region(box))}

    # ── what they address ──

    def _folder(self, path: str) -> str:
        """The folder's path, once it is there: PageDB lists one that is not as empty."""
        folder = path.strip("/")
        parent, _, name = folder.rpartition("/")
        if folder and name not in self._documents.list_folders(parent):
            raise ToolError("NOT_FOUND", f"No folder at {folder}. List the library with "
                                         "browse_documents to see the folders.")
        return folder

    def _document(self, path: str):
        import pagedb
        path = path.strip("/")
        try:
            return self._documents.get_document_at(path)
        except pagedb.NotFoundError:
            raise ToolError("NOT_FOUND", f"No document at {path}. List the folder with "
                                         "browse_documents to see the paths.") from None

    def _readable(self, path: str):
        document = self._document(path)
        if document.status != "ready":
            raise ToolError("NOT_READY", f"{document.path} cannot be read yet. "
                                         f"{_not_ready(document.status)}")
        return document


_KINDS = {"string": (str, "string"), "boolean": (bool, "boolean"),
          "object": (dict, "object"), "array": (list, "list of strings")}


def _is(value: Any, spec: dict[str, Any]) -> bool:
    if spec["type"] == "array":
        return isinstance(value, list) and all(_is(v, spec["items"]) for v in value)
    return isinstance(value, _KINDS[spec["type"]][0])


def _checked(schema: dict[str, Any], arguments: dict[str, Any]) -> dict[str, Any]:
    """The arguments the tool takes. A null is one left out; one it does not know is
    passed over."""
    given = {name: arguments[name] for name in schema["properties"]
             if arguments.get(name) is not None}
    for name in schema["required"]:
        if name not in given:
            raise ToolError("INVALID_INPUT", f"`{name}` is missing")
    for name, value in given.items():
        spec = schema["properties"][name]
        if not _is(value, spec):
            raise ToolError("INVALID_INPUT",
                            f"`{name}` must be of type {_KINDS[spec['type']][1]}")
    return given


def _asked(questions: "list[str]") -> "list[str]":
    asked = [question.strip() for question in questions if question.strip()]
    if not 1 <= len(asked) <= _MAX_QUESTIONS:
        raise ToolError("INVALID_INPUT", f"Give from 1 to {_MAX_QUESTIONS} questions")
    return asked


def _page_numbers(spec: str, page_count: int, most: int) -> "list[int]":
    """``"1,3-5"`` as [1, 3, 4, 5], each page once and in order."""
    pages: "set[int]" = set()
    for part in filter(None, (part.strip() for part in spec.split(","))):
        match = re.fullmatch(r"([0-9]{1,9})(?:\s*-\s*([0-9]{1,9}))?", part)
        if match is None:
            raise ToolError("INVALID_INPUT", f"`{part}` is not a page or a range of pages")
        first, last = int(match[1]), int(match[2] or match[1])
        if not 1 <= first <= last:
            raise ToolError("INVALID_INPUT",
                            f"`{part}` is not a range of pages counted from 1")
        if last > page_count:
            raise ToolError("INVALID_INPUT", f"The document has {page_count} pages; "
                                             f"`{part}` goes past them")
        pages.update(range(first, last + 1))
        if len(pages) > most:
            raise ToolError("INVALID_INPUT", f"At most {most} pages a call")
    if not pages:
        raise ToolError("INVALID_INPUT", "No pages given")
    return sorted(pages)


def _region(box: dict) -> "tuple[float, ...]":
    sides = [box.get(side) for side in ("x0", "y0", "x1", "y1")]
    if all(isinstance(side, (int, float)) for side in sides):
        x0, y0, x1, y1 = sides
        if 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1:
            return tuple(map(float, sides))
    raise ToolError("INVALID_INPUT", "`box` takes fractions of the page, with x0 < x1 "
                                     "and y0 < y1")


def _texts(document, numbers: "list[int]") -> dict:
    return {"path": document.path, "page_count": document.page_count,
            "pages": [{"page": page.number, "text": page.text or ""}
                      for page in document.get_page(numbers)]}


def _listed(document) -> dict:
    item = {"path": document.path, "page_count": document.page_count,
            "status": document.status}
    if document.error:
        item["error"] = document.error
    return item


def _outline(document) -> str:
    outline = document.get_outline("text") or ""
    return outline if outline.strip() else ""


def _outline_status(document) -> str:
    if _outline(document):
        return "ready"
    building = any(stage["name"] == _OUTLINE_STAGE
                   and stage["status"] in ("pending", "running")
                   for stage in document.get_stages())
    return "building" if building else "none"


def _not_ready(status: str) -> str:
    if status == "failed":
        return "Processing it failed: get_document says why."
    return "It is being processed; check again with get_document in a few seconds."


def _plain(snippet: str) -> str:
    """A snippet without the marks around the words found."""
    import pagedb
    return snippet.replace(pagedb.MATCH_START, "").replace(pagedb.MATCH_END, "")
