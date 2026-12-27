"""Local implementation of the PageIndex SDK surface."""
from __future__ import annotations

import base64
import json
import multiprocessing
import operator
import os
import re
import unicodedata
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Iterable, Sequence

# utils, which loads the LLM libraries, is imported where it is used: reading a
# library (`pageindex mcp`) takes none of them.
from .errors import PageIndexAPIError
from .local_search import passages
from .local_store import DocStore, open_store
from .naming import sanitize_filename, truncate_filename, validate_folder_name


_SURROGATES = re.compile("[\ud800-\udfff]")

# The most page_image() and zoom_in() draw a page, or a part of one, at.
_LARGE = {"dpi": 600, "max_side": 1568}

# What Relevance Search judges: a page's text up to here, and a document by its
# first pages'.
_JUDGED_PAGE_CHARACTERS = 20_000
_JUDGED_DOCUMENT_CHARACTERS = 8_000
_JUDGED_DOCUMENT_PAGES = 50


def _scrub_surrogates(text: str) -> str:
    """Lone surrogates (surrogateescape'd names, PyPDF2's surrogatepass
    decodes) cannot encode to UTF-8; replace with U+FFFD."""
    return _SURROGATES.sub("\ufffd", text)


def _pages_listed(node) -> int:
    """How many pages a PDF's tree of pages has, those PyPDF2 leaves out too."""
    kids = node.get("/Kids")
    return 1 if kids is None else sum(_pages_listed(kid.get_object()) for kid in kids)


def _now_iso() -> str:
    """Naive UTC, millisecond precision."""
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    return now.replace(microsecond=now.microsecond // 1000 * 1000).isoformat()


def search_api(api_key: str | None, base_url: str):
    """The API that Relevance Search asks, given the key for it."""
    if api_key is None:
        return None
    from .cloud_api import CloudAPI
    return CloudAPI(SimpleNamespace(api_key=api_key, BASE_URL=base_url))


class LocalAPI:
    """Backs PageIndexClient's local mode. One instance per client. A folder's id is
    its path, and the documents are in ``store``, by default the one that
    ``storage_path`` has. ``search_api``, a CloudAPI, is for Relevance Search; without one
    it is Keyword Search."""

    def __init__(self, storage_path: str, summary_model: str | None = None,
                 index_backend: dict | None = None,
                 summary_max_words: int | None = None,
                 summary_concurrency: int | None = None,
                 use_embedded_toc: bool = True,
                 optimize: str = "full",
                 summary_reasoning_effort: str | None = None,
                 store=None, search_api=None):
        self._store = store or open_store(storage_path)
        self._search_api = search_api
        self._summary_model = summary_model
        self._index_backend = index_backend
        self._summary_max_words = summary_max_words
        self._summary_reasoning_effort = summary_reasoning_effort
        self._summary_concurrency = summary_concurrency
        self._use_embedded_toc = use_embedded_toc
        self._optimize = optimize

    def _with_backend(self, usage, models, func, *args):
        """Scope the indexing lane's connection overrides and the `usage`
        tally around one operation — runs inside whatever thread
        run_off_loop picked. A reasoning effort among the overrides goes to
        each of `models`, the ones the operation calls, as chosen_effort
        carries it to that one, or fails first."""
        from .integrations.claude_agent_sdk import is_claude_code
        from .utils import _llm_backend, _llm_effort, _llm_usage, chosen_effort
        backend = self._index_backend
        effort = (backend or {}).get("reasoning_effort")
        token = _llm_backend.set(backend)  # chosen_effort reads it
        usage_token = _llm_usage.set(usage)
        effort_token = None
        try:
            effort_token = _llm_effort.set({
                model: chosen_effort(model, effort, name='index_backend["reasoning_effort"]')
                for model in dict.fromkeys(models)
                if effort and model and not is_claude_code(model)})
            return func(*args)
        finally:
            if effort_token is not None:
                _llm_effort.reset(effort_token)
            _llm_usage.reset(usage_token)
            _llm_backend.reset(token)

    # ── indexing ──

    def submit_document(
        self,
        file_path: str,
        mode: str | None = None,
        beta_headers: list[str] | None = None,
        folder_id: str | None = None,
        metadata: dict | None = None,
        collection_id: str | None = None,
        outline_structure: str | None = None,
        tier: str | None = None,
        path: str | None = None,
        cloud_outline: Callable[[str], dict] | None = None,
    ) -> dict[str, Any]:
        """``cloud_outline`` makes the outline in the cloud, given the PDF's path."""
        if getattr(multiprocessing.current_process(), "_inheriting", False):
            raise PageIndexAPIError(
                "Failed to submit document: called again while a spawned worker "
                "process was importing your script. Put your top-level code under "
                "if __name__ == '__main__': so worker processes do not re-run it."
            )
        if beta_headers is not None:
            raise PageIndexAPIError(
                "Failed to submit document: beta_headers is not supported in local mode."
            )
        folder = self._folder_path(folder_id, "Failed to submit document")
        if collection_id is not None and folder_id is not None:
            raise PageIndexAPIError(
                "Failed to submit document: collection_id cannot be combined with "
                "folder_id.", status_code=400)
        if path is not None:
            path = _place_named(path, "Failed to submit document")
        for name, value in (("outline_structure", outline_structure), ("tier", tier)):
            if value is not None:
                raise PageIndexAPIError(
                    f"Failed to submit document: {name} is for an outline made in the "
                    'cloud: pass outline="cloud" too.'
                )
        if metadata is not None:
            _check_metadata(metadata, "Failed to submit document")
        if mode not in (None, "flash"):
            raise PageIndexAPIError(
                f"Failed to submit document: a local document has no mode {mode!r}. "
                "Leave mode out for Flash, or pass outline=\"cloud\" to have the "
                "PageIndex API make the outline."
            )
        if cloud_outline is not None:
            if mode is not None:
                raise PageIndexAPIError(
                    f"Failed to submit document: mode={mode!r} makes the outline on this "
                    'machine, and outline="cloud" in the cloud. Drop mode, or pass '
                    'outline="local".')
            mode = "cloud"
        if mode is None:
            mode = "flash"
        file_path = os.path.abspath(os.path.expanduser(str(file_path)))
        if not os.path.isfile(file_path):
            raise FileNotFoundError(f"No such file: {file_path}")
        doc_name = sanitize_filename(os.path.basename(file_path))
        if not doc_name.lower().endswith(".pdf"):
            raise PageIndexAPIError(
                "Failed to submit document: only PDF files are supported in local mode."
            )

        try:
            page_texts = self._extract_page_texts(file_path)
        except PageIndexAPIError:
            raise
        except Exception as e:
            raise PageIndexAPIError(
                f"Failed to submit document: could not read PDF: {e}"
            ) from e
        if not any(text.strip() for text in page_texts):
            raise PageIndexAPIError(
                "Failed to submit document: the PDF has no text. All pages are "
                "blank or scans, and scans need PageIndex Cloud."
            )
        self._check_fields(metadata, folder, collection_id, "Failed to submit document")
        if collection_id is None:
            self._unique_doc_name(doc_name)
        else:
            self._place(collection_id, path, doc_name)

        doc_id = "pi-" + uuid.uuid4().hex
        try:
            return self._index(doc_id, file_path, doc_name, page_texts, mode,
                               folder_id, metadata, collection_id, path, cloud_outline)
        except BaseException:
            self._store.delete_document(doc_id)
            raise

    def _index(self, doc_id: str, file_path: str, doc_name: str,
               page_texts: list[str], mode: str, folder_id: str | None,
               metadata: dict | None, collection_id: str | None,
               path: str | None,
               cloud_outline: Callable[[str], dict] | None) -> dict[str, Any]:
        from .utils import remove_fields
        try:
            # Before the model calls: a PDF the store cannot keep costs none.
            stored_texts = self._store.add_pdf(doc_id, file_path)
        except Exception as e:
            raise PageIndexAPIError(
                f"Failed to submit document: could not keep the PDF: {e}") from e
        if stored_texts is not None and len(stored_texts) != len(page_texts):
            raise PageIndexAPIError(
                f"Failed to submit document: PageDB reads {len(stored_texts)} "
                f"pages in the PDF where PyPDF2 reads {len(page_texts)}.")

        usage = _usage()
        structure, description, job = self._outlined(
            "Failed to submit document", file_path, stored_texts or page_texts, usage,
            cloud_outline)

        pages = [{"page_index": i + 1, "markdown": text}
                 for i, text in enumerate(stored_texts or page_texts)]
        # Check-then-write under the store lock; the early pre-checks in
        # submit_document are advisory only.
        with self._store.lock():
            try:  # its folder may have been moved meanwhile
                folder = self._folder_path(folder_id, "")
            except PageIndexAPIError:  # or deleted
                folder = ""
            self._check_fields(
                metadata, folder, collection_id, "Failed to submit document")
            placed = {}
            if collection_id is None:
                doc_name = self._unique_doc_name(doc_name)
            else:
                path = self._place(collection_id, path, doc_name)
                doc_name = path.rpartition("/")[2]
                placed = {"path": path}
            meta = {
                "id": doc_id,
                "name": doc_name,
                "description": description,
                "status": "completed",
                "createdAt": _now_iso(),
                "pageNum": len(page_texts),
                "folderId": folder or None,
                "collectionId": collection_id,
                "metadata": metadata,
                "mode": mode,
                **{key: job[key] for key in ("tier", "outline_structure") if job},
                **placed,
            }
            self._store.save_document(
                doc_id, meta, remove_fields(structure, fields=["text"]), pages)
        return {"doc_id": doc_id, "name": meta["name"], "usage": usage}

    def _outlined(self, prefix: str, file_path: str, page_texts: list[str], usage: dict,
                  cloud_outline: Callable[[str], dict] | None,
                  ) -> tuple[list, str | None, dict[str, Any]]:
        """The PDF's tree, its description, and the cloud's job when it made them, or
        {}."""
        from .flash.embedded_toc import bookmarks_to_structure
        from .utils import LLMRetriesExhausted, run_off_loop
        outline, job = [], {}
        try:
            if cloud_outline is not None:
                job = cloud_outline(file_path)
                outline = [{"page_texts": page_texts, "structure": bookmarks_to_structure(
                    [{"level": 1, **heading} for heading in job["result"]["outline"]],
                    len(page_texts))}]
            structure, description = run_off_loop(
                self._with_backend, usage, (self._summary_model,),
                self._index_flash, file_path, *outline)
        except PageIndexAPIError:
            raise
        except LLMRetriesExhausted as e:
            # with a status its message names the cause; the chain stays on __context__
            raise PageIndexAPIError(f"{prefix}: {e}") from (
                None if e.status_code else e)
        except Exception as e:
            raise PageIndexAPIError(f"{prefix}: {e}") from e
        self._check_page_bounds(structure, len(page_texts), prefix)
        return structure, description, job

    def build_outline(self, doc_id: str,
                      cloud_outline: Callable[[str], dict]) -> dict[str, Any]:
        """Replaces the document's outline with the one ``cloud_outline`` makes, whose
        job is returned."""
        from .utils import remove_fields
        prefix = "Failed to build outline"
        meta = self._require_doc(doc_id, prefix)
        if meta["status"] != "completed":
            raise PageIndexAPIError(
                f"{prefix}: the document is {meta['status']}.", status_code=409)
        pages = self._require_pages(doc_id, prefix)
        structure, description, job = self._outlined(
            prefix, str(self._store.pdf(doc_id)), [page["markdown"] for page in pages],
            _usage(), cloud_outline)
        with self._store.lock():
            # As it is now: it may have been moved, or deleted, meanwhile.
            meta = self._require_doc(doc_id, prefix)
            self._store.save_document(doc_id, {
                **meta, "description": description or meta.get("description"),
                "mode": "cloud", "tier": job["tier"],
                "outline_structure": job["outline_structure"],
            }, remove_fields(structure, fields=["text"]), pages)
        return job

    def _place(self, collection_id: str, path: str | None, name: str,
               prefix: str = "Failed to submit document", moved: str | None = None) -> str:
        """The path a file takes in a collection. The last part of it is its file name,
        numbered when taken, unless ``path`` has it: ``path`` may be a folder, ending in
        "/", or None. Refused is a path a document is at, and one that is a folder where
        a document is or a document where a folder is. ``moved`` is the ID of a document
        that is moved: where it is now is free."""
        documents = self._documents_in(collection_id)
        paths = {_path(meta) for meta in documents if meta["id"] != moved}
        if path is None or path.endswith("/"):
            folder = (path or "").lstrip("/")
            taken = {other[len(folder):].partition("/")[0] for other in paths
                     if other.startswith(folder)}
            if path is None:
                return self._unique_doc_name(name, taken, prefix, moved)
            path = folder + self._numbered(name, taken, prefix)
        if path in paths:
            raise PageIndexAPIError(
                f"{prefix}: {path!r} is already a document in this collection.",
                status_code=409)
        if any(other.startswith(f"{path}/") for other in paths):
            raise PageIndexAPIError(
                f"{prefix}: {path!r} is a folder in this collection.", status_code=409)
        for other in map(_path, documents):
            if path.startswith(f"{other}/"):
                raise PageIndexAPIError(
                    f"{prefix}: {other!r} is a document in this collection, so it "
                    "cannot hold one.", status_code=409)
        return path

    def _unique_doc_name(self, name: str, others: Iterable[str] = (),
                         prefix: str = "Failed to submit document",
                         moved: str | None = None) -> str:
        """Mirror the cloud upload: a name the library has is numbered. ``others``
        are the names it cannot have either: those at the top of its collection."""
        return self._numbered(name, {
            meta.get("name") for meta in self._store.list_metas()
            if meta["id"] != moved}.union(others), prefix)

    @staticmethod
    def _numbered(name: str, taken: "set[str]", prefix: str) -> str:
        """``name``, with _1.._99 appended when taken; beyond that it is refused."""
        if name not in taken:
            return name
        for num in range(1, 100):
            candidate = truncate_filename(name, suffix=f"_{num}")
            if candidate not in taken:
                return candidate
        raise PageIndexAPIError(
            f"{prefix}: Too many files with similar names. "
            "Please use a different file name."
        )

    @staticmethod
    def _check_page_bounds(structure: list, page_count: int, prefix: str) -> None:
        """The tree (pdfium) and stored pages (PyPDF2) come from different
        parsers; a span outside 1..page_count IndexErrors every later read."""
        stack = list(structure)
        while stack:
            node = stack.pop()
            start, end = node.get("start_index"), node.get("end_index")
            if (start is not None and end is not None
                    and not (1 <= start and end <= page_count)):
                raise PageIndexAPIError(
                    f"{prefix}: the extracted structure "
                    f"references pages {start}-{end} outside the PDF's "
                    f"{page_count} readable pages."
                )
            stack.extend(node.get("nodes") or [])

    @staticmethod
    def _extract_page_texts(file_path: str) -> list[str]:
        import PyPDF2
        with open(file_path, "rb") as f:
            reader = PyPDF2.PdfReader(f)
            read = len(reader.pages)
            listed = _pages_listed(reader.trailer["/Root"]["/Pages"])
            if read != listed:  # the pages after one left out would be numbered wrong
                raise PageIndexAPIError(
                    f"Failed to submit document: only {read} of the {listed} pages "
                    "the PDF lists can be read.")
            # PyPDF2 decodes broken ToUnicode maps with surrogatepass; lone
            # surrogates would crash every utf-8 JSON save downstream.
            return [_scrub_surrogates(page.extract_text() or "")
                    for page in reader.pages]

    def _index_flash(self, file_path: str,
                     outline: dict | None = None) -> tuple[list, str | None]:
        """Flash's headings at one level, or the ``outline`` given as it is, with
        its summaries."""
        from .flash import page_index_flash
        from .flash.api import flash_rejection_reason
        from .utils import (create_clean_structure_for_description,
                            generate_doc_description, write_node_id)
        result = page_index_flash(file_path, summary=self._summary_model is not None,
                                  summary_model=self._summary_model,
                                  optimize=False if outline or self._optimize == "off"
                                  else self._optimize,
                                  optimize_model=self._summary_model,
                                  summary_concurrency=self._summary_concurrency,
                                  summary_max_words=self._summary_max_words,
                                  summary_reasoning_effort=self._summary_reasoning_effort,
                                  use_embedded_toc=self._use_embedded_toc,
                                  outline=outline, flat=outline is None)
        structure = result.get("structure", [])
        reason = flash_rejection_reason(result) if outline is None else None
        if reason:
            raise PageIndexAPIError(f"Failed to submit document: {reason}")
        write_node_id(structure)
        if self._summary_model is None or not structure:
            return structure, None
        description = generate_doc_description(
            create_clean_structure_for_description(structure, top_level_only=True),
            model=self._summary_model,
        )
        return structure, description

    # ── tree / ocr ──

    def _load_tree_with_text(self, doc_id: str, error_prefix: str) -> list:
        """Each node's own text (see utils.own_pages)."""
        from .utils import add_node_text
        structure = self._require_data(
            self._store.get_tree(doc_id), error_prefix)
        pages = self._require_pages(doc_id, error_prefix)
        pdf_pages = [(p.get("markdown", ""), 0) for p in pages]
        add_node_text(structure, pdf_pages)
        return structure

    def get_tree(self, doc_id: str, node_summary: bool = False,
                 include_text: bool = True) -> dict[str, Any]:
        meta = self._require_doc(doc_id, "Failed to get tree result")
        if include_text:
            structure = self._load_tree_with_text(doc_id, "Failed to get tree result")
        else:
            structure = self._require_data(
                self._store.get_tree(doc_id), "Failed to get tree result")
        result = [_format_tree_node(node, node_summary) for node in structure]
        return self._completed_envelope(doc_id, result, meta)

    def get_outline(self, doc_id: str, format: str = "json") -> dict[str, Any]:
        """The document's tree as an outline, in the cloud's shape: as the cloud made
        it, or flat unless a heading has one below it."""
        from .utils import outline_headings, outline_text
        meta = self._require_doc(doc_id, "Failed to get outline")
        outline = list(outline_headings(self._require_data(
            self._store.get_tree(doc_id), "Failed to get outline")))
        structure = meta.get("outline_structure") or (
            "hierarchical" if any(h["level"] > 1 for h in outline) else "flat")
        flat = structure == "flat"
        if flat:
            outline = [{"title": h["title"], "page": h["page"]} for h in outline]
        return {
            "doc_id": doc_id,
            "status": "completed",
            "index_status": "completed",
            "outline_structure": structure,
            "tier": meta.get("tier"),
            "result": {
                "pages": meta.get("pageNum"),
                "outline": (outline_text(outline, flat)
                            if format == "text" else outline),
            },
        }

    def get_ocr(self, doc_id: str, format: str = "page") -> dict[str, Any]:
        if format not in ["page", "node", "raw"]:
            raise ValueError("Format parameter must be 'page', 'node', or 'raw'")
        meta = self._require_doc(doc_id, "Failed to get OCR result")
        if format == "node":
            result: Any = []
            def _walk(nodes, level):
                for node in nodes:
                    result.append({
                        "title": node.get("title", ""),
                        "level": level,
                        "page_index": node.get("start_index"),
                        "text": node.get("text", ""),
                    })
                    _walk(node.get("nodes") or [], level + 1)
            _walk(self._load_tree_with_text(doc_id,
                                           "Failed to get OCR result"), 1)
        else:
            pages = self._require_pages(doc_id, "Failed to get OCR result")
            if format == "page":
                result = pages
            else:  # raw
                result = "\n\n".join(p.get("markdown", "") for p in pages)
        return self._completed_envelope(doc_id, result, meta)

    @staticmethod
    def _require_data(data, error_prefix: str):
        if data is None:
            raise PageIndexAPIError(f"{error_prefix}: stored document data is unreadable.")
        return data

    def _require_pages(self, doc_id: str, error_prefix: str) -> list:
        pages = self._require_data(self._store.get_pages(doc_id), error_prefix)
        if not pages:
            raise PageIndexAPIError(
                f"{error_prefix}: stored document has no page content.")
        return pages

    def _completed_envelope(self, doc_id: str, result, meta: dict) -> dict[str, Any]:
        return {
            "doc_id": doc_id,
            "status": "completed",
            "retrieval_ready": True,
            "result": result,
            "metadata": meta.get("metadata"),
            "features": {},
        }

    # ── document management ──

    def _require_doc(self, doc_id: str, error_prefix: str) -> dict:
        meta = self._store.get_meta(doc_id)
        if meta is None:
            raise PageIndexAPIError(
                f"{error_prefix}: Document not found.", status_code=404)
        return meta

    def get_document(self, doc_id: str) -> dict[str, Any]:
        meta = self._store.get_meta(doc_id)
        if meta is None:
            raise PageIndexAPIError(
                "Failed to get document metadata: Document not found",
                status_code=404)
        return {**{key: meta.get(key) for key in
                   ("id", "name", "description", "status", "createdAt", "pageNum",
                    "collectionId", "metadata")},
                "folderId": self._folder_ids()(meta.get("folderId")),
                "path": _path(meta),
                **({"error": meta["error"]} if meta.get("error") else {})}

    def page_image(self, doc_id: str, page: int,
                   box: Sequence[float] | None = None) -> bytes:
        prefix = "Failed to get page image"
        pages = self._require_doc(doc_id, prefix)["pageNum"]
        if type(page) is not int or not 1 <= page <= pages:
            raise PageIndexAPIError(
                f"{prefix}: the document has pages 1 to {pages}, not {page!r}.")
        if box is not None:
            try:
                x0, y0, x1, y1 = box = tuple(map(float, box))
            except (TypeError, ValueError):
                x0 = y0 = x1 = y1 = 0.0
            if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
                raise PageIndexAPIError(
                    f"{prefix}: box takes 4 fractions of the page, x0 < x1 and y0 < y1.")
        try:
            return self._store.draw(doc_id, page, box, **_LARGE)[0]
        except Exception as e:
            raise PageIndexAPIError(f"{prefix}: {e}") from e

    def draw(self, doc_id: str, page: int, box=None) -> tuple[bytes, str]:
        """A page's picture for a model, and its media type: a whole page at the
        size the cloud's chat sees one, a part of it larger."""
        return self._store.draw(doc_id, page, box, **({} if box is None else _LARGE))

    def picture_pages(self, doc_id: str) -> list[int]:
        return self._store.picture_pages(doc_id)

    def outline_building(self, doc_id: str) -> bool:
        return self._store.outline_building(doc_id)

    def search(self, questions: list[str], doc_ids: list[str]) -> list:
        """Per question, the pages of these documents that have its words, best
        first, as (doc_id, page, score)."""
        return self._store.search(questions, doc_ids)

    def search_names(self, questions: list[str], doc_ids: list[str]) -> list:
        """Per question, those of these documents whose file names have its words,
        as {doc_id: score}."""
        return self._store.search_names(questions, doc_ids)

    @property
    def relevance_search(self) -> bool:
        """Whether a search is Relevance Search, which sends the API what it searches."""
        return self._search_api is not None

    def judge_pages(self, doc_id: str, questions: list[str],
                    first: int, last: int) -> tuple[dict[int, list[float]], list[int]]:
        """How likely each page from ``first`` to ``last`` is to help answer each
        question, and the pages that could not be judged."""
        from .local_relevance_search import scores
        pictured = set(self.picture_pages(doc_id))
        return scores(self._search_api, "page", "page", questions, (
            {"page": page["page_index"],
             "text": (page.get("markdown") or "")[:_JUDGED_PAGE_CHARACTERS],
             **self._picture(doc_id, page["page_index"], pictured)}
            for page in self._require_pages(doc_id, "Failed to search pages")
            if first <= page["page_index"] <= last))

    def judge_documents(self, documents: list[dict], questions: list[str],
                        ) -> tuple[dict[str, list[float]], list[str]]:
        """How likely each of these listed documents is to have what answers each
        question, by its name, metadata and first pages, and those that could not be
        judged."""
        from .local_relevance_search import scores

        def sent(document: dict) -> dict[str, Any]:
            pages = (self._store.get_pages(document["id"]) or [])[:_JUDGED_DOCUMENT_PAGES]
            texts = ((page.get("markdown") or "").strip() for page in pages)
            return {"id": document["id"], "name": document["name"],
                    "metadata": document.get("metadata"),
                    "text": "\n\n".join(filter(None, texts))[:_JUDGED_DOCUMENT_CHARACTERS],
                    **self._picture(document["id"], 1, self.picture_pages(document["id"]))}
        return scores(self._search_api, "document", "id", questions, map(sent, documents))

    def _picture(self, doc_id: str, page: int, pictured) -> dict[str, str]:
        """The page's picture to send, when it is one of ``pictured``."""
        return ({"image": base64.b64encode(self.draw(doc_id, page)[0]).decode()}
                if page in pictured else {})

    def beginning(self, doc_id: str) -> str:
        """The first page's text on one line, "" when it has none."""
        pages = self._store.get_pages(doc_id) or [{}]
        return " ".join((pages[0].get("markdown") or "").split())

    def passages(self, doc_id: str, question: str, pages: list[int]) -> dict[int, str]:
        """Where each of these pages has the question's words, by page number."""
        return passages(question, {
            page["page_index"]: page.get("markdown") or ""
            for page in self._store.get_pages(doc_id) if page["page_index"] in pages})

    def update_document(self, doc_id: str, metadata: dict | None = None,
                        folder_id: str | None = None, collection_id: str | None = None,
                        path: str | None = None) -> dict[str, Any]:
        """``path`` is a place in the collection ``collection_id`` names."""
        prefix = "Failed to update document"
        if collection_id is not None and folder_id is not None:
            raise PageIndexAPIError(
                f"{prefix}: collection_id cannot be combined with folder_id.",
                status_code=400)
        if path is not None:
            path = _place_named(path, prefix)
        changes: dict[str, Any] = {}
        with self._store.lock():
            meta = self._require_doc(doc_id, prefix)
            if folder_id is not None:
                changes["folderId"] = self._folder_path(folder_id, prefix) or None
                if meta.get("collectionId"):
                    changes.update(collectionId=None, path=None, name=self._unique_doc_name(
                        meta["name"], prefix=prefix, moved=doc_id))
            elif path is not None or collection_id not in (None, meta.get("collectionId")):
                self._require_collection(collection_id, prefix)
                path = self._place(collection_id, path, meta["name"], prefix, doc_id)
                changes.update(folderId=None, collectionId=collection_id, path=path,
                               name=path.rpartition("/")[2])
            if metadata is not None:
                _check_metadata(metadata, prefix)
                changes["metadata"] = {
                    key: value for key, value in
                    {**(meta.get("metadata") or {}), **metadata}.items()
                    if value is not None}
            meta = {**meta, **changes}
            self._check_fields(meta.get("metadata"), meta.get("folderId"),
                               meta.get("collectionId"), prefix)
            self._store.update_meta(doc_id, **changes)
        return {"doc_id": doc_id, "metadata": meta.get("metadata"),
                "folderId": self._folder_ids()(meta.get("folderId")),
                "collectionId": meta.get("collectionId"),
                "path": _path(meta)}

    def convert_to_pagedb(self, files_dir: str | None = None) -> dict[str, Any]:
        """``files_dir`` is a folder with the submitted files the library did not keep."""
        from . import pagedb_store
        prefix = "Failed to convert the library"
        if not isinstance(self._store, DocStore):
            return {"document_count": 0}
        if not pagedb_store.installed():
            raise PageIndexAPIError(f"{prefix}: PageDB is not installed: pip install pagedb")
        if files_dir is not None and not Path(files_dir).expanduser().is_dir():
            raise PageIndexAPIError(f"{prefix}: no folder at {files_dir}")
        with self._store.lock():
            store, metas = open_store(self._store._root), []
            if isinstance(store, DocStore):  # another process may have converted it
                metas = store.list_metas()
                given = [(sanitize_filename(path.name), path)
                         for path in sorted(Path(files_dir).expanduser().rglob("*"))
                         if path.suffix.lower() == ".pdf"] if files_dir is not None else []
                found = {meta["id"]: self._pdf_of(meta, given, prefix) for meta in metas}
                missing = [_path(meta) for meta in metas if found[meta["id"]] is None]
                if missing:
                    raise PageIndexAPIError(
                        f"{prefix}: PageDB keeps the PDFs, and the library does not have "
                        f"those of {len(missing)} of its documents, submitted before PDFs "
                        "were kept. Pass the folder they are in as files_dir=, under the names "
                        "and with the pages they were submitted with, or delete these "
                        f"documents first: {', '.join(missing[:20])}"
                        + (", …" if missing[20:] else ""))
                store = pagedb_store.convert(store, found)
            self._store = store
        return {"document_count": len(metas)}

    def _pdf_of(self, meta: dict, given: "list[tuple[str, Path]]",
                prefix: str) -> Path | None:
        """The document's PDF: the library's own, or the one of those given that has its
        name, numbered or not, and its pages."""
        try:
            return self._store.pdf(meta["id"])
        except PageIndexAPIError:
            pass  # submitted before PDFs were kept
        number = re.search(r"_\d{1,2}(?=\.pdf$)", meta["name"], re.IGNORECASE)
        pages = [page["markdown"] for page in self._require_pages(meta["id"], prefix)]
        for name, path in given:
            if meta["name"] in (name, number and truncate_filename(name, suffix=number[0])):
                try:
                    if self._extract_page_texts(str(path)) == pages:
                        return path
                except Exception:
                    continue  # one that cannot be read is not the one submitted
        return None

    def delete_document(self, doc_id: str) -> dict[str, Any]:
        if not self._store.delete_document(doc_id):
            raise PageIndexAPIError(
                "Failed to delete document: Document not found.", status_code=404)
        return {"message": "Document deleted successfully."}

    def list_documents(
        self,
        limit: int = 50,
        offset: int = 0,
        folder_id: str | None = None,
        name: str | None = None,
        recursive: bool = False,
        collection_id: str | None = None,
        metadata_filter: dict | None = None,
        path: str | None = None,
    ) -> dict[str, Any]:
        if limit < 1 or limit > 10000:
            raise ValueError("limit must be between 1 and 10000")
        if offset < 0:
            raise ValueError("offset must be non-negative")
        prefix = "Failed to list documents"
        folder = self._folder_path(folder_id, prefix)
        try:
            meets = _filter(metadata_filter) if metadata_filter not in (None, {}) else None
        except ValueError as e:
            raise PageIndexAPIError(f"{prefix}: {e}", status_code=400) from e
        metas = sorted(self._store.list_metas(), reverse=True,
                       key=lambda m: m.get("createdAt") or "")
        if collection_id is not None:
            if folder_id is not None:
                raise PageIndexAPIError(
                    f"{prefix}: collection_id cannot be combined with folder_id.",
                    status_code=400)
            self._require_collection(collection_id, prefix)
            metas = [m for m in metas if m.get("collectionId") == collection_id]
            if path is not None:  # the folder's documents, or the one document at it
                place = _collection_path(path, prefix)
                metas = [m for m in metas if _path(m) == place
                         or _in_folder(_path(m).rpartition("/")[0], place, recursive)]
        if name is not None:
            metas = [m for m in metas if m.get("name") == name]
        if folder_id is not None:
            metas = [m for m in metas if not m.get("collectionId")
                     and _in_folder(m.get("folderId"), folder, recursive)]
        if meets is not None:
            metas = [m for m in metas if meets(m.get("metadata") or {})]
        id_of = self._folder_ids()
        documents = [{
            "id": m.get("id"),
            "name": m.get("name"),
            "description": m.get("description"),
            "status": m.get("status"),
            "createdAt": m.get("createdAt"),
            "pageNum": m.get("pageNum", 0),
            "folderId": id_of(m.get("folderId")),
            "collectionId": m.get("collectionId"),
            "path": _path(m),
            "metadata": m.get("metadata"),
            "features": {},
            # Of a document whose processing, by another program, failed.
            **({"error": m["error"]} if m.get("error") else {}),
        } for m in metas[offset:offset + limit]]
        return {
            "documents": documents,
            "total": len(metas),
            "limit": limit,
            "offset": offset,
        }

    # ── folders ──

    def _folder_ids(self) -> Callable[[str | None], str | None]:
        """Gives a folder's ID for its path, None for the library root's. A folder that
        another program made has none kept: its path makes one."""
        details = self._store.folder_details()
        kept = {row.get("id") for row in details.values()}

        def id_of(path: str | None) -> str | None:
            if not path:
                return None
            made = details.get(path, {}).get("id")
            if made is None:
                made = path
                # Another's, when the folder that was at this path has been moved.
                while (made := "fld-" + uuid.uuid5(uuid.NAMESPACE_URL, made).hex) in kept:
                    pass
            return made
        return id_of

    def _folder_path(self, folder_id: str | None, error_prefix: str) -> str:
        """The folder's path, "" for the library root, once it is there."""
        if folder_id in (None, "", "root"):
            return ""
        id_of = self._folder_ids()
        for path in self._store.folders():
            if id_of(path) == folder_id:
                return path
        raise PageIndexAPIError(
            f"{error_prefix}: Folder not found: {folder_id!r}.", status_code=404)

    def create_folder(self, name: str, description: str | None = None,
                      parent_folder_id: str | None = None) -> dict[str, Any]:
        prefix = "Failed to create folder"
        with self._store.lock():
            path = self._folder_named(name, parent_folder_id, prefix)
            if path in self._store.folders():
                raise PageIndexAPIError(
                    f"{prefix}: {path!r} already exists.", status_code=400)
            self._store.create_folder(path)
            folder_id = "fld-" + uuid.uuid4().hex
            self._store.save_folder_details({
                **self._store.folder_details(),
                path: {"id": folder_id, "description": description}})
        return {"folder": next(folder for folder in self.list_folders()["folders"]
                               if folder["id"] == folder_id)}

    def _folder_named(self, name: str, parent_folder_id: str | None, prefix: str) -> str:
        """The path of a folder of that name in the parent folder."""
        try:
            name = validate_folder_name(name)
        except ValueError as e:
            raise PageIndexAPIError(f"{prefix}: {e}") from e
        path = "/".join(filter(None, (self._folder_path(parent_folder_id, prefix), name)))
        if path == "root":
            raise PageIndexAPIError(f'{prefix}: "root" names the library root.')
        return path

    def update_folder(self, folder_id: str, name: str | None = None,
                      description: str | None = None,
                      parent_folder_id: str | None = None) -> dict[str, Any]:
        """``parent_folder_id`` is "root" for the library root."""
        prefix = "Failed to update folder"
        with self._store.lock():
            source = self._folder_path(folder_id, prefix)
            if not source:
                raise PageIndexAPIError(f"{prefix}: the library root is not a folder.")
            id_of = self._folder_ids()
            parent, _, old_name = source.rpartition("/")
            target = source if name is parent_folder_id is None else self._folder_named(
                old_name if name is None else name,
                id_of(parent) if parent_folder_id is None else parent_folder_id, prefix)
            details = self._store.folder_details()
            rows = {target + path[len(source):]: {**details.get(path, {}), "id": id_of(path)}
                    for path in self._store.folders() if _in_folder(path, source, True)}
            if description is not None:
                rows[target]["description"] = description
            if target != source:
                self._check_folder_move(source, target, "fields" in rows[target], prefix)
                # Under both paths until it has moved: no interruption loses them.
                self._store.save_folder_details({**details, **rows})
                try:
                    self._store.move_folder(source, target)
                except BaseException:
                    self._store.save_folder_details(details)
                    raise
            self._store.save_folder_details({
                **{path: row for path, row in details.items()
                   if not _in_folder(path, source, True)}, **rows})
        return {"folder": {
            "id": folder_id, "name": target.rpartition("/")[2],
            "description": rows[target].get("description"),
            "parent_folder_id": id_of(parent) if parent_folder_id is None else (
                None if parent_folder_id == "root" else parent_folder_id)}}

    def _check_folder_move(self, source: str, target: str, has_fields: bool,
                           prefix: str) -> None:
        """That a folder of the library can go to ``target``, with its documents'
        metadata."""
        if _in_folder(target, source, True):
            raise PageIndexAPIError(
                f"{prefix}: a folder cannot be moved into itself.", status_code=400)
        if target in self._store.folders():
            raise PageIndexAPIError(
                f"{prefix}: {target!r} already exists.", status_code=409)
        if "/" in target and has_fields:
            raise PageIndexAPIError(
                f"{prefix}: it has metadata fields of its own, which only a top-level "
                "folder can have: call delete_metadata_schema() first.", status_code=400)
        if "/" in source or "/" in target:  # else the fields for it stay the same
            for meta in self._store.list_metas():
                if not meta.get("collectionId") and _in_folder(
                        meta.get("folderId"), source, True):
                    self._check_fields(meta.get("metadata"), target, None,
                                       f"{prefix}: {_path(meta)}")

    def move_collection_folder(self, collection_id: str, path: str,
                               new_path: str) -> dict[str, Any]:
        prefix = "Failed to update folder"
        source, target = (_collection_path(one, prefix) for one in (path, new_path))
        if not source or not target:
            raise PageIndexAPIError(
                f"{prefix}: a collection's top is not a folder.", status_code=400)
        with self._store.lock():
            self._require_collection(collection_id, prefix)
            documents = sum(_in_folder(_path(meta).rpartition("/")[0], source, True)
                            for meta in self._documents_in(collection_id))
            if not documents:
                raise PageIndexAPIError(
                    f"{prefix}: no folder at path {source!r} in this collection.",
                    status_code=404)
            if target != source:
                if _in_folder(target, source, True):
                    raise PageIndexAPIError(
                        f"{prefix}: a folder cannot be moved into itself.", status_code=400)
                self._place(collection_id, target, "", prefix)
                self._store.move_folder(source, target, collection_id)
        return {"collection_id": collection_id, "path": target,
                "document_count": documents}

    def list_folders(self, parent_folder_id: str | None = None) -> dict[str, Any]:
        parent = self._folder_path(parent_folder_id, "Failed to list folders")
        paths = self._store.folders()
        details = self._store.folder_details()
        files = Counter(meta.get("folderId") for meta in self._store.list_metas())
        children = Counter(path.rpartition("/")[0] for path in paths)
        id_of = self._folder_ids()
        folders = [{
            "id": id_of(path),
            "name": path.rpartition("/")[2],
            "description": details.get(path, {}).get("description"),
            "parent_folder_id": id_of(path.rpartition("/")[0]),
            "created_at": None,
            "updated_at": None,
            "file_count": files[path],
            "children_count": children[path],
        } for path in paths
            if parent_folder_id is None or path.rpartition("/")[0] == parent]
        return {"folders": folders, "total": len(folders)}

    def list_collection_folders(self, collection_id: str) -> dict[str, Any]:
        self._require_collection(collection_id, "Failed to list folders")
        counts: Counter = Counter()
        for meta in self._documents_in(collection_id):
            folder = _path(meta).rpartition("/")[0]
            while folder:
                counts[folder] += 1
                folder = folder.rpartition("/")[0]
        return {"folders": [{"path": path, "document_count": counts[path]}
                            for path in sorted(counts)], "total": len(counts)}

    def delete_folder(self, folder_id: str) -> dict[str, Any]:
        prefix = "Failed to delete folder"
        with self._store.lock():
            folder = self._folder_path(folder_id, prefix)
            if not folder:
                raise PageIndexAPIError(f"{prefix}: the library root is not a folder.")
            documents = sum(_in_folder(meta.get("folderId"), folder, True)
                            for meta in self._store.list_metas())
            folders = sum(_in_folder(path, folder, True) for path in self._store.folders())
            self._store.delete_folder(folder)
            details = self._store.folder_details()
            left = {path: row for path, row in details.items()
                    if not _in_folder(path, folder, True)}
            if left != details:
                self._store.save_folder_details(left)
        return {"folder_id": folder_id, "deleted": True, "deleted_documents": documents,
                "deleted_folders": folders, "surviving_folders": 0}

    # ── collections ──

    def _require_collection(self, collection_id: str, error_prefix: str) -> None:
        if collection_id not in self._store.collections():
            raise PageIndexAPIError(
                f"{error_prefix}: Collection not found: {collection_id!r}.",
                status_code=404)

    def _check_fields(self, metadata: dict | None, folder: str | None,
                      collection_id: str | None, error_prefix: str) -> None:
        """That a document's collection is there, and that its metadata has only the
        fields declared for its place, of their types. In a collection with none
        declared, each value is of the type which the documents there have it in."""
        if collection_id is not None:
            self._require_collection(collection_id, error_prefix)
        declared = self._declared(folder, collection_id)
        if declared is None and collection_id is None:
            return
        fields = (_fields(self._documents_in(collection_id)) if declared is None
                  else declared)
        for key, value in (metadata or {}).items():
            if declared is not None and key not in declared:
                raise PageIndexAPIError(
                    f"{error_prefix}: unknown metadata field {key!r} (not in schema)",
                    status_code=400)
            kind = _type(value)
            wanted = fields[key]["type"] if key in fields else kind
            if kind is None or kind != wanted:
                raise PageIndexAPIError(
                    f"{error_prefix}: metadata field {key!r}: expected "
                    f"{wanted or 'string, number or boolean'}, got "
                    f"{type(value).__name__}", status_code=400)

    def _documents_in(self, collection_id: str) -> list[dict]:
        return [meta for meta in self._store.list_metas()
                if meta.get("collectionId") == collection_id]

    def create_collection(self, name: str,
                          description: str | None = None) -> dict[str, Any]:
        with self._store.lock():
            collection_id = "col-" + uuid.uuid4().hex
            row = {"name": self._collection_name(
                name, collection_id, "Failed to create collection"),
                "description": description}
            self._store.save_collection(collection_id, {**row, "createdAt": _now_iso()})
        return {"collection": {"id": collection_id, **row}}

    def update_collection(self, collection_id: str, name: str | None = None,
                          description: str | None = None) -> dict[str, Any]:
        prefix = "Failed to update collection"
        with self._store.lock():
            self._require_collection(collection_id, prefix)
            row = dict(self._store.collections()[collection_id])
            if name is not None:
                row["name"] = self._collection_name(name, collection_id, prefix)
            if description is not None:
                row["description"] = description
            self._store.save_collection(collection_id, row)
        return {"collection": {"id": collection_id, "name": row["name"],
                               "description": row["description"]}}

    def _collection_name(self, name: str, collection_id: str, error_prefix: str) -> str:
        """``name`` as the collection takes it, once no other collection has it."""
        name = name.strip()
        if not 1 <= len(name) <= 255:
            raise PageIndexAPIError(
                f"{error_prefix}: name must be 1-255 characters.", status_code=400)
        if any(other.casefold() == name.casefold()
               for key, other in self.collection_names().items() if key != collection_id):
            raise PageIndexAPIError(
                f"{error_prefix}: A collection with this name already exists.",
                status_code=409)
        return name

    def collection_names(self) -> dict[str, str]:
        """Each collection's name, by its id."""
        return {key: row["name"] for key, row in self._store.collections().items()}

    def list_collections(self) -> dict[str, Any]:
        rows = self._store.collections()
        documents: dict[str, list[dict]] = {collection_id: [] for collection_id in rows}
        for meta in self._store.list_metas():
            if meta.get("collectionId") in documents:
                documents[meta["collectionId"]].append(meta)
        collections = [{
            "id": collection_id,
            "name": row["name"],
            "description": row["description"],
            "metadata_schema": {"fields": row["fields"]} if "fields" in row else _learned({
                key: {"type": field["type"]}
                for key, field in _fields(documents[collection_id]).items()}),
            "created_at": row["createdAt"],
            "document_count": len(documents[collection_id]),
        } for collection_id, row in reversed(rows.items())]
        return {"collections": collections, "total": len(collections)}

    def delete_collection(self, collection_id: str) -> dict[str, Any]:
        with self._store.lock():
            self._require_collection(collection_id, "Failed to delete collection")
            documents = len(self._documents_in(collection_id))
            self._store.delete_collection(collection_id)
        return {"collection_id": collection_id, "deleted": True,
                "deleted_documents": documents}

    # ── metadata fields: a collection's, a top-level folder's, or, by the path "",
    # those of the library root and of the folders that declare none ──

    def _declared(self, folder: str | None, collection_id: str | None) -> dict | None:
        """The fields declared for the documents of a folder or a collection."""
        if collection_id is not None:
            return self._store.collections()[collection_id].get("fields")
        details = self._store.folder_details()
        own = details.get((folder or "").partition("/")[0], {})
        return own.get("fields", details.get("", {}).get("fields"))

    def field_descriptions(self, collection_id: str | None = None) -> dict[str, str]:
        """What declared fields mean, by name: the collection's, or the whole library's
        that are described in one way everywhere."""
        collections = self._store.collections()
        said: dict[str, set[str]] = {}
        for row in ([*collections.values(), *self._store.folder_details().values()]
                    if collection_id is None else [collections[collection_id]]):
            for key, field in row.get("fields", {}).items():
                if field.get("description"):
                    said.setdefault(key, set()).add(field["description"])
        return {key: texts.pop() for key, texts in said.items() if len(texts) == 1}

    def _declare(self, folder_id: str | None, collection_id: str | None,
                 fields: dict | None, error_prefix: str) -> list[dict]:
        """Keeps the fields, or with None drops those there are; the documents the
        fields apply to."""
        if collection_id is not None:
            self._require_collection(collection_id, error_prefix)
            row, documents = (self._store.collections()[collection_id],
                              self._documents_in(collection_id))
        else:
            folder = self._folder_path(folder_id, error_prefix)
            if "/" in folder:
                raise PageIndexAPIError(
                    f"{error_prefix}: only a top-level folder has fields of its own.",
                    status_code=400)
            details = self._store.folder_details()
            row = details.get(folder, {})
            others = [path for path in details if path and "fields" in details[path]]
            documents = [
                meta for meta in self._store.list_metas() if not meta.get("collectionId")
                and (_in_folder(meta.get("folderId"), folder, True) if folder else
                     (meta.get("folderId") or "").partition("/")[0] not in others)]
        if fields is not None and "fields" in row:
            raise PageIndexAPIError(
                f"{error_prefix}: it has fields already; to replace them, call "
                "delete_metadata_schema() first.", status_code=409)
        row = {key: value for key, value in row.items() if key != "fields"}
        if fields is not None:
            row["fields"] = fields
        if collection_id is not None:
            self._store.save_collection(collection_id, row)
        else:
            self._store.save_folder_details({**details, folder: row})
        return documents

    def create_metadata_schema(self, folder_id: str | None = None,
                               fields: dict | None = None,
                               collection_id: str | None = None) -> dict[str, Any]:
        prefix = "Failed to create metadata schema"
        owner = _schema_owner(folder_id, collection_id)
        _check_declaration(fields, prefix)
        with self._store.lock():
            for meta in self._declare(folder_id, collection_id, fields, prefix):
                metadata = meta.get("metadata") or {}
                fitting = {key: value for key, value in metadata.items()
                           if key in fields and _type(value) == fields[key]["type"]}
                if fitting != metadata:
                    self._store.update_meta(meta["id"], metadata=fitting)
        return {**owner, "schema": {"fields": fields}}

    def get_metadata_schema(self, folder_id: str | None = None,
                            collection_id: str | None = None) -> dict[str, Any]:
        prefix = "Failed to get metadata schema"
        owner = _schema_owner(folder_id, collection_id)
        if collection_id is not None:
            self._require_collection(collection_id, prefix)
            documents = self._documents_in(collection_id)
            declared, fields = self._declared(None, collection_id), _fields(documents)
            nothing = {"number": {"min": None, "max": None}, "string": {"values": []}}
            return {**owner, "documents": len(documents), "schema": (
                _learned(fields) if declared is None else {"fields": {
                    key: {**field, "documents": 0, **nothing.get(field["type"], {}),
                          **fields.get(key, {})} for key, field in declared.items()}})}
        folder = self._folder_path(folder_id, prefix)
        top = folder.partition("/")[0]
        fields = self._declared(folder, None)
        return {**owner, "workspace_id": self._folder_ids()(top) or "root",
                "inherited": folder != top or bool(top) and (
                    "fields" not in self._store.folder_details().get(top, {})),
                "schema": None if fields is None else {"fields": fields}}

    def delete_metadata_schema(self, folder_id: str | None = None,
                               collection_id: str | None = None) -> dict[str, Any]:
        owner = _schema_owner(folder_id, collection_id)
        with self._store.lock():
            self._declare(
                folder_id, collection_id, None, "Failed to delete metadata schema")
        return {**owner, "deleted": True}


def _usage() -> dict[str, Any]:
    """The tokens of no model call, in the shape those of indexing are summed in."""
    return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0,
            "prompt_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
            "completion_tokens_details": {"reasoning_tokens": 0}}


def _path(meta: dict) -> str:
    """Where a document is: in a collection the path it has there, its file name when
    it was given none; in the library its folder's path and its name."""
    if meta.get("collectionId"):
        return meta.get("path") or meta["name"]
    return "/".join(filter(None, (meta.get("folderId"), meta["name"])))


def _collection_path(path: str, error_prefix: str) -> str:
    """A path in a collection in the one form PageDB keeps a path in, however it is
    written: its parts with "/" between them, none empty or with spaces around it,
    in composed Unicode. "" is the collection itself."""
    parts = [part.strip() for part in unicodedata.normalize(
        "NFC", str(path)).replace("\\", "/").split("/")]
    parts = [part for part in parts if part]
    if any(part in (".", "..") for part in parts) or any(
            unicodedata.category(character) in ("Cc", "Cs")
            for part in parts for character in part):
        raise PageIndexAPIError(
            f'{error_prefix}: a path cannot have ".", ".." or a control character '
            f"in it: {path!r}.", status_code=400)
    return "/".join(parts)


def _place_named(path: str, error_prefix: str) -> str:
    """The place in a collection that ``path`` names for a file: ending in a separator,
    it is a folder, and keeps one to say so."""
    into_folder = str(path).replace("\\", "/").rstrip().endswith("/")
    path = _collection_path(path, error_prefix)
    if into_folder:
        return path + "/"
    if not path.lower().endswith(".pdf"):
        raise PageIndexAPIError(
            f'{error_prefix}: {path!r} does not end in ".pdf", as the file does. To put '
            f'the file in that folder, write path="{path}/".', status_code=400)
    return path


def _in_folder(folder_id: str | None, folder: str, recursive: bool) -> bool:
    """Whether a document's folder is ``folder`` ("" for the library root) or, with
    ``recursive``, one under it."""
    if recursive and (not folder or (folder_id or "").startswith(f"{folder}/")):
        return True
    return (folder_id or "") == folder


def _fields(documents: list[dict], most: int | None = 20,
            count: str = "documents") -> dict[str, dict]:
    """The metadata fields of documents, each with its type, how many documents have it
    (as ``count``) and its values: a number's least and greatest, a string's ``most``
    commonest, by the documents that have them. In a collection a field has one type;
    elsewhere this is the commonest, and may be a list."""
    values: dict[str, dict[tuple, list]] = {}
    for meta in documents:
        for key, value in (meta.get("metadata") or {}).items():
            items = _items(value)
            kind = _type(items[0]) if items else None
            if kind:
                values.setdefault(key, {}).setdefault((isinstance(value, list), kind), []).append(
                    {item for item in items if _type(item) == kind})
    fields = {}
    for key, kinds in values.items():
        (listed, kind), sets = max(kinds.items(), key=lambda item: len(item[1]))
        fields[key] = field = {
            **({"type": "array", "items": {"type": kind}} if listed else {"type": kind}),
            count: len(sets)}
        found = [item for items in sets for item in items]
        if kind == "number":
            field.update(min=min(found), max=max(found))
        elif kind == "string":
            commonest = sorted(Counter(found).items(), key=lambda kv: (-kv[1], kv[0]))
            field["values"] = [{"value": value, count: having}
                               for value, having in commonest[:most]]
    return fields


def _schema_owner(folder_id: str | None, collection_id: str | None) -> dict[str, str]:
    """Whose metadata fields are meant, as the answers name it."""
    if (folder_id is None) == (collection_id is None):
        raise PageIndexAPIError(
            "A metadata schema belongs to a folder or to a collection: "
            "pass exactly one of folder_id and collection_id.")
    return ({"folder_id": folder_id} if collection_id is None
            else {"collection_id": collection_id})


def _check_declaration(fields, error_prefix: str) -> None:
    if fields is None:
        raise PageIndexAPIError(f"{error_prefix}: fields is required.")
    if not isinstance(fields, dict):
        raise PageIndexAPIError(f"{error_prefix}: fields must be a dict.")
    for name, field in fields.items():
        if not (isinstance(name, str) and name and isinstance(field, dict)
                and field.keys() <= {"type", "description"}
                and field.get("type") in ("string", "number", "boolean")
                and isinstance(field.get("description", ""), str)):
            raise PageIndexAPIError(
                f'{error_prefix}: field {name!r} must be {{"type": "string", "number" or '
                '"boolean"}, and may have a "description", a string.', status_code=400)


def _learned(fields: dict) -> dict | None:
    """A collection's fields as the cloud gives those it learned from its documents."""
    return {"fields": fields, "learned": True} if fields else None


def _type(value) -> str | None:
    """A metadata value's type, by the cloud's name; None for one it does not take."""
    return ("boolean" if isinstance(value, bool)
            else "number" if isinstance(value, (int, float))
            else "string" if isinstance(value, str) else None)


def _items(value) -> list:
    """What a condition is tried on: a list's items, or the value."""
    return value if isinstance(value, list) else [value]


_RANGES = {"$gt": operator.gt, "$gte": operator.ge, "$lt": operator.lt, "$lte": operator.le}


def _filter(wanted) -> Callable[[dict], bool]:
    """Whether a document's metadata meets a filter: the function that tells. As on the
    cloud, one with a mistake in it raises ValueError, and $ne holds for a document
    without the key. The cloud takes one operator for a key, and has no lists: here a
    key takes several, and a list meets a condition when one of its items does."""
    if not isinstance(wanted, dict) or not wanted:
        raise ValueError("a metadata filter is a dict (a JSON object), not empty")
    tests: list[Callable[[dict], bool]] = []
    for key, condition in wanted.items():
        if key in ("$and", "$or"):
            if not isinstance(condition, list) or not condition:
                raise ValueError(f"{key} takes a list of filters that is not empty")
            tests.append(_joined(all if key == "$and" else any, map(_filter, condition)))
        elif str(key).startswith("$"):
            raise ValueError(f"{key} is no filter operator, or needs a metadata key")
        else:
            tests.append(_condition(key, condition))
    return _joined(all, tests)


def _joined(join, tests) -> Callable[[dict], bool]:
    tests = list(tests)
    return lambda metadata: join(test(metadata) for test in tests)


def _condition(key: str, condition) -> Callable[[dict], bool]:
    if not isinstance(condition, dict):
        condition = {"$eq": condition}
    if not condition:
        raise ValueError(f"the filter for {key!r} has no operator")
    return _joined(all, [_comparison(key, *one) for one in condition.items()])


def _comparison(key: str, sign: str, value) -> Callable[[dict], bool]:
    values = value if sign == "$in" else [value]
    if not isinstance(values, list) or not values or None in map(_type, values):
        raise ValueError(f"{sign} for {key!r} takes " + (
            "a list, not empty, of strings, numbers or booleans" if sign == "$in" else
            "a string, a number or a boolean"))
    if sign in ("$eq", "$in", "$ne"):
        # 1 == True in Python, and not in JSON.
        listed = [(_type(value), value) for value in values]
        return lambda metadata: any(
            (_type(item), item) in listed for item in _items(metadata.get(key))
        ) != (sign == "$ne")
    if sign not in _RANGES or _type(value) == "boolean":
        raise ValueError(f"{sign} for {key!r}: unknown, or not for a boolean")
    return lambda metadata: any(
        _type(item) == _type(value) and _RANGES[sign](item, value)
        for item in _items(metadata.get(key)))


def _check_metadata(metadata, error_prefix: str) -> None:
    if not isinstance(metadata, dict):
        raise PageIndexAPIError(f"{error_prefix}: metadata must be a dict.")
    try:
        json.dumps(metadata, allow_nan=False)
    except (TypeError, ValueError) as e:
        raise PageIndexAPIError(
            f"{error_prefix}: metadata must be valid JSON. {e}") from e


def _format_tree_node(node: dict, node_summary: bool) -> dict:
    children = node.get("nodes") or []
    out = {
        "title": node.get("title", ""),
        "node_id": node.get("node_id"),
        "start_index": node.get("start_index"),
        "end_index": node.get("end_index"),
    }
    if node.get("key_items"):
        out["key_items"] = node["key_items"]
    if node_summary:
        summary = node.get("summary")
        if summary is not None:
            out["summary"] = summary
    if "text" in node:
        out["text"] = node["text"]
    if children:
        out["nodes"] = [_format_tree_node(child, node_summary) for child in children]
    return out
