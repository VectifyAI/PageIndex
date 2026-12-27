"""Local implementation of the PageIndex SDK surface."""
from __future__ import annotations

import base64
import hashlib
import json
import logging
import multiprocessing
import operator
import os
import re
import unicodedata
import uuid
from collections import Counter
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any, Callable, Sequence

# utils, which loads the LLM libraries, is imported where it is used: reading a
# library (`pageindex mcp`) takes none of them.
from .errors import PageIndexAPIError
from .local_search import passages
from .local_store import open_store
from .naming import sanitize_filename, truncate_filename, validate_folder_name

logger = logging.getLogger(__name__)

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

    def __init__(self, storage_path: str, model: str | None = None,
                 summary_model: str | None = None,
                 index_backend: dict | None = None,
                 summary_max_words: int | None = None,
                 summary_concurrency: int | None = None,
                 use_embedded_toc: bool = True,
                 optimize: str = "full",
                 summary_reasoning_effort: str | None = None,
                 store=None, search_api=None):
        self._store = store or open_store(storage_path)
        self._search_api = search_api
        self._model = model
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
        headings: Callable[[str], list[dict]] | None = None,
    ) -> dict[str, Any]:
        """``headings`` makes the outline in the cloud, given the PDF's path."""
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
        into_folder = False
        if path is not None:
            if collection_id is None:
                raise PageIndexAPIError(
                    "Failed to submit document: path is where a document goes in a "
                    "collection: pass collection_id too. In the library's folders it "
                    "goes by folder_id.", status_code=400)
            # Ending in a separator, it is a folder, for the file under its own name.
            into_folder = str(path).replace("\\", "/").rstrip().endswith("/")
            path = _collection_path(path, "Failed to submit document")
            if not path and not into_folder:
                raise PageIndexAPIError(
                    "Failed to submit document: a path needs a name.", status_code=400)
        for name, value in (("outline_structure", outline_structure), ("tier", tier)):
            if value is not None:
                raise PageIndexAPIError(
                    f"Failed to submit document: {name} is for an outline made in the "
                    'cloud: pass outline="cloud" too.'
                )
        if metadata is not None:
            _check_metadata(metadata, "Failed to submit document")
        if mode not in (None, "standard", "flash"):
            raise PageIndexAPIError(
                f"Failed to submit document: unknown local processing mode {mode!r}. "
                "Supported: 'flash' (default) or 'standard'."
            )
        if headings is not None:
            if mode is not None:
                raise PageIndexAPIError(
                    f"Failed to submit document: mode={mode!r} makes the outline on this "
                    'machine, and outline="cloud" in the cloud. Drop mode, or pass '
                    'outline="local".')
            mode = "cloud"
        if mode is None:
            mode = "flash"
        if mode == "standard" and (self._summary_max_words is not None
                                   or self._summary_concurrency is not None
                                   or self._summary_reasoning_effort is not None):
            raise PageIndexAPIError(
                "Failed to submit document: summary_max_words, "
                "summary_concurrency and summary_reasoning_effort are "
                "flash-only; mode='standard' does not support them.")
        file_path = os.path.abspath(os.path.expanduser(str(file_path)))
        if not os.path.isfile(file_path):
            raise FileNotFoundError(f"No such file: {file_path}")
        doc_name = sanitize_filename(os.path.basename(file_path))
        if not doc_name.lower().endswith(".pdf"):
            raise PageIndexAPIError(
                "Failed to submit document: only PDF files are supported in local mode."
            )
        if into_folder:
            path = _collection_path(f"{path}/{doc_name}", "Failed to submit document")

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
        self._check_collection(collection_id, metadata, "Failed to submit document")
        file_hash = None
        if collection_id is None:
            self._unique_doc_name(doc_name)
        else:
            with open(file_path, "rb") as f:
                file_hash = hashlib.sha256(f.read()).hexdigest()
            with self._store.lock():
                there, _ = self._place(collection_id, path, doc_name, file_hash)
                if there is not None:
                    return self._already(there, metadata, _usage())

        doc_id = "pi-" + uuid.uuid4().hex
        try:
            return self._index(doc_id, file_path, doc_name, page_texts, mode,
                               folder, metadata, collection_id, path, file_hash,
                               headings)
        except BaseException:
            self._store.delete_document(doc_id)
            raise

    def _index(self, doc_id: str, file_path: str, doc_name: str,
               page_texts: list[str], mode: str, folder: str,
               metadata: dict | None, collection_id: str | None,
               path: str | None, file_hash: str | None,
               headings: Callable[[str], list[dict]] | None) -> dict[str, Any]:
        from .utils import LLMRetriesExhausted, remove_fields, run_off_loop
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
        try:
            if mode == "flash":
                structure, description = run_off_loop(
                    self._with_backend, usage, (self._summary_model,),
                    self._index_flash, file_path
                )
            elif headings is not None:
                from .flash.embedded_toc import bookmarks_to_structure
                outline = bookmarks_to_structure(
                    [{"level": 1, **heading} for heading in headings(file_path)],
                    len(page_texts))
                structure, description = run_off_loop(
                    self._with_backend, usage, (self._summary_model,),
                    self._index_flash, file_path,
                    {"structure": outline, "page_texts": stored_texts or page_texts}
                )
            else:
                structure, description = run_off_loop(
                    self._with_backend, usage, (self._model, self._summary_model),
                    self._index_standard, file_path, page_texts
                )
        except PageIndexAPIError:
            raise
        except LLMRetriesExhausted as e:
            # with a status its message names the cause; the chain stays on __context__
            raise PageIndexAPIError(f"Failed to submit document: {e}") from (
                None if e.status_code else e)
        except Exception as e:
            raise PageIndexAPIError(f"Failed to submit document: {e}") from e
        self._check_page_bounds(structure, len(page_texts))

        pages = [{"page_index": i + 1, "markdown": text}
                 for i, text in enumerate(stored_texts or page_texts)]
        # Check-then-write under the store lock; the early pre-checks in
        # submit_document are advisory only.
        with self._store.lock():
            self._check_collection(collection_id, metadata, "Failed to submit document")
            placed = {}
            if collection_id is None:
                doc_name = self._unique_doc_name(doc_name)
            else:
                there, path = self._place(collection_id, path, doc_name, file_hash)
                if there is not None:  # another program added this file meanwhile
                    self._store.delete_document(doc_id)
                    return self._already(there, metadata, usage)
                doc_name = path.rpartition("/")[2]
                placed = {"path": path, "fileHash": file_hash}
            meta = {
                "id": doc_id,
                "name": doc_name,
                "description": description,
                "status": "completed",
                "createdAt": _now_iso(),
                "pageNum": len(page_texts),
                # At the library root if its folder was deleted meanwhile.
                "folderId": folder if folder and folder in self._store.folders() else None,
                "collectionId": collection_id,
                "metadata": metadata,
                "mode": mode,
                **placed,
            }
            self._store.save_document(
                doc_id, meta, remove_fields(structure, fields=["text"]), pages)
        return {"doc_id": doc_id, "name": meta["name"], "usage": usage}

    def _place(self, collection_id: str, path: str | None, name: str,
               file_hash: str | None) -> "tuple[dict | None, str]":
        """Where a file goes in a collection, as PageDB places one: the document it is
        already, at ``path`` or, without one, anywhere in the collection; else its
        path there, which without one is its file name, numbered when taken. Refused
        is a path another file is at, and one that is a folder where a document is
        or a document where a folder is."""
        prefix = "Failed to submit document"
        documents = self._documents_in(collection_id)
        paths = {_path(meta): meta for meta in documents}
        if path is None:
            same = [meta for meta in documents if meta.get("fileHash") == file_hash]
            if same:
                return min(same, key=lambda meta: meta["createdAt"]), ""
            return None, self._unique_doc_name(
                name, frozenset(other.partition("/")[0] for other in paths))
        if path in paths:
            if paths[path].get("fileHash") == file_hash:
                return paths[path], path
            raise PageIndexAPIError(
                f"{prefix}: {path!r} is already another file in this collection.",
                status_code=409)
        for other in paths:
            if other.startswith(f"{path}/"):
                raise PageIndexAPIError(
                    f"{prefix}: {path!r} is a folder in this collection.",
                    status_code=409)
            if path.startswith(f"{other}/"):
                raise PageIndexAPIError(
                    f"{prefix}: {other!r} is a document in this collection, so it "
                    "cannot hold one.", status_code=409)
        return None, path

    def _already(self, there: dict, metadata: dict | None, usage: dict) -> dict[str, Any]:
        """What submitting a file that is in its collection already returns: that
        document, with the metadata it is submitted with now, as on the cloud."""
        if metadata is not None:
            self._store.update_meta(there["id"], metadata=metadata)
        return {"doc_id": there["id"], "name": there["name"], "usage": usage}

    def _unique_doc_name(self, name: str, folders: frozenset = frozenset()) -> str:
        """Mirror the cloud upload: a taken name gets _1.._99 appended,
        beyond that the submit is rejected. ``folders`` are the names it cannot
        have either: those at the top of its collection."""
        taken = {meta.get("name") for meta in self._store.list_metas()} | folders
        if name not in taken:
            return name
        for num in range(1, 100):
            candidate = truncate_filename(name, suffix=f"_{num}")
            if candidate not in taken:
                return candidate
        raise PageIndexAPIError(
            "Failed to submit document: Too many files with similar names. "
            "Please use a different file name."
        )

    @staticmethod
    def _check_page_bounds(structure: list, page_count: int) -> None:
        """The tree (pdfium) and stored pages (PyPDF2) come from different
        parsers; a span outside 1..page_count IndexErrors every later read."""
        stack = list(structure)
        while stack:
            node = stack.pop()
            start, end = node.get("start_index"), node.get("end_index")
            if (start is not None and end is not None
                    and not (1 <= start and end <= page_count)):
                raise PageIndexAPIError(
                    f"Failed to submit document: the extracted structure "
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

    def _index_standard(self, file_path: str, page_texts: list[str]) -> tuple[list, str | None]:
        from .page_index_classic import page_index_main
        from .utils import ConfigLoader, count_tokens
        page_list = [(text, count_tokens(text, model=self._model)) for text in page_texts]
        opt = ConfigLoader().load({
            "model": self._model,
            "summary_model": self._summary_model,
            "if_add_node_id": "yes",
            "if_add_node_summary": "yes",
            "if_add_node_text": "no",
            "if_add_doc_description": "yes",
        })
        result = page_index_main(file_path, opt, logger=logger, page_list=page_list)
        structure = result.get("structure") or []
        if not structure:
            raise PageIndexAPIError(
                "Failed to submit document: standard indexing produced no structure."
            )
        return structure, result.get("doc_description")

    def _index_flash(self, file_path: str,
                     outline: dict | None = None) -> tuple[list, str | None]:
        """Flash's tree, or the ``outline`` given as it is, with its summaries."""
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
                                  outline=outline)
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
        """The document's tree as a hierarchical outline, in the cloud's shape."""
        from .utils import outline_headings, outline_text
        meta = self._require_doc(doc_id, "Failed to get outline")
        outline = list(outline_headings(self._require_data(
            self._store.get_tree(doc_id), "Failed to get outline")))
        return {
            "doc_id": doc_id,
            "status": "completed",
            "index_status": "completed",
            "outline_structure": "hierarchical",
            "tier": None,
            "result": {
                "pages": meta.get("pageNum"),
                "outline": (outline_text(outline, flat=False)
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
                    "folderId", "collectionId", "metadata")},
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
                        folder_id: str | None = None) -> dict[str, Any]:
        prefix = "Failed to update document"
        changes: dict[str, Any] = {}
        with self._store.lock():
            meta = self._require_doc(doc_id, prefix)
            if folder_id is not None:
                if meta.get("collectionId"):
                    raise PageIndexAPIError(
                        f"{prefix}: a document in a collection cannot be moved to a "
                        "folder.", status_code=400)
                changes["folderId"] = self._folder_path(folder_id, prefix) or None
            if metadata is not None:
                _check_metadata(metadata, prefix)
                changes["metadata"] = {
                    key: value for key, value in
                    {**(meta.get("metadata") or {}), **metadata}.items()
                    if value is not None}
                self._check_collection(
                    meta.get("collectionId"), changes["metadata"], prefix)
            self._store.update_meta(doc_id, **changes)
        meta = {**meta, **changes}
        return {"doc_id": doc_id, "metadata": meta.get("metadata"),
                "folderId": meta.get("folderId")}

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
        if path is not None and collection_id is None:
            raise PageIndexAPIError(
                f"{prefix}: path is a folder of a collection: pass collection_id too. "
                "A folder of the library goes by folder_id.", status_code=400)
        if collection_id is not None:
            if folder_id is not None or recursive:
                raise PageIndexAPIError(
                    f"{prefix}: collection_id cannot be combined with folder_id or "
                    "recursive.", status_code=400)
            self._require_collection(collection_id, prefix)
            metas = [m for m in metas if m.get("collectionId") == collection_id]
            under = _collection_path(path or "", prefix)
            if under:  # the folder's documents and those below it, or the one document
                metas = [m for m in metas if f"{_path(m)}/".startswith(f"{under}/")]
        if name is not None:
            metas = [m for m in metas if m.get("name") == name]
        if folder_id is not None:
            metas = [m for m in metas if not m.get("collectionId")
                     and _in_folder(m.get("folderId"), folder, recursive)]
        if meets is not None:
            metas = [m for m in metas if meets(m.get("metadata") or {})]
        documents = [{
            "id": m.get("id"),
            "name": m.get("name"),
            "description": m.get("description"),
            "status": m.get("status"),
            "createdAt": m.get("createdAt"),
            "pageNum": m.get("pageNum", 0),
            "folderId": m.get("folderId"),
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

    def _folder_path(self, folder_id: str | None, error_prefix: str) -> str:
        """The folder's path, "" for the library root, once it is there."""
        if folder_id in (None, "", "root"):
            return ""
        if folder_id not in self._store.folders():
            raise PageIndexAPIError(
                f"{error_prefix}: Folder not found: {folder_id!r}.", status_code=404)
        return folder_id

    def create_folder(self, name: str, description: str | None = None,
                      parent_folder_id: str | None = None) -> dict[str, Any]:
        prefix = "Failed to create folder"
        if description is not None:
            raise PageIndexAPIError(
                f"{prefix}: description is not supported in local mode.")
        try:
            name = validate_folder_name(name)
        except ValueError as e:
            raise PageIndexAPIError(f"{prefix}: {e}") from e
        with self._store.lock():
            parent = self._folder_path(parent_folder_id, prefix)
            path = f"{parent}/{name}" if parent else name
            if path == "root":
                raise PageIndexAPIError(
                    f'{prefix}: "root" names the library root.')
            if path in self._store.folders():
                raise PageIndexAPIError(
                    f"{prefix}: {path!r} already exists.", status_code=400)
            self._store.create_folder(path)
        return {"folder": next(folder for folder in self.list_folders()["folders"]
                               if folder["id"] == path)}

    def list_folders(self, parent_folder_id: str | None = None) -> dict[str, Any]:
        parent = self._folder_path(parent_folder_id, "Failed to list folders")
        paths = self._store.folders()
        files = Counter(meta.get("folderId") for meta in self._store.list_metas())
        children = Counter(path.rpartition("/")[0] for path in paths)
        folders = [{
            "id": path,
            "name": path.rpartition("/")[2],
            "description": None,
            "parent_folder_id": path.rpartition("/")[0] or None,
            "created_at": None,
            "updated_at": None,
            "file_count": files[path],
            "children_count": children[path],
        } for path in paths
            if parent_folder_id is None or path.rpartition("/")[0] == parent]
        return {"folders": folders, "total": len(folders)}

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
        return {"folder_id": folder, "deleted": True, "deleted_documents": documents,
                "deleted_folders": folders, "surviving_folders": 0}

    # ── collections ──

    def _require_collection(self, collection_id: str, error_prefix: str) -> None:
        if collection_id not in self._store.collections():
            raise PageIndexAPIError(
                f"{error_prefix}: Collection not found: {collection_id!r}.",
                status_code=404)

    def _check_collection(self, collection_id: str | None, metadata: dict | None,
                          error_prefix: str) -> None:
        """That a document's collection is there, and that each value of its metadata
        is of the type which the documents there have it in."""
        if collection_id is None:
            return
        self._require_collection(collection_id, error_prefix)
        fields = _fields(self._documents_in(collection_id))
        for key, value in (metadata or {}).items():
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
        prefix = "Failed to create collection"
        name = name.strip()
        if not 1 <= len(name) <= 255:
            raise PageIndexAPIError(
                f"{prefix}: name must be 1-255 characters.", status_code=400)
        with self._store.lock():
            if name.casefold() in map(str.casefold, self.collection_names().values()):
                raise PageIndexAPIError(
                    f"{prefix}: A collection with this name already exists.",
                    status_code=409)
            collection_id = "col-" + uuid.uuid4().hex
            row = {"name": name, "description": description}
            self._store.create_collection(collection_id, {**row, "createdAt": _now_iso()})
        return {"collection": {"id": collection_id, **row}}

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
            "metadata_schema": _learned({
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

    def get_metadata_schema(self, folder_id: str | None = None,
                            collection_id: str | None = None) -> dict[str, Any]:
        if folder_id is not None or collection_id is None:
            raise PageIndexAPIError(
                "get_metadata_schema(folder_id) is cloud-only — in local mode, the "
                "documents of a collection have metadata fields: pass collection_id.")
        self._require_collection(collection_id, "Failed to get metadata schema")
        documents = self._documents_in(collection_id)
        return {"collection_id": collection_id, "documents": len(documents),
                "schema": _learned(_fields(documents))}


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
