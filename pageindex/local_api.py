"""Local implementation of the PageIndex SDK surface: documents, folders and
collections in a PageDB database.

The library may also be one that another program keeps, whose documents may be
waiting to be processed, or have an outline still being built."""
from __future__ import annotations

import base64
import json
import multiprocessing
import operator
import os
import sys
import unicodedata
import uuid
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import cache
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Sequence

# utils, which loads the LLM libraries, is imported where it is used: reading a
# library (`pageindex mcp`) takes none of them.
from .errors import PageIndexAPIError
from .local_search import passages, without_common_words
from .naming import sanitize_filename, validate_folder_name

# The longest side of a page's picture, the size the cloud's chat sees one at.
_PAGE_SIDE = 1320

# The most get_page_image() and zoom_in() draw a page, or a part of one, at.
_LARGE = {"dpi": 600, "max_side": 1568}

# What Relevance Search judges: a page's text up to here, and a document by its
# first pages'.
_JUDGED_PAGE_CHARACTERS = 20_000
_JUDGED_DOCUMENT_CHARACTERS = 8_000
_JUDGED_DOCUMENT_PAGES = 50

# The key in a PageDB document's metadata for what this SDK keeps of its own. It
# is there and empty while the document is being submitted.
_OURS = "pageindex"
# The stage in which a program that builds outlines records how far it is.
_OUTLINE_STAGE = "outline"
# The name of the PageDB collection that the library's own documents are in, those in
# none of its collections: PageDB has every document in one.
_LIBRARY = "PageIndex library"


def installed() -> bool:
    spec = find_spec("pagedb")
    # A folder of that name, as under storage_path=".", imports with no origin.
    return spec is not None and spec.origin is not None


def _require_pagedb() -> None:
    if not installed():
        raise PageIndexAPIError(
            "Local documents are kept in PageDB, which is not installed: pip install pagedb")


def is_library(folder: Path) -> bool:
    return (folder / "collection.db").is_file()


def library_at(storage_path) -> Path:
    """The library's folder for local mode's ``storage_path``, which may be yet to be
    made."""
    _require_pagedb()
    storage = Path(storage_path).expanduser()
    library, old = storage / "pagedb" / "documents", storage / "docs"
    if not is_library(library) and any(old.glob("*/doc.json")):
        raise PageIndexAPIError(
            f"The documents in {old} were kept by PageIndex 0.8.13 or earlier, as JSON "
            "files, which this version does not read. Submit their PDFs again with "
            "another storage path, or move that folder away first.")
    return library


def library_in(folder) -> Path:
    """The folder of a library that another program keeps, which must be there: a
    mistyped path is an error, never a new, empty library."""
    _require_pagedb()
    import pagedb
    library = Path(folder).expanduser().absolute()
    if not is_library(library):
        raise PageIndexAPIError(f"No library at {library}")
    try:
        pagedb.PageDB(library)
    except (pagedb.PageDBError, ValueError) as e:
        raise PageIndexAPIError(f"Cannot open the library at {library}: {e}") from e
    return library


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
    """Backs PageIndexClient's local mode. One instance per client. The documents are in
    the PageDB database in the folder ``library``, by default the one that
    ``storage_path`` has. ``search_api``, a CloudAPI, is for Relevance Search; without one
    it is Keyword Search."""

    def __init__(self, storage_path: str, summary_model: str | None = None,
                 index_backend: dict | None = None,
                 summary_max_words: int | None = None,
                 summary_concurrency: int | None = None,
                 use_embedded_toc: bool = True,
                 optimize: str = "full",
                 summary_reasoning_effort: str | None = None,
                 library: Path | None = None, search_api=None):
        self._library = library or library_at(storage_path)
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

    # ── the database ──

    def _db(self):
        """Opened for each call, which takes under a millisecond, so a client stays
        picklable and safe to fork."""
        import pagedb
        return pagedb.PageDB(self._library)

    def _places(self) -> dict:
        """PageDB's collections by ID, oldest first, and by None the one of the library's
        own documents. That one has the folder's name: as its ID, when it was made here,
        or as its name, which PageDB gives it in a library older than 0.1.0a7."""
        places: dict = {}
        for place in self._db().list_collections() if is_library(self._library) else []:
            own = None not in places and self._library.name in (place.id, place.name)
            places[None if own else place.id] = place
        return places

    def _own(self):
        """The collection of the library's own documents, made if need be."""
        return self._places().get(None) or self._db().create_collection(
            _LIBRARY, id=self._library.name, exist_ok=True)

    def _collection(self, collection_id: str, error_prefix: str):
        place = self._places().get(collection_id) if collection_id is not None else None
        if place is None:
            raise PageIndexAPIError(
                f"{error_prefix}: Collection not found: {collection_id!r}.",
                status_code=404)
        return place

    def _find(self, doc_id: str) -> tuple:
        """The document and the ID of the collection it is in, None for the library's own.
        (None, None) when there is no such document."""
        import pagedb
        for collection_id, place in self._places().items() if isinstance(doc_id, str) else ():
            try:
                return place.get_document(doc_id), collection_id
            except pagedb.NotFoundError:
                pass
        return None, None

    def _require_doc(self, doc_id: str, error_prefix: str) -> tuple:
        """As ``_find``, of a document whose submission is done."""
        document, collection_id = self._find(doc_id)
        if document is None or document.metadata.get(_OURS) == {}:
            raise PageIndexAPIError(
                f"{error_prefix}: Document not found", status_code=404)
        return document, collection_id

    def _listed(self, places: dict | None = None, folder: str = "",
                recursive: bool = True) -> list[dict]:
        """The documents in ``folder`` of these of the ``_places()``, by default all, last
        added first: another program's may have been added in the same second."""
        return [_meta(document, collection_id)
                for collection_id, place in (
                    self._places() if places is None else places).items()
                for document in reversed(
                    place.list_documents(folder=folder, recursive=recursive))
                if document.metadata.get(_OURS) != {}]

    @contextmanager
    def _lock(self):
        """Every change is made under it, for what is checked first to hold still. One that
        PageDB refuses, as a folder where a document is, is an error of this package."""
        import pagedb
        with _locked(self._library.parent / ".lock"):
            try:
                yield
            except pagedb.ConflictError as e:
                raise PageIndexAPIError(
                    f"Failed to change the library: {e}", status_code=409) from e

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
        """``cloud_outline`` makes the outline in the cloud, given the PDF's path: that of
        ``outline_structure`` and ``tier``."""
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
            if value is not None and cloud_outline is None:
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

        self._check_fields(metadata, collection_id, "Failed to submit document")
        if collection_id is None:
            path = f"{folder}/"
        with self._added(file_path, doc_name, path, collection_id) as document:
            if document.metadata.get(_OURS) != {}:  # that very file is there already
                from .client import _serves
                usage, ours = _usage(), _ours(document)
                if metadata is not None:
                    with self._lock():
                        self._check_fields(metadata, collection_id, "Failed to submit document")
                        _keep(document, **{**document.metadata.get(_OURS, {}),
                                           "metadata": metadata})
                if cloud_outline is not None and not (ours.get("tier") and _serves(
                        ours, tier or ("standard" if outline_structure else None),
                        outline_structure)):
                    self._replace_outline(document, cloud_outline, usage)
                return {"doc_id": document.id, "name": document.name, "usage": usage}
            try:
                return self._index(document, file_path, mode, metadata, collection_id,
                                   cloud_outline)
            except BaseException:
                unfinished, _ = self._find(document.id)
                if unfinished is not None and unfinished.metadata.get(_OURS) == {}:
                    self._remove(document.id)
                raise

    @contextmanager
    def _added(self, *args):
        """``_add``'s document, for one submission of its file at a time: a second one
        waits for the first, and goes by what came of it."""
        while True:
            document = self._add(*args)
            with _locked(Path(document.file_path), "rb"):
                document, _ = self._find(document.id)
                if document is not None:  # else the first failed, and removed it
                    yield document
                    return

    def _add(self, file_path: str, doc_name: str, path: str | None,
             collection_id: str | None):
        """The file as a PageDB document at ``path``, or the one that has it there
        already. A new one is unfinished: its place is taken, and nothing lists it."""
        import pagedb
        try:
            # name_fields: it is found by its description beside its file name, not by the
            # PDF's own title, PageDB's default, which is often a number or that of
            # another file.
            self._db().configure(max_side=_PAGE_SIDE, name_fields=[f"{_OURS}.description"])
            place = self._own() if collection_id is None else self._collection(
                collection_id, "Failed to submit document")
            return place.add_document(
                file_path, filename=doc_name, path=path, metadata={_OURS: {}})
        except PageIndexAPIError:
            raise
        except Exception as e:
            raise PageIndexAPIError(
                f"Failed to submit document: {e}",
                status_code=409 if isinstance(e, pagedb.ConflictError) else None) from e

    def _index(self, document, file_path: str, mode: str, metadata: dict | None,
               collection_id: str | None,
               cloud_outline: Callable[[str], dict] | None) -> dict[str, Any]:
        from .utils import remove_fields
        prefix, doc_id = "Failed to submit document", document.id
        page_texts = [page.text or "" for page in document]
        if not any(text.strip() for text in page_texts):
            raise PageIndexAPIError(
                "Failed to submit document: the PDF has no text. All pages are "
                "blank or scans, and scans need PageIndex Cloud."
            )
        usage = _usage()
        structure, description, job = self._outlined(
            prefix, file_path, page_texts, usage, cloud_outline)

        with self._lock():
            self._check_fields(metadata, collection_id, prefix)
            document, _ = self._find(doc_id)  # as it is now: its folder may have been moved
            if document is None:
                raise PageIndexAPIError(
                    f"{prefix}: it was deleted meanwhile.", status_code=404)
            document.set_outline(_encodable(remove_fields(structure, fields=["text"])))
            # Last: from here on the document is there for others.
            _keep(document, description=description, createdAt=_now_iso(),
                  metadata=metadata, mode=mode,
                  **{key: job[key] for key in ("tier", "outline_structure") if job})
        return {"doc_id": doc_id, "name": document.name, "usage": usage}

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

    def _replace_outline(self, document, cloud_outline: Callable[[str], dict],
                         usage: dict) -> None:
        from .utils import remove_fields
        prefix = "Failed to submit document"
        structure, description, job = self._outlined(
            prefix, str(document.file_path), [page.text or "" for page in document],
            usage, cloud_outline)
        with self._lock():
            # As it is now: it may have been moved, or deleted, meanwhile.
            document, _ = self._require_doc(document.id, prefix)
            ours = _ours(document)
            document.set_outline(_encodable(remove_fields(structure, fields=["text"])))
            _keep(document, **{
                "createdAt": document.created_at, **ours,
                "description": description or ours.get("description"), "mode": "cloud",
                "tier": job["tier"], "outline_structure": job["outline_structure"]})

    @staticmethod
    def _check_page_bounds(structure: list, page_count: int, prefix: str) -> None:
        """The tree (pdfium) and stored pages (PageDB) come from different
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

    def get_tree(self, doc_id: str) -> list:
        """The document's tree as it is kept, with its summaries."""
        return _tree(self._require_doc(doc_id, "Failed to get tree result")[0])

    def get_outline(self, doc_id: str, format: str = "json") -> dict[str, Any]:
        """The document's tree as an outline, in the cloud's shape: as the cloud made
        it, or flat unless a heading has one below it."""
        from .utils import outline_headings, outline_text
        document, _ = self._require_doc(doc_id, "Failed to get outline")
        ours = _ours(document)
        outline = list(outline_headings(_tree(document)))
        structure = ours.get("outline_structure") or (
            "hierarchical" if any(h["level"] > 1 for h in outline) else "flat")
        flat = structure == "flat"
        if flat:
            outline = [{"title": h["title"], "page": h["page"]} for h in outline]
        return {
            "doc_id": doc_id,
            "status": "completed",
            "index_status": "completed",
            "outline_structure": structure,
            "tier": ours.get("tier"),
            "result": {
                "pages": document.page_count,
                "outline": (outline_text(outline, flat)
                            if format == "text" else outline),
            },
        }

    def get_ocr(self, doc_id: str, format: str = "page") -> dict[str, Any]:
        """The document's pages; ``format`` is the cloud's, here always "page"."""
        document, _ = self._require_doc(doc_id, "Failed to get page content")
        return {
            "doc_id": document.id,
            "status": "completed",
            "retrieval_ready": True,
            "result": [{"page_index": page.number, "markdown": page.text or ""}
                       for page in document],
            "metadata": _ours(document).get("metadata"),
            "features": {},
        }

    # ── document management ──

    def _shown(self, metas: list[dict]) -> list[dict[str, Any]]:
        id_of = self._folder_ids()
        return [{**{key: meta[key] for key in
                    ("id", "name", "description", "status", "createdAt", "pageNum",
                     "collectionId", "metadata")},
                 # A collection's folders have no ID, and may be named as the library's.
                 "folderId": None if meta["collectionId"] else id_of(meta["folder"]),
                 "path": meta["path"],
                 # Of a document whose processing, by another program, failed.
                 **({"error": meta["error"]} if meta["error"] else {})} for meta in metas]

    def get_document(self, doc_id: str) -> dict[str, Any]:
        return self._shown([_meta(*self._require_doc(
            doc_id, "Failed to get document metadata"))])[0]

    def get_page_image(self, doc_id: str, page: int,
                       box: Sequence[float] | None = None) -> bytes:
        prefix = "Failed to get page image"
        document, _ = self._require_doc(doc_id, prefix)
        if type(page) is not int or not 1 <= page <= document.page_count:
            raise PageIndexAPIError(
                f"{prefix}: the document has pages 1 to {document.page_count}, "
                f"not {page!r}.")
        if box is not None:
            try:
                x0, y0, x1, y1 = box = tuple(map(float, box))
            except (TypeError, ValueError):
                x0 = y0 = x1 = y1 = 0.0
            if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
                raise PageIndexAPIError(
                    f"{prefix}: box takes 4 fractions of the page, x0 < x1 and y0 < y1.")
        try:
            return document.get_page(page).render(region=box, format="jpeg", **_LARGE).data
        except Exception as e:
            raise PageIndexAPIError(f"{prefix}: {e}") from e

    def draw(self, doc_id: str, page: int, box=None) -> tuple[bytes, str]:
        """A page's picture for a model, and its media type: a whole page at the
        size the cloud's chat sees one, a part of it larger."""
        row = self._require_doc(doc_id, "Failed to draw the page")[0].get_page(page)
        if box is not None:
            picture = row.render(region=box, format="jpeg", **_LARGE)
        elif row.read_as == "image":
            picture = row.image  # stored when the document was added
        else:
            picture = row.render(max_side=_PAGE_SIDE, format="jpeg")
        return picture.data, picture.media_type

    def picture_pages(self, doc_id: str) -> list[int]:
        document, _ = self._require_doc(doc_id, "Failed to read the pages")
        return [page.number for page in document if page.read_as == "image"]

    def outline_building(self, doc_id: str) -> bool:
        document, _ = self._find(doc_id)
        return document is not None and any(
            stage["name"] == _OUTLINE_STAGE and stage["status"] in ("pending", "running")
            for stage in document.get_stages())

    def search(self, questions: list[str], doc_ids: list[str]) -> list:
        """Per question, the pages of these documents that have its words, best
        first, as (doc_id, page, score)."""
        places = self._holding(doc_ids)
        for place in places[1:]:
            # Into the index first: a score depends on all that is in it.
            place.bm25_search_pages("", doc_ids=doc_ids)
        # No limit: a range of pages may be picked from these, and none be of the best.
        return [sorted(((hit.doc_id, hit.page, hit.score) for place in places
                        for hit in place.bm25_search_pages(without_common_words(question),
                                                           doc_ids=doc_ids, limit=sys.maxsize)),
                       key=lambda hit: -hit[2])
                for question in questions]

    def search_names(self, questions: list[str], doc_ids: list[str]) -> list:
        """Per question, those of these documents whose file names have its words,
        as {doc_id: score}."""
        places = self._holding(doc_ids)
        for place in places[1:]:
            place.bm25_search_names("", doc_ids=doc_ids)
        return [{doc_id: score for place in places
                 for doc_id, score in place.bm25_search_names(
                     without_common_words(question), doc_ids=doc_ids, limit=sys.maxsize)}
                for question in questions]

    def _holding(self, doc_ids: list[str]) -> list:
        """The PageDB collections that have any of these documents: a search is of one."""
        wanted = set(doc_ids)
        return [place for place in self._places().values() if wanted and not
                wanted.isdisjoint(document.id for document in place.list_documents())]

    @property
    def relevance_search(self) -> bool:
        """Whether a search is Relevance Search, which sends the API what it searches."""
        return self._search_api is not None

    def judge_pages(self, doc_id: str, questions: list[str],
                    first: int, last: int) -> tuple[dict[int, list[float]], list[int]]:
        """How likely each page from ``first`` to ``last`` is to help answer each
        question, and the pages that could not be judged."""
        from .local_relevance_search import scores
        document, _ = self._require_doc(doc_id, "Failed to search pages")
        return scores(self._search_api, "page", "page", questions, (
            {"page": page.number, "text": (page.text or "")[:_JUDGED_PAGE_CHARACTERS],
             **self._picture(page)} for page in document.get_page(range(first, last + 1))))

    def judge_documents(self, documents: list[dict], questions: list[str],
                        ) -> tuple[dict[str, list[float]], list[str]]:
        """How likely each of these listed documents is to have what answers each
        question, by its name, metadata and first pages, and those that could not be
        judged."""
        from .local_relevance_search import scores

        def sent(document: dict) -> dict[str, Any]:
            pages = self._require_doc(document["id"], "Failed to search documents")[0].get_page(
                range(1, min(document["pageNum"], _JUDGED_DOCUMENT_PAGES) + 1))
            texts = ((page.text or "").strip() for page in pages)
            return {"id": document["id"], "name": document["name"],
                    "metadata": document.get("metadata"),
                    "text": "\n\n".join(filter(None, texts))[:_JUDGED_DOCUMENT_CHARACTERS],
                    **self._picture(pages[0])}
        return scores(self._search_api, "document", "id", questions, map(sent, documents))

    def _picture(self, page) -> dict[str, str]:
        """The page's picture to send, when it is one."""
        return ({"image": base64.b64encode(page.image.data).decode()}
                if page.read_as == "image" else {})

    def beginning(self, doc_id: str) -> str:
        """The first page's text on one line, "" when it has none."""
        page = self._require_doc(doc_id, "Failed to read the document")[0].get_page(1)
        return " ".join((page.text or "").split())

    def passages(self, doc_id: str, question: str, pages: list[int]) -> dict[int, str]:
        """Where each of these pages has the question's words, by page number."""
        document, _ = self._require_doc(doc_id, "Failed to search pages")
        return passages(question, {
            page.number: page.text or "" for page in document.get_page(pages)})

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
        with self._lock():
            document, held = self._require_doc(doc_id, prefix)
            kept = _ours(document).get("metadata")
            place, target = held, document.path
            if folder_id is not None:
                place, target = None, f"{self._folder_path(folder_id, prefix)}/"
            elif path is not None or collection_id not in (None, held):
                place, target = collection_id, path or "/"
            if metadata is not None:
                _check_metadata(metadata, prefix)
                kept = {key: value for key, value in {**(kept or {}), **metadata}.items()
                        if value is not None}
            self._check_fields(kept, place, prefix)
            if (place, target) != (held, document.path):
                left = document.path.rpartition("/")[0]
                document = (self._own() if place is None else self._collection(
                    place, prefix)).move_document(doc_id, target)
                self._drop_emptied(held, left)
            if metadata is not None:
                _keep(document, **{**document.metadata.get(_OURS, {}), "metadata": kept})
            shown, = self._shown([_meta(document, place)])
        return {"doc_id": doc_id, **{key: shown[key] for key in (
            "metadata", "folderId", "collectionId", "path")}}

    def _remove(self, doc_id: str) -> bool:
        document, collection_id = self._find(doc_id)
        if document is None:
            return False
        deleted = self._places()[collection_id].delete_document(doc_id)
        self._drop_emptied(collection_id, document.path.rpartition("/")[0])
        return deleted

    def _drop_emptied(self, collection_id: str | None, folder: str) -> None:
        """A collection has the folders its documents' paths name and no other: PageDB
        keeps a folder that was emptied, where a document could not go."""
        import pagedb
        if collection_id is not None:
            try:
                while folder:
                    self._places()[collection_id].delete_folder(folder, recursive=False)
                    folder = folder.rpartition("/")[0]
            except (pagedb.ConflictError, pagedb.NotFoundError):
                pass  # it has documents still, or another program took it away

    def delete_document(self, doc_id: str) -> dict[str, Any]:
        if not self._remove(doc_id):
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
        if collection_id is not None:
            if folder_id is not None:
                raise PageIndexAPIError(
                    f"{prefix}: collection_id cannot be combined with folder_id.",
                    status_code=400)
            if path is None:
                metas = self._documents_in(collection_id, prefix)
            else:  # the folder's documents, or the one document at it
                place = _collection_path(path, prefix)
                metas = self._documents_in(collection_id, prefix, place, recursive) or [
                    meta for meta in self._documents_in(collection_id, prefix)
                    if meta["path"] == place]
        elif folder_id is not None:
            own = {key: place for key, place in self._places().items() if key is None}
            metas = self._listed(own, folder, recursive)
        else:
            metas = self._listed()
        if name is not None:
            metas = [m for m in metas if m["name"] == name]
        if meets is not None:
            metas = [m for m in metas if meets(m["metadata"] or {})]
        metas.sort(key=lambda m: m["createdAt"], reverse=True)
        documents = [{**document, "features": {}}
                     for document in self._shown(metas[offset:offset + limit])]
        return {
            "documents": documents,
            "total": len(metas),
            "limit": limit,
            "offset": offset,
        }

    # ── folders ──

    def _folders(self) -> dict[str, dict]:
        """The library's folders by path, sorted: each with its ID and metadata, and its
        folders and documents, as PageDB's folder tree has them."""
        def under(tree):
            for folder in tree["folders"].values():
                yield folder["path"], folder
                yield from under(folder)
        own = self._places().get(None)
        return {} if own is None else dict(sorted(under(own.get_folder_tree())))

    def _folder_ids(self) -> Callable[[str], str | None]:
        """Gives a folder's ID for its path, None for the library root's."""
        folders = cache(self._folders)
        return lambda path: folders()[path]["id"] if path in folders() else None

    def _folder_path(self, folder_id: str | None, error_prefix: str) -> str:
        """The folder's path, "" for the library root, once it is there."""
        if folder_id in (None, "", "root"):
            return ""
        for path, folder in self._folders().items():
            if folder["id"] == folder_id:
                return path
        raise PageIndexAPIError(
            f"{error_prefix}: Folder not found: {folder_id!r}.", status_code=404)

    def create_folder(self, name: str, description: str | None = None,
                      parent_folder_id: str | None = None) -> dict[str, Any]:
        prefix = "Failed to create folder"
        with self._lock():
            path = self._folder_named(name, parent_folder_id, prefix)
            if path in self._folders():
                raise PageIndexAPIError(
                    f"{prefix}: {path!r} already exists.", status_code=400)
            folder_id = "fld-" + uuid.uuid4().hex
            self._own().create_folder(
                path, id=folder_id, metadata=_encodable({"description": description}))
        return {"folder": next(folder for folder in self.list_folders()["folders"]
                               if folder["id"] == folder_id)}

    def _folder_named(self, name: str, parent_folder_id: str | None, prefix: str) -> str:
        """The path of a folder of that name in the parent folder."""
        try:
            name = validate_folder_name(name)
        except ValueError as e:
            raise PageIndexAPIError(f"{prefix}: {e}") from e
        path = _joined_path(self._folder_path(parent_folder_id, prefix), name)
        if path == "root":
            raise PageIndexAPIError(f'{prefix}: "root" names the library root.')
        return path

    def update_folder(self, folder_id: str, name: str | None = None,
                      description: str | None = None,
                      parent_folder_id: str | None = None) -> dict[str, Any]:
        """``parent_folder_id`` is "root" for the library root."""
        prefix = "Failed to update folder"
        with self._lock():
            source = self._folder_path(folder_id, prefix)
            if not source:
                raise PageIndexAPIError(f"{prefix}: the library root is not a folder.")
            id_of = self._folder_ids()
            parent, _, old_name = source.rpartition("/")
            target = source if name is parent_folder_id is None else self._folder_named(
                old_name if name is None else name,
                id_of(parent) if parent_folder_id is None else parent_folder_id, prefix)
            metadata = self._folders()[source]["metadata"]
            if target != source:
                if _in_folder(target, source):
                    raise PageIndexAPIError(
                        f"{prefix}: a folder cannot be moved into itself.", status_code=400)
                if target in self._folders():
                    raise PageIndexAPIError(
                        f"{prefix}: {target!r} already exists.", status_code=409)
                self._own().move_folder(source, target)
            if description is not None:
                metadata = {**metadata, "description": description}
                self._own().set_folder_metadata(target, _encodable(metadata))
        return {"folder": {
            "id": folder_id, "name": target.rpartition("/")[2],
            "description": metadata.get("description"),
            "parent_folder_id": id_of(parent) if parent_folder_id is None else (
                None if parent_folder_id == "root" else parent_folder_id)}}

    def move_collection_folder(self, collection_id: str, path: str,
                               new_path: str) -> dict[str, Any]:
        prefix = "Failed to update folder"
        source, target = (_collection_path(one, prefix) for one in (path, new_path))
        if not source or not target:
            raise PageIndexAPIError(
                f"{prefix}: a collection's top is not a folder.", status_code=400)
        with self._lock():
            documents = len(self._documents_in(collection_id, prefix, source))
            if not documents:
                raise PageIndexAPIError(
                    f"{prefix}: no folder at path {source!r} in this collection.",
                    status_code=404)
            if target != source:
                if _in_folder(target, source):
                    raise PageIndexAPIError(
                        f"{prefix}: a folder cannot be moved into itself.", status_code=400)
                if self._documents_in(collection_id, prefix, target):
                    raise PageIndexAPIError(
                        f"{prefix}: {target!r} already exists.", status_code=409)
                self._collection(collection_id, prefix).move_folder(source, target)
                self._drop_emptied(collection_id, source.rpartition("/")[0])
        return {"collection_id": collection_id, "path": target,
                "document_count": documents}

    def list_folders(self, parent_folder_id: str | None = None) -> dict[str, Any]:
        parent = self._folder_path(parent_folder_id, "Failed to list folders")
        id_of = self._folder_ids()
        folders = [{
            "id": folder["id"],
            "name": path.rpartition("/")[2],
            "description": folder["metadata"].get("description"),
            "parent_folder_id": id_of(path.rpartition("/")[0]),
            "created_at": None,
            "updated_at": None,
            "file_count": len(folder["documents"]),
            "children_count": len(folder["folders"]),
        } for path, folder in self._folders().items()
            if parent_folder_id is None or path.rpartition("/")[0] == parent]
        return {"folders": folders, "total": len(folders)}

    def list_collection_folders(self, collection_id: str) -> dict[str, Any]:
        counts: Counter = Counter()
        for meta in self._documents_in(collection_id, "Failed to list folders"):
            folder = meta["folder"]
            while folder:
                counts[folder] += 1
                folder = folder.rpartition("/")[0]
        return {"folders": [{"path": path, "document_count": counts[path]}
                            for path in sorted(counts)], "total": len(counts)}

    def delete_folder(self, folder_id: str) -> dict[str, Any]:
        prefix = "Failed to delete folder"
        with self._lock():
            folder = self._folder_path(folder_id, prefix)
            if not folder:
                raise PageIndexAPIError(f"{prefix}: the library root is not a folder.")
            folders = sum(_in_folder(path, folder) for path in self._folders())
            documents = self._own().delete_folder(folder, recursive=True)
        return {"folder_id": folder_id, "deleted": True, "deleted_documents": documents,
                "deleted_folders": folders, "surviving_folders": 0}

    # ── collections ──

    def _check_fields(self, metadata: dict | None, collection_id: str | None,
                      error_prefix: str) -> None:
        """That a document's collection is there, and that its metadata has only the
        fields declared for it, of their types. In a collection with none declared,
        each value is of the type which the documents there have it in."""
        if collection_id is None:
            return
        declared = self._collection(collection_id, error_prefix).metadata.get("fields")
        fields = (_fields(self._documents_in(collection_id, error_prefix))
                  if declared is None else declared)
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

    def _documents_in(self, collection_id: str, error_prefix: str, folder: str = "",
                      recursive: bool = True) -> list[dict]:
        return self._listed({collection_id: self._collection(collection_id, error_prefix)},
                            folder, recursive)

    def create_collection(self, name: str, description: str | None = None,
                          fields: dict | None = None) -> dict[str, Any]:
        prefix = "Failed to create collection"
        _check_declaration(fields or {}, prefix)
        with self._lock():
            collection_id = "col-" + uuid.uuid4().hex
            name = self._collection_name(name, collection_id, prefix)
            self._own()  # the older of the two, should this one have the folder's name
            self._db().create_collection(name, id=collection_id, metadata=_encodable({
                "description": description, "createdAt": _now_iso(),
                **({} if fields is None else {"fields": fields})}))
        return {"collection": {"id": collection_id, "name": name,
                               "description": description}}

    def update_collection(self, collection_id: str, name: str | None = None,
                          description: str | None = None) -> dict[str, Any]:
        prefix = "Failed to update collection"
        with self._lock():
            place = self._collection(collection_id, prefix)
            if name is not None:
                name = self._collection_name(name, collection_id, prefix)
            place = self._db().update_collection(
                collection_id, name=name, metadata=None if description is None else
                _encodable({**place.metadata, "description": description}))
        return {"collection": {"id": collection_id, "name": place.name,
                               "description": place.metadata.get("description")}}

    def _collection_name(self, name: str, collection_id: str, error_prefix: str) -> str:
        """``name`` as the collection takes it, once no other collection has it."""
        name = _encodable(name.strip())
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
        return {key: place.name for key, place in self._places().items() if key}

    def list_collections(self) -> dict[str, Any]:
        collections = [{
            "id": collection_id,
            "name": place.name,
            "description": place.metadata.get("description"),
            "metadata_schema": {"fields": place.metadata["fields"]}
            if "fields" in place.metadata else _learned({
                key: {"type": field["type"]}
                for key, field in _fields(self._listed({collection_id: place})).items()}),
            "created_at": place.metadata.get("createdAt") or place.created_at,
            "document_count": place.document_count,
        } for collection_id, place in reversed(self._places().items()) if collection_id]
        return {"collections": collections, "total": len(collections)}

    def delete_collection(self, collection_id: str) -> dict[str, Any]:
        with self._lock():
            documents = self._collection(
                collection_id, "Failed to delete collection").document_count
            self._db().delete_collection(collection_id)
        return {"collection_id": collection_id, "deleted": True,
                "deleted_documents": documents}

    # ── metadata fields: only a collection declares them ──

    def field_descriptions(self, collection_id: str | None = None) -> dict[str, str]:
        """What declared fields mean, by name: the collection's, or those of every
        collection that are described in one way everywhere."""
        said: dict[str, set[str]] = {}
        for place_id, place in self._places().items():
            if collection_id not in (None, place_id):
                continue
            for key, field in place.metadata.get("fields", {}).items():
                if field.get("description"):
                    said.setdefault(key, set()).add(field["description"])
        return {key: texts.pop() for key, texts in said.items() if len(texts) == 1}

    def get_metadata_schema(self, folder_id: str | None = None,
                            collection_id: str | None = None) -> dict[str, Any]:
        if collection_id is None or folder_id is not None:
            raise PageIndexAPIError(
                "Locally only collections have metadata fields; documents in folders take "
                "any metadata. Pass collection_id alone.")
        prefix = "Failed to get metadata schema"
        documents = self._documents_in(collection_id, prefix)
        declared = self._collection(collection_id, prefix).metadata.get("fields")
        fields = _fields(documents)
        nothing = {"number": {"min": None, "max": None}, "string": {"values": []}}
        return {"collection_id": collection_id, "documents": len(documents), "schema": (
            _learned(fields) if declared is None else {"fields": {
                key: {**field, "documents": 0, **nothing.get(field["type"], {}),
                      **fields.get(key, {})} for key, field in declared.items()}})}


def _usage() -> dict[str, Any]:
    """The tokens of no model call, in the shape those of indexing are summed in."""
    return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0,
            "prompt_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
            "completion_tokens_details": {"reasoning_tokens": 0}}


@contextmanager
def _locked(file: Path, mode: str = "w"):
    """Cross-process mutex on ``file`` for check-then-write sequences. fcntl
    is absent on Windows, where the pre-existing best-effort behavior stays,
    as it does without the file, when ``mode`` does not make it."""
    try:
        import fcntl
        file.parent.mkdir(parents=True, exist_ok=True)
        handle = open(file, mode)
    except (ImportError, FileNotFoundError):
        yield
        return
    with handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _ours(document) -> dict:
    """What this SDK keeps of a document: its ``metadata``, description and so on. Of one
    another program added, PageDB's metadata is that."""
    return document.metadata.get(_OURS) or {"metadata": document.metadata or None}


def _keep(document, **ours) -> None:
    document.update_metadata({_OURS: _encodable(ours)})


def _meta(document, collection_id: str | None) -> dict[str, Any]:
    ours, folder = _ours(document), document.path.rpartition("/")[0]
    return {
        "id": document.id,
        "name": document.name,
        "description": ours.get("description"),
        "status": "completed" if document.status == "ready" else document.status,
        "error": document.error,
        "createdAt": ours.get("createdAt") or document.created_at,
        "pageNum": document.page_count or 0,
        "collectionId": collection_id,
        "path": document.path,
        "folder": folder,
        "metadata": ours.get("metadata"),
    }


def _tree(document) -> list:
    # Only a document submitted here has its time there: a change of another program's
    # document adds the key too.
    if "createdAt" in _ours(document):
        return document.get_outline("json") or []
    # Another program's outline may have any shape: PageDB finds the headings.
    return _nested(document.get_outline("headings") or [], document.page_count or 0)


def _nested(headings: list[dict], page_count: int) -> list:
    """PageDB's {title, level, page} headings as a tree. A section ends on the page where
    the next at its level or above starts, which the two may share, or on the last. A
    page that the document does not have counts as none."""
    pages = [heading["page"] if heading["page"] in range(1, page_count + 1) else None
             for heading in headings]
    tree: list = []
    above: list[tuple[int, list]] = []
    for i, heading in enumerate(headings):
        level, start = heading["level"], pages[i]
        while above and above[-1][0] >= level:
            above.pop()
        node = {"title": heading["title"], "start_index": start, "nodes": []}
        if start is not None:
            node["end_index"] = max(start, next(
                (pages[j] for j in range(i + 1, len(headings))
                 if headings[j]["level"] <= level and pages[j] is not None), page_count))
        (above[-1][1] if above else tree).append(node)
        above.append((level, node["nodes"]))
    return tree


def _encodable(value):
    """``value`` with each lone surrogate replaced, which PageDB refuses."""
    return json.loads(json.dumps(value, ensure_ascii=False).encode("utf-8", "replace"))


def _joined_path(folder: str, name: str) -> str:
    return f"{folder}/{name}" if folder else name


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


def _in_folder(path: str, folder: str) -> bool:
    """Whether the path is ``folder`` or under it."""
    return path == folder or path.startswith(f"{folder}/")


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


def _check_declaration(fields: dict, error_prefix: str) -> None:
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
