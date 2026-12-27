"""Local documents kept in PageDB, whose collection is a folder of PDFs with folders of
its own. The methods are those of local_store's DocStore. One PageDB collection is the
whole library, as PageDB scores a page against the others of its collection only: what
is in one of the SDK's collections is under a folder named by its id, which ``folders``
leaves out.

The library may also be one that another program keeps, whose documents may be
waiting to be processed, or have an outline still being built."""
from __future__ import annotations

import json
import os
import shutil
import sys
import uuid
from importlib.util import find_spec
from pathlib import Path

from .errors import PageIndexAPIError
from .local_search import without_common_words
from .local_store import (COLLECTIONS, FOLDER_DETAILS, PAGE_SIDE, _read_list, _write_json_atomic,
                          locked)

#: The key in a PageDB document's metadata for what this SDK keeps of its own. It
#: is there and empty while the document is being submitted.
_OURS = "pageindex"
#: The stage in which a program that builds outlines records how far it is.
_OUTLINE_STAGE = "outline"


def installed() -> bool:
    spec = find_spec("pagedb")
    # A folder of that name, as under storage_path=".", imports with no origin.
    return spec is not None and spec.origin is not None


def library_path(storage_path) -> Path:
    """The library's folder, for local mode's ``storage_path``."""
    return Path(storage_path).expanduser() / "pagedb" / "documents"


class PageDBStore:
    """Opens PageDB for each call, which takes under a millisecond, so a client stays
    picklable and safe to fork."""

    def __init__(self, folder: Path):
        self._folder = folder
        self._collections = folder.parent / COLLECTIONS
        self._folder_details = folder.parent / FOLDER_DETAILS

    def exists(self) -> bool:
        return (self._folder / "collection.db").is_file()

    def _collection(self):
        import pagedb
        return pagedb.PageDB(self._folder.parent).create_collection(
            self._folder.name, exist_ok=True)

    def _document(self, doc_id: str):
        """The document, or None when there is none, or none yet."""
        if not isinstance(doc_id, str) or not self.exists():
            return None
        import pagedb
        try:
            document = self._collection().get_document(doc_id)
        except pagedb.NotFoundError:
            return None
        return None if document.metadata.get(_OURS) == {} else document

    def lock(self):
        return locked(self._folder.parent)

    # ── documents ──
    def add_pdf(self, doc_id: str, pdf: str) -> "list[str] | None":
        collection = self._collection()
        # name_fields: found by its description beside its file name, not by the PDF's own
        # title, PageDB's default, which is often a number or that of another file.
        collection.configure(max_side=PAGE_SIDE, name_fields=[f"{_OURS}.description"])
        document = collection.add_document(
            pdf, id=doc_id, path=f"{doc_id}.pdf", metadata={_OURS: {}})
        return [page.text or "" for page in document]

    def save_document(self, doc_id: str, meta: dict, tree: list, pages: list) -> None:
        """Of the document ``add_pdf`` left: PageDB has the pages already."""
        document = self._collection().get_document(doc_id)
        document.set_outline(_encodable(tree))
        document.move(_path(meta))
        document.update_metadata({_OURS: _encodable({
            key: meta[key] for key in ("description", "createdAt", "metadata", "mode",
                                       "tier", "outline_structure", "collectionId")
            if key in meta})})

    def update_meta(self, doc_id: str, **changes) -> None:
        document = self._document(doc_id)
        meta = {**_meta(document), **changes}
        if "folderId" in changes:
            left = document.path.rpartition("/")[0]
            document.move(_path(meta))
            self._drop_emptied(left)
        if "metadata" in changes or "collectionId" in changes:
            document.update_metadata({_OURS: _encodable({
                **document.metadata.get(_OURS, {}), "metadata": meta.get("metadata"),
                "collectionId": meta.get("collectionId")})})

    def get_meta(self, doc_id: str) -> "dict | None":
        document = self._document(doc_id)
        return None if document is None else _meta(document)

    def get_tree(self, doc_id: str) -> "list | None":
        document = self._document(doc_id)
        if document is None:
            return None
        if _OURS in document.metadata:
            return document.get_outline("json") or []
        # Another program's outline may have any shape: PageDB finds the headings.
        return _nested(document.get_outline("headings") or [], document.page_count or 0)

    def outline_building(self, doc_id: str) -> bool:
        document = self._document(doc_id)
        return document is not None and any(
            stage["name"] == _OUTLINE_STAGE and stage["status"] in ("pending", "running")
            for stage in document.get_stages())

    def get_pages(self, doc_id: str) -> "list | None":
        document = self._document(doc_id)
        return None if document is None else [
            {"page_index": page.number, "markdown": page.text or ""} for page in document]

    def list_metas(self) -> "list[dict]":
        # Last added first: another program's may have been added in the same second.
        return [_meta(document) for document in reversed(self._collection().list_documents())
                if document.metadata.get(_OURS) != {}] if self.exists() else []

    def delete_document(self, doc_id: str) -> bool:
        import pagedb
        if not self.exists():
            return False
        collection = self._collection()
        try:
            folder = collection.get_document(doc_id).path.rpartition("/")[0]
        except pagedb.NotFoundError:
            return False
        deleted = collection.delete_document(doc_id)
        self._drop_emptied(folder)
        return deleted

    def _drop_emptied(self, folder: str) -> None:
        """One of the SDK's collections has the folders its documents' paths name and no
        other: PageDB keeps a folder that was emptied, where a document could not go."""
        import pagedb
        if folder.partition("/")[0] in self.collections():
            try:
                while "/" in folder:
                    self._collection().delete_folder(folder, recursive=False)
                    folder = folder.rpartition("/")[0]
            except (pagedb.ConflictError, pagedb.NotFoundError):
                pass  # it has documents still, or another program took it away

    # ── folders ──
    def folders(self) -> "list[str]":
        collections = self.collections()

        def paths(tree):
            for folder in tree["folders"].values():
                if folder["path"] not in collections:
                    yield folder["path"]
                    yield from paths(folder)
        return sorted(paths(self._collection().get_folder_tree())) if self.exists() else []

    def create_folder(self, path: str) -> None:
        self._collection().create_folder(path)

    def delete_folder(self, path: str) -> None:
        self._collection().delete_folder(path, recursive=True)

    def move_folder(self, source: str, target: str,
                    collection_id: "str | None" = None) -> None:
        top = "" if collection_id is None else f"{collection_id}/"
        self._collection().move_folder(top + source, top + target)
        self._drop_emptied((top + source).rpartition("/")[0])

    def folder_details(self) -> "dict[str, dict]":
        return _read_list(self._folder_details) or {}

    def save_folder_details(self, details: "dict[str, dict]") -> None:
        self._collection()  # the library, by which a store is known to be there
        _write_json_atomic(self._folder_details, details)

    # ── collections ──
    def collections(self) -> "dict[str, dict]":
        return _read_list(self._collections) or {}

    def save_collection(self, collection_id: str, row: dict) -> None:
        self._collection()  # the library, by which a store is known to be there
        _write_json_atomic(self._collections, {**self.collections(), collection_id: row})

    def delete_collection(self, collection_id: str) -> None:
        import pagedb
        try:
            self.delete_folder(collection_id)
        except pagedb.NotFoundError:
            pass  # it never had a document
        _write_json_atomic(self._collections, {
            key: row for key, row in self.collections().items() if key != collection_id})

    # ── search and pictures ──
    def search(self, questions: "list[str]", doc_ids: "list[str]") -> list:
        if not doc_ids:
            return [[] for _ in questions]
        collection = self._collection()
        # No limit: a range of pages may be picked from these, and none be of the best.
        return [[(hit.doc_id, hit.page, hit.score) for hit in collection.bm25_search_pages(
                    without_common_words(question), doc_ids=doc_ids, limit=sys.maxsize)]
                for question in questions]

    def search_names(self, questions: "list[str]", doc_ids: "list[str]") -> list:
        if not doc_ids:
            return [{} for _ in questions]
        collection = self._collection()
        return [dict(collection.bm25_search_names(
                    without_common_words(question), doc_ids=doc_ids, limit=sys.maxsize))
                for question in questions]

    def picture_pages(self, doc_id: str) -> "list[int]":
        return [page.number for page in self._document(doc_id) if page.read_as == "image"]

    def draw(self, doc_id: str, page: int, box=None, max_side: int = PAGE_SIDE,
             dpi: "int | None" = None) -> "tuple[bytes, str]":
        row = self._document(doc_id).get_page(page)
        if box is None and dpi is None and row.read_as == "image":
            picture = row.image  # stored when the document was added
        else:
            picture = row.render(region=box, max_side=max_side, dpi=dpi, format="jpeg")
        return picture.data, picture.media_type

    def pdf(self, doc_id: str) -> Path:
        return self._document(doc_id).file_path


def open_library(path) -> PageDBStore:
    """The library in a PageDB collection's folder, which must be there: a mistyped path
    is an error, never a new, empty library."""
    store = PageDBStore(Path(path).expanduser().absolute())
    if not store.exists():
        raise PageIndexAPIError(f"No library at {store._folder}")
    if not installed():
        raise PageIndexAPIError(
            'Reading a library needs PageDB: pip install pagedb')
    import pagedb
    try:
        store._collection()
    except (pagedb.PageDBError, ValueError) as e:
        raise PageIndexAPIError(f"Cannot open the library at {store._folder}: {e}") from e
    return store


def convert(library, pdfs: "dict[str, Path]") -> PageDBStore:
    """The JSON ``library`` in PageDB, given each document's PDF by its id. It is made
    beside the JSON files, which stay as they are, and renamed to where ``open_store``
    looks: until then the library is the JSON one."""
    folder = library_path(library._root)
    made = PageDBStore(library._root / f"pagedb-{uuid.uuid4().hex}" / folder.name)
    try:
        made.save_folder_details(library.folder_details())
        _write_json_atomic(made._collections, library.collections())
        for path in library.folders():
            made.create_folder(path)
        for meta in sorted(library.list_metas(), key=lambda meta: meta["createdAt"]):
            try:
                pages = made.add_pdf(meta["id"], str(pdfs[meta["id"]]))
                if len(pages) != meta["pageNum"]:
                    raise ValueError(f"PageDB reads {len(pages)} pages in the PDF, which "
                                     f"has {meta['pageNum']} in the library")
                tree = library.get_tree(meta["id"])
                if tree is None:
                    raise ValueError("its outline in the library cannot be read")
                made.save_document(meta["id"], meta, tree, [])
            except Exception as e:
                raise PageIndexAPIError(
                    f"Failed to convert the library: {_path(meta)}: {e}") from e
        os.rename(made._folder.parent, folder.parent)
    except BaseException:
        shutil.rmtree(made._folder.parent, ignore_errors=True)
        raise
    return PageDBStore(folder)


def _path(meta: dict) -> str:
    if meta.get("collectionId"):
        return f'{meta["collectionId"]}/{meta["path"]}'
    return "/".join(filter(None, (meta.get("folderId"), meta["name"])))


def _meta(document) -> dict:
    ours = document.metadata.get(_OURS) or {}
    status = document.status
    return {
        "id": document.id,
        "name": document.filename,
        "description": None,
        "status": "completed" if status == "ready" else status,
        "error": document.error,
        "createdAt": document.created_at,
        "pageNum": document.page_count or 0,
        "folderId": (None if ours.get("collectionId") else
                     document.path.rpartition("/")[0] or None),
        **({"path": document.path.partition("/")[2]} if ours.get("collectionId") else {}),
        **(ours or {"metadata": document.metadata or None}),
    }


def _encodable(value):
    """``value`` with each lone surrogate replaced, which PageDB refuses."""
    return json.loads(json.dumps(value, ensure_ascii=False).encode("utf-8", "replace"))


def _nested(headings: "list[dict]", page_count: int) -> list:
    """PageDB's {title, level, page} headings as a tree. A section ends on the page where
    the next at its level or above starts, which the two may share, or on the last. A
    page that the document does not have counts as none."""
    pages = [heading["page"] if heading["page"] in range(1, page_count + 1) else None
             for heading in headings]
    tree: list = []
    above: "list[tuple[int, list]]" = []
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
