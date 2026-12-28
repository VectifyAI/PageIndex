"""Local documents kept in a PageDB database, with their folders and collections. The
methods are those of local_store's DocStore.

The library may also be one that another program keeps, whose documents may be
waiting to be processed, or have an outline still being built."""
from __future__ import annotations

import json
import os
import shutil
import sys
import uuid
from contextlib import contextmanager
from importlib.util import find_spec
from pathlib import Path

from .errors import PageIndexAPIError
from .local_search import without_common_words
from .local_store import PAGE_SIDE, locked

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

    def exists(self) -> bool:
        return (self._folder / "collection.db").is_file()

    def _library(self):
        import pagedb
        return pagedb.PageDB(self._folder)

    def _place(self, collection_id: "str | None"):
        """The collection, or the library itself, whose documents are in none."""
        library = self._library()
        return library.get_collection(collection_id) if collection_id else library

    def _document(self, doc_id: str):
        """The document, or None when there is none, or none yet."""
        if not isinstance(doc_id, str) or not self.exists():
            return None
        import pagedb
        try:
            document = self._library().get_document(doc_id)
        except pagedb.NotFoundError:
            return None
        return None if document.metadata.get(_OURS) == {} else document

    @contextmanager
    def lock(self):
        """Every change is made under it: one that PageDB refuses, as a folder where a
        document is, is an error of this package here."""
        import pagedb
        with locked(self._folder.parent):
            try:
                yield
            except pagedb.ConflictError as e:
                raise PageIndexAPIError(
                    f"Failed to change the library: {e}", status_code=409) from e

    # ── documents ──
    def add_pdf(self, doc_id: str, pdf: str) -> "list[str] | None":
        library = self._library()
        # name_fields: found by its description beside its file name, not by the PDF's own
        # title, PageDB's default, which is often a number or that of another file.
        library.configure(max_side=PAGE_SIDE, name_fields=[f"{_OURS}.description"])
        document = library.add_document(
            pdf, id=doc_id, path=f"{doc_id}.pdf", metadata={_OURS: {}})
        return [page.text or "" for page in document]

    def save_document(self, doc_id: str, meta: dict, tree: list, pages: list) -> None:
        """Of the document ``add_pdf`` left: PageDB has the pages already."""
        document = self._library().get_document(doc_id)
        document.set_outline(_encodable(tree))
        self._place(meta.get("collectionId")).move_document(doc_id, _path(meta))
        document.update_metadata({_OURS: _encodable({
            key: meta[key] for key in ("description", "createdAt", "metadata", "mode",
                                       "tier", "outline_structure")
            if key in meta})})

    def update_meta(self, doc_id: str, **changes) -> None:
        document = self._document(doc_id)
        meta = {**_meta(document), **changes}
        if "folderId" in changes:
            self._place(meta.get("collectionId")).move_document(doc_id, _path(meta))
            self._drop_emptied(document.collection_id, document.path.rpartition("/")[0])
        if "metadata" in changes:
            document.update_metadata({_OURS: _encodable({
                **document.metadata.get(_OURS, {}), "metadata": meta.get("metadata")})})

    def get_meta(self, doc_id: str) -> "dict | None":
        document = self._document(doc_id)
        return None if document is None else _meta(document)

    def get_tree(self, doc_id: str) -> "list | None":
        document = self._document(doc_id)
        if document is None:
            return None
        # Only a document submitted here has its time there: a change of another program's
        # document adds the key too.
        if "createdAt" in document.metadata.get(_OURS, {}):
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
        return [_meta(document) for document in reversed(self._library().list_documents())
                if document.metadata.get(_OURS) != {}] if self.exists() else []

    def delete_document(self, doc_id: str) -> bool:
        import pagedb
        if not self.exists():
            return False
        library = self._library()
        try:
            document = library.get_document(doc_id)
        except pagedb.NotFoundError:
            return False
        deleted = library.delete_document(doc_id)
        self._drop_emptied(document.collection_id, document.path.rpartition("/")[0])
        return deleted

    def _drop_emptied(self, collection_id: "str | None", folder: str) -> None:
        """A collection has the folders its documents' paths name and no other: PageDB
        keeps a folder that was emptied, where a document could not go."""
        import pagedb
        if collection_id is not None:
            try:
                while folder:
                    self._place(collection_id).delete_folder(folder, recursive=False)
                    folder = folder.rpartition("/")[0]
            except (pagedb.ConflictError, pagedb.NotFoundError):
                pass  # it has documents still, or another program took it away

    # ── folders ──
    def folders(self) -> "dict[str, dict]":
        def rows(tree):
            for folder in tree["folders"].values():
                yield folder["path"], {**folder["metadata"], "id": folder["folder_id"]}
                yield from rows(folder)
        return dict(sorted(rows(self._library().get_folder_tree()))) if self.exists() else {}

    def create_folder(self, path: str, row: dict) -> None:
        self._library().create_folder(path, id=row["id"], metadata=_kept(row))

    def save_folder(self, path: str, row: dict) -> None:
        self._library().set_folder_metadata(path, _kept(row))

    def delete_folder(self, path: str) -> None:
        self._library().delete_folder(path, recursive=True)

    def move_folder(self, source: str, target: str,
                    collection_id: "str | None" = None) -> None:
        self._place(collection_id).move_folder(source, target)
        self._drop_emptied(collection_id, source.rpartition("/")[0])

    def details(self) -> dict:
        return self._library().metadata if self.exists() else {}

    def save_details(self, details: dict) -> None:
        self._library().set_metadata(_encodable(details))

    # ── collections ──
    def collections(self) -> "dict[str, dict]":
        return {collection.id: {"createdAt": collection.created_at, **collection.metadata,
                                "name": collection.name, "description": collection.description}
                for collection in self._library().list_collections()} if self.exists() else {}

    def save_collection(self, collection_id: str, row: dict) -> None:
        library, row = self._library(), _kept(row)
        columns = {"name": row.pop("name"), "description": row.pop("description")}
        if collection_id in self.collections():
            library.update_collection(collection_id, **columns, metadata=row)
        else:
            library.create_collection(id=collection_id, **columns, metadata=row)

    def delete_collection(self, collection_id: str) -> None:
        self._library().delete_collection(collection_id)

    # ── search and pictures ──
    def search(self, questions: "list[str]", doc_ids: "list[str]") -> list:
        if not doc_ids:
            return [[] for _ in questions]
        library = self._library()
        # No limit: a range of pages may be picked from these, and none be of the best.
        return [[(hit.doc_id, hit.page, hit.score) for hit in library.bm25_search_pages(
                    without_common_words(question), doc_ids=doc_ids, limit=sys.maxsize)]
                for question in questions]

    def search_names(self, questions: "list[str]", doc_ids: "list[str]") -> list:
        if not doc_ids:
            return [{} for _ in questions]
        library = self._library()
        return [dict(library.bm25_search_names(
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
    """The library PageDB keeps in this folder, which must be there: a mistyped path is an
    error, never a new, empty library."""
    store = PageDBStore(Path(path).expanduser().absolute())
    if not store.exists():
        raise PageIndexAPIError(f"No library at {store._folder}")
    if not installed():
        raise PageIndexAPIError(
            'Reading a library needs PageDB: pip install pagedb')
    import pagedb
    try:
        store._library()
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
        made.save_details(library.details())
        for path, row in library.folders().items():
            made.create_folder(path, row)
        for collection_id, row in library.collections().items():
            made.save_collection(collection_id, row)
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
    """In its collection, or in the library when it is in none."""
    return meta["path"] if meta.get("collectionId") else "/".join(
        filter(None, (meta.get("folderId"), meta["name"])))


def _kept(row: dict) -> dict:
    """``row`` as PageDB takes it, which has a column for the "id"."""
    return _encodable({key: value for key, value in row.items() if key != "id"})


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
        **({"folderId": document.path.rpartition("/")[0] or None}
           if document.collection_id is None else
           {"folderId": None, "collectionId": document.collection_id, "path": document.path}),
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
