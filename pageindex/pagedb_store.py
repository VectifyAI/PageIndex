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
#: The name of the PageDB collection that the library's own documents are in, those in none
#: of its collections: PageDB has every document in one.
_LIBRARY = "PageIndex library"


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

    def _places(self) -> "dict[str | None, object]":
        """PageDB's collections by ID, oldest first, and by None the one of the library's
        own documents. That one has the folder's name: as its ID, when it was made here, or
        as its name, which PageDB gives it in a library older than 0.1.0a7."""
        places: dict = {}
        for place in self._library().list_collections() if self.exists() else []:
            own = None not in places and self._folder.name in (place.id, place.name)
            places[None if own else place.id] = place
        return places

    def _place(self, collection_id: "str | None"):
        """The collection, or the one of the library's own documents, made if need be."""
        if collection_id:
            return self._library().get_collection(collection_id)
        own = self._places().get(None)
        return own if own is not None else self._library().create_collection(
            _LIBRARY, id=self._folder.name, exist_ok=True)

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

    def _document(self, doc_id: str):
        """The document, or None when there is none, or none yet."""
        document, _ = self._find(doc_id)
        return None if document is None or document.metadata.get(_OURS) == {} else document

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
        # name_fields: found by its description beside its file name, not by the PDF's own
        # title, PageDB's default, which is often a number or that of another file.
        self._library().configure(max_side=PAGE_SIDE, name_fields=[f"{_OURS}.description"])
        document = self._place(None).add_document(
            pdf, id=doc_id, path=f"{doc_id}.pdf", metadata={_OURS: {}})
        return [page.text or "" for page in document]

    def save_document(self, doc_id: str, meta: dict, tree: list, pages: list) -> None:
        """Of the document ``add_pdf`` left: PageDB has the pages already."""
        document, _ = self._find(doc_id)
        document.set_outline(_encodable(tree))
        document = self._place(meta.get("collectionId")).move_document(doc_id, _path(meta))
        document.update_metadata({_OURS: _encodable({
            key: meta[key] for key in ("description", "createdAt", "metadata", "mode",
                                       "tier", "outline_structure")
            if key in meta})})

    def update_meta(self, doc_id: str, **changes) -> None:
        document, collection_id = self._find(doc_id)
        meta = {**_meta(document, collection_id), **changes}
        if "folderId" in changes:
            folder = document.path.rpartition("/")[0]
            document = self._place(meta.get("collectionId")).move_document(doc_id, _path(meta))
            self._drop_emptied(collection_id, folder)
        if "metadata" in changes:
            document.update_metadata({_OURS: _encodable({
                **document.metadata.get(_OURS, {}), "metadata": meta.get("metadata")})})

    def get_meta(self, doc_id: str) -> "dict | None":
        document, collection_id = self._find(doc_id)
        return (None if document is None or document.metadata.get(_OURS) == {}
                else _meta(document, collection_id))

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
        return [_meta(document, collection_id) for collection_id, place in self._places().items()
                for document in reversed(place.list_documents())
                if document.metadata.get(_OURS) != {}]

    def delete_document(self, doc_id: str) -> bool:
        document, collection_id = self._find(doc_id)
        if document is None:
            return False
        deleted = self._place(collection_id).delete_document(doc_id)
        self._drop_emptied(collection_id, document.path.rpartition("/")[0])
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
                yield folder["path"], {**folder["metadata"], "id": folder["id"]}
                yield from rows(folder)
        own = self._places().get(None)
        return {} if own is None else dict(sorted(rows(own.get_folder_tree())))

    def create_folder(self, path: str, row: dict) -> None:
        self._place(None).create_folder(path, id=row["id"], metadata=_kept(row))

    def save_folder(self, path: str, row: dict) -> None:
        self._place(None).set_folder_metadata(path, _kept(row))

    def delete_folder(self, path: str) -> None:
        self._place(None).delete_folder(path, recursive=True)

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
        return {collection_id: {"createdAt": place.created_at, "description": None,
                                **place.metadata, "name": place.name}
                for collection_id, place in self._places().items() if collection_id}

    def save_collection(self, collection_id: str, row: dict) -> None:
        library, row = self._library(), _kept(row)
        name = row.pop("name")
        if collection_id in self._places():
            library.update_collection(collection_id, name=name, metadata=row)
        else:
            self._place(None)  # the older of the two, should this one have the folder's name
            library.create_collection(name, id=collection_id, metadata=row)

    def delete_collection(self, collection_id: str) -> None:
        self._library().delete_collection(collection_id)

    # ── search and pictures ──
    def search(self, questions: "list[str]", doc_ids: "list[str]") -> list:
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

    def search_names(self, questions: "list[str]", doc_ids: "list[str]") -> list:
        places = self._holding(doc_ids)
        for place in places[1:]:
            place.bm25_search_names("", doc_ids=doc_ids)
        return [{doc_id: score for place in places
                 for doc_id, score in place.bm25_search_names(
                     without_common_words(question), doc_ids=doc_ids, limit=sys.maxsize)}
                for question in questions]

    def _holding(self, doc_ids: "list[str]") -> list:
        """The PageDB collections that have any of these documents: a search is of one."""
        wanted = set(doc_ids)
        return [place for place in self._places().values() if wanted and not
                wanted.isdisjoint(document.id for document in place.list_documents())]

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


def _meta(document, collection_id: "str | None") -> dict:
    ours = document.metadata.get(_OURS) or {}
    status = document.status
    return {
        "id": document.id,
        "name": document.name,
        "description": None,
        "status": "completed" if status == "ready" else status,
        "error": document.error,
        "createdAt": document.created_at,
        "pageNum": document.page_count or 0,
        **({"folderId": document.path.rpartition("/")[0] or None}
           if collection_id is None else
           {"folderId": None, "collectionId": collection_id, "path": document.path}),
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
