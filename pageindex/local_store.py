"""On-disk document store behind PageIndexClient's local mode.

Documents indexed from a PDF are kept in PageDB (``<storage>/pagedb``): the PDF, each page's
text, its picture when asked for, the tree as the outline, and the document's record in its
metadata. Stores made before PageDB, a folder of JSON files per document (``<storage>/docs``),
are still read, and written for documents given without their PDF.
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import uuid
from contextlib import contextmanager, nullcontext
from pathlib import Path

logger = logging.getLogger(__name__)


def _write_json_atomic(path: Path, data) -> None:
    tmp = path.with_name(path.name + f".{uuid.uuid4().hex}.tmp")
    try:
        # errors=: a lone surrogate (os.fsdecode'd path in metadata, an
        # LLM-written \ud83d escape) must not crash the store after a whole
        # indexing run — it is replaced instead.
        with open(tmp, "w", encoding="utf-8", errors="replace") as f:
            json.dump(data, f, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _read_json(path: Path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, NotADirectoryError, IsADirectoryError,
            PermissionError):
        return None
    except ValueError:
        logger.warning("Unreadable JSON at %s; treating it as absent", path)
        return None


def _is_safe_id(value: str) -> bool:
    return (
        isinstance(value, str)
        and value not in ("", ".", "..")
        and os.path.basename(value) == value
        and "\\" not in value
    )


def _is_valid_meta(meta, doc_id: str) -> bool:
    if not isinstance(meta, dict) or meta.get("id") != doc_id:
        return False
    page_num = meta.get("pageNum")
    return (
        isinstance(meta.get("name"), str)
        and (meta.get("description") is None
             or isinstance(meta.get("description"), str))
        and isinstance(meta.get("status"), str)
        and isinstance(meta.get("createdAt"), str)
        and isinstance(page_num, int)
        and not isinstance(page_num, bool)
        and page_num >= 0
        and (meta.get("folderId") is None
             or isinstance(meta.get("folderId"), str))
        and (meta.get("metadata") is None
             or isinstance(meta.get("metadata"), dict))
        and (meta.get("mode") is None or isinstance(meta.get("mode"), str))
    )


class JsonStore:
    """A document as JSON files: doc.json, tree.json, pages.json."""

    def __init__(self, storage_dir: str):
        self._root = Path(storage_dir).expanduser()
        self._docs = self._root / "docs"
        self._manifest = self._root / "manifest.json"

    def _doc_dir(self, doc_id: str) -> Path | None:
        if not _is_safe_id(doc_id):
            return None
        return self._docs / doc_id

    # ── manifest cache ──
    def _read_manifest(self) -> dict:
        data = _read_json(self._manifest)
        docs = data.get("docs") if isinstance(data, dict) else None
        return docs if isinstance(docs, dict) else {}

    def _write_manifest(self, docs: dict) -> None:
        try:
            _write_json_atomic(self._manifest, {"docs": docs})
        except OSError:
            pass

    @contextmanager
    def lock(self):
        """Cross-process mutex for check-then-write sequences (name
        uniquing before save). fcntl is absent on Windows, where the
        pre-existing best-effort behavior stays."""
        try:
            import fcntl
        except ImportError:
            yield
            return
        self._root.mkdir(parents=True, exist_ok=True)
        with open(self._root / ".lock", "w") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)

    # ── documents ──
    def save_document(self, doc_id: str, meta: dict, tree: list, pages: list) -> None:
        doc_dir = self._doc_dir(doc_id)
        if doc_dir is None:
            raise ValueError(f"Invalid doc_id: {doc_id!r}")
        doc_dir.mkdir(parents=True, exist_ok=True)
        _write_json_atomic(doc_dir / "tree.json", tree)
        _write_json_atomic(doc_dir / "pages.json", pages)
        _write_json_atomic(doc_dir / "doc.json", meta)
        manifest = self._read_manifest()
        manifest[doc_id] = meta
        self._write_manifest(manifest)

    def _read_doc_file(self, doc_id: str, name: str):
        doc_dir = self._doc_dir(doc_id)
        if doc_dir is None or not (doc_dir / "doc.json").is_file():
            return None
        return _read_json(doc_dir / name)

    def get_meta(self, doc_id: str) -> dict | None:
        doc_dir = self._doc_dir(doc_id)
        if doc_dir is None or not (doc_dir / "doc.json").is_file():
            return None
        meta = _read_json(doc_dir / "doc.json")
        if not _is_valid_meta(meta, doc_id):
            meta = self._read_manifest().get(doc_id)
        return meta if _is_valid_meta(meta, doc_id) else None

    def get_tree(self, doc_id: str) -> list | None:
        return self._read_doc_file(doc_id, "tree.json")

    def get_pages(self, doc_id: str) -> list | None:
        return self._read_doc_file(doc_id, "pages.json")

    def list_metas(self) -> list[dict]:
        if not self._docs.is_dir():
            return []
        with os.scandir(self._docs) as entries:
            dir_names = {entry.name for entry in entries
                         if entry.is_dir() and _is_safe_id(entry.name)}
        cached = self._read_manifest()
        fresh = {}
        for name in dir_names:
            if not (self._docs / name / "doc.json").is_file():
                continue
            meta = cached.get(name)
            if not _is_valid_meta(meta, name):
                meta = _read_json(self._docs / name / "doc.json")
            if _is_valid_meta(meta, name):
                fresh[name] = meta
        if fresh != cached:
            self._write_manifest(fresh)
        return list(fresh.values())

    def delete_document(self, doc_id: str) -> bool:
        doc_dir = self._doc_dir(doc_id)
        if doc_dir is None:
            return False
        try:
            (doc_dir / "doc.json").unlink()
            existed = True
        except (FileNotFoundError, NotADirectoryError):
            existed = False
        except OSError:
            if not (doc_dir / "doc.json").is_dir():
                raise
            existed = False
        if doc_dir.is_dir():
            shutil.rmtree(doc_dir, ignore_errors=True)
        manifest = self._read_manifest()
        if manifest.pop(doc_id, None) is not None:
            self._write_manifest(manifest)
        return existed


META_KEY = "_pageindex"  # the document's record, in its PageDB metadata
COLLECTION = "documents"


class DocStore:
    """PageDB for documents indexed from their PDF, JsonStore for the rest and for stores made
    before PageDB. The same calls for both.

    ``DocStore.over(collection)`` reads a PageDB collection kept by something else instead, such
    as a desktop library: its documents need no record of ours, and are named by their path."""

    def __init__(self, storage_dir: str):
        self._root = Path(storage_dir).expanduser()
        self._json: JsonStore | None = JsonStore(storage_dir)
        self._collection = None
        self._foreign = False

    @classmethod
    def over(cls, collection) -> "DocStore":
        """The documents of ``collection``, an open PageDB collection, read as they are."""
        store = cls.__new__(cls)
        store._root = None
        store._json = None
        store._collection = collection
        store._foreign = True
        return store

    def _pagedb(self, create: bool = False):
        """The collection, or None when there is none yet and create is False."""
        if self._collection is None:
            path = self._root / "pagedb"
            if not create and not path.exists():
                return None
            from pagedb import PageDB
            self._collection = PageDB(path).create_collection(COLLECTION, exist_ok=True)
            _search_descriptions(self._collection)
        return self._collection

    def _pagedb_doc(self, doc_id: str):
        coll = self._pagedb()
        if coll is None or not _is_safe_id(doc_id):
            return None
        from pagedb import NotFoundError
        try:
            return coll.get_document(doc_id)
        except NotFoundError:
            return None

    def _meta_of(self, doc) -> dict | None:
        meta = (doc.metadata or {}).get(META_KEY)
        if _is_valid_meta(meta, doc.id):
            return meta
        return foreign_meta(doc) if self._foreign else None

    def lock(self):
        return self._json.lock() if self._json is not None else _NO_LOCK

    # ── documents ──
    def save_document(self, doc_id: str, meta: dict, tree: list, pages: list | None = None,
                      pdf_path: str | None = None) -> int | None:
        """With the PDF, into PageDB, its pages read from it: returns how many it has. Without,
        the pages given, as JSON."""
        if pdf_path is None:
            if self._json is None:
                raise ValueError("this collection keeps documents with their PDF only")
            self._json.save_document(doc_id, meta, tree, pages or [])
            return None
        if not _is_safe_id(doc_id):
            raise ValueError(f"Invalid doc_id: {doc_id!r}")
        coll = self._pagedb(create=True)
        doc = coll.add_document(pdf_path, id=doc_id, path=meta["name"], outline=tree,
                                metadata={**(meta.get("metadata") or {}), META_KEY: meta})
        return doc.page_count

    def get_meta(self, doc_id: str) -> dict | None:
        doc = self._pagedb_doc(doc_id)
        if doc is not None:
            return self._meta_of(doc)
        return self._json.get_meta(doc_id) if self._json is not None else None

    def get_tree(self, doc_id: str) -> list | None:
        doc = self._pagedb_doc(doc_id)
        if doc is not None:
            outline = doc.get_outline(format="json")
            if self._foreign and META_KEY not in (doc.metadata or {}):
                return outline_tree(outline, doc.page_count)
            return outline
        return self._json.get_tree(doc_id) if self._json is not None else None

    def get_pages(self, doc_id: str) -> list | None:
        doc = self._pagedb_doc(doc_id)
        if doc is not None:
            return [{"page_index": page.number, "markdown": page.text or ""} for page in doc]
        return self._json.get_pages(doc_id) if self._json is not None else None

    def list_metas(self) -> list[dict]:
        coll = self._pagedb()
        metas = [m for m in (self._meta_of(d) for d in coll.list_documents()) if m] if coll else []
        if self._json is None:
            return metas
        seen = {m["id"] for m in metas}
        return metas + [m for m in self._json.list_metas() if m["id"] not in seen]

    def delete_document(self, doc_id: str) -> bool:
        if self._pagedb_doc(doc_id) is not None:
            return self._pagedb().delete_document(doc_id)
        return self._json.delete_document(doc_id) if self._json is not None else False

    def collection(self, create: bool = False):
        """The PageDB collection, for what only it can do: pictures of pages, folders."""
        return self._pagedb(create)


_NO_LOCK = nullcontext()
NAME_FIELD = f"{META_KEY}.description"


def _search_descriptions(collection) -> None:
    """Has the descriptions PageIndex writes searched with the documents' names."""
    fields = collection.settings.get("name_fields")
    if fields is not None and NAME_FIELD not in fields:
        collection.configure(name_fields=[*fields, NAME_FIELD])


def foreign_meta(doc) -> dict:
    """The record of a document PageIndex did not index: named by its file name, at its path in
    the collection's folders, with its own metadata; a description, if its metadata has one."""
    metadata = doc.metadata or {}
    description = metadata.get("description")
    return {
        "id": doc.id,
        "name": doc.filename,
        "path": doc.path,
        "description": description if isinstance(description, str) else None,
        "status": "completed",
        "createdAt": str(doc.created_at or ""),
        "pageNum": int(doc.page_count),
        "metadata": metadata or None,
    }


def outline_tree(outline, page_count: int) -> list:
    """A PageDB outline as a PageIndex tree. The outline is a list of headings, each with a
    ``title`` and perhaps its ``page`` and ``level``, or a tree of them under ``children`` or
    ``nodes``; one already in PageIndex's shape (with ``start_index``) is kept. Each node runs from
    its page to the page before the next heading's, or that page when the next starts on it."""
    if not isinstance(outline, list) or not outline:
        return []
    if any(isinstance(n, dict) and "start_index" in n for n in outline):
        return outline
    flat: list[tuple[int, str, int | None]] = []  # (depth, title, page), in reading order

    def walk(items, depth):
        for item in items:
            if not isinstance(item, dict):
                continue
            level, page = item.get("level"), item.get("page")
            leveled = isinstance(level, int) and not isinstance(level, bool)
            page = page if isinstance(page, int) and not isinstance(page, bool) else None
            flat.append((max(level - 1, 0) if leveled else depth,
                         str(item.get("title") or "").strip() or "(untitled)", page))
            kids = item.get("children") or item.get("nodes")
            if isinstance(kids, list):
                walk(kids, depth + 1)

    walk(outline, 0)
    if not flat:
        return []
    last = max(int(page_count or 1), 1)
    starts, page = [], 1
    for _, _, p in flat:
        page = min(max(p or page, 1), last)
        starts.append(page)
    nodes = [{"title": title, "node_id": f"{i:04d}", "start_index": starts[i], "nodes": []}
             for i, (_, title, _) in enumerate(flat)]
    roots: list = []
    stack: list[tuple[int, dict]] = []
    for i, (depth, _, _) in enumerate(flat):
        while stack and stack[-1][0] >= depth:
            stack.pop()
        (stack[-1][1]["nodes"] if stack else roots).append(nodes[i])
        stack.append((depth, nodes[i]))
    for i, (depth, _, _) in enumerate(flat):
        after = next((j for j in range(i + 1, len(flat)) if flat[j][0] <= depth), None)
        if after is None:
            nodes[i]["end_index"] = last
        else:
            following = starts[after]
            nodes[i]["end_index"] = max(starts[i], following - 1 if following > starts[i] else following)
    for node in nodes:
        if not node["nodes"]:
            del node["nodes"]
    return roots
