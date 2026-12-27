"""Where local mode keeps its documents: JSON files here, or PageDB (pagedb_store).

The two stores have the same methods, so that everything above them works on
either. ``open_store`` picks the one a storage path has."""
from __future__ import annotations

import json
import logging
import os
import shutil
import uuid
from contextlib import contextmanager
from pathlib import Path

from .errors import PageIndexAPIError
from .local_search import search
from .pdf_pages import draw, picture_pages

logger = logging.getLogger(__name__)

#: The longest side of a page's picture, the size the cloud's chat sees one at.
PAGE_SIDE = 1320


def open_store(storage_path):
    """The store at ``storage_path``: a JSON one stays one until it is converted; a new
    one is PageDB's unless this machine has no pagedb."""
    from . import pagedb_store
    plain = DocStore(storage_path)
    folder = pagedb_store.library_path(storage_path)
    store = pagedb_store.PageDBStore(folder)
    if plain.exists() and not store.exists():  # with both, it was converted
        return plain
    if pagedb_store.installed():
        return store
    if folder.exists():
        raise PageIndexAPIError(
            f"The documents in {folder} are kept in PageDB, which is not installed: "
            'pip install pagedb')
    return plain


@contextmanager
def locked(folder: Path):
    """Cross-process mutex for check-then-write sequences (name
    uniquing before save). fcntl is absent on Windows, where the
    pre-existing best-effort behavior stays."""
    try:
        import fcntl
    except ImportError:
        yield
        return
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / ".lock", "w") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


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


def _read_list(path: Path):
    """What the library lists in this file, None when there is no file. One that cannot
    be read is an error: taken for empty, the next change would write over it."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as e:
        raise PageIndexAPIError(f"Cannot read {path}: {e}") from e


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
        and (meta.get("path") is None or isinstance(meta.get("path"), str))
        and (meta.get("metadata") is None
             or isinstance(meta.get("metadata"), dict))
        and (meta.get("mode") is None or isinstance(meta.get("mode"), str))
    )


class DocStore:
    """A folder of JSON files, one folder in it a document."""

    def __init__(self, storage_dir: str):
        self._root = Path(storage_dir).expanduser()
        self._docs = self._root / "docs"
        self._manifest = self._root / "manifest.json"
        self._folders = self._root / "folders.json"
        self._collections = self._root / "collections.json"

    def exists(self) -> bool:
        """Whether a document, folder or collection is kept here: a "docs" folder may
        be any."""
        return (self._folders.is_file() or self._collections.is_file()
                or any(self._docs.glob("*/doc.json")))

    def _doc_dir(self, doc_id: str) -> Path | None:
        if not _is_safe_id(doc_id):
            return None
        return self._docs / doc_id

    # ── manifest: a second copy of each doc.json, for one that cannot be read ──
    def _read_manifest(self) -> dict:
        data = _read_json(self._manifest)
        docs = data.get("docs") if isinstance(data, dict) else None
        return docs if isinstance(docs, dict) else {}

    def _write_manifest(self, docs: dict) -> None:
        try:
            _write_json_atomic(self._manifest, {"docs": docs})
        except OSError:
            pass

    def lock(self):
        return locked(self._root)

    # ── documents ──
    def add_pdf(self, doc_id: str, pdf: str) -> "list[str] | None":
        """Keeps the PDF under an id ``save_document`` then makes a document of. Returns
        its pages' texts, when the store reads them itself."""
        from pypdfium2 import PdfiumError
        doc_dir = self._docs / doc_id
        doc_dir.mkdir(parents=True)
        shutil.copyfile(pdf, doc_dir / "document.pdf")
        try:
            pictures = picture_pages(
                doc_dir / "document.pdf", doc_dir / "pictures", PAGE_SIDE)
        except PdfiumError as e:  # a damaged PDF, whose text PyPDF2 has read all the same
            logger.warning("No page pictures for %s: %s", pdf, e)
            pictures = []
        _write_json_atomic(doc_dir / "pictures.json", pictures)
        return None

    def save_document(self, doc_id: str, meta: dict, tree: list, pages: list) -> None:
        doc_dir = self._doc_dir(doc_id)
        if doc_dir is None:
            raise ValueError(f"Invalid doc_id: {doc_id!r}")
        doc_dir.mkdir(parents=True, exist_ok=True)
        _write_json_atomic(doc_dir / "tree.json", tree)
        _write_json_atomic(doc_dir / "pages.json", pages)
        self._write_meta(doc_id, meta)

    def _write_meta(self, doc_id: str, meta: dict) -> None:
        _write_json_atomic(self._docs / doc_id / "doc.json", meta)
        manifest = self._read_manifest()
        manifest[doc_id] = meta
        self._write_manifest(manifest)

    def update_meta(self, doc_id: str, **changes) -> None:
        """Changes a document's ``metadata``, or its place: ``folderId``, or
        ``collectionId`` with ``path`` and ``name``."""
        self._write_meta(doc_id, {**self.get_meta(doc_id), **changes})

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

    def outline_building(self, doc_id: str) -> bool:
        return False  # a document is saved with its tree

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
            # Not the manifest's first: another process may have written back one it
            # read before the document was moved.
            meta = _read_json(self._docs / name / "doc.json")
            if not _is_valid_meta(meta, name):
                meta = cached.get(name)
            if _is_valid_meta(meta, name):
                fresh[name] = meta
        if fresh != cached:
            self._write_manifest(fresh)
        return [fresh[doc_id] for doc_id in sorted(fresh)]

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

    # ── folders: a document's is its meta's folderId, the folder's path ──
    def _rows(self) -> dict[str, dict]:
        """What is kept of each folder, by its path, and of the library itself, by ""."""
        return _read_list(self._folders) or {}

    def _save_rows(self, rows: dict[str, dict]) -> None:
        self._root.mkdir(parents=True, exist_ok=True)
        _write_json_atomic(self._folders, dict(sorted(rows.items())))

    def folders(self) -> dict[str, dict]:
        """Each folder's {"id", "description", "fields"} by its path, in order."""
        return {path: row for path, row in self._rows().items() if path}

    def create_folder(self, path: str, row: dict) -> None:
        self.save_folder(path, row)

    def save_folder(self, path: str, row: dict) -> None:
        self._save_rows({**self._rows(), path: row})

    def delete_folder(self, path: str) -> None:
        """With every folder and document in it."""
        def inside(folder: str | None) -> bool:
            return f"{folder or ''}/".startswith(f"{path}/")
        for meta in self.list_metas():
            if inside(meta.get("folderId")):
                self.delete_document(meta["id"])
        self._save_rows({f: row for f, row in self._rows().items() if not inside(f)})

    def move_folder(self, source: str, target: str,
                    collection_id: "str | None" = None) -> None:
        """With everything in it, to ``target``, where no folder is; or, when a file
        cannot be written, nothing. With ``collection_id``, a folder of the collection."""
        key = "folderId" if collection_id is None else "path"

        def inside(folder: str | None) -> bool:
            return f"{folder or ''}/".startswith(f"{source}/")

        def moved(folder: str) -> str:
            return target + folder[len(source):] if inside(folder) else folder

        def write(metas):
            for meta in metas:
                _write_json_atomic(self._docs / meta["id"] / "doc.json", meta)
        before = [meta for meta in self.list_metas()
                  if meta.get("collectionId") == collection_id and inside(meta.get(key))]
        try:
            write({**meta, key: moved(meta[key])} for meta in before)
            if collection_id is None:
                self._save_rows({moved(f): row for f, row in self._rows().items()})
        except BaseException:
            write(before)
            raise

    def details(self) -> dict:
        """What is kept of the library itself: the {"fields"} of its documents."""
        return self._rows().get("", {})

    def save_details(self, details: dict) -> None:
        self.save_folder("", details)

    # ── collections: a document's is its meta's collectionId ──
    def collections(self) -> "dict[str, dict]":
        """What is kept of each collection, by its id, oldest first."""
        return _read_list(self._collections) or {}

    def save_collection(self, collection_id: str, row: dict) -> None:
        self._root.mkdir(parents=True, exist_ok=True)
        _write_json_atomic(self._collections, {**self.collections(), collection_id: row})

    def delete_collection(self, collection_id: str) -> None:
        """With every document in it."""
        for meta in self.list_metas():
            if meta.get("collectionId") == collection_id:
                self.delete_document(meta["id"])
        _write_json_atomic(self._collections, {
            key: row for key, row in self.collections().items() if key != collection_id})

    # ── search and pictures ──
    def search(self, questions: list[str], doc_ids: list[str]) -> list:
        """Each question's hits in these documents (see local_search). Every call
        reads all their pages: a large library is for PageDB, which has an index."""
        return search(questions, (
            (doc_id, page["page_index"], page.get("markdown") or "")
            for doc_id in doc_ids for page in self.get_pages(doc_id) or []))

    def search_names(self, questions: list[str], doc_ids: list[str]) -> list:
        """Each question's {document id: score}, of those with its words in their names or
        descriptions."""
        wanted = set(doc_ids)
        names = [(meta["id"], 1, f"{Path(meta['name']).stem} {meta.get('description') or ''}")
                 for meta in self.list_metas() if meta["id"] in wanted]
        return [{doc_id: score for doc_id, _, score in hits}
                for hits in search(questions, names)]

    def picture_pages(self, doc_id: str) -> list[int]:
        """The pages that are pictures: scans and charts."""
        return self._read_doc_file(doc_id, "pictures.json") or []

    def draw(self, doc_id: str, page: int, box=None, max_side: int = PAGE_SIDE,
             dpi: int | None = None) -> tuple[bytes, str]:
        """A page, or its part ``box``, as (image, media type)."""
        kept = self._docs / doc_id / "pictures" / f"{page}.jpeg"
        if box is None and dpi is None and kept.is_file():
            return kept.read_bytes(), "image/jpeg"  # drawn when the document was added
        return draw(self.pdf(doc_id), page, max_side, box, dpi), "image/jpeg"

    def pdf(self, doc_id: str) -> Path:
        """Where the document's PDF is."""
        pdf = self._docs / doc_id / "document.pdf"
        if not pdf.is_file():
            raise PageIndexAPIError(
                "the library does not have this document's PDF, as it was submitted "
                "before PDFs were kept. Only the user can change that, by deleting it and "
                "then submitting its PDF again.")
        return pdf
