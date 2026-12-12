"""On-disk document store behind PageIndexClient's local mode."""
from __future__ import annotations

import json
import logging
import os
import shutil
import time
import uuid
from contextlib import contextmanager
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


# pages.json is one JSON array. A short page range must not json.loads that
# array. The side file records byte spans so a later read parses only the
# requested objects. Old stores grow the side file on first slice; pages.json
# itself is never rewritten.
_PAGE_INDEX_VERSION = 1


def _skip_ws(data: bytes, i: int) -> int:
    n = len(data)
    while i < n and data[i] in (0x20, 0x09, 0x0A, 0x0D):
        i += 1
    return i


def _skip_string(data: bytes, i: int) -> int:
    """i points at the opening quote. Returns the index after the closer."""
    i += 1
    n = len(data)
    while i < n:
        c = data[i]
        if c == 0x5C:  # backslash: skip the escaped byte, even if it is a quote
            i += 2
            continue
        if c == 0x22:
            return i + 1
        i += 1
    raise ValueError("unterminated string in pages.json")


def _skip_container(data: bytes, i: int, open_b: int, close_b: int) -> int:
    depth = 0
    n = len(data)
    while i < n:
        c = data[i]
        if c == 0x22:
            i = _skip_string(data, i)
            continue
        if c == open_b:
            depth += 1
        elif c == close_b:
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    raise ValueError("truncated JSON value in pages.json")


def _skip_value(data: bytes, i: int) -> int:
    i = _skip_ws(data, i)
    if i >= len(data):
        raise ValueError("truncated JSON value in pages.json")
    c = data[i]
    if c == 0x22:
        return _skip_string(data, i)
    if c == 0x7B:
        return _skip_container(data, i, 0x7B, 0x7D)
    if c == 0x5B:
        return _skip_container(data, i, 0x5B, 0x5D)
    n = len(data)
    while i < n and data[i] not in (0x2C, 0x5D, 0x7D, 0x20, 0x09, 0x0A, 0x0D):
        i += 1
    return i


def _page_index_of(data: bytes, start: int, end: int) -> int | None:
    """Read page_index from one object without decoding its markdown string."""
    if start >= end or data[start] != 0x7B:
        return None
    i = start + 1
    while i < end:
        i = _skip_ws(data, i)
        if i >= end or data[i] == 0x7D:
            return None
        if data[i] != 0x22:
            return None
        key_start = i
        i = _skip_string(data, i)
        key = data[key_start + 1:i - 1]
        i = _skip_ws(data, i)
        if i < end and data[i] == 0x3A:
            i += 1
        i = _skip_ws(data, i)
        if key == b"page_index":
            j = i
            if j < end and data[j] == 0x2D:
                j += 1
            while j < end and 48 <= data[j] <= 57:
                j += 1
            if j == i or (data[i] == 0x2D and j == i + 1):
                return None
            return int(data[i:j])
        i = _skip_value(data, i)
        i = _skip_ws(data, i)
        if i < end and data[i] == 0x2C:
            i += 1
    return None


def _scan_page_spans(data: bytes) -> list[tuple[int, int, int]]:
    """Byte spans of top-level page objects. Does not json.loads the array."""
    i = 3 if data.startswith(b"\xef\xbb\xbf") else 0
    i = _skip_ws(data, i)
    if i >= len(data) or data[i] != 0x5B:
        raise ValueError("pages.json is not a JSON array")
    i += 1
    spans: list[tuple[int, int, int]] = []
    n = len(data)
    while i < n:
        i = _skip_ws(data, i)
        if i >= n or data[i] == 0x5D:
            break
        if data[i] == 0x2C:
            i += 1
            continue
        start = i
        i = _skip_value(data, i)
        page_index = _page_index_of(data, start, i)
        if isinstance(page_index, int):
            spans.append((page_index, start, i))
    return spans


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


class DocStore:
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
        _write_json_atomic(self._manifest, {"docs": docs})

    @contextmanager
    def lock(self):
        """Cross-process mutex for check-then-write sequences (name
        uniquing before save). POSIX uses flock. Windows uses msvcrt
        and waits up to 60 seconds instead of skipping the lock."""
        self._root.mkdir(parents=True, exist_ok=True)
        handle = open(self._root / ".lock", "a+b")
        try:
            if os.name == "nt":
                import msvcrt
                handle.seek(0, os.SEEK_END)
                if handle.tell() == 0:
                    handle.write(b"\0")
                    handle.flush()
                handle.seek(0)
                fd = handle.fileno()
                deadline = time.monotonic() + 60
                while True:
                    try:
                        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                        break
                    except OSError:
                        if time.monotonic() >= deadline:
                            raise
                        time.sleep(0.05)
                try:
                    yield
                finally:
                    handle.seek(0)
                    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        finally:
            handle.close()

    # ── documents ──
    def save_document(self, doc_id: str, meta: dict, tree: list, pages: list) -> None:
        doc_dir = self._doc_dir(doc_id)
        if doc_dir is None:
            raise ValueError(f"Invalid doc_id: {doc_id!r}")
        doc_dir.mkdir(parents=True, exist_ok=True)
        _write_json_atomic(doc_dir / "tree.json", tree)
        _write_json_atomic(doc_dir / "pages.json", pages)
        (doc_dir / "pages.idx.json").unlink(missing_ok=True)
        (doc_dir / "page_terms.json").unlink(missing_ok=True)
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
        """Whole page list. Ranking still uses this; page reads use get_page_slice."""
        return self._read_doc_file(doc_id, "pages.json")

    def get_page_slice(
        self, doc_id: str, page_indexes: list[int]
    ) -> tuple[list, int] | None:
        """
        Page objects whose page_index is requested, in file order, plus how
        many pages the file holds. None when the document or pages.json is
        missing. JSON-parses only the matching objects, never the whole array.
        """
        doc_dir = self._doc_dir(doc_id)
        if doc_dir is None or not (doc_dir / "doc.json").is_file():
            return None
        pages_path = doc_dir / "pages.json"
        if not pages_path.is_file():
            return None
        spans = self._page_spans(pages_path)
        wanted = {int(i) for i in page_indexes}
        chosen = [span for span in spans if span[0] in wanted]
        if not chosen:
            return [], len(spans)
        pages = []
        with open(pages_path, "rb") as fh:
            for _page_index, start, end in chosen:
                fh.seek(start)
                pages.append(json.loads(fh.read(end - start).decode("utf-8")))
        return pages, len(spans)

    def _page_spans(self, pages_path: Path) -> list[tuple[int, int, int]]:
        index_path = pages_path.with_name("pages.idx.json")
        spans = self._read_page_index(index_path, pages_path)
        if spans is not None:
            return spans
        st = pages_path.stat()
        data = pages_path.read_bytes()
        if len(data) != st.st_size:
            st = pages_path.stat()
            data = pages_path.read_bytes()
        spans = _scan_page_spans(data)
        _write_json_atomic(index_path, {
            "v": _PAGE_INDEX_VERSION,
            "size": len(data),
            "mtime_ns": getattr(st, "st_mtime_ns", int(st.st_mtime * 1e9)),
            "spans": [list(span) for span in spans],
        })
        return spans

    def _read_page_index(
        self, index_path: Path, pages_path: Path
    ) -> list[tuple[int, int, int]] | None:
        payload = _read_json(index_path)
        if not isinstance(payload, dict) or payload.get("v") != _PAGE_INDEX_VERSION:
            return None
        try:
            st = pages_path.stat()
        except OSError:
            return None
        mtime_ns = getattr(st, "st_mtime_ns", int(st.st_mtime * 1e9))
        if payload.get("size") != st.st_size or payload.get("mtime_ns") != mtime_ns:
            return None
        raw = payload.get("spans")
        if not isinstance(raw, list):
            return None
        spans: list[tuple[int, int, int]] = []
        for item in raw:
            if (
                not isinstance(item, list) or len(item) != 3
                or not all(isinstance(n, int) and not isinstance(n, bool) for n in item)
            ):
                return None
            page_index, start, end = item
            if start < 0 or end < start or end > st.st_size:
                return None
            spans.append((page_index, start, end))
        return spans

    # ── precomputed token sidecar ──
    # tokens.json holds a document-level term-frequency map (and the raw
    # name/blob the substring bonus needs) so search scores without
    # re-reading tree.json/doc.json every call. Kept separate from
    # pages.json and compact: no per-page data, so a large book never
    # turns it into a multi-megabyte blob. Built lazily by the ranker on
    # first search for documents indexed before this sidecar existed.
    def get_tokens(self, doc_id: str) -> dict | None:
        doc_dir = self._doc_dir(doc_id)
        if doc_dir is None or not (doc_dir / "tokens.json").is_file():
            return None
        data = _read_json(doc_dir / "tokens.json")
        return data if isinstance(data, dict) else None

    def save_tokens(self, doc_id: str, data: dict) -> None:
        doc_dir = self._doc_dir(doc_id)
        if doc_dir is None:
            raise ValueError(f"Invalid doc_id: {doc_id!r}")
        doc_dir.mkdir(parents=True, exist_ok=True)
        _write_json_atomic(doc_dir / "tokens.json", data)

    def get_page_terms(self, doc_id: str) -> dict | None:
        """Document-level page term counts. None when the file is absent."""
        doc_dir = self._doc_dir(doc_id)
        if doc_dir is None or not (doc_dir / "page_terms.json").is_file():
            return None
        data = _read_json(doc_dir / "page_terms.json")
        return data if isinstance(data, dict) else None

    def save_page_terms(self, doc_id: str, data: dict) -> None:
        doc_dir = self._doc_dir(doc_id)
        if doc_dir is None:
            raise ValueError(f"Invalid doc_id: {doc_id!r}")
        doc_dir.mkdir(parents=True, exist_ok=True)
        _write_json_atomic(doc_dir / "page_terms.json", data)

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
        # Remove the precomputed token sidecar alongside doc.json so a
        # deleted document leaves no orphaned index behind.
        try:
            (doc_dir / "tokens.json").unlink()
        except (FileNotFoundError, NotADirectoryError):
            pass
        except OSError:
            pass
        try:
            (doc_dir / "page_terms.json").unlink()
        except (FileNotFoundError, NotADirectoryError):
            pass
        except OSError:
            pass
        if doc_dir.is_dir():
            shutil.rmtree(doc_dir, ignore_errors=True)
        manifest = self._read_manifest()
        if manifest.pop(doc_id, None) is not None:
            self._write_manifest(manifest)
        return existed
