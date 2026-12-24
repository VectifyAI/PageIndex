"""Small on-disk cache for LLM responses keyed by SHA-256 of (model, prompt)."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import uuid
from contextvars import ContextVar
from pathlib import Path

logger = logging.getLogger(__name__)

_ENABLED_VALUES = {"1", "true", "yes", "on"}
_DISABLED_VALUES = {"0", "false", "no", "off"}

# Scoped per indexing run (e.g. LocalAPI._with_backend) so local mode stores
# its cache inside storage_dir without affecting unrelated callers or tests.
_llm_cache: ContextVar[DiskCache | None] = ContextVar("_llm_cache", default=None)


def cache_disabled() -> bool:
    """Return True when the user explicitly disabled the cache via env var."""
    return os.environ.get("PAGEINDEX_CACHE", "").strip().lower() in _DISABLED_VALUES


def cache_enabled() -> bool:
    """Return True when on-disk caching is explicitly opted into via env var."""
    val = os.environ.get("PAGEINDEX_CACHE", "").strip().lower()
    if val in _DISABLED_VALUES:
        return False
    return val in _ENABLED_VALUES or bool(os.environ.get("PAGEINDEX_CACHE_DIR", "").strip())


def cache_key(model: str | None, prompt: str) -> str:
    """Deterministic SHA-256 hex key for a (model, prompt) pair."""
    payload = json.dumps([model or "", prompt], ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8", errors="replace")).hexdigest()


def file_sha256(file_path: str | os.PathLike[str], chunk_size: int = 1024 * 1024) -> str:
    """Compute the SHA-256 hex digest of a file without loading it all into memory."""
    digest = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


class DiskCache:
    """Atomic, best-effort on-disk cache storing LLM responses by (model, prompt)."""

    def __init__(self, cache_dir: str | os.PathLike[str]):
        self._root = Path(cache_dir).expanduser()

    @property
    def root(self) -> Path:
        return self._root

    def _entry_path(self, key: str) -> Path:
        return self._root / key[:2] / f"{key}.json"

    def get(self, model: str | None, prompt: str) -> str | None:
        key = cache_key(model, prompt)
        path = self._entry_path(key)
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (FileNotFoundError, NotADirectoryError, IsADirectoryError,
                PermissionError, OSError, ValueError):
            return None
        if not isinstance(data, dict):
            return None
        response = data.get("response")
        return response if isinstance(response, str) and response else None

    def set(self, model: str | None, prompt: str, response: str) -> None:
        if not isinstance(response, str) or not response:
            return
        key = cache_key(model, prompt)
        path = self._entry_path(key)
        tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(tmp, "w", encoding="utf-8", errors="replace") as f:
                json.dump(
                    {"model": model or "", "response": response},
                    f,
                    ensure_ascii=False,
                )
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)
        except OSError as e:
            logger.debug("LLM cache write failed at %s: %s", path, e)
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass


def get_active_cache() -> DiskCache | None:
    """Return the active DiskCache for the current context, or None if inactive."""
    if cache_disabled():
        return None
    env_dir = os.environ.get("PAGEINDEX_CACHE_DIR", "").strip()
    if env_dir:
        return DiskCache(env_dir)
    return _llm_cache.get()
