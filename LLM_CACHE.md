# On-Disk LLM Response Cache

PageIndex includes an opt-in, on-disk cache keyed by the **SHA-256** of `(model, prompt)`. Because summary generation accounts for the bulk of indexing calls, enabling this cache makes re-indexing the same (or overlapping) documents nearly free.

## Quick Start

Enable the cache in local mode using your document store's `llm_cache/` directory:

```powershell
$env:PAGEINDEX_CACHE = "1"
```

```bash
export PAGEINDEX_CACHE=1
```

Or point to a custom cache directory (implicitly enables the cache):

```powershell
$env:PAGEINDEX_CACHE_DIR = "C:\path\to\llm_cache"
```

```bash
export PAGEINDEX_CACHE_DIR="/path/to/llm_cache"
```

To explicitly disable the cache even when `PAGEINDEX_CACHE_DIR` is set:

```powershell
$env:PAGEINDEX_CACHE = "0"
```

```bash
export PAGEINDEX_CACHE=0
```

## Configuration

| Environment Variable | Values | Behavior |
| --- | --- | --- |
| `PAGEINDEX_CACHE` | `1`, `true`, `yes`, `on` | Enables local-mode caching at `<storage_dir>/llm_cache`. |
| `PAGEINDEX_CACHE` | `0`, `false`, `no`, `off` | Disables caching completely (overrides `PAGEINDEX_CACHE_DIR`). |
| `PAGEINDEX_CACHE_DIR` | Directory path | Enables caching and stores entries in the given directory (overrides `<storage_dir>/llm_cache`). |

> By default (when neither env var is set), caching is **off** to preserve existing behavior and token-usage accounting on repeated submits.

## How It Works

- **Key format:** `cache_key(model, prompt)` serializes `[model or "", prompt]` as compact JSON (`ensure_ascii=False`) and hashes the UTF-8 bytes with SHA-256.
- **Storage layout:** Entries are written to `<cache_dir>/<key[:2]>/<key>.json` as:
  ```json
  { "model": "openai/gpt-4o", "response": "..." }
  ```
- **Atomic & fault-tolerant:** Writes go to a temp file and swap in via `os.replace`. Empty responses are not cached, corrupt JSON entries are treated as cache misses, and write failures are logged at `DEBUG` without failing indexing.
- **Call coverage:**
  - `llm_acompletion(model, prompt, **params)` (used by summary generation) checks and populates the active cache.
  - `llm_completion(model, prompt, ...)` caches plain calls only; calls with `chat_history` or `return_finish_reason=True` bypass the cache.
- **File-hash tracking:** `submit_document` records `"fileHash"` (streaming SHA-256 of the PDF) in document metadata, and `DocStore.find_by_file_hash(file_hash)` lets callers look up matching documents. Automatic submit short-circuiting is intentionally left off so duplicate-name suffixing (`_1`, `_2`, ...) continues to work as before.

## Files Involved

- `pageindex/llm_cache.py` — `cache_key`, `file_sha256`, `DiskCache`, `cache_enabled`, `cache_disabled`, `get_active_cache`
- `pageindex/utils.py` — cache lookup/store in `llm_acompletion` and `llm_completion`
- `pageindex/local_api.py` — scopes `_llm_cache` in `LocalAPI._with_backend` and stores `fileHash` in metadata
- `pageindex/local_store.py` — `DocStore.find_by_file_hash(file_hash)`
- `tests/test_llm_cache.py` — unit tests for key hashing, cache guards, LLM integration, and file-hash lookup

## Running the Tests

```powershell
$env:PYTHONPATH = "PageIndex"
uv run --no-project --with pytest --with litellm --with pyyaml --with PyPDF2 --with tiktoken --with pypdfium2 --with python-dotenv pytest PageIndex\tests\test_llm_cache.py -v
```
