---
name: pageindex-indexing
description: Build a PageIndex tree index for a PDF or Markdown file, locally with the PageIndex SDK or run_pageindex.py, or on PageIndex Cloud, and read back the tree, pages and document list.
---

# Indexing documents with PageIndex

PageIndex replaces the vector index with a hierarchical tree index: each node has a title, a page range and (usually) a summary. Install the SDK with `pip install -U pageindex` (Python 3.10+).

## Choose local or cloud

- **Local** (no `api_key`): documents are indexed on your machine with your own LLM provider key (for example `OPENAI_API_KEY`) and stored under `./.pageindex`. Works with text-based PDFs.
- **Cloud** (`api_key=...`, `index="cloud"`, or `mode="cloud"`, key from `PAGEINDEX_API_KEY`): PageIndex indexes and stores the document, including scanned and image-rich PDFs.

A bare `PageIndexClient()` stays local even if `PAGEINDEX_API_KEY` is set. `base_url` is only valid for cloud clients.

```python
import os
from pageindex import PageIndexClient

os.environ["OPENAI_API_KEY"] = "your-openai-key"
client = PageIndexClient(index="gpt-6-luna")   # index model; a basic model is enough
doc_id = client.submit_document("report.pdf")["doc_id"]
```

Cloud:

```python
client = PageIndexClient(index="cloud")                       # PAGEINDEX_API_KEY
doc = client.submit_document("report.pdf", wait=True)         # blocks until ready
```

On Cloud, `submit_document` is asynchronous unless `wait=True`; poll `client.get_document(doc_id)["status"]` (`"queued"`, `"processing"`, `"completed"`, `"failed"`). Cloud-only options: `folder_id`, `collection_id` (not both), `outline_structure` (`"flat"` or `"hierarchical"`), `tier` (`"lite"`, `"standard"`, `"pro"`), `beta_headers`. `metadata=` takes your own JSON tags in both modes.

Locally, `submit_document` indexes in the call. `mode="flash"` (default) builds the tree from the PDF layout and refines it; `mode="standard"` builds a full LLM tree and is slower.

Local index settings go in the `index=` dict: `model`, `summary_model`, `storage_path`, `summary_max_words`, `summary_concurrency`, `summary_reasoning_effort`, `use_embedded_toc`, `optimize` (`"full"`, `"merge"` or `"off"`). Model names follow LiteLLM naming (`anthropic/claude-haiku-5-5`, `openrouter/...`). With a Claude subscription, install `pageindex[claude]` and use `claude-code/haiku` style names.

## Read and manage documents

```python
tree = client.get_document_structure(doc_id)    # titles, page ranges, summaries; no text
full = client.get_tree(doc_id)                  # {'doc_id', 'status', 'result', ...}
pages = client.get_page_content(doc_id, "5-7")  # also '3,8', '12', (5, 7) or 12
docs = client.list_documents()
doc_id = client.get_document_id("report.pdf")
client.delete_document(doc_id)
```

PDF tree nodes look like `{"title", "node_id", "start_index", "end_index", "summary", "nodes"}`; Markdown nodes use `line_num` instead of page ranges. `get_outline(doc_id)` returns the headings as text by default (`format="json"` for a list). Cloud-only: `get_block`, `page_image_url`, `page_image`, `build_outline`.

## Command line (from a clone of this repository)

`run_pageindex.py` writes `./results/<name>_structure.json`.

```bash
python run_pageindex.py --pdf_path examples/documents/2023-annual-report.pdf
python run_pageindex.py --pdf_path doc.pdf --mode standard --max-pages-per-node 10
python run_pageindex.py --pdf_path doc.pdf --no-summary
python run_pageindex.py --md_path doc.md --if-add-node-summary yes
```

- Flash is the default for PDFs. `--optimize {full,merge,off}`, `--embedded-toc/--no-embedded-toc`, `--summary/--no-summary` and the `--summary-*` flags need Flash with `--pdf_path`.
- `--toc-check-pages`, `--max-pages-per-node`, `--max-tokens-per-node` and the `--if-add-*` flags are standard-mode PDF options and are rejected in Flash mode.
- Markdown takes `--if-thinning`, `--thinning-threshold`, `--summary-token-threshold`.
- `--index-model` picks the indexing model (`--model` is the legacy name); `--summary-model` picks the summary model.

The library equivalents are `pageindex.page_index_flash(pdf)`, `pageindex.page_index(doc)` (standard) and `pageindex.page_index_md.md_to_tree(md_path)` (async). Defaults for the standard pipeline live in `pageindex/config.yaml`.
