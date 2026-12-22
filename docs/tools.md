# Local library tools

The tools PageIndex gives an agent over a local library: the documents in a
[PageDB](https://github.com/VectifyAI/pagedb) collection. They are defined in
[`pageindex/document_tools.py`](../pageindex/document_tools.py); that file is the source of truth
for every description and parameter below.

| Tool | What it does |
|---|---|
| [`list_documents`](#list_documents) | The documents and subfolders in a folder, with their metadata |
| [`search_documents`](#search_documents) | Documents by keyword (BM25), over their names and pages |
| [`get_outline`](#get_outline) | A document's table of contents |
| [`search_pages`](#search_pages) | Pages of one document by keyword (BM25), or visually |
| [`read_pages`](#read_pages) | Pages as text or as pictures |
| [`zoom_in`](#zoom_in) | Part of a page at a higher resolution |
| [`get_folder_structure`](#get_folder_structure) | The folders as a tree |
| [`get_metadata_schema`](#get_metadata_schema) | The metadata fields, for `filter` and `order_by` |
| [`remove_document`](#remove_document) | Deletes a document; only with management on |

The first six are `CORE`: what an agent needs to answer from the documents. The folder tree and
the metadata fields can go in the agent's prompt instead, as [`overview()`](#overview).

## Which tools run where

PageIndex has three tool sets. This document is about the third.

| Where | Client | Tools and descriptions |
|---|---|---|
| Cloud | `PageIndexClient(api_key=...)` | The cloud MCP server's, fetched at run time (`agent_tools._tool_specs` → `bridge.list_tools()`). Nothing in this repository describes them. |
| Local SDK | `PageIndexClient()` without a key | The cloud's names and shapes, so prompts port: `agent_tools.TOOL_CONTRACT`, with `local_tools.CONTRACT` for `search_documents`, `search_pages` and `view_pages`. |
| Local library | `pageindex.library.Library`, `pageindex mcp` | `document_tools.CONTRACT`: this document. |

A client with an `api_key` never reaches the local code: every cloud branch is on
`getattr(client, "api_key", None)`.

## Using them

In your own process, over a collection you keep yourself (the desktop app does this):

```python
from pagedb import PageDB
from pageindex.library import Library

library = Library(PageDB("~/Library").get_collection("Papers"))
for name, description, schema in library.tools():   # give them to your model
    ...
blocks, is_error = library.call("search_pages", {"document_id": "Web/arXiv/1706.03762v7.pdf",
                                                 "query": "multi-head attention heads"})
system_prompt = library.instructions() + "\n\n" + library.overview()
```

| `Library` | |
|---|---|
| `Library(collection, *, expand=None, visual=None)` | `expand(system, prompt) -> reply`: a quick model that adds words to each search ([below](#query-expansion)). `visual`: judges pages by their pictures; with it, `search_pages` has `mode="visual"`. |
| `tools(include_management=False)` | `(name, description, JSON schema)` of each tool. `True` adds `remove_document`. |
| `call(name, arguments, doc_ids=None, progress=None)` | Runs a tool: `(blocks, is_error)`. Never raises for a tool's failure. `doc_ids`: the only documents it may see. `progress`: told what a search finds as it finds it. |
| `overview(doc_ids=None)` | The folders and metadata fields as text, for the prompt. |
| `instructions()` | When to use which tool, as the MCP server tells its clients. |

Over MCP, for Claude, Cursor and other agents:

```sh
pageindex mcp                          # the library in ~/.pageindex (or $PAGEINDEX_STORAGE)
pageindex mcp --storage path/to/store  # another one
pageindex mcp --manage                 # with remove_document
pageindex add a.pdf b.pdf              # index PDFs into it
```

## Results

A result is MCP content: one JSON text block, then, for `read_pages` and `zoom_in` in image mode,
each picture after its label:

```
{"type": "text", "text": "{\"success\": true, ...}"}
{"type": "text", "text": "Page 3:"}
{"type": "image", "data": "<base64>", "mimeType": "image/jpeg"}
```

The JSON is the tool's fields, `success`, and `next_steps`: a line saying what was found and what
to do next, for the model.

```json
{
  "success": true,
  "...": "the tool's fields",
  "next_steps": {"summary": "10 of 15 page(s) searched",
                 "options": ["Read the most relevant first, with read_pages(), and stop once they hold the answer"]}
}
```

A failure has `error`, `errorCode` (`INVALID_INPUT`, `NOT_FOUND` or `INTERNAL_ERROR`), any
details, and `next_steps` saying how to recover:

```json
{
  "error": "No document \"1706.03762.pdf\"",
  "errorCode": "NOT_FOUND",
  "similar": ["1706.03762v7.pdf"],
  "next_steps": {"summary": "No document \"1706.03762.pdf\"",
                 "options": ["Copy a document_id from list_documents() or search_documents()"]}
}
```

Parameters the tool does not have, or required ones left out, are refused the same way. A JSON
response is at most 95,000 characters: longer page text and outlines are cut, and say so.

### Naming a document

`document_id` takes the document's id (`doc_bdfaa68d8984f0dc`), its path
(`Web/arXiv/1706.03762v7.pdf`), or its file name alone when only one document has it. Several with
that name are refused with their ids as `candidates`; none, with `similar` names. A document still
being processed, or that failed, can be listed but not read: its row has `status`.

### A document's row

`list_documents` and `search_documents` give each document as:

| Field | |
|---|---|
| `document_id` | Its id, for the other tools |
| `filename` | Its file name |
| `path` | Its folders and file name |
| `pages` | Its page count |
| `created_at` | When it was added, ISO 8601 UTC |
| `description` | When it has one |
| `metadata` | Its metadata, but `description` |
| `preview` | The first 300 characters of its first page's text, spaces collapsed |
| `status` | Only when it is not ready: `queued`, `processing` or `failed`. It has no `preview` then. |

---

## list_documents

`list_documents(path=None, recursive=False, filter=None, order_by=None, limit=20, cursor=None)`

List the documents in a folder, with their metadata, page count and a preview of their first page,
and the folders in it. Newest first, or as `order_by` says.

| Parameter | | |
|---|---|---|
| `path` | string | A folder's path, e.g. `"Research/2024"`. Left out, the library's top. |
| `recursive` | boolean | Also the documents in its folders, at any depth (default false). |
| `filter` | object | Only documents whose metadata meets it ([filters](#filters)). |
| `order_by` | string | `"filename"`, `"created_at"`, `"pages"` or a metadata field; `-` before it for the highest first, e.g. `"-year"`. Default `"-created_at"`. Documents without the field come last. |
| `limit` | integer | 1–50, default 20. |
| `cursor` | string | The `next_cursor` of the page before. |

Returns `total` (the documents that meet the filter), `documents` (their [rows](#a-documents-row),
this page's), `next_cursor` (`null` when there are no more) and, on the first page and not
recursive, `folders`: the subfolders, each with `path` and `documents`, its count at any depth.

```json
{
  "success": true,
  "total": 0,
  "documents": [],
  "next_cursor": null,
  "folders": [{"path": "Web", "documents": 3}],
  "next_steps": {"summary": "0 of 0 document(s) and 1 folder(s)",
                 "options": ["List one of the folders with its path, or everything under here with recursive: true"]}
}
```

A folder that does not exist is `NOT_FOUND`.

## search_documents

`search_documents(query, path=None, recursive=True, filter=None, limit=20)`

Search for documents by matching keywords against filenames and page content (BM25), each counting
for half, most relevant first. Gives their metadata, a preview of their first page, and
`matched_pages`, the pages that matched best: read those first. A document without text, such as a
scan, is found only by its filename and description.

| Parameter | | |
|---|---|---|
| `query` | string | Keywords for BM25, in the documents' language ([writing a query](#writing-a-query)). Up to 2,000 characters. |
| `path` | string | Only the documents in this folder. |
| `recursive` | boolean | Also those in its folders, at any depth (default **true**). |
| `filter` | object | Only documents whose metadata meets it ([filters](#filters)). |
| `limit` | integer | 1–50, default 20. |

Returns `documents`: the [rows](#a-documents-row) of those that match, best first, each with
`matched_pages`, its best pages, best first: at most 3, none when only its name matched. Only
ready documents are searched. How they are ranked: [Search](#search).

```json
{
  "success": true,
  "documents": [{
    "document_id": "doc_bdfaa68d8984f0dc",
    "filename": "1706.03762v7.pdf",
    "path": "Web/arXiv/1706.03762v7.pdf",
    "pages": 15,
    "created_at": "2026-12-22T04:03:01.000Z",
    "metadata": {"source_url": "https://arxiv.org/pdf/1706.03762", "arxiv_id": "1706.03762"},
    "preview": "Provided proper attribution is provided, Google hereby grants permission to reproduce …",
    "matched_pages": [5, 3, 2]
  }],
  "next_steps": {"summary": "1 of 3 document(s) searched match",
                 "options": ["Read the matched_pages of the most relevant, or look in it with get_outline() and search_pages()"]}
}
```

## get_outline

`get_outline(document_id)`

Get a document's table of contents: each section's title, level and pages. Use it to choose the
pages to read when the question says what part of the document it is about.

Returns `document_id`, `path`, `pages` and `outline`: each section in order, with `level` (from 1),
`title`, `pages` (`"5"` or `"5-8"`) and, when it has one, `summary`. An outline too long for a
response drops the summaries first, then the deepest levels, then the end, and its `summary` says
which. A document without an outline gives `[]`, with what to do instead.

```json
{
  "success": true,
  "document_id": "doc_bdfaa68d8984f0dc",
  "path": "Web/arXiv/1706.03762v7.pdf",
  "pages": 15,
  "outline": [
    {"level": 1, "title": "Abstract", "pages": "1"},
    {"level": 1, "title": "Introduction", "pages": "2"},
    {"level": 1, "title": "Background", "pages": "2"}
  ],
  "next_steps": {"summary": "38 section(s)", "options": ["Read the pages of the sections that should hold the answer"]}
}
```

## search_pages

`search_pages(document_id, query, mode="keyword", page_range=None, limit=None)`

Find the pages of one document that are relevant to a query, most relevant first. Use it for what
the outline does not place, such as a figure in a note or a mention under another heading. It
gives page numbers: read the pages with `read_pages()`. A page without text, such as a scan, is not
found by keyword.

| Parameter | | |
|---|---|---|
| `document_id` | string | The document ([naming](#naming-a-document)). |
| `query` | string | Keywords for BM25, in the document's language ([writing a query](#writing-a-query)). |
| `mode` | string | `"keyword"` (BM25, default), or `"visual"` when the library has a visual model. |
| `page_range` | string | Only these pages, e.g. `"20-45"`. Left out, the whole document. |
| `limit` | integer | At most how many pages, 1–50. Left out, 10. |

Returns `document_id`, `path`, `mode` and `pages`: `{"page": n}` each, best first.

```json
{
  "success": true,
  "document_id": "doc_bdfaa68d8984f0dc",
  "path": "Web/arXiv/1706.03762v7.pdf",
  "mode": "keyword",
  "pages": [{"page": 4}, {"page": 5}, {"page": 3}],
  "next_steps": {"summary": "10 of 15 page(s) searched",
                 "options": ["Read the most relevant first, with read_pages(), and stop once they hold the answer"]}
}
```

`visual` has a model look at every page's image and judge whether it answers the query, asked as a
question: it finds pages by meaning, scans and charts too, but costs money for each page. Its pages
come with `relevance`, and with whatever else the visual model tells. It is offered only when the
`Library` has `visual`; the description then says so.

## read_pages

`read_pages(document_id, pages, mode="image")`

Read one or more pages of a document: as pictures (`image`), which keep their layout, tables and
charts, or as their `text`, which costs less. A scanned page may have no text: read its image.

| Parameter | | |
|---|---|---|
| `document_id` | string | The document ([naming](#naming-a-document)). |
| `pages` | string | From 1: `"5"`, `"3,7,10"` or `"5-8"`. |
| `mode` | string | `"image"` (default) or `"text"`. |

Returns `document_id`, `path`, `total_pages`, `mode`, and `pages`: `{"page": n}` each in image
mode, its picture after the JSON; `{"page": n, "text": "..."}` in text mode, the page's Markdown.
At most 5 pictures, or as much text as fits in a response, come at once: the rest are named in
`remaining_pages`, to ask for next. Pages beyond the document's last are left out, and the
`summary` says so.

```json
{
  "success": true,
  "document_id": "doc_bdfaa68d8984f0dc",
  "path": "Web/arXiv/1706.03762v7.pdf",
  "total_pages": 15,
  "mode": "text",
  "pages": [{"page": 14, "text": "..."}, {"page": 15, "text": "..."}],
  "next_steps": {"summary": "Page(s) 14-15; 16-20 out of range: the document has 15 pages",
                 "options": ["Read a page with mode \"image\" where its layout matters, such as a table or a chart"]}
}
```

## zoom_in

`zoom_in(document_id, page_number, bbox)`

See part of a page at a higher resolution: for small print, a dense table or a chart that is hard
to read in the page's image.

| Parameter | | |
|---|---|---|
| `document_id` | string | The document ([naming](#naming-a-document)). |
| `page_number` | integer | The page, from 1. |
| `bbox` | number[4] | `[x_min, y_min, x_max, y_max]`, each from 0 to 1, from the page's top left. `[0, 0.3, 1, 0.6]` is the band from 30% to 60% of the way down. |

Returns `document_id`, `path`, `page_number` and `bbox`, then the picture of that part, drawn at
600 dpi within the collection's image size settings. A box cited from it is in fractions of the
whole page, as `bbox` is.

## get_folder_structure

`get_folder_structure(path=None)`

Get the library's folders as a tree, each with its path and document count.

| Parameter | | |
|---|---|---|
| `path` | string | Only this folder's subtree. Left out, the whole tree. |

Returns the folder (`""` for the top) as `path` and `documents` (its count at any depth), with
`folders` nested the same way. Past 500 folders, a folder is marked `truncated`.

```json
{
  "success": true,
  "path": "",
  "documents": 3,
  "folders": [{"path": "Web", "documents": 3, "folders": [
    {"path": "Web/SEC", "documents": 2},
    {"path": "Web/arXiv", "documents": 1}
  ]}],
  "next_steps": {"summary": "3 folder(s), 3 document(s)",
                 "options": ["List a folder's documents with list_documents(path), or search them with search_documents(query, path)"]}
}
```

## get_metadata_schema

`get_metadata_schema()`

Get the documents' metadata fields, with their types and values: what `filter` and `order_by` can
use.

Returns a JSON Schema object: each field's `type` (`array` with `items` for lists), `documents`
(how many have it), and its `values` when there are at most 12 of at most 40 characters,
`examples` otherwise, or `minimum` and `maximum` for numbers.

```json
{
  "success": true,
  "type": "object",
  "properties": {
    "company": {"type": "string", "documents": 2, "values": ["Apple Inc."]},
    "form": {"type": "string", "documents": 2, "values": ["10-K"]},
    "source_url": {"type": "string", "documents": 3, "examples": ["https://arxiv.org/pdf/1706.03762", "..."]}
  },
  "next_steps": {"summary": "7 metadata field(s)",
                 "options": ["Use them in list_documents() and search_documents(), as filter and order_by"]}
}
```

## remove_document

`remove_document(document_id)`

Permanently delete a document from the library. Only when the user asks for it. Listed only with
`include_management=True` (`pageindex mcp --manage`); unlike the others, its MCP annotations say
it is destructive.

Returns `document_id`, `path` and `"deleted": true`. A document not yet ready can be deleted too.

## overview

Not a tool: `Library.overview()` is what `get_folder_structure` and `get_metadata_schema` would
say, as text for the agent's prompt, so that it need not call them.

```
The library holds 3 document(s).
Its folders, each with how many documents are in it and under it:
- Web (3)
  - Web/SEC (2)
  - Web/arXiv (1)
The documents' metadata, for filter and order_by:
- "company" (string, in 2): "Apple Inc."
- "form" (string, in 2): "10-K"
- "source_url" (string, in 3)
```

At most 200 folders are listed.

---

## Filters

`filter` on `list_documents` and `search_documents` matches the documents' metadata:

```json
{"company": "3M", "year": {"$gte": 2020}}
{"$or": [{"form": "10-K"}, {"form": "10-Q"}]}
```

A field takes a value, or `$eq`, `$ne`, `$in` (a list), `$gt`, `$gte`, `$lt`, `$lte`. Numbers
compare with numbers and strings with strings. `$and` and `$or` take a list of filters. A list
field meets a condition when any of its items does. A missing field meets only `$ne`. A filter sent
as a JSON string is read as its object.

## Search

Search is split between PageDB and PageIndex. PageDB keeps the index and scores by BM25; PageIndex
decides what to ask and how to rank documents.

### PageDB: BM25 over pages and over names

`Collection.bm25_search_pages(query, *, doc_ids=None, path="", first=1, last=None, limit=10)` and
`Collection.bm25_search_names(query, *, doc_ids=None, path="", limit=10)` (PageDB 0.1.0a4 on).

- **Any language.** Text is cut into words by charabia, Chinese with jieba, and Chinese, Japanese
  and Korean also into overlapping pairs of characters. Case, accents, full-width forms and
  traditional Chinese are folded: 營收 finds 营收. English is stemmed: *growing* finds *grew*.
  Japanese and Korean words need a dictionary (`pagedb.use_dictionary`); without one, pairs of
  characters still find them.
- **Any one word is a match.** Nothing in the query is an operator.
- **A name** is the file name without `.pdf`, and the metadata the collection's `name_fields`
  setting names: PageIndex adds the description it writes.
- **The index** is in the collection, kept up at each search, whatever program changed the
  documents; a document is found once it is ready.

### PageIndex: ranking documents

[`pageindex/local_search.py`](../pageindex/local_search.py), `rank()`:

1. Search the names and the pages with the same words.
2. Give each document its name's score, and its best page's.
3. Turn each into a share of the highest of its kind: a name's BM25 score and a page's are not on
   one scale, but a share of the best is.
4. A document's score is half its name's share and half its best page's (`NAME_WEIGHT = 0.5`).
5. Leave out documents below a quarter of the first one's score (`MIN_SHARE = 0.25`): any word is
   a match, so in a small library nearly every document matches something.
6. Give each its 3 best pages (`MATCHED_PAGES`). At most 5,000 pages are looked at
   (`MAX_PAGE_HITS`).

`search_pages` takes PageDB's page order as it is.

### The words searched

The query's words, lowercased, without the commonest English ones (*the*, *of*, *what*, ...),
counted twice. With an `expand` model, each search also asks it for phrases of four kinds at once:
the exact terms and line items the document would use, section and table headings, the facts
needed with their years, and names, products, segments, regions and units. Up to 8 of each are
added as they come back, and the search runs again; a call not back in 1.2 s is sent again beside
it, and whatever is not back in 2 s is left out. On 80 questions over 39 10-Ks, evidence pages
among the first 10 went from 82% with the question's words alone to 90% with expansion.

### Writing a query

BM25 matches words, not meaning, so the query the agent writes matters. The `query` descriptions
tell it:

- **The documents' language**, which may not be the question's: a question in Chinese about
  filings in English is searched in English.
- **One query, several words for the same thing:** the document's own terms, synonyms,
  abbreviations and full names, e.g. `"revenue net sales turnover fiscal 2025"`. Pages with more of
  them, and rarer ones, rank higher.
- **No words almost every page has**, such as *company* or *report*, and no sentences.

Measured with gpt-6.1-terra writing each query (60 questions over 6 Chinese annual reports, 80 over
39 10-Ks, each also asked in the other language): searching the question as it is finds the
evidence page among the first 10 for only 12% of English questions about Chinese reports, and 60%
of Chinese questions about English filings; the query the agent writes finds it for 97–100%, in
either language. For `search_documents` the same advice ranks the right document first less often
than a plain "the words to look for" (80–98% against 91–98%): the agent writes the company's name
where the file is named by its ticker, and synonyms that every 10-K has.

## Code

| File | |
|---|---|
| [`document_tools.py`](../pageindex/document_tools.py) | The tools: `CONTRACT` (descriptions and parameters), `INSTRUCTIONS`, the implementations, `call()`, `overview()` |
| [`library.py`](../pageindex/library.py) | `Library`, for your own process |
| [`mcp_server.py`](../pageindex/mcp_server.py) | `pageindex mcp` and `pageindex add` |
| [`local_search.py`](../pageindex/local_search.py) | Ranking, the words searched, query expansion |
| [`local_store.py`](../pageindex/local_store.py) | The PageDB collection under the SDK's local mode |
| [`local_tools.py`](../pageindex/local_tools.py) | The local SDK's `search_documents`, `search_pages` and `view_pages`, in the cloud's shape |
| [`agent_tools.py`](../pageindex/agent_tools.py) | `client.agent_tools()`: the cloud's tools, and their local counterparts |
