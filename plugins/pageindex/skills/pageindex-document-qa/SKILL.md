---
name: pageindex-document-qa
description: Answer questions about documents indexed with PageIndex using PageIndexClient.chat(), with streaming, conversations, multiple documents, citations, and the cloud Page Search, Extract, Classify, Split and Outline clients.
---

# Question answering with PageIndex chat

Index the documents first (see the pageindex-indexing skill). `chat()` runs PageIndex's agent on your LLM: it finds the right pages in the tree, then writes the answer.

```python
from pageindex import PageIndexClient

client = PageIndexClient(index="gpt-6-luna", chat="gpt-6.2-sol")
doc_id = client.submit_document("report.pdf")["doc_id"]
answer = client.chat("What was the 2023 operating margin?", doc_id=doc_id)
print(answer)
```

Use the best model you can afford for `chat=`. On a cloud client with no chat model, the managed PageIndex chat answers instead; `chat=` always means your own model on your own keys.

## Options

- `messages`: a question string, or the conversation history as role/content dicts. For follow-ups, append each answer as an assistant message and pass the list back.
- `doc_id`: one ID or a list. Leave it out to search every indexed document, and keep it the same across a conversation.
- `stream=True`: returns a `ChatStream`. It weaves in thinking and tool calls by default; pass `show_process=False` to get only the answer, which is required before appending a streamed answer to history. `.events` gives typed event dicts.
- `protocol`: `"chat_completions"`, `"responses"` or `"messages"` return that API's own response shape. `responses()` and `messages()` no longer exist as methods.
- `reasoning_effort`, `instructions`, `max_turns` (own-model chat), `model` to override the chat model for one call.
- `folder_id` and `collection_id` are cloud-only; `collection_id` cannot be combined with `doc_id` or `folder_id`.

```python
for chunk in client.chat("Summarize this document.", doc_id=doc_id, stream=True, show_process=False):
    print(chunk, end="", flush=True)
```

## Citations

```python
cited = client.chat("Summarize this document.", doc_id=doc_id, citations=True)
# Revenue increased during the reporting period. <cite doc="report.pdf" page="12"/>
resolved = client.resolve_citations(cited)
print(resolved["answer"])      # numbered links such as [[1]](#pageindex-citation-01)
for c in resolved["citations"]:
    print(c["index"], c["document"], c["page"])
```

- `citations="page"` writes `<cite doc="..." page="..."/>` tags.
- `citations="box"` adds a box around the evidence (cloud documents).
- `citations="markdown"` writes `[doc, p. N]`.
- `True` means `"box"` on cloud documents and `"page"` on local ones, for own-model chat.

## Cloud Page APIs

These run on PageIndex Cloud with a PageIndex API key. `PageOutlineClient` can also run locally with `mode="local"`, which outlines with Flash on your machine and needs no key:

```python
from pageindex import (PageSearchClient, PageExtractClient, PageClassifyClient,
                       PageSplitClient, PageOutlineClient)

search = PageSearchClient()
doc_id = search.upload("report.pdf")["doc_id"]          # stored without an outline
hits = search.search("What was total revenue?", doc_id=doc_id)

job = PageExtractClient().extract("invoice.pdf", schema)   # JSON Schema or Pydantic model
result = job["extract_result"]

job = PageClassifyClient().classify("packet.pdf", types, granularity="page")
job = PageSplitClient().split("bundle.pdf")
job = PageOutlineClient().outline("report.pdf")
```

`search()` takes one question or up to 10, and can search one document (`doc_id`), a list of documents, a `collection_id`, a `folder_id`, or all of yours. Extract, classify, split and outline jobs accept a file path or an uploaded `doc_id`; with `wait=False` use the matching `wait_*`/`get_*` method to fetch the result.
