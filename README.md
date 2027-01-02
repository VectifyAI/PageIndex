<div align="center">
  
<a href="https://vectify.ai/pageindex" target="_blank">
<img width="1471" alt="pi_github_banner_low" src="https://github.com/user-attachments/assets/bae02956-6c4e-4a0b-adea-257b0be4aaa1" />
</a>

<br/>
<br/>

<p align="center">
  <a href="https://trendshift.io/repositories/14736" target="_blank"><img src="https://trendshift.io/api/badge/repositories/14736" alt="VectifyAI%2FPageIndex | Trendshift" style="width: 250px; height: 55px;" width="250" height="55"/></a>
</p>

# PageIndex: Vectorless, Reasoning-based RAG

<p align="center"><b>Reasoning-based RAG&nbsp; ◦ &nbsp;No Vector DB, No Chunking&nbsp; ◦ &nbsp;Context-Aware Retrieval&nbsp; ◦ &nbsp;Reads Like a Human</b></p>

<h4 align="center">
  <a href="https://pageindex.ai/developer">🌐 Website</a>&nbsp; • &nbsp;
  <a href="https://developer.pageindex.ai/">☁️ Cloud</a>&nbsp; • &nbsp;
  <a href="https://docs.pageindex.ai">📖 Docs</a>&nbsp; • &nbsp;
  <a href="https://pageindex.ai/blog">📝 Blog</a>&nbsp; • &nbsp;
  <a href="https://pageindex.ai/contact">✉️ Contact</a>&nbsp;
</h4>
  
</div>



<details open>
<summary><h2>Updates</h2></summary>

- [Dec '26] [**Page Split API**](https://pageindex.ai/split) splits a bundled PDF into separate documents (*#1 on PoliTax-Split*); [**Page Outline API**](https://pageindex.ai/outline) builds a document's outline; and [**Page Classify API**](https://pageindex.ai/classify) classifies a document or each of its pages.
- [Nov '26] 🔥 [**PageIndex Agent**](https://pageindex.ai/blog/pageindex-agent): vectorless, OCR-free, multimodal RAG for complex documents, with line-level citations for every answer.
- [Nov '26] 🔥 [**Page Extract API**](https://pageindex.ai/blog/page-extract-api): describe the fields you want in a JSON Schema and get them back from any PDF. *#1 on ExtractBench*, and its standard tier beats every other method at $0.03 a page.
- [Nov '26] [**Do We Still Need OCR?**](https://pageindex.ai/blog/do-we-need-ocr): we removed OCR from every PageIndex product. Reading the original pages raised accuracy and lowered cost.
- [Oct '26] [**Page Search API**](https://search.pageindex.ai): find the pages that answer each question in about a second, and send your LLM only those. *Cut 97% token cost on document question answering*; more accurate and faster than vector search ([benchmark](https://github.com/VectifyAI/page-search-benchmark)).
- [Aug '26] [**PageIndex SDK**](#quickstart): **local** and **cloud** modes — one client to index, retrieve, and chat on your machine (with your own LLM API key) or on [PageIndex Cloud](https://developer.pageindex.ai/).
- [PageIndex App](https://app.pageindex.ai): a human-like document analysis agent for long professional documents.<!-- Also available via [MCP](https://pageindex.ai/developer) or [API](https://pageindex.ai/developer). -->

</details>



# What is PageIndex?

Are you frustrated with vector database retrieval accuracy for long and complex documents? Vector-based RAG retrieves by semantic **similarity**. But **similarity ≠ relevance** — what retrieval actually needs is relevance, and relevance requires **reasoning**. On professional documents that demand contextual understanding, domain expertise, and multi-step reasoning, similarity search misses what is relevant but not similar, and returns what is similar but not relevant.

Inspired by AlphaGo, **[PageIndex](https://vectify.ai/pageindex)** replaces the vector index with a **hierarchical tree index** and lets an LLM **reason** its way through it, the way a human expert turns to and reads the right section of a long report. Retrieval happens in two steps:

1. **Index**: generate a **tree-structure index** for each document
2. **Retrieve**: agentically **search that tree** with LLM reasoning

<div align="center">
  <a href="https://pageindex.ai/blog/pageindex-intro" target="_blank" title="The PageIndex Framework">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/VectifyAI/PageIndex/main/assets/vectorless-rag-dark.svg">
      <img src="https://raw.githubusercontent.com/VectifyAI/PageIndex/main/assets/vectorless-rag-light.svg" width="70%" alt="Vectorless RAG with PageIndex: a document becomes a tree index, and LLM reasoning searches the tree to answer a query.">
    </picture>
  </a>
</div>


### TL;DR

<blockquote>PageIndex is a <b>vectorless</b>, <b>reasoning-based RAG</b> engine that <b>mirrors how humans read</b>, delivering <b>traceable</b>, <b>explainable</b>, and <b>context-aware</b> retrieval, with <b>no vector DBs</b> or <b>chunking</b>.</blockquote>

### Compare with Vector RAG

| | Vector RAG | **PageIndex** |
|---|---|---|
| **Index** | vector index | tree index |
| **Retrieval** | semantic similarity search | LLM reasoning over the tree |
| **Result** | opaque, “vibe retrieval” | traceable to explicit references |
| **Context** | query embedding only | full context: conversation history, domain knowledge, etc. |

It is ideal for financial reports, legal documents, regulatory filings, technical manuals, medical literature, academic textbooks, and any other long, complex professional document.




# Quickstart

```bash
pip install -U pageindex
```


```python
import os
from pageindex import PageIndexClient

os.environ["OPENAI_API_KEY"] = "your-openai-key"

client = PageIndexClient(chat="gpt-6.2-sol")  # model to search the tree
doc_id = client.submit_document("report.pdf")["doc_id"]

answer = client.chat("What was the 2023 operating margin?", doc_id=doc_id)
print(answer)
```

### Model Recommendations

- **`chat=`: use the best model you can afford.** The chat model searches the tree to retrieve information. See [Query cost and accuracy](#query-cost-and-accuracy).
- **`index=` is optional.** The tree structure is extracted from the document layout without an LLM. Name a model, e.g., `index="gpt-6-luna"`, and it also summarizes and refines the tree, which a basic model does well.

**Have a Claude subscription?** PageIndex can use your subscription to call Claude models through Claude Code: usage is covered by your plan, no API key needed. Install with `pip install -U "pageindex[claude]"`, then prefix the model name with `claude-code/`, e.g., `chat="claude-code/opus"`.

# PageIndex Cloud

The open-source version is ideal for text-heavy PDFs and local workflows. With **PageIndex Cloud, document indexing and storage run in the cloud**: PageIndex reads every page visually, with no OCR step ([why](https://pageindex.ai/blog/do-we-need-ocr)), builds the tree index, and stores it for you. The chat and retrieval layer remains **compatible with your model**, so you can search the cloud-hosted index using the model provider your application already uses.

Moving indexing and storage from Local to Cloud only requires a [PageIndex API key](https://developer.pageindex.ai/):

```python
import os
from pageindex import PageIndexClient

os.environ["PAGEINDEX_API_KEY"] = "your-pageindex-key"
os.environ["OPENAI_API_KEY"] = "your-openai-key"

client = PageIndexClient(
    storage="cloud",                     # build and store the index in PageIndex Cloud
    chat="gpt-6.2-sol",                  # use your preferred compatible model for chat
)
doc_id = client.submit_document("report.pdf", wait=True)["doc_id"]
print(client.chat("What was the 2023 operating margin?", doc_id=doc_id))
```

### Citations you can see

On Cloud, `citations=True` cites each claim with its page and a box around the evidence on that page, so you can show the reader exactly where the answer came from. On AMD's 2025 Form 10-K:

```python
answer = client.chat("What was total net revenue in fiscal 2025?", doc_id=doc_id, citations=True)
print(answer)
```

```text
AMD’s total net revenue was **$34.639 billion in fiscal 2025**, up **$8.854 billion (34%)** from **$25.785 billion in fiscal 2024**. <cite doc="0000002488-26-000018.pdf" page="71" box="0.055,0.145,0.946,0.336"/>
```

<div align="center">
  <img src="https://raw.githubusercontent.com/VectifyAI/PageIndex/main/assets/citation-box.png" width="80%" alt="Page 71 of AMD's 2025 Form 10-K, with the net revenue by segment table outlined in orange: the box the citation points to.">
</div>

| | **Local** | **Cloud** |
|---|---|---|
| Handles | Text-based PDFs | Text-based, scanned, and image-rich documents |
| Indexing | On your machine | Managed by PageIndex |
| Storage | Local directory | Cloud storage |
| Citations | Page-level | Page, with a box around the evidence |
| Search | [Keyword Search or Relevance Search](#local-search) | Relevance Search |
| Multimodal understanding | Charts, tables and figures | ✓ |
| [Collections & metadata](https://pageindex.ai/docs/documents/collections) | ✓ | ✓ |
| [Folders](https://pageindex.ai/docs/documents/folders) | ✓ | ✓ |
| [MCP server](https://pageindex.ai/docs/sdk/agents#connect-over-mcp) | On your machine | ✓ |

### Also on PageIndex Cloud

The same API key and SDK also work with:

- [**Page Search API**](https://pageindex.ai/docs/search/quick-start): find the pages that answer a question.
  - Cookbook: [**Vectorless, OCR-free RAG**](https://pageindex.ai/docs/cookbook/vectorless-rag) ([notebook](cookbook/vectorless-rag.ipynb)): upload a PDF, search its pages, and answer with any vision model, cited to a box on the page.
- [**Page Extract API**](https://pageindex.ai/docs/extract/quick-start): extract fields and tables as JSON.
- [**Page Classify API**](https://pageindex.ai/docs/classify/quick-start): name the type of a document or of each of its pages.
- [**Page Split API**](https://pageindex.ai/docs/split/quick-start): split a PDF bundle into its documents.
- [**Page Outline API**](https://pageindex.ai/docs/outline/quick-start): get a document's headings, each with its page.

### Ready to Try It?

- Get a [PageIndex API key](https://developer.pageindex.ai/)
- Read the [PageIndex Cloud documentation](https://docs.pageindex.ai/)

For dedicated deployment (VPC or on-premises), [contact us](https://pageindex.ai/contact) or [book a demo](https://calendly.com/pageindex/meet).

# Usage Guide

Run PageIndex on your machine, step by step. Each step builds on the one before.

## Step 1: Set up the client

<details>
<summary>Install and initialize:</summary>
<br>

```bash
pip install -U pageindex
```

```python
import os
from pageindex import PageIndexClient

os.environ["OPENAI_API_KEY"] = "your-openai-key"

client = PageIndexClient(chat="gpt-6.2-sol")  # model to search the tree
```

</details>

<details>
<summary>Models and API keys:</summary>
<br>

- **`chat=`: use the best model you can afford.** The chat model searches the tree to retrieve information. See [Query cost and accuracy](#query-cost-and-accuracy).
- **`index=` is optional.** The tree structure is extracted from the document layout without an LLM. Name a model, e.g., `index="gpt-6-luna"`, and it also summarizes and refines the tree, which a basic model does well.

Model names follow [LiteLLM's naming](https://docs.litellm.ai/docs/providers). The two models can come from different providers; set the API key of each provider you use:

| Provider | `chat=` | `index=` (optional) | API key |
|---|---|---|---|
| OpenAI | `gpt-6.2-sol` | `gpt-6-luna` | `OPENAI_API_KEY` |
| Anthropic | `anthropic/claude-opus-5-5` | `anthropic/claude-haiku-5-5` | `ANTHROPIC_API_KEY` |
| OpenRouter | `openrouter/anthropic/claude-opus-5-5` | `openrouter/anthropic/claude-haiku-5-5` | `OPENROUTER_API_KEY` |
| Claude subscription | `claude-code/opus` | `claude-code/haiku` | none; install `pageindex[claude]` |

For other providers, see the [LiteLLM provider list](https://docs.litellm.ai/docs/providers).

Indexed documents are kept in `./.pageindex`. To keep them elsewhere, name a folder: `storage="./my-library"`.

</details>

## Step 2: Index your documents

```python
doc_id = client.submit_document("report.pdf")["doc_id"]
```

`submit_document` builds the tree on your machine: its headings come from the PDF's own layout, all at one level, without an LLM. If you named an index model, it then writes node summaries and refines the tree.

Local mode works with text-based PDFs. For scanned files, use [PageIndex Cloud](#pageindex-cloud).

**Charts, tables and figures:** a chat model that accepts images can look at the pages themselves, not only their text. For this a copy of each PDF is kept with its index, all on your machine.

**Where they are kept:** in [PageDB](https://pypi.org/project/pagedb/), which is installed with the SDK and whose search stays fast however large your library grows. On a machine it has no package for, such as Windows on ARM, your library is a folder of JSON files, which does the same things. A library stays in the one it began in, so one you already have in JSON files goes on as it is.

<details>
<summary>Read and manage your documents:</summary>
<br>

Read what you indexed:

```python
tree = client.get_document_structure(doc_id)    # titles, page ranges, summaries; no text
pages = client.get_page_content(doc_id, "5-7")  # the text of pages 5 to 7
image = client.page_image(doc_id, 5)            # page 5 as a JPEG
docs = client.list_documents()                  # every indexed document
```

To remove a document, call `client.delete_document(doc_id)`.

Keep them in folders. A folder goes by its path:

```python
client.create_folder("Research/2024")                         # and "Research", when it isn't there yet
client.submit_document("paper.pdf", path="Research/2024/")    # ends in "/": into this folder
client.list_documents(path="Research", recursive=True)        # without recursive, no sub-folders
client.chat("What do these papers agree on?", path="Research")
client.update_document(doc_id, folder_id="Research")          # move a document: a local folder's ID is its path
client.delete_folder(path="Research/2024")                    # with the documents in it
```

Or keep them in a collection, a set of documents beside the folders that you filter by metadata:

```python
papers = client.create_collection("Papers")["collection"]["id"]
client.submit_document("paper.pdf", collection_id=papers, metadata={"year": 2024})
client.list_documents(collection_id=papers, filter={"year": {"$gte": 2023}})
client.chat("What do these papers agree on?", collection_id=papers)
```

A document can have a path in its collection, which gives the collection folders:

```python
client.submit_document("q3.pdf", collection_id=papers, path="2024/Q3/report.pdf")
client.list_documents(collection_id=papers, path="2024", recursive=True)
client.list_folders(collection_id=papers)                     # 2024 and 2024/Q3, with their document_count
```

A path that ends in `/` is a folder, which the file goes in under its own name, numbered when that name is taken. A collection's path may also name the document, as here; that name must be free. A collection's folders are the ones its documents' paths name, so you never create them.

A collection learns its metadata fields from its documents. To allow only the fields you name, declare them. This also removes any other metadata its documents have:

```python
client.create_metadata_schema(collection_id=papers, fields={"year": {"type": "number"}})
```

**Use them from an MCP client.** `pageindex mcp` lets Claude Code, Codex and other MCP clients read your indexed documents. It runs on your machine over stdio and needs no API key. `pageindex add` indexes PDFs from the command line:

```bash
pageindex add report.pdf paper.pdf
claude mcp add pageindex-local -- pageindex mcp --storage-path "$PWD/.pageindex"
```

An MCP client may start the server in another folder, so give the full path. Add `--manage` to let the client delete documents too. The tools list and search the documents, and read their outlines, page text and page pictures. With `PAGEINDEX_API_KEY` set, they can also search with [Relevance Search](#local-search), which is charged. A document indexed before its PDF was kept has no page pictures until you delete it and submit its PDF again.

<a id="local-search"></a>
**Choose how your library is searched.** The agent finds documents with Keyword Search, which covers all their text, and pages inside a document in one of two ways:

- **Keyword Search** matches words. It runs on your machine and is free.
- **Relevance Search** scores how likely each page is to answer the question, and also reads scans and charts. It needs a [PageIndex API key](https://developer.pageindex.ai/api-keys) and is charged.

By default, `search="auto"`, the agent picks for each search when there is a key, in `api_key=`, `PAGEINDEX_API_KEY` or `.env`: Keyword Search first, and Relevance Search for pictures, charts and scans, or when words did not find the answer. Without a key, it is always Keyword Search. `search=` can hold it to one of them, for the client or for one question:

```python
client = PageIndexClient(storage="local", api_key="YOUR_API_KEY")                    # the agent picks
client = PageIndexClient(storage="local", api_key="YOUR_API_KEY", search="keyword")  # Keyword Search
client.chat("What changed in 2025?", search="relevance")                             # this question only
```

`storage="local"` keeps your library on your machine; with `api_key=` and no `storage=`, documents live in PageIndex Cloud.

Relevance Search sends the PageIndex API the text of the pages it looks at, and pictures of those that are scans or charts. The API scores what it is sent and does not store it. One question costs $0.10 per 1,000 pages. See [Pricing](https://pageindex.ai/pricing).

For an MCP client, set the key in the server's environment, and hold it to one search, if you want, with `pageindex mcp --search keyword` or `--search relevance` in place of `auto`:

```bash
claude mcp add pageindex-local -e PAGEINDEX_API_KEY=YOUR_API_KEY -- pageindex mcp --storage-path "$PWD/.pageindex"
```

<a id="local-outline"></a>
**Choose where outlines are made.** A local library's outlines are made on your machine. `outline="cloud"` has [PageIndex Cloud](https://pageindex.ai/docs/outline/quick-start) make one instead, and still keeps the document on your machine:

```python
client = PageIndexClient(storage="local", api_key="YOUR_API_KEY")
client.submit_document("notes.pdf")                                  # on your machine
client.submit_document("report.pdf", outline="cloud")                # in the cloud
client.submit_document("contract.pdf", outline="cloud", tier="pro")  # by our most accurate model
client.submit_document("manual.pdf", outline="cloud", outline_structure="hierarchical")  # with levels

client.build_outline(doc_id, "hierarchical")                         # for a document you have already

client = PageIndexClient(storage="local", api_key="YOUR_API_KEY", outline="cloud")  # every document's
```

On the command line it is `pageindex add report.pdf --outline cloud`, with the key in `PAGEINDEX_API_KEY`.

The PDF is sent to the PageIndex API, and deleted there once the document is kept on your machine. It costs from $0.50 to $5 per 1,000 pages by `tier=` and `outline_structure=`, $1 by default.

A PageIndex tree looks like a table of contents optimized for LLMs and agents. With an index model, each node has a summary too:

```jsonc
{
  "title": "Financial Stability",
  "node_id": "0006",
  "start_index": 21,
  "end_index": 22,
  "summary": "The Federal Reserve ...",
  "nodes": [
    {
      "title": "Monitoring Financial Vulnerabilities",
      "node_id": "0007",
      "start_index": 22,
      "end_index": 28,
      "summary": "The Federal Reserve's monitoring ..."
    },
    {
      "title": "Domestic and International Cooperation and Coordination",
      "node_id": "0008",
      "start_index": 28,
      "end_index": 31,
      "summary": "In 2023, the Federal Reserve collaborated ..."
    }
  ]
}
```

See more example [documents](https://github.com/VectifyAI/PageIndex/tree/main/examples/documents) and generated [tree structures](https://github.com/VectifyAI/PageIndex/tree/main/examples/results).

</details>

## Step 3: Ask questions

Ask with your own LLM, or with an agent you already have.

### Option A: With your LLM

`chat()` runs PageIndex's agent on your LLM: it finds the right pages, then writes the answer.

```python
answer = client.chat("What changed in the risk factors?", doc_id=doc_id)
```

<details>
<summary>Streaming:</summary>
<br>

The stream shows the agent's thinking and tool calls as it works; pass `show_process=False` to stream only the answer:

```python
for chunk in client.chat("Summarize this document.", doc_id=doc_id, stream=True):
    print(chunk, end="", flush=True)
```

</details>

<details>
<summary>Citations:</summary>
<br>

Pass `citations=True`, and every claim cites its page:

```python
cited = client.chat("Summarize this document.", doc_id=doc_id, citations=True)
# Revenue increased during the reporting period. <cite doc="report.pdf" page="12"/>
```

On Cloud, each tag also names the box around the evidence on the page; `citations="page"` leaves it out. `citations="markdown"` writes `[report.pdf, p. 12]` instead. To show the citations, `resolve_citations()` turns the tags into numbered links and lists the sources:

```python
resolved = client.resolve_citations(cited)
print(resolved["answer"])
# Revenue increased during the reporting period. [[1]](#pageindex-citation-01)
for c in resolved["citations"]:
    print(c["index"], c["document"], c["page"])
# 1 report.pdf 12
```

</details>

<details>
<summary>Protocols (Chat Completions / Responses / Messages):</summary>
<br>

`protocol=` returns the response in that API's own shape: `"chat_completions"` or `"responses"` (OpenAI), or `"messages"` (Anthropic, with a Claude model):

```python
response = client.chat("Summarize this document.", doc_id=doc_id, protocol="responses")
print(response["output"])
```

</details>

<details>
<summary>Conversations and multiple documents:</summary>
<br>

**Continue a conversation.** Pass the messages so far in place of the question:

```python
messages = [
    {"role": "user", "content": "What changed in the risk factors?"},
    {"role": "assistant", "content": answer},
    {"role": "user", "content": "Which of these changes matters most?"},
]
answer = client.chat(messages, doc_id=doc_id)
```

**Ask across documents.** Index another document, then pass a list of IDs, and keep the same list for every call in a conversation. Leave out `doc_id` to search every indexed document:

```python
doc_id_2022 = client.submit_document("report-2022.pdf")["doc_id"]
answer = client.chat("How did the operating margin change from 2022?", doc_id=[doc_id, doc_id_2022])
```

</details>

### Option B: With your agent

Your agent keeps its own model and gets PageIndex's tools to find and read your indexed documents, so the client needs no `chat=` here. Name the documents in a first message and put the question in a second:

```python
instructions = client.agent_instructions()     # PageIndex's system prompt, or write your own
messages = [
    {"role": "user", "content": client.document_context(doc_id)},   # one ID or a list
    {"role": "user", "content": "What are the auditor's main concerns?"},
]
```

Leave out the first message to let the agent look across every indexed document. The context guides the agent; it is not a lock.

#### *Agent frameworks:*

Pass `instructions`, PageIndex's tools, and `messages` to your agent framework:

<details>
<summary>OpenAI Agents SDK:</summary>
<br>

Ships with the SDK, no extras needed:

```python
from agents import Agent, Runner

agent = Agent(
    name="PageIndex",
    instructions=instructions,
    tools=client.as_openai_tools(),
    model="gpt-6.2-sol",
)
result = Runner.run_sync(agent, messages)
print(result.final_output)
```

</details>

<details>
<summary>Anthropic SDK:</summary>
<br>

Install with `pip install -U "pageindex[anthropic]"`:

```python
import anthropic

runner = anthropic.Anthropic().beta.messages.tool_runner(
    model="claude-opus-5-5",
    max_tokens=16000,
    system=instructions,
    tools=client.as_anthropic_tools(),          # asynchronous=True for AsyncAnthropic
    messages=messages,
)
final = runner.until_done()
print("".join(block.text for block in final.content if block.type == "text"))
```

</details>

<details>
<summary>Claude Agent SDK:</summary>
<br>

Install with `pip install -U "pageindex[claude]"`:

```python
import asyncio
from claude_agent_sdk import ClaudeAgentOptions, ResultMessage, query

options = ClaudeAgentOptions(
    model="claude-opus-5-5",
    system_prompt=instructions,
    mcp_servers={"pageindex": client.as_claude_mcp()},
    allowed_tools=["mcp__pageindex"],
    max_buffer_size=16 * 2**20,  # room for page pictures
)

async def input_messages():
    for message in messages:
        yield {"type": "user", "message": message,
               "parent_tool_use_id": None, "session_id": ""}

async def main():
    async for message in query(prompt=input_messages(), options=options):
        if isinstance(message, ResultMessage):
            print(message.result)

asyncio.run(main())
```

</details>

<details>
<summary>Other agent frameworks:</summary>
<br>

```python
tools = client.agent_tools()
```

These are plain Python functions for LangChain, PydanticAI, or any other framework. Each takes JSON arguments and returns a JSON string. Give them and `instructions` to your agent, and pass `messages` as the conversation.

</details>

#### *More options:*

<details>
<summary>Citations:</summary>
<br>

Add the citation prompt to the instructions, and the agent cites each claim's page in the same tags as `chat(citations="page")`. Read them with `resolve_citations()`, as in Citations under With your LLM:

```python
instructions = client.agent_instructions() + "\n\n" + client.citation_prompt()
```

</details>

<details>
<summary>Document management:</summary>
<br>

The tools only read by default. Pass `include_management=True` to both `agent_instructions()` and the tool method, such as `as_openai_tools()`, to also let the agent delete documents.

</details>

<details>
<summary>One-call setup:</summary>
<br>

These helpers return the instructions and tools together, in place of the setup above:

```python
agent = Agent(**client.openai_agent_config(model="gpt-6.2-sol"))
runner_config = client.anthropic_runner_config(model="claude-opus-5-5")
options = ClaudeAgentOptions(**client.claude_agent_config(model="claude-opus-5-5"))
```

</details>


# Benchmarks

### Local indexing cost and time

Building a tree locally runs **about $0.001 per page** with `gpt-5.6-luna` as the index model, so a 1,000-page textbook costs a little over a dollar and a few minutes, once, and every later question reuses it. PageIndex is designed not to rely heavily on the model used at index time, so in our experiments a basic model does not hurt quality.

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/VectifyAI/PageIndex/main/assets/index-cost-dark.png">
  <img src="https://raw.githubusercontent.com/VectifyAI/PageIndex/main/assets/index-cost-light.png" width="75%" alt="Indexing cost against document length, log-log, for nine PDFs from 9 to 1,098 pages. Points track a $0.0011-per-page reference line; the spread around it is text density, not length.">
</picture>
</div>

Indexing time also scales predictably with document length. In the same local setup, the benchmark documents (9 to 1,098 pages) finished in roughly **13 seconds to 4.5 minutes**.

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/VectifyAI/PageIndex/main/assets/index-time-dark.png">
  <img src="https://raw.githubusercontent.com/VectifyAI/PageIndex/main/assets/index-time-light.png" width="75%" alt="Indexing time against document length, log-log, for nine PDFs from 9 to 1,098 pages. The measured indexing times range from about 13 seconds to 4.5 minutes and increase predictably with document length.">
</picture>
</div>



### Query cost and accuracy

[**PageIndex Financial QA Benchmark**](https://github.com/VectifyAI/pageindex-benchmarks/tree/main/financial-qa) compares the accuracy and query cost of 34 configurations of 19 LLMs answering 100 questions over 40 Form 10-K filings from 8 companies, with PageIndex doing the retrieval. Cost is measured per 100-question run and excludes one-time indexing.

<div align="center">
<a href="https://github.com/VectifyAI/pageindex-benchmarks/tree/main/financial-qa">
  <img src="https://raw.githubusercontent.com/VectifyAI/pageindex-benchmarks/main/financial-qa/results/accuracy_vs_cost.png" width="90%" alt="PageIndex Financial QA Benchmark: question answering accuracy versus cost per 100-question run across 19 models on 40 Form 10-K filings from 8 companies.">
</a>
</div>

Full results, data, and reproduction instructions are in the [benchmark repo](https://github.com/VectifyAI/pageindex-benchmarks/tree/main/financial-qa).

### Cost per query vs. native PDF input

The alternative to retrieval is handing the model the whole PDF on every question. That cost grows with the document; PageIndex's does not, because it reads only the nodes its reasoning reaches. On documents where both routes return the same answer, native PDF input costs **2.1× more at 52 pages and 16.6× more at 420** (`gpt-5.6-sol`, prompt caching excluded) — and at 805 pages the document no longer fits in the context window at all.

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/VectifyAI/PageIndex/main/assets/query-cost-dark.png">
  <img src="https://raw.githubusercontent.com/VectifyAI/PageIndex/main/assets/query-cost-light.png" width="75%" alt="Cost per query relative to PageIndex retrieval, for five PDFs from 52 to 805 pages. Passing the PDF natively costs 2.1x, 3.4x, 7.8x, and 16.6x more at 52, 85, 198, and 420 pages; at 805 pages it exceeds the model's context window.">
</picture>
</div>

### Leading accuracy on FinanceBench

PageIndex reached a state-of-the-art [**98.7% accuracy**](https://vectify.ai/blog/Mafin2.5) on [FinanceBench](https://arxiv.org/abs/2311.11944) (financial document QA benchmark), vastly outperforming vector-based RAG.

<div align="center">
<a href="https://github.com/VectifyAI/Mafin2.5-FinanceBench">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/VectifyAI/PageIndex/main/assets/financebench-dark.png">
  <img src="https://raw.githubusercontent.com/VectifyAI/PageIndex/main/assets/financebench-light.png" width="70%" alt="FinanceBench accuracy: PageIndex 98.7%, vector RAG 50%.">
</picture>
</a>
</div>

Explore the full FinanceBench [evaluation results](https://github.com/VectifyAI/Mafin2.5-FinanceBench) and the [blog post](https://vectify.ai/blog/Mafin2.5).


---

# ⭐ Support Us

Leave us a star 🌟 if you like our project. Thank you!  

<p>
  <img src="https://github.com/user-attachments/assets/eae4ff38-48ae-4a7c-b19f-eab81201d794" width="80%">
</p>

Please cite this work as:
```
Mingtian Zhang, Yu Tang and PageIndex Team,
"PageIndex: Next-Generation Vectorless, Reasoning-based RAG",
PageIndex Blog, Sep 2025.
```

<details>
<summary>Or use the BibTeX citation.</summary>

```bibtex
@article{zhang2025pageindex,
  author = {Mingtian Zhang and Yu Tang and PageIndex Team},
  title = {PageIndex: Next-Generation Vectorless, Reasoning-based RAG},
  journal = {PageIndex Blog},
  year = {2025},
  month = {September},
  note = {https://pageindex.ai/blog/pageindex-intro},
}
```
</details>




---

© 2026 [PageIndex AI](https://pageindex.ai)

<img width="288" height="80" alt="pageindex-wordmark-animated-288-warm" src="https://github.com/user-attachments/assets/e1c677f2-b590-4ffc-859d-e8cc7d794bdf" />
