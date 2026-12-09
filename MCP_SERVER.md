# PageIndex MCP Server (for Open WebUI)

This runs PageIndex's **local** document store over the MCP StreamableHTTP
protocol, so Open WebUI can list, read, and index your local documents.

## What it does

Exposes these tools to Open WebUI:

| Tool | Purpose |
|------|---------|
| `list_documents` | List documents in the local store |
| `get_document_structure` | Short outline (chapter titles by default). Pass `query` or `node_id` to zoom; never dumps a full 2000-node tree. |
| `get_page_content` | Text of a **required** short page range (e.g. `"1131-1134"`). Omitting `pages` or requesting more than 40 pages is rejected. |
| `submit_document` | Index a text-based PDF that lives inside `PAGEINDEX_INBOX` |
| `search` | Rank documents for a query (name, outline, page text). Hits include matching section titles and page ranges. |
| `chat` | Grounded answer; ranks first, then reads. Do not call this from Open WebUI SI on the same llama slot. |
| `list_folders` | Folder names and counts. Pass `folder="Programming"` to list that folder's id/name/pageNum. |

The process refuses to start when `PAGEINDEX_LLM_KEY` is empty.
`submit_document` and `chat` call the inference backend configured by
`PAGEINDEX_LLM_*`. Read tools do not call the model, but they share
that process.

## Run it

Option A — one-click launcher (double-click `start_pageindex_mcp.bat`).

Option B — from a shell (activate the venv first):

```pwsh
cd C:\PageIndex
$env:PAGEINDEX_PORT="8083"          # optional
C:\PageIndex\.venv\Scripts\python.exe C:\PageIndex\mcp_server.py
```

Set `PAGEINDEX_LLM_KEY` in the environment before starting. Do not put
that key, or `PAGEINDEX_MCP_TOKEN`, in `start_pageindex_mcp.bat`.

| Variable | Default | Meaning |
|----------|---------|---------|
| `PAGEINDEX_STORAGE_PATH` | `C:\PageIndex\.pageindex` | Local index directory |
| `PAGEINDEX_LLM_BASE` | `http://127.0.0.1:8082/v1` | OpenAI-compatible inference base URL on this PC. Other machines reach llama at `http://192.168.1.114:8082/v1`. |
| `PAGEINDEX_LLM_KEY` | *(required)* | Inference API key. Startup exits if this is empty. |
| `PAGEINDEX_LLM_MODEL` | `Qwen4-35B-A3B` | Model id for indexing and chat. Must match `/v1/models` on llama-server. |
| `PAGEINDEX_HOST` | `127.0.0.1` | Bind host (loopback by default) |
| `PAGEINDEX_PORT` | `8083` | Bind port |
| `PAGEINDEX_STREAM_PATH` | `/mcp` | MCP endpoint path |
| `PAGEINDEX_FOLDERS` | `C:\PageIndex\folders.json` | Folder catalog. Re-read when the file changes. |
| `PAGEINDEX_INBOX` | *(required to index)* | Only PDFs under this directory can be passed to `submit_document`. |
| `PAGEINDEX_MCP_TOKEN` | *(unset)* | Bearer token for clients that are not on this PC. Required to bind a non-loopback host. Loopback stays open. |

The server prints its endpoint, e.g. `http://127.0.0.1:8083/mcp`.

## Connect Open WebUI

1. In Open WebUI, go to **Settings → Admin Settings → MCP** (MCP Servers).
2. Click **Connect MCP Servers** → **Add Server**.
3. Server URL: `http://127.0.0.1:8083/mcp`
4. Click **Connect**.
5. Open a new chat — the PageIndex tools appear in the assistant's tool list.

To use the tools in a conversation, ask the assistant to search a topic
in a folder (no filename needed). `search` ranks the local library and
returns matching outline sections with page ranges. Call
`get_page_content` on those ranges. `get_document_structure` returns
chapter titles only unless `query` or `node_id` is set. `list_folders`
with no argument returns names and counts only.

## Index your documents

The store starts empty. To populate it:

- Via the MCP tool: put the PDF in `PAGEINDEX_INBOX` and call `submit_document(file_path=...)`, or
- Directly, using the PageIndex CLI / client (see `run_pageindex.py` and the
  PageIndex README).

Only **text-based PDFs** index locally. Scanned/image PDFs need OCR (PageIndex
Cloud) or conversion first.

## Notes

- The server binds to `127.0.0.1` by default. Open WebUI on the same machine
  reaches it directly, with no token. For another machine, set
  `PAGEINDEX_HOST=0.0.0.0` **and** `PAGEINDEX_MCP_TOKEN` to a shared secret.
  Connections from this PC (`127.0.0.1`) stay open. Every other client,
  including Open WebUI at `http://192.168.1.114:8083/mcp`, must send
  `Authorization: Bearer <token>`. Without a token, a non-loopback bind refuses
  to start. Allow the port through the firewall only after the token is set.
- `get_page_content` never returns full-document OCR. Pass a tight `pages`
  range (at most 40 pages); oversized responses are truncated to an SI char
  budget. Inner-agent instructions say the same: do not omit `pages`.
- `chat` returns `no ranked hits` when the ranker selects nothing. It does
  not fall back to every document in the folder.
- Tool failures (`PageIndexAPIError`, missing files, bad values) come back
  as `{"error": "..."}` instead of a raw exception.
- `folders.json` is this machine's catalog. It is not part of the git repo.
- Folder `search` scores name/outline first and only loads `pages.json` for a
  small top-N restage window (oversized OCR files are skipped for ranking).
- The server keeps the local index read/write; it does not run PageIndex's
  managed chat surface.
- Inner-agent `chat` and indexing LLM calls send no per-request thinking
  override; they follow the llama-server `--reasoning` default like Open
  WebUI. Restart MCP after a change here.
