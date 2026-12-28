# PageIndex Flash

Builds the PageIndex tree structure from a PDF using layout statistics without
an LLM. Augmenting the tree with summaries and refining it for retrieval needs
an LLM.

## Usage

### Python

```python
from pageindex.flash import page_index_flash

tree = page_index_flash("paper.pdf")                                 # optimized tree + summaries
tree = page_index_flash("paper.pdf", summary=False, optimize=False)  # raw tree only, no LLM
tree = page_index_flash("paper.pdf", optimize="merge")               # deterministic merge, no LLM expand
```

Takes a file path or an `io.BytesIO` stream and returns the tree as a dict.
Summaries are on by default and need an LLM API key.

### Command line

```bash
python3 run_pageindex.py --pdf_path document.pdf            # headings and their pages, no LLM
python3 run_pageindex.py --pdf_path document.pdf --summary  # optimized tree + summaries
```

As in a local library, the headings are all at one level; `--summary` splits
long sections, which adds a second.

Writes the tree to `results/<name>_structure.json`.

## Output

```python
{
    "doc_name": str,
    "doc_title": str,
    "structure": [
        {
            "title": str,
            "node_id": str,       # 4-digit, zero-padded
            "start_index": int,   # 1-based, inclusive
            "end_index": int,
            "summary": str,       # summary=True only
            "key_items": [str],   # optimize only: titles of subsections merged away
            "nodes": [...],       # entries with children only
        }
    ],
    "toc_source": str,  # "detected" | "bookmarks" | "hybrid" | "pages" | "unreadable"
}
```

`toc_source` says where the structure came from: `"detected"` from the layout,
`"bookmarks"` from the embedded outline, `"hybrid"` when bookmarks frame the
detected sections. `"pages"` means the layout yielded no hierarchy, so every
page became one node titled `Page N`; past `FLAT_TREE_MAX_NODES` (10) pages that
flat tree comes back without summaries or optimization, and the local client and
CLI refuse it. `"unreadable"` means no page carries text and `structure` is
empty.

Every page is in some node: a hierarchy that starts after page 1 is preceded by
a `Preface` node covering the pages before it.

## Benchmark

Nine PDFs, each run end to end with tree optimization: PDF parse, layout
outline, merge, LLM expand, then a summary for every node.

<img src="assets/time_vs_pages.png" alt="Time against document length" width="50%">

| Document | Pages | Input tokens | Output tokens |
|---|---:|---:|---:|
| Bitcoin whitepaper | 9 | 8,715 | 4,673 |
| Attention Is All You Need | 15 | 26,805 | 10,183 |
| KIMI K3 | 47 | 85,704 | 35,217 |
| DeepSeek-R1 | 86 | 68,398 | 26,351 |
| Situational Awareness | 165 | 115,130 | 54,347 |
| Federal Reserve 2023 report | 222 | 280,975 | 136,982 |
| 9/11 Commission Report | 585 | 720,624 | 200,202 |
| Pattern Recognition and Machine Learning | 758 | 857,983 | 277,675 |
| Machine Learning: A Probabilistic Perspective | 1,098 | 1,587,265 | 646,958 |
