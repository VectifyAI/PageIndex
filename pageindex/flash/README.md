# PageIndex Flash

Builds a flat outline of a PDF from layout statistics alone: no LLM, no
model, and no use of the PDF's embedded bookmarks. Every heading it finds is
one entry at a single level; there is no hierarchy.

## Usage

### Python

```python
from pageindex.flash import page_index_flash

result = page_index_flash("paper.pdf")
```

Takes a file path or an `io.BytesIO` stream and returns the outline as a dict.

### Command line

```bash
python3 run_pageindex.py --pdf_path document.pdf
```

Writes the outline to `results/<name>_structure.json`.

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
        }
    ],
    "toc_source": str,  # "detected" | "pages" | "unreadable"
}
```

`toc_source` says where the outline came from: `"detected"` from the layout.
`"pages"` means no heading was found, so every page became one entry titled
`Page N`; past `FLAT_TREE_MAX_NODES` (10) pages the local client and CLI refuse
that outline. `"unreadable"` means no page carries text and `structure` is
empty.

Every page is in some entry: an outline whose first heading starts after
page 1 is preceded by a `Preface` entry covering the pages before it. An entry
ends on the page before the next heading when that heading opens its page, and
on the next heading's page otherwise.
