"""The Python flash's input spans and its state at each checkpoint, for the Rust port to match.

    python lite/parity/dump.py [--light] OUT_DIR PDF...

--light writes input and outline only: a long document's checkpoints run to
hundreds of megabytes.

Writes OUT_DIR/<pdf stem>/{input,layout,blocks,classified,pre_assembly,final,outline}.json:
input        the spans the reader gave each page, the Rust port's input
layout       each page after process_page, before blocks; and the document statistics
blocks       each page's blocks in reading order, with their tokens
classified   every page after header/footer/watermark/TOC/body classification
pre_assembly every page just before outline assembly
final        every page after the run
outline      what extract_toc returns, page texts aside
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from snapshot import num, snapshot_pages  # noqa: E402

from pageindex.flash import main as flash_main  # noqa: E402
from pageindex.flash import parser_pdfium_parallel as pp  # noqa: E402
from pageindex.flash.coarse_read import NeedsCharRead  # noqa: E402


def write(path: Path, data) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False))


def rect(r):
    return [num(r.left), num(r.right), num(r.top), num(r.primary_slot)]


def read_spans(pdf: str):
    """The spans and page metadata the sequential path reads, as it reads them."""
    try:
        if not pp._COARSE:
            raise NeedsCharRead
        parsed, meta = pp._read_coarsely(pdf)
    except NeedsCharRead:
        parsed, meta = pp.parse_charlevel_meta(pdf)
    return list(parsed), list(meta)


def span_input(span):
    return {"bbox": rect(span.secondary_slot), "text": span.text, "font_name": span.font_name,
            "font_size": num(span.font_size), "bold": span.primary_slot, "italic": span.measure_slot,
            "skew": num(span.previous_slot), "font_family": span.font_family}


def dump(pdf: str, out: Path, light: bool = False) -> None:
    out.mkdir(parents=True, exist_ok=True)
    parsed, meta = read_spans(pdf)
    write(out / "input.json", {
        "doc_name": Path(pdf).name,
        "pages": [{"viewport": [num(v) for v in m[0]] if m[0] is not None else None, "rot": m[1],
                   "spans": [span_input(s) for s in spans]} for spans, m in zip(parsed, meta)],
    })
    pages = [pp._page_view(i, spans, meta[i]) for i, spans in enumerate(parsed)]
    doc_stats = pp.compute_doc_stats(pages)
    if not light:
        write(out / "layout.json", snapshot_pages(pages, doc_stats))
    for page in pages:
        pp._cluster(page, doc_stats)
    if not light:
        write(out / "blocks.json", snapshot_pages(pages, with_tokens=True))

    m = flash_main
    saved = m.build_pages, m.detect_title, m.assemble_outline
    m.build_pages = lambda *a, **k: (pages, doc_stats)

    def detect_title(doc, *a, **k):
        if not light:
            write(out / "classified.json", snapshot_pages(pages))
        return saved[1](doc, *a, **k)

    def assemble_outline(doc, *a, **k):
        if not light:
            write(out / "pre_assembly.json", snapshot_pages(pages))
        return saved[2](doc, *a, **k)

    m.detect_title, m.assemble_outline = detect_title, assemble_outline
    try:
        result = m.extract_toc(pdf, use_embedded_toc=False)  # the port detects; bookmarks come after
    finally:
        m.build_pages, m.detect_title, m.assemble_outline = saved
    if not light:
        write(out / "final.json", snapshot_pages(pages))
    result.pop("page_texts", None)
    write(out / "outline.json", result)


if __name__ == "__main__":
    os.environ.setdefault("PYTHON_KEYRING_BACKEND", "keyring.backends.null.Keyring")
    args = sys.argv[1:]
    light = "--light" in args
    args = [a for a in args if a != "--light"]
    root = Path(args[0])
    for pdf in args[1:]:
        dump(pdf, root / Path(pdf).stem, light)
        print("dumped", Path(pdf).name)
