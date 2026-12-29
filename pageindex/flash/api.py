"""Public API for PageIndex Flash: :func:`page_index_flash` builds the tree, :func:`flash_rejection_reason` is the refusal policy the local client and CLI share. Everything else in this package is internal pipeline machinery."""

from __future__ import annotations

import os
import threading
from io import BytesIO
from pathlib import Path
from typing import BinaryIO

import pypdfium2 as pdfium

from ..naming import sanitize_filename
from .main import extract_toc

#: PDFium is not thread-safe, not even across documents: hold this in any call to it.
PDFIUM_LOCK = threading.RLock()
if hasattr(os, "register_at_fork"):
    # a forked child lacks the thread that would release it
    os.register_at_fork(after_in_child=PDFIUM_LOCK._at_fork_reinit)

# Largest page-node fallback the managed pipelines accept as an index.
FLAT_TREE_MAX_NODES = 10


def _is_pdfium_password_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return "password" in msg or "security" in msg or "encrypted" in msg


def _validate_path(path: Path) -> str:
    if not path.exists():
        raise FileNotFoundError(f"PDF file not found: {path}")
    if not path.is_file():
        raise ValueError(f"PDF path is not a file: {path}")
    if not sanitize_filename(path.name).lower().endswith(".pdf"):
        raise ValueError(f"PDF file must have a .pdf extension: {path}")
    with path.open("rb") as score_value:
        if score_value.read(5) != b"%PDF-":
            raise ValueError(f"File does not look like a PDF: {path}")
    return str(path)


def _validate_stream(stream: BinaryIO) -> BinaryIO:
    try:
        pos = stream.tell()
        head = stream.read(5)
        stream.seek(pos)
    except Exception as exc:  # noqa: BLE001 - normalize stream capability errors
        raise TypeError("PDF stream must be seekable and readable") from exc
    if head != b"%PDF-":
        raise ValueError("Input stream does not look like a PDF")
    return stream


def _validate_pdf(pdf):
    if isinstance(pdf, (str, Path)):
        handle = _validate_path(Path(pdf))
        restore = None
    elif isinstance(pdf, BytesIO):
        handle = _validate_stream(pdf)
        restore = pdf.tell()
    else:
        raise TypeError("page_index_flash(pdf) expects a PDF path or io.BytesIO stream")

    doc = None
    try:
        doc = pdfium.PdfDocument(handle)
        if len(doc) == 0:
            raise ValueError("PDF contains no pages")
    except pdfium.PdfiumError as exc:
        if _is_pdfium_password_error(exc):
            raise ValueError("PDF is encrypted or password-protected") from exc
        raise ValueError(f"Could not open PDF: {exc}") from exc
    finally:
        if doc is not None:
            doc.close()
        if restore is not None:
            pdf.seek(restore)
    return pdf


def _page_nodes(page_texts: list[str]) -> list[dict]:
    """One node per page, so every page is reachable."""
    from ..utils import write_node_id
    if not any(text.strip() for text in page_texts):
        return []
    nodes = [{"title": f"Page {index}", "node_id": "", "start_index": index,
              "end_index": index} for index in range(1, len(page_texts) + 1)]
    write_node_id(nodes)
    return nodes


def _page_lines(page_texts: list[str]) -> list[list[str]]:
    return [[line_text.strip() for line_text in (page_text or "").splitlines()
             if line_text.strip()]
            for page_text in page_texts]


def _add_preface(structure: list[dict], lines: list[list[str]]) -> None:
    """The pages before a hierarchy that starts late become a Preface node.
    It runs onto the first section's page unless that heading opens it."""
    from ..tree_optimize import heading_at_page_start
    first = structure[0]
    opens = first["start_index"] <= len(lines) and heading_at_page_start(
        lines, first["start_index"], first["title"])
    structure.insert(0, {"title": "Preface", "start_index": 1,
                         "end_index": first["start_index"] - (1 if opens else 0)})


def flash_rejection_reason(result: dict) -> str | None:
    """Why a managed pipeline should refuse this flash result, or None to accept it.

    The local client and the CLI share this policy so they refuse the same
    documents.
    """
    structure = result.get("structure") or []
    in_the_cloud = ('submit_document(outline="cloud") has the PageIndex API make its '
                    "outline.")
    if result.get("toc_source") == "unreadable":
        return ("PageIndex Flash found no text layer in this PDF (scanned or "
                "image-only); run OCR before indexing it.")
    if result.get("toc_source") == "pages" and len(structure) > FLAT_TREE_MAX_NODES:
        return (f"PageIndex Flash found no layout structure in this document "
                f"({len(structure)} pages); {in_the_cloud}")
    if not structure:
        return ("PageIndex Flash could not extract a structure from this PDF; "
                f"{in_the_cloud}")
    return None


def _lite():
    """``pageindex_lite``, the Rust port of this package with its own PDF
    reader, when it is installed and ``PAGEINDEX_LITE`` is not ``0``."""
    if os.environ.get("PAGEINDEX_LITE", "").strip() == "0":
        return None
    try:
        import pageindex_lite
    except ImportError:
        return None
    return pageindex_lite


def _extract(pdf) -> dict:
    """extract_toc's result for ``pdf``: from pageindex_lite when it is
    there, else from the Python pipeline. Either way the PDF is checked
    first, so a missing, empty or encrypted file fails the same way."""
    lite = _lite()
    with PDFIUM_LOCK:  # against another thread that indexes too
        handle = _validate_pdf(pdf)
        if lite is None:
            return extract_toc(handle)
    if isinstance(handle, (str, Path)):
        data, name = Path(handle).read_bytes(), Path(str(handle)).name
    else:
        data, name = handle.getvalue(), "document.pdf"
    # The GIL is released inside; pages are read and laid out in parallel.
    return lite.extract_toc(data, name)


def page_index_flash(pdf) -> dict:
    """A PDF's outline from its page layout, with no model: its headings at one level, in reading order. Args: pdf: path to a PDF file (``str`` or ``pathlib.Path``) or an in-memory binary stream (``io.BytesIO``). Returns: dict with keys ``doc_name``, ``doc_title``, ``structure`` (a list of ``{"title", "node_id", "start_index", "end_index"}`` dicts, page indexes 1-based; each section runs to the page the next one starts on, or the page before it when the next heading opens its page; an outline that starts after page 1 is preceded by a ``Preface`` node covering the pages before it, and the first section's page too unless that heading opens it) and ``has_abstract_or_references_section`` (True when an entry is an abstract or references heading). ``toc_source`` says where the structure came from: ``"detected"`` (the layout), ``"pages"`` (no heading found, so one node per page titled ``Page N``, a structure the local client and CLI refuse past ``FLAT_TREE_MAX_NODES`` pages) or ``"unreadable"`` (no page carries text; ``structure`` is empty)."""
    result = _extract(pdf)
    page_texts = result.pop("page_texts", None) or []
    structure = result.get("structure", [])
    if not structure:
        # no heading found; the pages themselves are the outline
        result["structure"] = _page_nodes(page_texts)
        result["toc_source"] = "pages" if result["structure"] else "unreadable"
    elif structure[0]["start_index"] > 1:
        from ..utils import write_node_id
        _add_preface(structure, _page_lines(page_texts))
        write_node_id(structure)
    return result


__all__ = ["page_index_flash"]
