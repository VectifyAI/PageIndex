"""
End-to-end orchestrator for the TOC extraction pipeline. Pipeline order: 1. parse character-level spans and page viewport metadata 2. cluster spans into lines 3. compute page statistics 4. detect columns and recluster lines with column awareness 5. remove line-number artifacts and recompute statistics 6. compute document-level statistics 7. cluster lines into blocks and assign reading order 8. classify headers, footers, watermarks, TOC-like pages, captions, references, and body paragraphs 9. detect the document title 10. collect heading candidates and assemble the final outline The ordering is load-bearing: title selection, labeled-section detection,
heading candidate collection, and outline assembly each consume annotations
from the previous stages. ``to_pageindex_tree`` serializes the final outline
into the JSON shape that ``run_pageindex.py`` writes.
"""

from __future__ import annotations

import json
import os
import re
import unicodedata
from io import BytesIO
from pathlib import Path
from typing import Optional, Union

# (re is used by the title-reject regex below)

from .classification import is_body_paragraph, detect_header_footer, HeaderFooterContext, mark_watermarks, mark_toc_and_boilerplate, mark_build_steps
from .labels import detect_captions, build_caption_regions, CaptionContext
from .model import numbering_kind, block_text, deaccented_text, Block
from .outline_assembly import (
    build_heading_from_block, is_outline_valid, is_chapter_outline_valid, mark_outline_block_types, assemble_outline, compute_max_heading_gap, has_table_or_prominent, OutlineNode, outline_to_dict_tree,
)
from .parser_pdfium_parallel import _collection_paused, build_pages
from .phases import PageView
PageView = PageView  # re-export for type hints
from .title import detect_title


# --------------------------------------------------------------------------- #
# References-section dictionary (load once) #
# --------------------------------------------------------------------------- #


_DICT_PATH = Path(__file__).parent / "data" / "dictionaries.json"


def _normalize_text_key(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).strip().split()).lower()


_REFS_DICT_RAW = json.loads(_DICT_PATH.read_text(encoding="utf-8"))
REFERENCES_KEYWORDS = frozenset(_normalize_text_key(text_value) for text_value in _REFS_DICT_RAW.get("references", []) if text_value)


# --------------------------------------------------------------------------- #
# Document container #
# --------------------------------------------------------------------------- #


class DocumentState:
    """Document-level extraction state: pages, document statistics, and recurring-text frequency map. """

    __slots__ = ("primary_slot", "secondary_slot", "tertiary_slot")

    def __init__(self, pages: list[PageView]):
        self.primary_slot = pages
        self.secondary_slot = None      # set after document statistics are computed
        self.tertiary_slot: dict = {}


# --------------------------------------------------------------------------- #
# References-section detection #
# --------------------------------------------------------------------------- #


def find_references(doc: DocumentState) -> Optional[tuple[int, Block]]:
    """Return ``(page_num, block)`` for the first references heading in reading order."""
    for page in doc.primary_slot:
        for block in (page.secondary_slot or []):
            if block.type != 0:
                continue
            normalized = deaccented_text(block)
            if not normalized or len(normalized) > 80:
                continue
            if normalized in REFERENCES_KEYWORDS:
                return page.page_index, block
            # Allow short numbered prefix: "12. References"
            parts = normalized.split()
            if 1 <= len(parts) <= 4 and parts[-1] in REFERENCES_KEYWORDS:
                return page.page_index, block
    return None


def mark_references(doc: DocumentState, ref: Optional[tuple[int, Block]]) -> None:
    """Tag the references heading itself + everything after as type=3."""
    if ref is None:
        return
    ref_page, ref_block = ref
    seen = False
    for page in doc.primary_slot:
        if page.page_index < ref_page:
            continue
        for block in (page.secondary_slot or []):
            if not seen and block is ref_block:
                seen = True
                block.type = 3
                continue
            if seen:
                block.type = 3


# --------------------------------------------------------------------------- #
# Repeated-text accumulator #
# --------------------------------------------------------------------------- #


def page_by_block_lookup(pages, block) -> Optional[PageView]:
    """Find which page owns ``block``. Used for wrapping labeled blocks."""
    for page in pages:
        if block in (page.secondary_slot or []):
            return page
    return None


# --------------------------------------------------------------------------- #
# End-to-end entry point #
# --------------------------------------------------------------------------- #


@_collection_paused()
def extract_toc(
    doc_handle: Union[str, Path, BytesIO],
    workers: Optional[int] = None,
    use_embedded_toc: bool = True,
) -> dict:
    """Run the full pipeline. Returns a dict shaped like:: { "doc_name": "...", "doc_title": "...", "structure": [ {"title": "...", "start_index": 1, "end_index": 3, "nodes": [...]}, ... ], "has_abstract_or_references_section": False } ``has_abstract_or_references_section`` is True when any TOP-LEVEL outline entry is an abstract-keyword heading or carries the prominent-heading flag (a references-keyword heading, plain or numbered). The valid-outline branch reports False. ``workers`` sets the process count for the per-page parallel parser: None = auto (CPU count), 1 forces the sequential path; output is identical either way. ``use_embedded_toc`` consumes the PDF's embedded bookmarks when trustworthy: deep bookmarks become the frame with the detected sections they lack grafted back in, coarse ones become the chapter frame with detected nodes re-hung under them, garbage ones are ignored. On by default; pass False for the pure detected structure. ``toc_source`` is always present: ``"detected"``, ``"bookmarks"``, or ``"hybrid"``. With ``PAGEINDEX_FLASH_RUST=1`` the PDF is read and its headings detected by ``pageindex_lite``, the Rust port, which must be installed, on ``workers`` threads; the bookmarks are applied here either way. A detected title that stands on three pages in a row is listed where it first stands only, and one a page has twice is listed once. """
    if os.environ.get("PAGEINDEX_FLASH_RUST") == "1":
        import pageindex_lite
        threads = 0 if workers is None else max(1, workers)
        if isinstance(doc_handle, (str, Path)):
            result = pageindex_lite.extract_toc(Path(doc_handle).read_bytes(), Path(str(doc_handle)).name, threads)
        else:
            result = pageindex_lite.extract_toc(doc_handle.getvalue(), threads=threads)
    else:
        result = _detect(doc_handle, workers)
    result["structure"] = _without_repeats(result["structure"])
    if use_embedded_toc:
        from .embedded_toc import apply_embedded_toc
        page_texts = result["page_texts"]
        result["structure"], result["toc_source"] = apply_embedded_toc(
            result["structure"], doc_handle, len(page_texts), page_texts=page_texts
        )
    return result


def _without_repeats(structure: list[dict]) -> list[dict]:
    """The detected headings with a title that stands on three pages in a row,
    a running title, kept where it first stands only, and a title a page has
    twice kept once. The entry before one left out runs on to where that one
    ended."""
    pages: dict[str, set[int]] = {}
    for node in structure:
        pages.setdefault(node["title"].lower(), set()).add(node["start_index"])
    running = {title for title, on in pages.items() if any(page + 1 in on and page + 2 in on for page in on)}
    kept: list[dict] = []
    seen: set = set()
    for node in structure:
        title = node["title"].lower()
        mark = title if title in running else (title, node["start_index"])
        if mark in seen:
            kept[-1]["end_index"] = max(kept[-1]["end_index"], node["end_index"])
            continue
        seen.add(mark)
        kept.append(node)
    for index, node in enumerate(kept):
        node["node_id"] = str(index).zfill(4)
    return kept


def _detect(doc_handle: Union[str, Path, BytesIO], workers: Optional[int]) -> dict:
    """extract_toc's result before the bookmarks: the outline detected from the pages' layout."""
    # ----- 1-4) Parse, per-page layout, document-level stats, block
    # clustering and reading order per page -----------------------------
    pages, doc_stats = build_pages(doc_handle, workers=workers)
    doc = DocumentState(pages)
    doc.secondary_slot = doc_stats

    # ----- 5) Classification: header / footer / watermark / TOC pages ---
    detect_header_footer(HeaderFooterContext(doc, 1))                              # HEADER
    detect_header_footer(HeaderFooterContext(doc, 2))                              # FOOTER
    mark_watermarks(doc)
    mark_toc_and_boilerplate(doc)
    mark_build_steps(doc)

    # ----- 6) Body-paragraph flagging (post-classification) -------------
    # Populates body-paragraph flags, page substantive-body flags,
    # and per-page body-style hashes.
    from .model import dominant_style_of as span_style_hash
    for page in pages:
        for block in (page.output_slot or []):
            if block.type == 0:
                block.is_body_paragraph = is_body_paragraph(doc.secondary_slot, page, block)
                if block.is_body_paragraph:
                    # Text repeated from the page before is no new body text
                    page.state_slot = page.state_slot or block.repeat_of is None
                    # The empty style hash is significant for later page-level
                    # membership checks, so it must be retained.
                    page.style_slot.add(span_style_hash(block))

    # ----- 7) Title selection ------------------------------------------
    # Title selection and title-echo marking must run before labeled-section
    # detection and heading collection so title blocks are excluded from both.
    from .classification import bounded_edit_distance, _normalize_text_key
    doc_title: Optional[str] = None
    title_winner = detect_title(doc)
    if title_winner is not None:
        # Emit the full joined title string, preserving inter-block spaces.
        doc_title = title_winner.to_string()
        title_winner.page.auxiliary_slot = True
        for block in title_winner.output_slot:
            block.type = 3
        title_norm = _normalize_text_key(title_winner.to_string()).lower()
        # The body-paragraph break exits only the inner block loop; later
        # pages are still scanned for title-echo headers.
        for candidate_page in doc.primary_slot:
            for candidate_block in (candidate_page.output_slot or []):
                if candidate_block.type != 0:
                    continue
                normalized = deaccented_text(candidate_block).lower()
                if (len(normalized) > 20 and len(title_norm) > 20 and (
                        normalized.startswith(title_norm)
                        or title_norm.startswith(normalized)
                        or title_norm.endswith(normalized))):
                    candidate_page.auxiliary_slot = True
                    candidate_block.type = 3
                    continue
                threshold = 0.2 * min(len(normalized), len(title_norm))
                if bounded_edit_distance(normalized, title_norm, threshold) < threshold:
                    candidate_page.auxiliary_slot = True
                    candidate_block.type = 3
                elif candidate_block.is_body_paragraph:
                    break

    # ----- 8) Keyword-labeled section detection -------------------------
    # Labeled section regions are built here but extended after heading collection.
    caption_context = CaptionContext(doc)
    detect_captions(caption_context)

    # ----- 9) General heading collection --------------------------------
    # Heading collection runs before labeled regions claim their body blocks.
    # The start page skips the title page when a title was found.
    page_lookup: dict[int, int] = {}
    for page in pages:
        for block in (page.secondary_slot or []):
            page_lookup[id(block)] = page.page_index

    from .heading_detection import find_section_openers as _find_section_openers
    title_page_idx = title_winner.page.page_index if title_winner is not None else 0
    section_openers = _find_section_openers(doc, title_page_idx)

    # ----- 10) Extend labeled sections and claim body blocks ------------
    # Each labeled heading keeps its label type; body blocks are marked with
    # the used-as-heading flag so heading collection skips claimed caption/section bodies.
    # The head block type is preserved; claimed body blocks are not retyped.
    caption_regions = build_caption_regions(caption_context)
    for caption_region in caption_regions:
        head_block = caption_region.primary_slot
        head_block.state_slot = head_block.marker_slot
        for body_block in caption_region.output_slot:
            body_block.measure_slot = True

    # NOTE: References-section detection -- intentionally absent ---------
    # Bulk-marking everything after a references heading would hide later
    # appendix headings in some documents, so references detection remains off.
    # ref = find_references(doc)
    # mark_references(doc, ref)

    # NOTE: Ghost-text histogram -- intentionally absent -----------------
    # Recurring text is counted during header/footer/watermark marking. A
    # second doc-wide pass would double-count headers and pollute title scoring.

    # ----- 11) Outline assembly and validation gate ---------------------
    outline_nodes = assemble_outline(doc, section_openers)
    # Validate the assembled outline. Structured outlines must cover enough
    # chapters; unstructured outlines are filtered by density gap.
    # The abstract/references signal rides along with this gate: it is False on
    # the valid-outline branch, and on the other branch it is read off the
    # possibly-emptied list once the density filter has run.
    if is_outline_valid(doc, outline_nodes):
        if not is_chapter_outline_valid(doc, outline_nodes):
            outline_nodes = []
        has_abstract_or_references = False
    else:
        mark_outline_block_types(outline_nodes)
        page_count = len(doc.primary_slot)
        if (
            page_count >= 3
            and compute_max_heading_gap(outline_nodes, 1)["max_gap"] > 0.85 * page_count
        ):
            outline_nodes = []
        has_abstract_or_references = has_table_or_prominent(outline_nodes)
    if outline_nodes:
        structure = outline_to_dict_tree(outline_nodes, total_pages=len(pages))
    else:
        structure = []

    # ----- 12) Output ---------------------------------------------------
    if isinstance(doc_handle, (str, Path)):
        doc_name = Path(str(doc_handle)).name
    else:
        doc_name = "document.pdf"

    page_texts = []
    for page in pages:
        parts = []
        for block in (page.secondary_slot or []):
            parts.append(block_text(block))
        page_texts.append("\n".join(parts))

    return {
        "doc_name": doc_name,
        "doc_title": doc_title,
        "structure": structure,
        "has_abstract_or_references_section": has_abstract_or_references,
        "page_texts": page_texts,
        "toc_source": "detected",
    }


__all__ = ["extract_toc", "DocumentState", "find_references", "mark_references"]
