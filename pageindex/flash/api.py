"""Public API for PageIndex Flash: :func:`page_index_flash` builds the tree, :func:`flash_rejection_reason` is the refusal policy the local client and CLI share. Everything else in this package is internal pipeline machinery."""

from __future__ import annotations

import numbers
import os
import threading
from io import BytesIO
from pathlib import Path
from typing import BinaryIO, Iterator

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


async def _summarize(structure, page_list, model, concurrency=None, max_words=None,
                     reasoning_effort=None, drop_refused_effort=False):
    from ..utils import summarize_tree
    await summarize_tree(structure, page_list, model=model, concurrency=concurrency,
                         max_words=max_words, split_shared_pages=True,
                         reasoning_effort=reasoning_effort,
                         drop_refused_effort=drop_refused_effort)


async def _optimize_async(structure, page_texts, do_expand, model, on_final=None,
                          concurrency=None, summary_words=0):
    """Merge/expand refinement after extraction, overlapped with the summaries
    when `on_final` is passed; without it the caller runs them after.

    Beyond the merge the default path runs anyway, this adds LLM expand and
    reports before/after search-cost metrics. Expand reads the same page text
    the summaries use.
    """
    from ..tree_optimize import optimize
    lines = _page_lines(page_texts)
    outcome = await optimize(structure, page_texts, lines, model=model,
                             do_expand=do_expand, page_count=len(page_texts),
                             on_final=on_final, concurrency=concurrency,
                             summary_words=summary_words)
    return {"merges": outcome["merges"], "expands": outcome["expands"],
            "same_page_merges": outcome["same_page_merges"],
            "same_page_dropped": outcome["same_page_dropped"],
            "kept_collapsed": outcome["kept_collapsed"],
            "before": outcome["before"], "after": outcome["after"]}


def _optimize(structure, page_texts, do_expand, model, concurrency=None, summary_words=0):
    import asyncio
    return asyncio.run(_optimize_async(structure, page_texts, do_expand, model,
                                       concurrency=concurrency, summary_words=summary_words))


async def _optimize_and_summarize(structure, page_texts, optimize_model, summary_model,
                                  concurrency, max_words=None, reasoning_effort=None,
                                  drop_refused_effort=False):
    """Expand and summarize on one loop: a node is summarized as soon as
    expand can no longer change it, a parent once its children are done."""
    from ..utils import SUMMARY_MAX_WORDS, SummaryScheduler
    scheduler = SummaryScheduler(structure, [(text, 0) for text in page_texts],
                                 model=summary_model, concurrency=concurrency,
                                 max_words=max_words, split_shared_pages=True,
                                 reasoning_effort=reasoning_effort,
                                 drop_refused_effort=drop_refused_effort)
    report = await _optimize_async(structure, page_texts, True, optimize_model,
                                   on_final=scheduler.mark_final,
                                   concurrency=concurrency,
                                   summary_words=max_words or SUMMARY_MAX_WORDS)
    await scheduler.finish()
    return report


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


def _add_intros(structure: list[dict], lines: list[list[str]]) -> None:
    """The pages a parent opens with before its first child become its intro node."""
    from ..tree_optimize import add_intro_nodes
    from ..utils import write_node_id
    add_intro_nodes(structure, lines)
    write_node_id(structure)


def _add_preface(structure: list[dict], lines: list[list[str]]) -> None:
    """The pages before a hierarchy that starts late become a Preface node.
    It runs onto the first section's page unless that heading opens it."""
    from ..tree_optimize import heading_at_page_start
    first = structure[0]
    opens = first["start_index"] <= len(lines) and heading_at_page_start(
        lines, first["start_index"], first["title"])
    structure.insert(0, {"title": "Preface", "start_index": 1,
                         "end_index": first["start_index"] - (1 if opens else 0)})


def _at_one_level(nodes: list[dict]) -> Iterator[dict]:
    """Every heading in reading order, without children, over its own pages. An
    intro node names no heading: its pages go to its parent."""
    from ..utils import is_intro
    for node in nodes:
        children = node.pop("nodes", None) or []
        if children and is_intro(node, children[0]):
            node["end_index"] = children.pop(0)["end_index"]
        elif children:
            node["end_index"] = max(node["start_index"], children[0]["start_index"])
        yield node
        yield from _at_one_level(children)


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


def page_index_flash(pdf, summary=True, summary_model=None,
                     optimize: str | bool | None = None, optimize_expand=None,
                     optimize_model=None, summary_concurrency=None,
                     use_embedded_toc=True, summary_max_words=None,
                     summary_reasoning_effort=None, outline=None, flat=False,
                     intros=True) -> dict:
    """Build a PageIndex tree structure from a PDF using layout statistics. The tree extraction itself uses no LLM; by default an LLM writes node summaries and expands the tree (``summary=False, optimize=False`` runs fully LLM-free). Args: pdf: path to a PDF file (``str`` or ``pathlib.Path``) or an in-memory binary stream (``io.BytesIO``). summary: if True, generate LLM summaries for each node (requires ``summary_model``). summary_model: the LLM model identifier to use for summary generation. optimize: ``"full"`` for merge + LLM expand (a model unreachable after the retry ladder — a missing credential included — fails the run loudly from expand itself; a per-prompt rejection leaves just that node collapsed), ``"merge"`` for deterministic merge only, ``False`` to disable. ``True`` is accepted as ``"full"`` for backward compatibility; defaults to ``"full"``. Expand needs readable page text, so a bookmark-only or scanned PDF runs the merge half only (``expands`` reports 0). optimize_expand: deprecated — use ``optimize``. Honored only when ``optimize`` is not passed (or is the legacy ``True``): ``False`` maps to ``"merge"``, ``True`` to ``"full"``. optimize_model: the LLM model for expand (defaults to the summary model). summary_concurrency: cap on simultaneous indexing model calls per lane: the summaries, and expand up to its own ceiling of 32 (the lanes overlap, so up to cap + min(32, cap) calls run at once); None uses the library defaults (128 and 32). use_embedded_toc: if True, consume the PDF's embedded bookmarks when trustworthy: deep bookmarks become the frame and the detected sections they lack are grafted back in after noise filtering, coarse ones become the chapter frame with detected nodes re-hung under them (deeper sparse entries are filled in when the page text confirms them, and garbled extracted titles are repaired from the bookmark strings), garbage ones are ignored. On by default; pass False for the pure detected structure. summary_max_words: word cap each model-written node summary is asked to stay within (a leaf shorter than that keeps its raw text); None uses the library default (150). summary_reasoning_effort: the reasoning effort sent with each summary call (``"none"``, ``"low"``, ``"high"``, ...; a level LiteLLM's model map says the model doesn't take raises before any model call, as chat does, a model LiteLLM doesn't know on an OpenAI-format API, ``azure/`` or a provider LiteLLM lists as OpenAI-compatible, gets it as is (a level LiteLLM drops even then raises too), and one it doesn't know elsewhere, ``openai/`` included, goes as LiteLLM takes it, which may drop the effort unless LiteLLM's published map knows the model; a global ``litellm.drop_params = True`` turns these checks off, and LiteLLM then drops a level the model doesn't take, unseen); None sends the least thinking the model takes, trying ``"none"``, ``"minimal"``, ``"low"`` in turn (a Claude model under ``anthropic/``, ``bedrock/``, ``vertex_ai/``, ``azure_ai/`` or ``databricks/``: ``thinking`` ``disabled``, then ``between_tools``, then ``"low"``), skipping a level LiteLLM would not send or its model map says the model doesn't take, ``"minimal"`` tried only where the map lists it, and steps past a level the server refuses (HTTP 400 or 422) once a prompt goes through without it (never on ``claude-code/``, whose effort is checked up front). ``"none"`` also raises on a model whose thinking can't be turned off (Claude Opus 5.5 and Fable under ``anthropic/``, ``bedrock/``, ``vertex_ai/``, ``azure_ai/`` or ``databricks/``) and on any ``claude-code/`` model; the default runs them at ``"low"``. Expand keeps the model's own default. outline: an outline made elsewhere, ``{"structure", "page_texts"}``, to go on with in place of the one this finds; ``pdf`` is then not read. flat: if True, the headings found are all at one level, as the PageIndex API's ``lite`` outlines have them: the text layer tells which lines are headings better than how they nest. ``optimize="full"`` still splits a long section into children. intros: if False, no ``(intro)`` child is worked out for a parent's opening pages, which a list of headings, as an outline is, has no use for. Returns: dict with keys ``doc_name``, ``doc_title``, ``structure`` (a list of ``{"title", "node_id", "start_index", "end_index"}`` dicts; ``"nodes"`` holds the children where there are any and ``"summary"`` appears when summaries ran; page indexes are 1-based; a hierarchy that starts after page 1 is preceded by a ``Preface`` node covering the pages before it, and the first section's page too unless that heading opens it; a parent whose first child starts on a later page opens with a child titled ``"<parent title> (intro)"`` holding the pages before it; a parent's range and summary cover its whole subtree) and ``has_abstract_or_references_section`` (True when a top-level entry is an abstract or references heading). ``toc_source`` says where the structure came from: ``"detected"`` (layout), ``"bookmarks"`` (the embedded outline), ``"hybrid"`` (bookmarks framing the detected sections), ``"pages"`` (no hierarchy found, so one node per page titled ``Page N``; left unsummarized and unoptimized when there are more than ``FLAT_TREE_MAX_NODES`` pages, a size the local client and CLI refuse) or ``"unreadable"`` (no page carries text; ``structure`` is empty). With ``optimize`` an ``optimize`` key reports merge/expand counts and before/after search-cost metrics; a refused flat tree carries neither it nor node summaries. """
    for name, value in (("summary_concurrency", summary_concurrency),
                        ("summary_max_words", summary_max_words)):
        if value is not None and not (isinstance(value, numbers.Integral) and int(value) >= 1):
            raise ValueError(f"{name} must be a positive int, got {value!r}")
    if summary_reasoning_effort is not None and not (
            isinstance(summary_reasoning_effort, str) and summary_reasoning_effort.strip()):
        raise ValueError(f"summary_reasoning_effort must be a non-empty str, "
                         f"got {summary_reasoning_effort!r}")
    effort = summary_reasoning_effort and summary_reasoning_effort.strip()
    if summary and summary_model is None:
        from ..utils import ConfigLoader
        cfg = ConfigLoader().load()
        summary_model = getattr(cfg, 'summary_model', None) or cfg.model
    if summary:
        _refuse_effort(summary_model, effort)
    from ..integrations.claude_agent_sdk import claude_code_workflows, is_claude_code
    prewarm = ()
    if summary and is_claude_code(summary_model):
        from ..utils import default_summary_reasoning_effort
        effort = effort or default_summary_reasoning_effort(summary_model)
        prewarm = ((summary_model, effort),)  # its session launches while the PDF is read
    with claude_code_workflows(prewarm=prewarm):
        return _page_index_flash(pdf, summary, summary_model, optimize, optimize_expand,
                                 optimize_model, summary_concurrency, use_embedded_toc,
                                 summary_max_words, summary_reasoning_effort, outline,
                                 flat, intros)


def _refuse_effort(model, effort):
    """Raise when a chosen ``effort`` can't reach ``model`` as chosen. A
    verdict LiteLLM's published map may change, its download still
    running, the summaries' own check judges: the PDF read by then and
    before any model call (expand's included)."""
    from ..integrations.claude_agent_sdk import is_claude_code
    if effort == "none" and is_claude_code(model):
        raise ValueError(
            f"{model} takes no summary_reasoning_effort='none'; pass 'low' "
            "or leave it unset.")
    if effort and not is_claude_code(model):
        from ..utils import chosen_effort, start_learning_if_effort_dropped
        if not start_learning_if_effort_dropped(model, effort):
            chosen_effort(model, effort, name="summary_reasoning_effort")


def _extract(pdf, use_embedded_toc, intros=True) -> dict:
    """extract_toc's result, its structure one that every page can be reached in."""
    with PDFIUM_LOCK:  # against another thread that indexes too
        result = extract_toc(_validate_pdf(pdf), use_embedded_toc=use_embedded_toc)
    structure = result.get("structure", [])
    if not structure:
        # the layout yields no hierarchy; the pages themselves are the tree
        structure = _page_nodes(result.get("page_texts") or [])
        result["structure"] = structure
        result["toc_source"] = "pages" if structure else "unreadable"
    elif structure[0]["start_index"] > 1:
        _add_preface(structure, _page_lines(result.get("page_texts") or []))
    if structure and intros:
        _add_intros(structure, _page_lines(result.get("page_texts") or []))
    elif structure:
        from ..utils import write_node_id
        write_node_id(structure)
    return result


def _page_index_flash(pdf, summary, summary_model, optimize, optimize_expand,
                      optimize_model, summary_concurrency, use_embedded_toc,
                      summary_max_words, summary_reasoning_effort, outline, flat,
                      intros):
    if optimize_expand is not None:
        import warnings
        warnings.warn(
            "optimize_expand is deprecated: pass optimize='full', 'merge', "
            "or False. When optimize is not passed it maps onto it (False "
            "-> 'merge', True -> 'full'), so the optimize pass now runs "
            "where the old optimize=False default ran nothing.",
            DeprecationWarning, stacklevel=3)
    if optimize is None or optimize is True:
        # legacy spellings only — an explicit 'full'/'merge' wins
        optimize = "merge" if optimize_expand is False else "full"
    if not optimize:
        optimize = False
    elif optimize not in ("full", "merge"):
        raise ValueError(
            f"optimize must be 'full', 'merge', or False, got {optimize!r}")
    from ..integrations.claude_agent_sdk import claude_code_check, is_claude_code
    effort = summary_reasoning_effort and summary_reasoning_effort.strip()
    if summary and not effort and not is_claude_code(summary_model):
        from ..utils import start_learning_if_effort_dropped
        start_learning_if_effort_dropped(summary_model)  # downloads while the PDF is read
    result = _extract(pdf, use_embedded_toc, intros) if outline is None else outline
    if flat:
        from ..utils import write_node_id
        result["structure"] = list(_at_one_level(result["structure"]))
        write_node_id(result["structure"])
    structure = result["structure"]
    if result.get("toc_source") == "pages" and len(structure) > FLAT_TREE_MAX_NODES:
        # the managed pipelines refuse a flat tree this size; skip the model passes
        result.pop("page_texts", None)
        return result
    from ..utils import (SUMMARY_MAX_WORDS, default_summary_reasoning_effort,
                         learn_model_if_effort_dropped)
    if summary and structure and not is_claude_code(summary_model):
        learn_model_if_effort_dropped(summary_model, effort)  # before the default or the chosen check reads the map
    defaulted = not effort
    if summary and structure and defaulted:
        effort = default_summary_reasoning_effort(summary_model)
    if summary and structure and not defaulted and effort != "none" \
            and is_claude_code(summary_model):
        # a summary call would first check the effort after expand has
        # billed its prompts
        import asyncio
        asyncio.run(claude_code_check(summary_model, effort))
    # bookmark-only extractions carry no page_texts and scanned ones
    # only empty strings; expand needs text
    pages = result.pop("page_texts", None) or []
    do_expand = optimize == "full" and any(pages)
    if optimize and structure and summary and do_expand:
        import asyncio
        result["optimize"] = asyncio.run(_optimize_and_summarize(
            structure, pages, optimize_model=optimize_model or summary_model,
            summary_model=summary_model, concurrency=summary_concurrency,
            max_words=summary_max_words, reasoning_effort=effort,
            drop_refused_effort=defaulted))
        return result
    if optimize and structure:
        result["optimize"] = _optimize(structure, pages, do_expand,
                                       optimize_model or summary_model,
                                       concurrency=summary_concurrency,
                                       summary_words=(summary_max_words or SUMMARY_MAX_WORDS)
                                       if summary else 0)
    if summary and structure:
        import asyncio
        page_list = [(text, 0) for text in pages]
        asyncio.run(_summarize(structure, page_list, summary_model,
                               concurrency=summary_concurrency,
                               max_words=summary_max_words, reasoning_effort=effort,
                               drop_refused_effort=defaulted))
    elif structure:
        from ..utils import strip_internal_keys
        strip_internal_keys(structure)   # summarize_tree does this on its way out
    return result


__all__ = ["page_index_flash"]
