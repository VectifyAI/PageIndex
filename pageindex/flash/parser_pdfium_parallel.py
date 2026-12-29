"""Per-page parallel driver for the per-page pipeline.

Runs the UNMODIFIED per-page steps (``_page_pass1`` / ``_page_pass2`` /
``_page_spans``, ``process_page``, block clustering, reading order) in worker
processes. PDFium's FFI is not thread-safe and its handles are process-local,
so parallelism uses processes, each opening its own copy of the document.

Block clustering reads the document's statistics, so the workers run two
rounds: each parses and lays out its pages and sends what the statistics
read; the driver computes them; each worker then clusters the pages it holds
and sends them back.

Parity contract: per-page processing depends on no cross-page state
except the document's statistics and the document-wide identity-matrix Type-3
extent union. An empty union makes ``_apply_type3_sizes`` a no-op, so
per-page == whole-document exactly. Workers parse assuming the union stays
empty and fail the run the moment any page accumulates an extent; the driver
then discards the parallel attempt and reruns the document on the sequential
path, which is the source of truth. Any other worker failure falls back the
same way, so this entry returns sequential-identical output — except in a
spawn child re-importing an unguarded __main__, where it re-raises.

Workers are forked from the calling process on Linux when it has one thread,
else from a fork server that has this package loaded, else spawned.
``min_pages`` routes documents too small to pay for the workers' start to the
sequential path directly.
"""

from __future__ import annotations

import gc
import multiprocessing
import os
import sys
import threading
from contextlib import contextmanager
from io import BytesIO
from multiprocessing.connection import wait
from pathlib import Path
from types import SimpleNamespace
from typing import Optional, Union

import pypdfium2 as pdfium
import PyPDF2 as _pypdf2  # declared dependency (also imported by pageindex.utils/client)

from .blocks import BlockClusterContext, cluster_lines_into_blocks
from .coarse_read import SUPPORTED as _COARSE_SUPPORTED, NeedsCharRead, read_page
from .model import Rect, Span
from .parser_pdfium_charlevel import (
    parse_charlevel_meta,
    _PdfDoc,
    _page_pass1,
    _page_pass2,
    _page_spans,
)
from .phases import PageView, assign_reading_order, process_page
from .stats import DocStats, compute_doc_stats
from .tokens import tokenize_block

# Page counts from which workers pay, by what their start costs.
_LOADED_PAGES = 5    # workers that start with this package loaded
_SERVER_PAGES = 24   # a fork server to start first
_SPAWN_PAGES = 64    # workers that import this package themselves

# Read pages by their text objects; PAGEINDEX_FLASH_COARSE=0 reads them char by char.
_COARSE = _COARSE_SUPPORTED and os.environ.get("PAGEINDEX_FLASH_COARSE") != "0"

_IMPORT_PID = os.getpid()
# Per process: whether its fork server's workers start with this package loaded.
_server_loaded: dict = {}


class _Type3Detected(Exception):
    """A page accumulated an identity-matrix Type-3 extent: the document
    needs the cross-page font sizing only the sequential path performs."""


class _NoWorkers(Exception):
    """The start method cannot start workers in this process."""


# Per-worker state, set once by _init_worker in each worker process.
_worker_pdf = None
_worker_pdf_doc = None
_worker_font_maps: dict = {}
_worker_coarse = False


_window_lock = threading.Lock()
_window_depth = 0
_window_saved: dict = {}


@contextmanager
def _anonymous_main():
    """Hide __main__'s import identity while workers start: a spawned or
    fork-server worker re-executes the caller's script otherwise, which for an
    unguarded script means one duplicate full run per worker. Our workers import
    everything by module name and never need __main__. Depth-counted so
    overlapping windows restore the true originals, not a mid-window snapshot.

    The window covers the workers' start; a concurrent pool spawned from
    another thread whose tasks live in __main__ would break during it."""
    global _window_depth, _window_saved
    main = sys.modules.get("__main__")
    if main is None:
        yield
        return
    d = main.__dict__
    with _window_lock:
        _window_depth += 1
        if _window_depth == 1:
            _window_saved = {k: d.pop(k) for k in ("__file__", "__spec__")
                             if k in d}
            d["__spec__"] = None  # get_preparation_data reads it via attribute access
    try:
        yield
    finally:
        with _window_lock:
            _window_depth -= 1
            if _window_depth == 0:
                d.pop("__spec__", None)
                d.update(_window_saved)
                _window_saved = {}


@contextmanager
def _collection_paused(on: bool):
    """No garbage collection in the caller while forked workers share its memory."""
    on = on and gc.isenabled()
    if on:
        gc.disable()
    try:
        yield
    finally:
        if on:
            gc.enable()


def _init_worker(kind: str, payload, coarse: bool) -> None:
    global _worker_pdf, _worker_pdf_doc, _worker_font_maps, _worker_coarse
    # Open the document exactly as parse_charlevel_meta does, including
    # the guarded PyPDF2 open and its separate bytes copy.
    if kind == "path":
        _worker_pdf = pdfium.PdfDocument(payload)
    else:
        _worker_pdf = pdfium.PdfDocument(BytesIO(payload))
    _worker_pdf_doc = None
    _worker_coarse = coarse
    if coarse:
        return
    try:
        if kind == "path":
            _worker_pdf_doc = _PdfDoc(_pypdf2.PdfReader(payload))
        else:
            _worker_pdf_doc = _PdfDoc(_pypdf2.PdfReader(BytesIO(payload)))
    except Exception:
        _worker_pdf_doc = None
    _worker_font_maps = {}


def _run_page(page_idx: int):
    if _worker_coarse:
        page = _worker_pdf[page_idx]
        try:
            return read_page(page)
        finally:
            page.close()
    type3_ext: dict = {}
    page, raw_chars, page_vb, page_rot = _page_pass1(
        _worker_pdf, _worker_pdf_doc, page_idx, type3_ext, _worker_font_maps)
    try:
        if type3_ext:
            raise _Type3Detected(page_idx)
        merged = _page_pass2(raw_chars, page_vb, {})
        spans = _page_spans(merged)
    finally:
        page.close()
    return spans, (page_vb, page_rot)


def _page_view(index: int, spans: list[Span], meta) -> PageView:
    viewport_box_value, rot = meta
    viewport_x0, viewport_y0, viewport_x1, viewport_y1 = viewport_box_value
    # page bbox uses DISPLAYED (post-/Rotate) dims.
    viewport_width, viewport_height = abs(viewport_x1 - viewport_x0), abs(viewport_y1 - viewport_y0)
    page_width, page_height = (viewport_height, viewport_width) if rot % 180 == 90 else (viewport_width, viewport_height)
    page_bbox = Rect(0, page_width, page_height, 0)
    page = process_page(spans, page_num=index + 1, page_bbox=page_bbox)
    if viewport_box_value is not None:
        page.viewport_box, page.rot = viewport_box_value, rot
    return page


def _cluster(page: PageView, doc_stats: DocStats) -> None:
    ctx = BlockClusterContext(doc_stats, page.bounds, page.primary_slot, page.lines, page.tertiary_slot)
    page.blocks = cluster_lines_into_blocks(ctx)
    assign_reading_order(page, page.blocks)
    # Tokenized here, where the pages are read in parallel, rather than on
    # first use in the document-wide passes, which run in one process. The
    # tokens are cached on the block, which drops them if its lines change.
    for block in page.blocks:
        tokenize_block(block)


class _StatsView:
    """What ``compute_doc_stats`` reads of a page."""

    __slots__ = ("texts", "bounds", "primary_slot")

    def __init__(self, page: PageView):
        self.texts = [span.text for span in page.text or []]
        self.bounds = page.bounds
        self.primary_slot = page.primary_slot

    @property
    def text(self) -> list:
        return [SimpleNamespace(text=text) for text in self.texts]


def _work(conn, origin: str, kind: str, payload, coarse: bool, page_ids, inherited=()) -> None:
    """A worker's two rounds over its pages; None tells the driver it failed,
    NeedsCharRead that the document is to be read char by char."""
    for other in inherited:
        other.close()
    if inherited:  # forked
        gc.freeze()
    # A worker makes a few million small objects and then ends: collecting
    # cycles among them would cost a third of its time and free nearly nothing.
    gc.disable()
    try:
        if os.path.realpath(origin) != os.path.realpath(__file__):
            # A fork server can have loaded another copy of this package.
            raise RuntimeError("not the driver's code")
        conn.send(_IMPORT_PID != os.getpid())
        _init_worker(kind, payload, coarse)
        views = {}
        for page_idx in page_ids:
            views[page_idx] = _page_view(page_idx, *_run_page(page_idx))
            conn.send((page_idx, _StatsView(views[page_idx])))
        doc_stats = conn.recv()
        for page_idx, page in views.items():
            _cluster(page, doc_stats)
            conn.send((page_idx, page))
    except Exception as exc:
        try:
            conn.send(NeedsCharRead if isinstance(exc, NeedsCharRead) else None)
        except OSError:
            pass


def _gather(conns: list, counts: list[int]) -> list:
    """That many messages from each worker."""
    got = []
    left = dict(zip(conns, counts))
    while left:
        for conn in wait(list(left)):
            message = conn.recv()
            if message is None:
                raise RuntimeError("a worker failed")
            if message is NeedsCharRead:
                raise NeedsCharRead
            got.append(message)
            left[conn] -= 1
            if not left[conn]:
                del left[conn]
    return got


def _pooled(method: str, src: tuple, n_pages: int, w: int, coarse: bool) -> tuple[list[PageView], DocStats, bool]:
    ctx = multiprocessing.get_context(method)
    if method == "forkserver":
        from multiprocessing import forkserver
        kept = getattr(getattr(forkserver, "_forkserver", None), "_preload_modules", [])
        ctx.set_forkserver_preload(list(dict.fromkeys([*kept, __name__])))
    started = []
    try:
        try:
            with _anonymous_main():
                for k in range(w):
                    conn, child = ctx.Pipe()
                    # A forked worker closes the driver's ends, so each side sees the other die.
                    inherited = [c for _, c in started] + [conn] if method == "fork" else ()
                    process = ctx.Process(
                        target=_work, daemon=True,
                        args=(child, __file__, *src, coarse, range(k, n_pages, w), inherited))
                    process.start()
                    child.close()
                    started.append((process, conn))
            conns = [conn for _, conn in started]
            loaded = all(_gather(conns, [1] * w))
        except Exception as exc:
            if _bootstrapping():
                raise
            raise _NoWorkers from exc
        counts = [len(range(k, n_pages, w)) for k in range(w)]
        stats_views = dict(_gather(conns, counts))
        doc_stats = compute_doc_stats([stats_views[i] for i in range(n_pages)])
        for conn in conns:
            conn.send(doc_stats)
        pages = dict(_gather(conns, counts))
        return [pages[i] for i in range(n_pages)], doc_stats, loaded
    finally:
        # A worker whose pipe is closed ends at its next message.
        for _, conn in started:
            conn.close()
        for process, _ in started:
            process.join()


def _read_coarsely(doc_handle):
    pdf = pdfium.PdfDocument(doc_handle)
    try:
        read = []
        for page in pdf:
            read.append(read_page(page))
            page.close()
        return zip(*read)
    finally:
        pdf.close()


def _sequential(doc_handle) -> tuple[list[PageView], DocStats]:
    try:
        if not _COARSE or isinstance(doc_handle, pdfium.PdfDocument):
            raise NeedsCharRead
        parsed, page_meta = _read_coarsely(doc_handle)
    except NeedsCharRead:
        parsed, page_meta = parse_charlevel_meta(doc_handle)
    pages = [_page_view(index, spans, page_meta[index]) for index, spans in enumerate(parsed)]
    doc_stats = compute_doc_stats(pages)
    for page in pages:
        _cluster(page, doc_stats)
    return pages, doc_stats


def _bootstrapping() -> bool:
    return getattr(multiprocessing.current_process(), "_inheriting", False)


def _one_thread() -> bool:
    try:
        return len(os.listdir("/proc/self/task")) == 1
    except OSError:
        return False


def _usable_cpus() -> int:
    """CPUs this process may use: its affinity, capped by a container's CPU limit."""
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    try:
        try:
            with open("/sys/fs/cgroup/cpu.max") as f:
                quota, period = f.read().split()
        except FileNotFoundError:
            with open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us") as f, \
                    open("/sys/fs/cgroup/cpu/cpu.cfs_period_us") as g:
                quota, period = f.read(), g.read()
        if int(quota) > 0:  # no limit: "max" (cgroup v2) or -1 (v1)
            cpus = min(cpus, max(1, int(quota) // int(period)))
    except (OSError, ValueError):
        pass
    return cpus


def _start_methods() -> list[tuple[str, int]]:
    """Worker start methods to try in turn, each with the page count it pays from."""
    available = multiprocessing.get_all_start_methods()
    if _bootstrapping():
        return [("spawn", _SPAWN_PAGES)]
    if sys.platform == "linux" and "fork" in available and _one_thread():
        return [("fork", _LOADED_PAGES)]
    methods = [("spawn", _SPAWN_PAGES)]
    loaded = _server_loaded.get(os.getpid())
    if "forkserver" in available and loaded is not False:
        methods.insert(0, ("forkserver", _LOADED_PAGES if loaded else _SERVER_PAGES))
    return methods


def build_pages(
    doc_handle: Union[str, Path, BytesIO],
    workers: Optional[int] = None,
    min_pages: Optional[int] = None,
) -> tuple[list[PageView], DocStats]:
    """Every page laid out with its blocks in reading order, and the document's
    statistics: identical with or without workers. ``workers`` caps the worker
    count (default: the CPUs this process may use); ``min_pages`` is the page
    count workers are used from (default: by what their start costs in this
    process)."""
    if isinstance(doc_handle, (str, Path)):
        src = ("path", str(doc_handle))
    elif isinstance(doc_handle, BytesIO):
        src = ("bytes", doc_handle.getvalue())
    else:
        # An already-open PdfDocument cannot be reopened per worker.
        return _sequential(doc_handle)

    probe = pdfium.PdfDocument(BytesIO(src[1]) if src[0] == "bytes" else src[1])
    n_pages = len(probe)
    probe.close()

    max_w = _usable_cpus()
    if sys.platform == "win32":
        max_w = min(max_w, 61)  # wait() takes at most 63 pipes on Windows before Python 3.13
    w = max(1, min(workers if workers is not None else max_w, max_w, n_pages))
    for method, pays_from in _start_methods() if w > 1 else ():
        if n_pages < (pays_from if min_pages is None else min_pages):
            break
        try:
            with _collection_paused(method == "fork"):
                try:
                    pages, doc_stats, loaded = _pooled(method, src, n_pages, w, _COARSE)
                except NeedsCharRead:
                    pages, doc_stats, loaded = _pooled(method, src, n_pages, w, False)
        except _NoWorkers:
            if method == "forkserver":
                _server_loaded[os.getpid()] = False
            continue
        except Exception:
            # _Type3Detected or any worker failure: rerun sequentially.
            if _bootstrapping():
                # Spawn child re-importing an unguarded __main__; a sequential rerun
                # here would silently duplicate the caller's whole run per worker.
                raise
            break
        if method == "forkserver":
            _server_loaded[os.getpid()] = loaded
        return pages, doc_stats
    # A stream of its own: reading moves the position of the caller's.
    return _sequential(BytesIO(src[1]) if src[0] == "bytes" else src[1])


__all__ = ["build_pages"]
