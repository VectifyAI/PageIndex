"""Pins the pdfium 5.x text-extraction semantics the parser is calibrated to.

pdfium split FPDFFont_GetFontName into GetBaseFontName (/BaseFont, per-face)
and GetFamilyName (old family semantics); the parser uses the per-face names,
which changes word joining and figure-label pickup. These sentinels come from
a 4.30-vs-5.13 corpus A/B and fail if the semantics move again.
"""
from importlib.metadata import version
from pathlib import Path

import pytest

PDF = Path(__file__).parent.parent / "examples" / "documents" / "earthmover.pdf"


def test_read_bookmarks_same_on_pdfium_4_and_5():
    """Users may install pypdfium2 4.x or 5.x (floor >=4.30) — the bookmark
    reader has one branch per major and both must yield the same entries.
    The CI pdfium-4 leg runs this against the 4.x branch; everywhere else
    it pins the 5.x branch to the same values."""
    from pageindex.flash.embedded_toc import read_bookmarks

    pdf = Path(__file__).parent.parent / "examples" / "documents" / "attention-residuals.pdf"
    bookmarks = read_bookmarks(str(pdf))
    assert len(bookmarks) == 22
    assert bookmarks[0] == {"title": "Introduction", "level": 1, "page": 2}
    assert bookmarks[2] == {"title": "Training Deep Networks via Residuals",
                            "level": 2, "page": 3}


@pytest.mark.skipif(int(version("pypdfium2").split(".")[0]) < 5,
                    reason="extraction is pinned to pdfium 5.x font-name semantics")
def test_page_text_pins_pdfium5_semantics():
    from pageindex.flash.main import extract_toc

    page7 = extract_toc(str(PDF))["page_texts"][6]
    assert "p5\nEMD\n1.0" in page7          # figure axis label pdfium 4.x dropped
    assert "break loop\n5: if lbp" in page7  # pseudocode lines no longer glued


def test_page_mode_walk_uses_merged_surrogate_census():
    """The page-mode unicode walk must consume the char census char_extract
    built (astral chars merged to one entry at the high-surrogate slot).
    Re-reading the textpage split them back into two lone-surrogate slots,
    desynced the walk against their one-char cmap targets, and silently
    dropped every patch on any page containing an astral char."""
    from pageindex.flash.parser_pdfium_charlevel.unicode_apply import (
        _apply_font_unicode)

    astral = {"i": 0, "ch": "\U0001d44e", "is_gen": False}   # slots 0-1 merged
    unmapped = {"i": 2, "ch": "\x00", "is_gen": False}       # PDFium found no unicode
    raw_chars = [astral, unmapped]
    show_codes = [(7, (5, 6), 100.0)]
    map_cache = {7: (1, {5: "\U0001d44e", 6: "β"})}

    # objects vs show ops count differs -> page mode.
    _apply_font_unicode(raw_chars, [], show_codes, None, map_cache)

    assert astral["ch"] == "\U0001d44e"
    assert unmapped["ch"] == "β"


def test_rtl_sign_takes_a_multi_code_point_glyph():
    """A ToUnicode value can be several code points (a Devanagari conjunct, a
    Thai cluster, an Arabic ligature); the first one decides the direction."""
    from pageindex.flash.parser_pdfium_charlevel.text_normalize import _rtl_sign

    assert _rtl_sign("\u094d\u0924") == 1    # Devanagari conjunct
    assert _rtl_sign("\u0e01\u0e34") == 1    # Thai cluster
    assert _rtl_sign("\u0626\u062c") == -1   # Arabic ligature
    assert _rtl_sign("") == 1


def _helvetica(widths, encoding="/WinAnsiEncoding"):
    return ("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica "
            f"/Encoding {encoding} /FirstChar 32 /LastChar 126 /Widths [{' '.join(map(str, widths))}] >>")


def test_ink_past_the_advance_does_not_split_the_word(tmp_path, either_read):
    """A glyph whose ink reaches past its advance (a bold-italic 'f') must not
    open a space before the next letters: the gap is measured from the pen
    end the font's width for the char's code gives, not from the ink."""
    from conftest import build_pdf
    from pageindex.flash.main import extract_toc

    widths = [556] * 95
    widths[ord("f") - 32] = 50   # Helvetica's 'f' ink now reaches into the 'e'
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(build_pdf(["inference"], font=_helvetica(widths)))
    assert extract_toc(str(pdf))["page_texts"] == ["inference"]


def test_dropped_glyph_after_ink_past_the_advance_does_not_split_the_word(tmp_path, either_read):
    """An 'f' painted first where the word's second 'f' lands makes PDFium drop
    that glyph; the re-emitted 'f' starts at the first one's pen end, not at
    its ink edge. The 'f' PDFium keeps reads last."""
    from conftest import build_pdf
    from pageindex.flash.main import extract_toc

    widths = [556] * 95
    widths[ord("f") - 32] = 50
    lines, x = [], 72.0
    for ch in "the effects of":
        lines.append((round(x, 3), 720, 12, ch))
        x += widths[ord(ch) - 32] * 12 / 1000
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(build_pdf([[(lines[6][0], 720, 12, "f")] + lines], font=_helvetica(widths)))
    assert extract_toc(str(pdf))["page_texts"] == ["the effects off"]


def test_dropped_glyph_with_no_next_survivor_advances_by_its_code_width():
    """With no later glyph to measure against, a re-emitted glyph starts at
    the previous glyph's pen end and advances by its own code width."""
    from pageindex.flash.parser_pdfium_charlevel.unicode_apply import _synthesize_dropped_glyphs

    obj = {"fs_raw": 10.0, "scale_x": 1.0, "fs_eff": 10.0, "l": 0.0, "b": 0.0, "font_name": "F"}
    prev = {"i": 0, "ch": "f", "ox": 100.0, "oy": 700.0, "right": 104.0, "code_w": 0.25, "obj": obj}
    raw_chars = [prev]
    _synthesize_dropped_glyphs([{"t": "f", "owner": obj, "w": 0.25, "prev_i": 0, "next_i": None}],
                               raw_chars, {0: prev})
    assert (raw_chars[-1]["ox"], raw_chars[-1]["w_synth"]) == (102.5, 2.5)


def test_rotated_text_ignores_code_widths(tmp_path, either_read):
    """A rotated pen moves along y, so a narrow glyph's code width must not
    open gaps in rotated words."""
    from conftest import build_pdf
    from pageindex.flash.main import extract_toc

    widths = [556] * 95
    widths[ord("'") - 32] = 191
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(build_pdf([b"BT /F1 12 Tf 0 -1 1 0 300 700 Tm (O'Brien rock'n'roll) Tj ET"],
                              font=_helvetica(widths)))
    assert extract_toc(str(pdf))["page_texts"] == ["O'Brien rock'n'roll"]


def test_rtl_chars_ignore_code_widths(tmp_path, either_read):
    """PDFium returns Hebrew in logical order, so the code walk pairs each
    char with its mirror's code; that width must not move the line's gaps."""
    from conftest import build_pdf
    from pageindex.flash.main import extract_toc

    widths = [556] * 95
    widths[ord("a") - 32], widths[ord("b") - 32] = 550, 150
    hebrew = "<< /Type /Encoding /BaseEncoding /WinAnsiEncoding /Differences [97 /afii57664 /afii57665] >>"
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(build_pdf(["xyba z"], font=_helvetica(widths, hebrew)))
    assert extract_toc(str(pdf))["page_texts"] == ["xy \u05d0\u05d1 z"]


def test_composite_font_widths_read_both_w_forms():
    """/W holds `c [w1 w2 ...]` and `c_first c_last w` entries, /DW covers
    the rest, and a range is bounded to two-byte codes."""
    from types import SimpleNamespace
    from PyPDF2.generic import ArrayObject, DictionaryObject, NameObject, NumberObject
    from pageindex.flash.parser_pdfium_charlevel.font_unicode import _font_widths

    def array(*items):
        return ArrayObject(NumberObject(item) if isinstance(item, int) else item for item in items)

    descendant = DictionaryObject({NameObject("/DW"): NumberObject(800),
                                   NameObject("/W"): array(10, array(500, 600), 20, 2 ** 31, 700)})
    font = DictionaryObject({NameObject("/Subtype"): NameObject("/Type0"),
                             NameObject("/Encoding"): NameObject("/Identity-H"),
                             NameObject("/DescendantFonts"): ArrayObject([descendant])})
    widths = _font_widths(SimpleNamespace(_resolve_object=lambda xref: font), 1)
    assert [widths(code) for code in (10, 11, 12, 20, 0xFFFF, 5)] == pytest.approx(
        [0.5, 0.6, 0.8, 0.7, 0.7, 0.8])


def test_optimize_full_keyless_reports_file_errors_first(tmp_path, monkeypatch):
    """No credential pre-check: a bad path is a FileNotFoundError even
    keyless (validation runs first), and the LLM-free spellings still run
    end to end."""
    from conftest import build_pdf
    from pageindex.flash import page_index_flash
    import litellm  # noqa: F401 — first import may load a .env; delenv after it
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("CHATGPT_API_KEY", raising=False)

    with pytest.raises(FileNotFoundError):
        page_index_flash(str(tmp_path / "missing.pdf"), summary=False)

    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(build_pdf(["1 Introduction", "Body text"]))
    result = page_index_flash(str(pdf), summary=False, optimize="merge")
    assert "structure" in result
    result = page_index_flash(str(pdf), summary=False, optimize=False)
    assert "structure" in result


def test_no_heading_result_carries_page_texts(tmp_path):
    """A document that yields no headings still carries its per-page text,
    so the page-node fallback and the summary/expand passes can read it."""
    from conftest import build_pdf
    from pageindex.flash.main import extract_toc

    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(build_pdf(["Alpha body", "Beta body"]))
    result = extract_toc(str(pdf))
    assert result["structure"] == []  # two body-only pages: nothing to detect
    assert len(result["page_texts"]) == 2
    assert "Alpha" in result["page_texts"][0]


def test_propose_children_clamps_to_loaded_pages(monkeypatch):
    """A tree from another parser may overrun the loaded pages; the span is
    clamped instead of IndexErroring into a silently frozen node."""
    import asyncio
    from types import SimpleNamespace
    import pageindex.tree_optimize as tree_optimize

    seen = {}

    async def fake_ask(model, prompt):
        seen["prompt"] = prompt
        return {"subsections": []}

    monkeypatch.setattr(tree_optimize, "ask_model", fake_ask)
    node = {"title": "T", "start_index": 1, "end_index": 3, "node_id": "n1"}
    out = asyncio.run(tree_optimize.propose_children(
        node, ["page one", "page two"], SimpleNamespace(model="m")))
    assert out == []
    assert "<page_2>" in seen["prompt"] and "<page_3>" not in seen["prompt"]

    seen.clear()
    node = {"title": "T", "start_index": 3, "end_index": 4, "node_id": "n2"}
    out = asyncio.run(tree_optimize.propose_children(
        node, ["page one", "page two"], SimpleNamespace(model="m")))
    assert out == [] and "prompt" not in seen  # fully beyond: no model call


def test_propose_children_keeps_non_latin_headings(monkeypatch):
    """Headings in any script are told apart and checked against their page,
    where a Han heading may be printed letter-spaced or spaced off its digits;
    spacing beside Han never tells two headings apart."""
    import asyncio
    from types import SimpleNamespace
    import pageindex.tree_optimize as tree_optimize

    async def fake_ask(model, prompt):
        return {"subsections": [{"title": "第一节 范围", "page": 1},
                                {"title": "第二节 定义", "page": 2},
                                {"title": "第三节 附则", "page": 2},
                                {"title": "1、2019年度", "page": 2},
                                {"title": "1.1 Overview", "page": 2}]}

    monkeypatch.setattr(tree_optimize, "ask_model", fake_ask)
    pages = ["第一章 总则\n第一节 范围\n本办法适用于",
             "第 二 节  定 义\n本办法所称\n1、2019 年度\nSection 11 Overview"]
    both = ["第一节 范围", "第二节 定义"]
    for title, kept in (("第一章 总则", both + ["1、2019年度"]),
                        ("Chapter 1", both + ["1、2019年度"]),
                        ("1、2019 年度", both)):
        node = {"title": title, "start_index": 1, "end_index": 2, "node_id": "n1"}
        out = asyncio.run(tree_optimize.propose_children(
            node, pages, SimpleNamespace(model="m")))
        assert [c["title"] for c in out] == kept
    assert tree_optimize.same_heading("1 总则", "总则")
    assert tree_optimize.same_heading("⑥药物工艺", "⑥ 药物工艺")
    assert not tree_optimize.same_heading("第一章 总则", "第二章 总则")
    assert not tree_optimize.same_heading("1", "2")


def _page_text(tmp_path, lines):
    from conftest import build_pdf
    from pageindex.flash.main import extract_toc

    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(build_pdf([lines]))
    return extract_toc(str(pdf))["page_texts"][0]


def test_years_down_the_side_of_a_table_are_no_line_numbers(tmp_path, either_read):
    prose = [(20, 740 - 14 * n, 10, f"Sentence {n} of the note on the leases of the company and its terms.") for n in range(20)]
    table = [line for n in range(5) for line in ((20, 440 - 14 * n, 10, str(2024 + n)), (400, 440 - 14 * n, 10, f"{9 - n},943"))]
    text = _page_text(tmp_path, prose + table)
    assert all(str(year) in text for year in range(2024, 2029))


def test_line_numbers_are_left_out(tmp_path, either_read):
    text = _page_text(tmp_path, [line for n in range(25) for line in (
        (20, 740 - 24 * n, 10, str(n + 1)), (72, 740 - 24 * n, 10, "The witness was sworn and then testified as follows."))])
    assert "witness" in text and not any(char.isdigit() for char in text)


def _worker_methods():
    import multiprocessing
    import sys

    return [m for m in multiprocessing.get_all_start_methods()
            if m != "fork" or sys.platform == "linux"]


class _RefusedContext:
    """A start method whose workers cannot start."""

    def __init__(self, error):
        self.error = error

    def Pipe(self):
        import multiprocessing

        return multiprocessing.Pipe()

    def set_forkserver_preload(self, names):
        pass

    def Process(self, **kwargs):
        raise self.error


def test_bootstrap_reimport_is_not_swallowed(monkeypatch):
    # An unguarded caller script re-imported by a spawn worker must die loudly,
    # not fall back to a silent full sequential rerun in every worker.
    import multiprocessing
    import sys

    from pageindex.flash import parser_pdfium_parallel as mod

    monkeypatch.setattr(mod, "_server_loaded", {})
    cur = multiprocessing.current_process()

    monkeypatch.setattr(cur, "_inheriting", True, raising=False)
    with pytest.raises(RuntimeError):
        mod.build_pages(str(PDF), workers=2, min_pages=1)
    assert hasattr(sys.modules["__main__"], "__file__")  # window restored on error

    monkeypatch.delattr(cur, "_inheriting")
    gather, calls = mod._gather, []

    def fails_after_the_workers_start(conns, counts):
        calls.append(counts)
        if len(calls) > 1:
            raise RuntimeError("a worker failed")
        return gather(conns, counts)

    monkeypatch.setattr(mod, "_gather", fails_after_the_workers_start)
    pages, _ = mod.build_pages(str(PDF), workers=2, min_pages=1)
    assert len(pages) > 0 and len(calls) == 2  # normal failures still fall back sequentially


def test_workers_that_cannot_start_fall_back_sequential(monkeypatch):
    """Restricted environments refuse new processes: sequential, except in a bootstrapping spawn child."""
    import multiprocessing

    from pageindex.flash import parser_pdfium_parallel as mod

    monkeypatch.setattr(mod, "_server_loaded", {})
    monkeypatch.setattr(mod.multiprocessing, "get_context",
                        lambda method: _RefusedContext(OSError("Function not implemented")))
    pages, _ = mod.build_pages(str(PDF), workers=2, min_pages=1)
    assert len(pages) > 0

    cur = multiprocessing.current_process()
    monkeypatch.setattr(cur, "_inheriting", True, raising=False)
    with pytest.raises(OSError):
        mod.build_pages(str(PDF), workers=2, min_pages=1)


def test_a_stream_can_be_indexed_again():
    """One page is always read without workers, which used to leave the stream at its end."""
    from io import BytesIO

    from conftest import build_pdf
    from pageindex.flash import page_index_flash

    stream = BytesIO(build_pdf(["Hello"]))
    first = page_index_flash(stream, summary=False, optimize=False)
    assert page_index_flash(stream, summary=False, optimize=False) == first


def test_unusable_fork_server_falls_back_to_spawned_workers(monkeypatch):
    """A fork server started by a parent process fails in its forked child."""
    import multiprocessing
    import os

    from pageindex.flash import parser_pdfium_parallel as mod

    real = multiprocessing.get_context
    monkeypatch.setattr(mod, "_server_loaded", {})
    monkeypatch.setattr(mod, "_start_methods", lambda: [("forkserver", 1), ("spawn", 1)])
    monkeypatch.setattr(mod, "_sequential", lambda doc_handle: pytest.fail("ran in one process"))
    monkeypatch.setattr(mod.multiprocessing, "get_context", lambda method: (
        _RefusedContext(ChildProcessError(10, "No child processes"))
        if method == "forkserver" else real(method)))
    pages, _ = mod.build_pages(str(PDF), workers=2)
    assert len(pages) == 12
    assert mod._server_loaded == {os.getpid(): False}


@pytest.mark.skipif("forkserver" not in __import__("multiprocessing").get_all_start_methods(),
                    reason="no fork server on this platform")
def test_workers_of_another_copy_of_the_package_are_not_used(monkeypatch):
    """Before Python 3.13 a fork server imports its preload on its own sys.path."""
    import os

    from pageindex.flash import parser_pdfium_parallel as mod

    monkeypatch.setattr(mod, "_server_loaded", {})
    monkeypatch.setattr(mod, "_start_methods", lambda: [("forkserver", 1)])
    monkeypatch.setattr(mod, "__file__", "/another/copy/parser_pdfium_parallel.py")
    pages, _ = mod.build_pages(str(PDF), workers=2)
    assert len(pages) == 12
    assert mod._server_loaded == {os.getpid(): False}


def test_start_methods_by_what_the_workers_cost(monkeypatch):
    import multiprocessing
    import os

    from pageindex.flash import parser_pdfium_parallel as mod

    monkeypatch.setattr(mod, "_server_loaded", {})
    monkeypatch.setattr(mod.multiprocessing, "get_all_start_methods",
                        lambda: ["fork", "spawn", "forkserver"])
    monkeypatch.setattr(mod.sys, "platform", "linux")
    monkeypatch.setattr(mod, "_one_thread", lambda: True)
    assert mod._start_methods() == [("fork", 5)]

    monkeypatch.setattr(mod, "_one_thread", lambda: False)
    assert mod._start_methods() == [("forkserver", 24), ("spawn", 64)]
    mod._server_loaded[os.getpid()] = True
    assert mod._start_methods() == [("forkserver", 5), ("spawn", 64)]
    mod._server_loaded[os.getpid()] = False
    assert mod._start_methods() == [("spawn", 64)]

    monkeypatch.setattr(mod, "_one_thread", lambda: True)
    monkeypatch.setattr(mod.sys, "platform", "darwin")
    assert mod._start_methods() == [("spawn", 64)]
    monkeypatch.setattr(mod.multiprocessing, "get_all_start_methods", lambda: ["spawn"])
    mod._server_loaded.clear()
    assert mod._start_methods() == [("spawn", 64)]

    monkeypatch.setattr(mod.sys, "platform", "linux")
    monkeypatch.setattr(mod.multiprocessing, "get_all_start_methods",
                        lambda: ["fork", "spawn", "forkserver"])
    monkeypatch.setattr(multiprocessing.current_process(), "_inheriting", True, raising=False)
    assert mod._start_methods() == [("spawn", 64)]


V1 = "/sys/fs/cgroup/cpu/cpu.cfs_quota_us", "/sys/fs/cgroup/cpu/cpu.cfs_period_us"


@pytest.mark.parametrize("files, cpus", [
    ({"/sys/fs/cgroup/cpu.max": "100000 100000\n"}, 1),
    ({"/sys/fs/cgroup/cpu.max": "250000 100000\n"}, 2),
    ({"/sys/fs/cgroup/cpu.max": "max 100000\n"}, 8),
    (dict(zip(V1, ["50000\n", "100000\n"])), 1),
    (dict(zip(V1, ["-1\n", "100000\n"])), 8),
    ({}, 8),
])
def test_workers_fit_the_container_cpu_limit(files, cpus, monkeypatch):
    import io

    from pageindex.flash import parser_pdfium_parallel as mod

    def read(path, *args, **kwargs):
        if path not in files:
            raise FileNotFoundError(path)
        return io.StringIO(files[path])

    monkeypatch.setattr(mod, "open", read, raising=False)
    monkeypatch.setattr(mod.os, "sched_getaffinity", lambda pid: set(range(8)), raising=False)
    assert mod._usable_cpus() == cpus


def test_one_usable_cpu_starts_no_workers(monkeypatch):
    from pageindex.flash import parser_pdfium_parallel as mod

    monkeypatch.setattr(mod, "_usable_cpus", lambda: 1)
    monkeypatch.setattr(mod, "_pooled", lambda *args: pytest.fail("started workers"))
    pages, _ = mod.build_pages(str(PDF), min_pages=1)
    assert len(pages) == 12


def test_windows_starts_no_more_workers_than_it_can_wait_on(monkeypatch):
    from pageindex.flash import parser_pdfium_parallel as mod

    started = []

    def pooled(method, src, n_pages, w, coarse):
        started.append(w)
        raise mod._NoWorkers

    monkeypatch.setattr(mod, "_usable_cpus", lambda: 96)
    monkeypatch.setattr(mod, "_start_methods", lambda: [("spawn", 1)])
    monkeypatch.setattr(mod, "_pooled", pooled)
    monkeypatch.setattr(mod, "_sequential", lambda doc_handle: ([], None))
    for platform in ("win32", "linux"):
        monkeypatch.setattr(mod.sys, "platform", platform)
        mod.build_pages(str(PDF.parent / "2023-annual-report.pdf"))
    assert started == [61, 96]


@pytest.mark.skipif(__import__("sys").platform != "linux", reason="workers are forked on Linux only")
@pytest.mark.parametrize("collecting", [True, False])
def test_forked_workers_leave_the_shared_memory_unwritten(collecting, tmp_path, monkeypatch):
    import gc
    import multiprocessing.context
    import os

    from pageindex.flash import parser_pdfium_parallel as mod

    start, work, at_start = multiprocessing.context.ForkProcess.start, mod._work, []

    def start_watched(self):
        at_start.append(gc.isenabled())
        start(self)

    def work_watched(*args):
        work(*args)
        (tmp_path / str(os.getpid())).write_text(f"{gc.get_freeze_count()} {gc.isenabled()}")

    monkeypatch.setattr(multiprocessing.context.ForkProcess, "start", start_watched)
    monkeypatch.setattr(mod, "_work", work_watched)
    monkeypatch.setattr(mod, "_start_methods", lambda: [("fork", 1)])
    frozen = gc.get_freeze_count()
    if not collecting:
        gc.disable()
    try:
        pages, _ = mod.build_pages(str(PDF), workers=2)
        assert gc.isenabled() == collecting and gc.get_freeze_count() == frozen
    finally:
        gc.enable()
    assert len(pages) == 12 and at_start == [False, False]
    workers = [p.read_text().split() for p in tmp_path.iterdir()]
    assert len(workers) == 2 and all(int(n) == frozen and on == "False" for n, on in workers)


def test_no_garbage_collection_while_a_document_is_outlined(monkeypatch):
    import gc

    from pageindex.flash import main as mod

    build, during = mod.build_pages, []
    monkeypatch.setattr(mod, "build_pages", lambda *a, **k: during.append(gc.isenabled()) or build(*a, **k))
    mod.extract_toc(str(PDF))
    assert during == [False] and gc.isenabled()


def test_rust_switch_hands_the_pdf_to_pageindex_lite(monkeypatch):
    import io
    import sys
    import types

    from pageindex.flash import main as mod

    seen = []

    def extract_toc(pdf, name="document.pdf", threads=0):
        seen.append((pdf, name, threads))
        return {"structure": [], "page_texts": [""], "toc_source": "detected"}

    monkeypatch.setitem(sys.modules, "pageindex_lite", types.SimpleNamespace(extract_toc=extract_toc))
    monkeypatch.setattr(mod, "_detect", lambda *a: pytest.fail("the Python pipeline ran"))
    monkeypatch.setenv("PAGEINDEX_FLASH_RUST", "1")
    data = PDF.read_bytes()
    assert mod.extract_toc(str(PDF))["toc_source"] == "detected"
    mod.extract_toc(io.BytesIO(data), use_embedded_toc=False)
    mod.extract_toc(str(PDF), workers=2)
    mod.extract_toc(io.BytesIO(data), workers=0, use_embedded_toc=False)
    assert seen == [(data, PDF.name, 0), (data, "document.pdf", 0), (data, PDF.name, 2), (data, "document.pdf", 1)]


def test_a_running_title_is_listed_once_and_so_is_a_title_a_page_has_twice():
    from pageindex.flash.main import _without_repeats

    def entry(title, start, end):
        return {"title": title, "node_id": "", "start_index": start, "end_index": end}

    kept = _without_repeats([
        entry("Acme Inc.", 1, 1), entry("Overview", 1, 2), entry("ACME INC.", 2, 2), entry("Rates", 2, 3),
        entry("Rates", 2, 3), entry("Acme Inc.", 3, 4), entry("Risks", 4, 5), entry("Rates", 5, 6),
        entry("Notes", 6, 6), entry("Notes", 7, 9)])
    assert [(node["title"], node["start_index"], node["end_index"], node["node_id"]) for node in kept] == [
        ("Acme Inc.", 1, 1, "0000"), ("Overview", 1, 2, "0001"), ("Rates", 2, 4, "0002"), ("Risks", 4, 5, "0003"),
        ("Rates", 5, 6, "0004"), ("Notes", 6, 6, "0005"), ("Notes", 7, 9, "0006")]
    assert _without_repeats([]) == []


def test_rust_switch_without_pageindex_lite_is_an_error(monkeypatch):
    import sys

    from pageindex.flash.main import extract_toc

    monkeypatch.setitem(sys.modules, "pageindex_lite", None)
    monkeypatch.setenv("PAGEINDEX_FLASH_RUST", "1")
    with pytest.raises(ImportError):
        extract_toc(str(PDF))


def test_lite_takes_farser_at_the_head_of_its_develop_branch():
    lite = Path(__file__).parent.parent / "lite"
    assert 'Farser", branch = "develop"' in (lite / "reader" / "Cargo.toml").read_text()
    # A lock file naming farser would hold every build to that commit.
    for lock in ("reader", "python"):
        assert 'name = "farser"' not in (lite / lock / "Cargo.lock").read_text()


def test_rust_outline_is_the_python_one(tmp_path, monkeypatch):
    pytest.importorskip("pageindex_lite")
    from pageindex.flash.main import extract_toc

    titles = ["Market Overview", "Search Engines", "Vector Search", "Customers"]
    pdf = tmp_path / "report.pdf"
    pdf.write_bytes(_layout_pdf([("Annual Report", _body("cover")), *[(title, _body(title.lower())) for title in titles]]))
    python = extract_toc(str(pdf))
    monkeypatch.setenv("PAGEINDEX_FLASH_RUST", "1")
    rust = extract_toc(str(pdf))
    assert [node["title"] for node in python["structure"]] == titles
    assert rust == python


def test_tokens_a_worker_packs_are_built_back_the_same():
    from pageindex.flash.parser_pdfium_parallel import build_pages
    from pageindex.flash.tokens.tokenizer import pack_tokens, tokenize_block

    def told(block):
        return [(token.type, token.str, token.boundary_slot, token.primary_slot, token.secondary_slot,
                 [(id(anchor.line), id(anchor.anchor_span), anchor.start_offset, anchor.primary_slot)
                  for anchor in token.anchor_ranges])
                for token in tokenize_block(block).primary_slot]

    pages, _ = build_pages(str(PDF), workers=1)
    blocks = [block for page in pages for block in page.blocks]
    cut = [told(block) for block in blocks]
    for block in blocks:
        pack_tokens(block)
    assert all(type(block.tokens_cache) is list for block in blocks)
    assert [told(block) for block in blocks] == cut and any(cut)


@pytest.mark.parametrize("method", _worker_methods())
def test_workers_give_the_sequential_result(method, monkeypatch, either_read):
    from pageindex.flash import parser_pdfium_parallel as mod
    from pageindex.flash.main import extract_toc
    from pageindex.flash.stats import DocStats

    sequential = extract_toc(str(PDF), workers=1)
    _, sequential_stats = mod.build_pages(str(PDF), workers=1)

    monkeypatch.setattr(mod, "_server_loaded", {})
    monkeypatch.setattr(mod, "_start_methods", lambda: [(method, 1)])
    monkeypatch.setattr(mod, "_sequential", lambda doc_handle: pytest.fail("ran in one process"))
    assert extract_toc(str(PDF), workers=3) == sequential
    _, stats = mod.build_pages(str(PDF), workers=3)
    for slot in DocStats.__slots__:
        assert getattr(stats, slot) == getattr(sequential_stats, slot)


def test_type3_document_reruns_sequentially(monkeypatch):
    from pageindex.flash import parser_pdfium_parallel as mod

    reruns = []
    sequential = mod._sequential
    monkeypatch.setattr(mod, "_server_loaded", {})
    monkeypatch.setattr(mod, "_sequential", lambda doc_handle: reruns.append(doc_handle) or sequential(doc_handle))
    pages, _ = mod.build_pages(str(PDF.parent / "four-lectures.pdf"), workers=2, min_pages=1)
    assert len(pages) > 0 and len(reruns) == 1


@pytest.mark.skipif("forkserver" not in __import__("multiprocessing").get_all_start_methods(),
                    reason="no fork server on this platform")
@pytest.mark.parametrize("server_started_before, loaded", [(False, True), (True, False)])
def test_fork_server_workers_report_whether_the_package_was_loaded(tmp_path, server_started_before, loaded):
    """A fork server started before the first call has no preload of ours."""
    import os
    import subprocess
    import sys

    script = tmp_path / "server.py"
    script.write_text(
        "import multiprocessing, os\n"
        "if __name__ == '__main__':\n"
        f"    if {server_started_before}:\n"
        "        p = multiprocessing.get_context('forkserver').Process(target=int)\n"
        "        p.start(); p.join()\n"
        "    from pageindex.flash import parser_pdfium_parallel as mod\n"
        "    mod._start_methods = lambda: [('forkserver', 1)]\n"
        f"    mod.build_pages({str(PDF)!r}, workers=2)\n"
        f"    assert mod._server_loaded == {{os.getpid(): {loaded}}}, mod._server_loaded\n"
    )
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).parent.parent)}
    res = subprocess.run([sys.executable, str(script)], capture_output=True, env=env, timeout=120)
    assert res.returncode == 0, res.stderr.decode()


def test_submit_document_refuses_during_bootstrap(tmp_path, monkeypatch):
    import multiprocessing

    from pageindex import PageIndexAPIError, PageIndexLocalClient

    c = PageIndexLocalClient(storage_path=str(tmp_path))
    monkeypatch.setattr(
        multiprocessing.current_process(), "_inheriting", True, raising=False
    )
    with pytest.raises(PageIndexAPIError, match="__main__"):
        c.submit_document("whatever.pdf")


@pytest.mark.parametrize("method", _worker_methods())
def test_unguarded_script_parses_parallel_without_reexecution(tmp_path, method):
    # workers must not re-run an unguarded caller script: one completion,
    # no dead-worker noise (dying workers would trip the sequential fallback).
    import os
    import subprocess
    import sys

    marker = tmp_path / "runs.txt"
    script = tmp_path / "unguarded.py"
    script.write_text(
        "from pageindex.flash import parser_pdfium_parallel as mod\n"
        f"mod._start_methods = lambda: [({method!r}, 1)]\n"
        "mod._sequential = None\n"
        f"pages, _ = mod.build_pages({str(PDF)!r}, workers=2)\n"
        "assert len(pages) == 12\n"
        f"open({str(marker)!r}, 'a').write('ran\\n')\n"
    )
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).parent.parent)}
    res = subprocess.run(
        [sys.executable, str(script)], capture_output=True, env=env, timeout=120
    )
    assert res.returncode == 0, res.stderr.decode()
    assert marker.read_text() == "ran\n"
    assert b"Traceback" not in res.stderr


def test_optimize_wins_over_deprecated_optimize_expand(tmp_path, monkeypatch):
    """Explicit optimize= beats optimize_expand; legacy True still honors it."""
    from conftest import build_pdf
    from pageindex.flash import page_index_flash
    import litellm  # noqa: F401 — first import may load a .env; delenv after it
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("CHATGPT_API_KEY", raising=False)

    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(build_pdf(["1 Introduction", "Body text"]))
    # explicit "merge" wins even when the deprecated flag says expand
    with pytest.warns(DeprecationWarning):
        result = page_index_flash(str(pdf), summary=False,
                                  optimize="merge", optimize_expand=True)
    assert "structure" in result
    with pytest.warns(DeprecationWarning):
        result = page_index_flash(str(pdf), summary=False,
                                  optimize=True, optimize_expand=False)
    assert "structure" in result
    # optimize=None means unset ("full"), not off
    from pageindex.flash import api as flash_api
    seen = {}

    def fake_optimize(structure, pages, do_expand, model, concurrency=None, summary_words=0):
        seen["do_expand"] = do_expand
        return {"merges": 0}

    monkeypatch.setattr(flash_api, "_optimize", fake_optimize)
    monkeypatch.setattr(flash_api, "extract_toc",
                        lambda pdf, use_embedded_toc=True: {
                            "structure": [{"title": "T", "start_index": 1,
                                           "end_index": 1, "nodes": []}],
                            "page_texts": ["body"]})
    page_index_flash(str(pdf), summary=False, optimize=None)
    assert seen["do_expand"] is True


def test_lone_surrogate_from_broken_tounicode_is_replaced(monkeypatch):
    """An unpaired UTF-16 surrogate leaves as U+FFFD, not a str that crashes utf-8 save."""
    import json
    from io import BytesIO

    import pypdfium2 as pdfium
    import pypdfium2.raw as pdfium_c
    from conftest import build_pdf
    from pageindex.flash.parser_pdfium_charlevel.char_extract import (
        _extract_raw_chars)

    orig = pdfium_c.FPDFText_GetUnicode
    monkeypatch.setattr(pdfium_c, "FPDFText_GetUnicode",
                        lambda tp, i: 0xD83D if i == 0 else orig(tp, i))
    pdf = pdfium.PdfDocument(BytesIO(build_pdf(["Hello broken cmap"])))
    page = pdf[0]
    # hold the textpage: GC finalizes an unreferenced one mid-extraction,
    # closing the handle so every per-char call reads back 0
    text_page = page.get_textpage()
    raw_chars, _objects = _extract_raw_chars(page, text_page.raw)
    text = "".join(char["ch"] for char in raw_chars)
    assert "\ud83d" not in text
    assert text.startswith("�ello")
    json.dumps(text)  # the save-time crash this guards against


def test_lone_surrogate_targets_never_patched_into_chars():
    """A surrogate-band code with no cmap entry (chr fallback) must not patch a lone surrogate back in."""
    from pageindex.flash.parser_pdfium_charlevel.unicode_apply import (
        _apply_font_unicode)

    char = {"i": 0, "ch": "X", "is_gen": False}
    show_codes = [(7, (0xD8, 0x3D), 100.0)]
    map_cache = {7: (2, {})}  # Identity map, no ToUnicode: target = chr(0xD83D)

    _apply_font_unicode([char], [], show_codes, None, map_cache)

    assert char["ch"] == "�"


def test_lone_surrogate_from_single_byte_map_is_replaced():
    """The single-byte branch scrubs mapped lone surrogates like the
    two-byte branch does."""
    from pageindex.flash.parser_pdfium_charlevel.unicode_apply import (
        _apply_font_unicode)

    char = {"i": 0, "ch": "X", "is_gen": False}
    show_codes = [(7, (0x41,), 100.0)]
    map_cache = {7: (1, {0x41: "\ud83d"})}

    _apply_font_unicode([char], [], show_codes, None, map_cache)

    assert char["ch"] == "�"


def test_anonymous_main_overlapping_windows_restore(monkeypatch):
    """The last window out must restore the true originals, not a mid-window snapshot."""
    import sys
    import threading

    from pageindex.flash.parser_pdfium_parallel import _anonymous_main

    main = sys.modules["__main__"]
    spec = object()
    monkeypatch.setattr(main, "__file__", "sentinel-file", raising=False)
    monkeypatch.setattr(main, "__spec__", spec, raising=False)
    a_in, b_in, a_out = (threading.Event() for _ in range(3))
    errors = []

    def first():
        try:
            with _anonymous_main():
                a_in.set()
                assert b_in.wait(5)
            a_out.set()
        except BaseException as exc:  # in-thread failures only warn in pytest
            errors.append(exc)

    def second():
        try:
            assert a_in.wait(5)
            with _anonymous_main():
                b_in.set()
                assert a_out.wait(5)
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=first), threading.Thread(target=second)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)
    assert not errors
    assert main.__spec__ is spec
    assert main.__file__ == "sentinel-file"


def test_optimize_full_skips_expand_without_page_texts(tmp_path, monkeypatch):
    """A bookmark-only extraction (no page_texts) skips expand; merge still runs."""
    from conftest import build_pdf
    from pageindex.flash import api as flash_api

    monkeypatch.setenv("OPENAI_API_KEY", "k")
    calls = {}

    def fake_optimize(structure, pages, do_expand, model, concurrency=None, summary_words=0):
        calls["pages"] = pages
        calls["do_expand"] = do_expand
        return {"merges": 0}

    monkeypatch.setattr(flash_api, "_optimize", fake_optimize)
    monkeypatch.setattr(flash_api, "extract_toc",
                        lambda pdf, use_embedded_toc=True: {
                            "structure": [{"title": "T", "start_index": 1,
                                           "end_index": 1, "nodes": []}]})
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(build_pdf(["x"]))
    result = flash_api.page_index_flash(str(pdf), summary=False)
    assert calls == {"pages": [], "do_expand": False}
    assert result["optimize"] == {"merges": 0}


def test_optimize_full_skips_expand_on_textless_pages(tmp_path, monkeypatch):
    """Scanned PDFs yield page_texts of empty strings; expand still skips —
    proposals against empty text are all rejected, so the calls are waste."""
    from conftest import build_pdf
    from pageindex.flash import api as flash_api

    monkeypatch.setenv("OPENAI_API_KEY", "k")
    calls = {}

    def fake_optimize(structure, pages, do_expand, model, concurrency=None, summary_words=0):
        calls["do_expand"] = do_expand
        return {"merges": 0}

    monkeypatch.setattr(flash_api, "_optimize", fake_optimize)
    monkeypatch.setattr(flash_api, "extract_toc",
                        lambda pdf, use_embedded_toc=True: {
                            "structure": [{"title": "T", "start_index": 1,
                                           "end_index": 2, "nodes": []}],
                            "page_texts": ["", ""]})
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(build_pdf(["x"]))
    result = flash_api.page_index_flash(str(pdf), summary=False)
    assert calls == {"do_expand": False}
    assert result["optimize"] == {"merges": 0}


def test_optimize_expand_warning_names_the_behavior_change(tmp_path,
                                                           monkeypatch):
    """The deprecation must say the optimize pass now runs, not just that
    the parameter was renamed."""
    from conftest import build_pdf
    from pageindex.flash import api as flash_api

    monkeypatch.setattr(flash_api, "extract_toc",
                        lambda pdf, use_embedded_toc=True: {"structure": []})
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(build_pdf(["x"]))
    with pytest.warns(DeprecationWarning, match="now runs"):
        flash_api.page_index_flash(str(pdf), summary=False,
                                   optimize_expand=False)


# ── run_pageindex.py flash branch (twelfth review) ──

SCRIPT = Path(__file__).resolve().parent.parent / "run_pageindex.py"


def _run_flash_cli(monkeypatch, tmp_path, argv, structure, toc_source=None):
    """Drive run_pageindex.py in-process with a stubbed flash indexer."""
    import runpy
    import sys

    import pageindex.flash

    pdf = tmp_path / "t.pdf"
    pdf.write_bytes(b"%PDF-1.4 stub")
    captured = {}

    def fake_flash(path, **kw):
        captured.update(kw)
        result = {"structure": structure}
        if toc_source:
            result["toc_source"] = toc_source
        return result
    monkeypatch.setattr(pageindex.flash, "page_index_flash", fake_flash)
    monkeypatch.setattr(sys, "argv",
                        ["run_pageindex.py", "--pdf_path", str(pdf), *argv])
    monkeypatch.chdir(tmp_path)
    runpy.run_path(str(SCRIPT), run_name="__main__")
    return captured


def test_flash_cli_summary_model_follows_config_chain(monkeypatch, tmp_path):
    """--model must not outrank a file-supplied summary_model: the flash
    branch resolves through ConfigLoader's chain like the standard and
    markdown branches, and like the --summary-model help promises."""
    import pageindex.utils as U

    cfg = tmp_path / "config.yaml"
    cfg.write_text((Path(U.__file__).parent / "config.yaml").read_text()
                   + "\nsummary_model: yaml-summary\n")
    orig = U.ConfigLoader.__init__
    monkeypatch.setattr(U.ConfigLoader, "__init__",
                        lambda self, default_path=None: orig(self, str(cfg)))
    captured = _run_flash_cli(
        monkeypatch, tmp_path, ["--model", "cli-model"],
        [{"title": "T", "start_index": 1, "end_index": 1}])
    assert captured["summary_model"] == "yaml-summary"
    assert captured["optimize_model"] == "yaml-summary"


@pytest.mark.parametrize("argv, summary, optimize", [
    ([], False, False),
    (["--optimize", "merge"], False, "merge"),
    (["--summary"], True, "full"),
    (["--index-model", "m"], True, "full"),
    (["--summary-max-words", "80"], True, "full"),
    (["--index-model", "m", "--no-summary"], False, "full")])
def test_flash_cli_uses_a_model_only_when_asked(monkeypatch, tmp_path, argv, summary, optimize):
    captured = _run_flash_cli(monkeypatch, tmp_path, argv,
                              [{"title": "T", "start_index": 1, "end_index": 1}])
    assert (captured["summary"], captured["optimize"]) == (summary, optimize)


def test_flash_cli_outline_has_no_levels(monkeypatch, tmp_path):
    """As the local client's: bookmarks that nest give one level."""
    import io
    import json
    import runpy
    import sys

    from PyPDF2 import PdfReader, PdfWriter
    titles = ["Mission", "Fruit", "Pears", "Prices"]
    writer = PdfWriter()
    writer.append_pages_from_reader(PdfReader(io.BytesIO(
        _layout_pdf([(title, _body(title)) for title in titles]))))
    chapter = writer.add_outline_item("Fruit", 1)
    writer.add_outline_item("Pears", 2, parent=chapter)
    writer.add_outline_item("Prices", 3)
    writer.write(str(tmp_path / "t.pdf"))
    monkeypatch.setattr(sys, "argv", ["run_pageindex.py", "--pdf_path", str(tmp_path / "t.pdf")])
    monkeypatch.chdir(tmp_path)
    runpy.run_path(str(SCRIPT), run_name="__main__")
    result = json.loads((tmp_path / "results" / "t_structure.json").read_text())
    assert [node["title"] for node in result["structure"]][-3:] == titles[1:]


def test_flash_cli_rejects_empty_structure(monkeypatch, tmp_path):
    """A PDF flash cannot structure must error like the SDK does, not write
    "structure": [] and exit 0 with a success message."""
    with pytest.raises(ValueError, match='outline="cloud"'):
        _run_flash_cli(monkeypatch, tmp_path, [], [])
    assert not (tmp_path / "results").exists()


def test_flash_cli_rejects_oversized_flat_tree(monkeypatch, tmp_path):
    """The CLI applies the same refusal policy as the local client."""
    from pageindex.flash.api import FLAT_TREE_MAX_NODES

    nodes = [{"title": f"Page {n}", "start_index": n, "end_index": n, "nodes": []}
             for n in range(1, FLAT_TREE_MAX_NODES + 2)]
    with pytest.raises(ValueError, match='no layout structure.*outline="cloud"'):
        _run_flash_cli(monkeypatch, tmp_path, [], nodes, toc_source="pages")
    assert not (tmp_path / "results").exists()


def _layout_pdf(pages, landscape=False, glyph_headings=False):
    """Uncompressed PDF, per page a 20pt heading line (none if empty) then
    11pt body lines: ``pages`` is a list of ``(heading, [body line, ...])``,
    optionally followed by lines printed one under another above the heading,
    in 9pt. A line given as ``("bold", text)`` prints in 11pt Helvetica-Bold,
    and ``("bold", text, rest)`` goes on in regular type. ``glyph_headings``
    draws each heading glyph by glyph in 13pt Courier-Bold instead, as some
    SEC filings do."""
    width, height = (792, 612) if landscape else (595, 842)
    objs = {1: "<</Type/Catalog/Pages 2 0 R>>", 3: "<</Font<</F1 5 0 R/F3 6 0 R>>>>",
            5: "<</Type/Font/Subtype/Type1/BaseFont/Helvetica"
               "/Encoding/WinAnsiEncoding>>",
            6: "<</Type/Font/Subtype/Type1/BaseFont/Helvetica-Bold/Encoding/WinAnsiEncoding>>"}
    if glyph_headings:
        objs[3] = "<</Font<</F1 5 0 R/F2 4 0 R/F3 6 0 R>>>>"
        objs[4] = "<</Type/Font/Subtype/Type1/BaseFont/Courier-Bold/Encoding/WinAnsiEncoding>>"
    kids, nxt = [], 7
    for heading, lines, *above in pages:
        ops = [(9, height - 40 - 12 * n, line) for n, line in enumerate(above)]
        if heading and not glyph_headings:
            ops.append((20, height - 80, heading))
        y = height - 120
        for line in lines:
            ops.append((11, y, line))
            y -= 16
        stream = "".join(f"BT /F3 11 Tf 72 {top} Td ({text[1]}) Tj{''.join(f' /F1 11 Tf ({rest}) Tj' for rest in text[2:])} ET\n"
                         if isinstance(text, tuple)
                         else f"BT /F1 {size} Tf 72 {top} Td ({text}) Tj ET\n"
                         for size, top, text in ops)
        if glyph_headings:
            # Courier advances 0.6 em, so 13pt glyphs sit 7.8pt apart
            stream += "BT /F2 13 Tf " + "".join(
                f"1 0 0 1 {72 + 7.8 * i:.1f} {height - 80} Tm ({char}) Tj "
                for i, char in enumerate(heading)) + "ET\n"
        objs[nxt] = f"<</Length {len(stream)}>>\nstream\n{stream}endstream"
        objs[nxt + 1] = (f"<</Type/Page/MediaBox[0 0 {width} {height}]"
                         f"/Resources 3 0 R/Parent 2 0 R/Contents {nxt} 0 R>>")
        kids.append(nxt + 1)
        nxt += 2
    objs[2] = (f"<</Type/Pages/Count {len(kids)}"
               f"/Kids[{' '.join(f'{k} 0 R' for k in kids)}]>>")
    out, offsets = bytearray(b"%PDF-1.7\n"), {}
    for num in sorted(objs):
        offsets[num] = len(out)
        out += f"{num} 0 obj\n{objs[num]}\nendobj\n".encode("latin-1")
    xref = len(out)
    out += f"xref\n0 {nxt}\n0000000000 65535 f \n".encode()
    for num in range(1, nxt):
        out += (f"{offsets[num]:010d} 00000 n \n" if num in offsets
                else "0000000000 65535 f \n").encode()
    out += (f"trailer\n<</Size {nxt}/Root 1 0 R>>\nstartxref\n{xref}\n"
            "%%EOF\n").encode()
    return bytes(out)


DECK_TITLES = ["Revenue Overview", "Operating Expenses", "Customer Growth",
               "Product Roadmap", "Regional Performance", "Engineering Metrics",
               "Risk Factors", "Outlook and Guidance"]


def _deck_pdf():
    return _layout_pdf(
        [(title, [f"Detail {n} for slide {slide} with a few more words of body text"
                  for n in range(1, 6)]) for slide, title in enumerate(DECK_TITLES, 1)],
        landscape=True)


def test_landscape_deck_is_structured(tmp_path):
    """A text-light landscape deck is an ordinary document: every slide title
    becomes a node."""
    from pageindex.flash.main import extract_toc

    pdf = tmp_path / "deck.pdf"
    pdf.write_bytes(_deck_pdf())
    result = extract_toc(str(pdf))
    # slide 1 is spent on the document title, as on any title page
    assert [node["title"] for node in result["structure"]] == DECK_TITLES[1:]
    assert result["toc_source"] == "detected"


def test_short_document_headings_are_detected(tmp_path):
    """Three pages of heading-plus-a-line are enough for detection."""
    from pageindex.flash.main import extract_toc

    pdf = tmp_path / "memo.pdf"
    pdf.write_bytes(_layout_pdf([("Mission", ["The launch is named Skylark."]),
                                 ("Budget", ["The budget is 420 euros."]),
                                 ("Team", ["The lead is Ada."])]))
    result = extract_toc(str(pdf))
    assert [node["title"] for node in result["structure"]] == ["Budget", "Team"]
    assert result["doc_title"] == "Mission"


@pytest.mark.parametrize("rust", [False, True])
def test_articles_ending_in_references_keep_their_outline(tmp_path, monkeypatch, rust):
    """A journal issue whose articles each end in a References list keeps its
    article outline, though no heading reads "Chapter N"."""
    from pageindex.flash.main import extract_toc

    if rust:
        pytest.importorskip("pageindex_lite")
        monkeypatch.setenv("PAGEINDEX_FLASH_RUST", "1")
    articles = ["Oral Oncolytics", "A New Front Door", "Remote Monitoring"]
    pages = [("Issue Contents", ["Volume 38, number 3 of the journal."])]
    for title in articles:
        pages.append((title, _body(title)))
        pages.append(("", _body(title)[:3] + [("bold", "References")]
                      + [f"{n}. Author A. A paper. J Onc. 2023;{n}:1-9." for n in range(1, 5)]))
    pdf = tmp_path / "issue.pdf"
    pdf.write_bytes(_layout_pdf(pages))
    result = extract_toc(str(pdf))
    assert [node["title"] for node in result["structure"]] == [
        title for article in articles for title in (article, "References")]


def _body(title):
    return [f"Line {n} of the {title.lower()} section with some body text."
            for n in range(1, 6)]


def test_running_contents_link_does_not_hide_headings(tmp_path, monkeypatch):
    """SEC filings print a "Table of Contents" link at the top of pages (here
    only the first half, as some filings do). Over mostly prose pages it is
    a navigation link, so neither a body page nor a table page becomes a
    contents page, while the contents page under it is still found by its
    own title."""
    from pageindex.flash.classification import toc_boilerplate
    from pageindex.flash.main import extract_toc

    flagged = []
    detect = toc_boilerplate.detect_toc_range

    def spy(doc, page, *args):
        toc = detect(doc, page, *args)
        if toc is not None:
            flagged.append(page.page_index)
        return toc
    monkeypatch.setattr(toc_boilerplate, "detect_toc_range", spy)

    linked = ["Mission", "Revenue", "Budget", "Team", "Risks"]
    unlinked = ["Outlook", "Markets", "Partners", "Strategy", "Summary", "Glossary", "Contacts"]
    titles = linked + unlinked
    table = ["Product 2022 2021", "Cards 120 110", "Loans 80 75"]
    pages = [("Annual Report", ["Fiscal year ended December 31, 2022"], "Table of Contents"),
             ("Table of Contents", [f"{title} {page}" for page, title in enumerate(titles, 3)],
              "Table of Contents"),
             *[(title, table if title == "Revenue" else _body(title), "Table of Contents")
               for title in linked],
             *[(title, _body(title)) for title in unlinked]]
    pdf = tmp_path / "filing.pdf"
    pdf.write_bytes(_layout_pdf(pages))
    result = extract_toc(str(pdf))
    assert [node["title"] for node in result["structure"]] == titles
    assert flagged == [2]


def test_running_contents_link_leaves_headings_below_it(tmp_path):
    """Header detection stops at the link: headings printed right under it,
    glyph by glyph, are not read as running headers."""
    from pageindex.flash.main import extract_toc

    titles = ["Sales", "Leases", "Seals", "Lessees", "Assets", "Tassels",
              "Easels", "Teases", "Stales", "Slates", "Steals", "Tales"]
    pages = [("Report", ["Annual report for the year"], "Table of Contents"),
             *[(title, _body(title), "Table of Contents") for title in titles]]
    pdf = tmp_path / "filing.pdf"
    pdf.write_bytes(_layout_pdf(pages, glyph_headings=True))
    result = extract_toc(str(pdf))
    assert [node["title"] for node in result["structure"]] == titles


def test_running_contents_title_still_marks_its_pages(tmp_path):
    """A "Contents" title repeated over the contents pages marks them all,
    one with an introduction among them, so their entries yield no headings."""
    from pageindex.flash.main import extract_toc

    pdf = tmp_path / "handbook.pdf"
    pdf.write_bytes(_layout_pdf([
        ("Handbook", ["A practical guide"]),
        ("Part One", ["Strategy 3", "Planning 5", *_body("Introduction")], "Contents"),
        ("Part Two", ["People 9", "Reward 12"], "Contents"),
        ("Part Three", ["Learning 15", "Wellbeing 18"], "Contents"),
        ("Strategy", _body("Strategy")), ("People", _body("People")),
        ("Learning", _body("Learning"))]))
    result = extract_toc(str(pdf))
    assert [node["title"] for node in result["structure"]] == ["Strategy", "People", "Learning"]


def test_running_contents_links_weigh_body_text(tmp_path, monkeypatch):
    """Contents pages whose entries outweigh a short introduction are not
    prose, so their repeated title is no link even when most of them carry
    a body paragraph."""
    from pageindex.flash.classification import toc_boilerplate
    from pageindex.flash.main import extract_toc

    found = []
    links = toc_boilerplate.running_contents_links

    def spy(doc):
        found.append(links(doc))
        return found[-1]
    monkeypatch.setattr(toc_boilerplate, "running_contents_links", spy)

    def entries(first_page, *titles):
        return [f"{title} {first_page + 2 * n}" for n, title in enumerate(titles)]
    intro = ["This handbook covers how the firm manages people.",
             "It is updated every year by the HR team."]
    pdf = tmp_path / "handbook.pdf"
    pdf.write_bytes(_layout_pdf([
        ("Handbook", ["A practical guide"]),
        ("Part One", [*entries(3, "Strategy", "Planning", "Design", "Jobs", "Culture", "Change"), "",
                      *entries(15, "Roles", "Teams", "Skills", "Talent", "Careers", "Exits"), "",
                      *intro], "Contents"),
        ("Part Two", [*entries(27, "Reward", "Pay", "Benefits", "Bonuses", "Pensions", "Equity"), "",
                      *entries(39, "Grading", "Markets", "Reviews", "Awards", "Leave", "Perks"), "",
                      *intro], "Contents"),
        ("Part Three", entries(51, "Learning", "Wellbeing", "Safety", "Diversity", "Voice", "Ethics"),
         "Contents"),
        ("Strategy", _body("Strategy"))]))
    extract_toc(str(pdf))
    assert found == [set()]


def test_title_printed_again_with_its_opening_is_no_running_header(tmp_path):
    """Two audit reports print the same title and the same opening sentence
    two pages apart: the content repeats, not the page, so the title stays a
    heading instead of being read as a running header."""
    from pageindex.flash.main import extract_toc

    report = "Report of Independent Auditors"
    opening = "To the Shareholders and the Board of Directors of Skylark Inc."
    titles = ["Overview", report, "Balance Sheet", report, "Income Statement", "Cash Flows", "Equity",
              "Notes", "Revenue", "Leases", "Debt", "Taxes", "Segments", "Outlook", "Risks"]
    bodies = {1: [opening, "", *_body("Opinion")], 3: [opening, "", *_body("Controls")]}
    pdf = tmp_path / "filing.pdf"
    pdf.write_bytes(_layout_pdf([("Annual Report", ["Fiscal year ended December 31, 2022"]),
                                 *[(title, bodies.get(n, _body(title))) for n, title in enumerate(titles)]]))
    result = extract_toc(str(pdf))
    assert report in [node["title"] for node in result["structure"]]


def test_heading_each_section_repeats_is_no_running_header(tmp_path):
    """The same subheading at the same place after each section's own larger
    title, sections of four pages, is a heading, not a running header."""
    from pageindex.flash.main import extract_toc

    titles = ["Climate", "Water", "Waste", "Energy", "Safety"]
    pages = [("Sustainability Report", ["For the year ended December 31, 2022"])]
    for title in titles:
        pages += [(title, [("bold", "Governance"), *_body(title)]),
                  *[("", _body(f"{title} part {part}")) for part in (2, 3, 4)]]
    pdf = tmp_path / "report.pdf"
    pdf.write_bytes(_layout_pdf(pages))
    outline = extract_toc(str(pdf))["structure"]
    assert [node["title"] for node in outline] == [name for title in titles for name in (title, "Governance")]


@pytest.mark.parametrize("cover", [["SKYLARK HOLDINGS INC.", "Fiscal year ended December 31, 2022"],
                                   ["Fiscal year ended December 31, 2022",
                                    "SKYLARK HOLDINGS INC. (Exact name of registrant as specified in its charter)"]])
def test_company_name_under_the_contents_link_is_a_running_header(tmp_path, cover):
    """A company name printed under the running "Table of Contents" link on
    most of its pages, the name the cover gives, on a line of its own or
    within one, belongs to that running header, so it is no heading."""
    from pageindex.flash.main import extract_toc

    titles = ["Business", "Risk Factors", "Properties", "Legal Proceedings", "Market", "Selected Data",
              "Discussion", "Market Risk", "Statements", "Controls", "Directors", "Compensation"]
    company = ("bold", "SKYLARK HOLDINGS INC.")
    pdf = tmp_path / "filing.pdf"
    pdf.write_bytes(_layout_pdf([("Annual Report", cover, "Table of Contents"),
                                 *[(title, _body(title), "Table of Contents", company) for title in titles]]))
    result = extract_toc(str(pdf))
    assert [node["title"] for node in result["structure"]] == titles


@pytest.mark.parametrize("cover", [[], ["The footnotes to consolidated financial statements are part of this report."]])
def test_section_title_under_the_contents_link_still_opens_its_section(tmp_path, cover):
    """A section title printed under the running "Table of Contents" link on
    each of its pages, here more than half of them, still opens its section on
    its first page, also when the cover holds its letters but not its words:
    only its later copies belong to the running header."""
    from pageindex.flash.main import extract_toc

    link, notes_title = "Table of Contents", "NOTES TO CONSOLIDATED FINANCIAL STATEMENTS"
    notes = [f"Note {n} - {name}" for n, name in enumerate(["Organization", "Accounting Policies", "Revenue", "Leases",
             "Debt", "Income Taxes", "Equity", "Segments", "Commitments", "Subsequent Events"], 1)]
    pdf = tmp_path / "quarterly.pdf"
    pdf.write_bytes(_layout_pdf([("Quarterly Report", ["For the quarter ended June 30, 2023", *cover], link),
                                 ("Balance Sheets", _body("balance sheets"), link),
                                 ("Statements of Operations", _body("operations"), link),
                                 *[("", [("bold", note), *_body(note)], link, ("bold", notes_title)) for note in notes],
                                 ("Controls and Procedures", _body("controls"), link)]))
    titles = [node["title"] for node in extract_toc(str(pdf))["structure"]]
    assert titles == ["Balance Sheets", "Statements of Operations", notes_title, *notes, "Controls and Procedures"]


@pytest.mark.parametrize("figure", ["", "20.5% Share of restructured debt"])
@pytest.mark.parametrize("mid_page", [False, True])
def test_numbered_headings_continue_past_19(tmp_path, mid_page, figure):
    """Notes numbered 20 and on continue the sequence of the same-style notes
    before them, so they are numbered headings like notes 1 to 19, whether
    the notes open their pages or follow text of the note before. A bold
    figure in note 19 that opens with "20." is no note 20."""
    from pageindex.flash.main import extract_toc

    topics = ["Organization", "Policies", "Revenue", "Leases", "Debt", "Taxes", "Equity", "Segments", "Pensions",
              "Goodwill", "Inventory", "Receivables", "Payables", "Derivatives", "Hedging", "Contingencies",
              "Commitments", "Acquisitions", "Disposals", "Restructuring", "Subsequent Events", "Related Parties"]
    notes = [f"{n}. {topic}" for n, topic in enumerate(topics, 1)]
    pages = [("Annual Report", ["Fiscal year ended December 31, 2022"]), ("Notes to the Financial Statements", [])]
    for start in range(0, len(notes), 3):
        lines = [f"More of the note before, line {k}, with some body text in it to read." for k in (1, 2, 3)] + [""] if mid_page else []
        for note in notes[start:start + 3]:
            topic = note.split(". ", 1)[1].lower()
            lines += [("bold", note), *[f"Line {k} of the note on {topic} with some body text in it." for k in range(1, 4)], ""]
            if figure and note.startswith("19."):
                lines += [("bold", figure), ""]
        pages.append(("", lines))
    pdf = tmp_path / "notes.pdf"
    pdf.write_bytes(_layout_pdf(pages))
    result = extract_toc(str(pdf))
    assert [node["title"] for node in result["structure"]] == notes


def test_numbering_continues_from_a_note_opening_its_page(tmp_path):
    """Note 20 opening its page after a page that holds only note 19, so a
    section opener, still continues the sequence and brings in the notes after
    it."""
    from pageindex.flash.main import extract_toc

    notes = [f"{n}. Topic {n}" for n in range(1, 24)]
    groups = [notes[start:start + 3] for start in range(0, 18, 3)] + [notes[18:19], notes[19:22], notes[22:]]
    pages = [("Annual Report", ["Fiscal year ended December 31, 2022"]), ("Notes to the Financial Statements", []),
             *[("", [line for note in group for line in (
                 ("bold", note), *[f"Line {k} of the note on {note.lower()} with some body text in it." for k in (1, 2, 3)], "")])
               for group in groups]]
    pdf = tmp_path / "notes.pdf"
    pdf.write_bytes(_layout_pdf(pages))
    assert [node["title"] for node in extract_toc(str(pdf))["structure"]] == notes


def test_run_in_clause_numbering_continues_past_19(tmp_path):
    """Clauses numbered 20 and on whose bold title runs into the clause text
    are titled by that title alone, as clauses 1 to 19 are."""
    from pageindex.flash.main import extract_toc

    clauses = [f"{n}. {name}." for n, name in enumerate([
        "DEFINITIONS", "SERVICES", "TERM", "FEES", "PAYMENT", "TAXES", "WARRANTIES", "LIABILITY", "INDEMNITY",
        "INSURANCE", "CONFIDENTIALITY", "DATA", "AUDIT", "PERSONNEL", "SUBCONTRACTING", "TERMINATION", "TRANSITION",
        "FORCE MAJEURE", "GOVERNING LAW", "NOTICES", "ASSIGNMENT", "SEVERABILITY", "ENTIRE AGREEMENT"], 1)]
    text = ["Each party shall comply with this clause. The parties agree that the provisions",
            "of this clause apply to all services under this agreement and to any statement",
            "of work entered into by the parties, unless the parties agree otherwise in writing."]
    pages = [("Master Services Agreement", ["Between Skylark Holdings Inc. and its supplier"]),
             *[("", [line for clause in clauses[start:start + 3] for line in (("bold", clause, " " + text[0]), *text[1:], "")])
               for start in range(0, len(clauses), 3)]]
    pdf = tmp_path / "agreement.pdf"
    pdf.write_bytes(_layout_pdf(pages))
    assert [node["title"] for node in extract_toc(str(pdf))["structure"]] == clauses


def test_lone_19_pulls_in_no_20(tmp_path):
    """Numbering continues past 19 only from a 19 that follows its 18 in the
    outline: a lone 19, like the lower half of a year printed over two lines
    on a timeline, pulls in no 20."""
    from pageindex.flash.main import extract_toc

    timeline = ["", ("bold", "19 Online GPU search"), *_body("GPU search"), "", ("bold", "20 Streaming index"), *_body("streaming")]
    # Numbered appendix entries make the lone 19 a numbered heading
    appendix = [line for entry in ("1 Methods", "2 Data", "3 Glossary") for line in (("bold", entry), *_body(entry), "")]
    pdf = tmp_path / "report.pdf"
    pdf.write_bytes(_layout_pdf([("Product Report", ["Prepared for the board, October 2022"]),
                                 ("Market Overview", _body("market")), ("Search Engines", _body("search engines")),
                                 ("Vector Search", _body("vector search") + timeline), ("Customers", _body("customers")),
                                 ("Appendix", appendix)]))
    titles = [node["title"] for node in extract_toc(str(pdf))["structure"]]
    assert titles[titles.index("Vector Search") + 1:titles.index("Customers")] == ["19 Online GPU search"]


def test_numbering_continues_only_up_to_the_next_section(tmp_path):
    """Notes that end at 19 pull in no "20." from a later section: the next
    number continues the sequence only before the section opening after it."""
    from pageindex.flash.main import extract_toc

    topics = ["Organization", "Policies", "Revenue", "Leases", "Debt", "Taxes", "Equity", "Segments", "Pensions",
              "Goodwill", "Inventory", "Receivables", "Payables", "Derivatives", "Hedging", "Contingencies",
              "Commitments", "Acquisitions", "Disposals"]
    notes = [f"{n}. {topic}" for n, topic in enumerate(topics, 1)]
    pages = [("Annual Report", ["Fiscal year ended December 31, 2022"]), ("Notes to the Financial Statements", [])]
    for start in range(0, len(notes), 3):
        pages.append(("", [line for note in notes[start:start + 3] for line in (
            ("bold", note), *[f"Line {k} of the note on {note.lower()} with some body text in it." for k in (1, 2, 3)], "")]))
    exhibits = [("bold", "20. Form of Indemnification Agreement"), *_body("exhibit"), "",
                ("bold", "21. Subsidiaries of the Registrant"), *_body("subsidiaries")]
    pdf = tmp_path / "notes.pdf"
    pdf.write_bytes(_layout_pdf([*pages, ("Exhibits", exhibits)]))
    assert [node["title"] for node in extract_toc(str(pdf))["structure"]] == [*notes, "Exhibits"]


def test_slide_built_up_step_by_step_is_one_section(tmp_path):
    """A slide built up over pages repeats the page before and adds to it: a
    heading it repeats continues its section, so each heading is one entry, on
    the page it first appears."""
    from pageindex.flash.main import extract_toc

    pre = [("bold", "Preprocessing Stage"), "\x95 Parse the document into pages and sections.",
           "\x95 Build a tree of the sections with summaries.", ""]
    query = [("bold", "Query Stage"), "\x95 Read the tree and pick the sections to open."]
    more = ["\x95 Answer from the opened sections with citations."]
    slides = ["Revenue Overview", "Operating Expenses", "Customer Growth", "Regional Performance",
              "Engineering Metrics", "Risk Factors", "Outlook and Guidance", "Hiring Plan"]
    pdf = tmp_path / "deck.pdf"
    pdf.write_bytes(_layout_pdf([("Company Update", ["Quarterly review for the board"]),
                                 ("How Search Works", pre), ("How Search Works", pre + query),
                                 ("How Search Works", pre + query + more),
                                 *[(title, [f"Detail {n} for {title.lower()} with a few more words of body text"
                                            for n in range(1, 6)]) for title in slides]], landscape=True))
    structure = extract_toc(str(pdf))["structure"]
    assert [(node["title"], node["start_index"]) for node in structure] == [
        ("How Search Works", 2), ("Preprocessing Stage", 2), ("Query Stage", 3),
        *[(title, page) for page, title in enumerate(slides, 5)]]


def test_body_paragraph_repeated_on_a_built_up_page_is_no_new_body_text(tmp_path, monkeypatch):
    """A slide built up from the page before brings no new body text: the body
    paragraph it repeats does not mark it as a page with body text, which the
    title of the slide after it is checked against."""
    import pageindex.flash.main as main_module

    flags = []
    detect = main_module.detect_title

    def spy(doc):
        flags.append([bool(page.state_slot) for page in doc.primary_slot])
        return detect(doc)
    monkeypatch.setattr(main_module, "detect_title", spy)

    step = _body("search pipeline")
    pdf = tmp_path / "deck.pdf"
    pdf.write_bytes(_layout_pdf([("Search Pipeline", step), ("Search Pipeline", step + ["", "\x95 Answer with citations."]),
                                 ("Results", _body("results"))], landscape=True))
    main_module.extract_toc(str(pdf))
    assert flags == [[True, False, True]]


def test_title_printed_again_on_the_next_slides_continues_its_section(tmp_path, monkeypatch):
    """A slide title printed again with its opening on the next slides is one
    section going on: each copy points at the copy on the page before it, as
    on a slide built up step by step, so a copy that reaches assembly opens no
    section. Here the copies are also section openers' nearby duplicates, so
    the series stays one node either way; the links are what this pins."""
    import pageindex.flash.main as main_module

    links = []
    detect = main_module.detect_title

    def spy(doc):
        page_of = {id(block): page.page_index for page in doc.primary_slot for block in page.output_slot}
        links.extend((page_of[id(block)], page_of[id(block.repeat_of)])
                     for page in doc.primary_slot for block in page.output_slot if block.repeat_of is not None)
        return detect(doc)
    monkeypatch.setattr(main_module, "detect_title", spy)

    opening = _body("relational paradigm")
    series = [("Why Relational Databases Last", opening + ["", f"\x95 Point {n} about {topic}."])
              for n, topic in enumerate(["algebra", "independence", "optimizers"], 1)]
    slides = [(title, _body(title)) for title in ["Revenue Overview", "Operating Expenses", "Customer Growth",
              "Regional Performance", "Engineering Metrics", "Risk Factors", "Outlook and Guidance", "Hiring Plan",
              "Product Roadmap", "Market Share", "Partnerships", "Security Review", "Board Questions", "Next Steps"]]
    pdf = tmp_path / "deck.pdf"
    pdf.write_bytes(_layout_pdf([("Company Update", ["Quarterly review for the board"]), *slides[:4], *series, *slides[4:]],
                                landscape=True))
    structure = main_module.extract_toc(str(pdf))["structure"]
    assert links == [(7, 6), (8, 7)]
    series_node = next(node for node in structure if node["title"] == "Why Relational Databases Last")
    assert (series_node["start_index"], series_node["end_index"], series_node.get("nodes", [])) == (6, 8, [])


def test_bookmark_title_printed_a_page_after_its_target_is_no_child():
    """A bookmark can target the page before its title is printed: a detected
    heading with exactly the bookmark's title on the next page is the
    bookmark's own heading, not a child of it, while another title there
    stays a child, and so does one that only ends with the bookmark's title
    (that looser match counts on the bookmark's own page only)."""
    from pageindex.flash.embedded_toc import merge_bookmark_tree

    entries = [{"title": "Overview", "level": 1, "page": 1}, {"title": "Declarations", "level": 1, "page": 5},
               {"title": "Appendix", "level": 1, "page": 9}]
    detected = [{"title": "Declarations", "start_index": 6, "end_index": 8, "nodes": []},
                {"title": "Signatures", "start_index": 7, "end_index": 8, "nodes": []},
                {"title": "A. Appendix", "start_index": 10, "end_index": 10, "nodes": []}]
    tree = {node["title"]: node for node in merge_bookmark_tree(detected, entries, 10)}
    assert [child["title"] for child in tree["Declarations"]["nodes"]] == ["Signatures"]
    assert [child["title"] for child in tree["Appendix"]["nodes"]] == ["A. Appendix"]


def test_toc_source_is_always_present(tmp_path):
    """The pure-detected path (no bookmark pass) labels its result too, so
    callers can rely on the key."""
    from pageindex.flash import page_index_flash

    pdf = tmp_path / "memo.pdf"
    pdf.write_bytes(_layout_pdf([("Mission", ["The launch is named Skylark."]),
                                 ("Budget", ["The budget is 420 euros."]),
                                 ("Team", ["The lead is Ada."])]))
    result = page_index_flash(str(pdf), summary=False, optimize=False,
                              use_embedded_toc=False)
    assert result["toc_source"] == "detected"
    assert [node["title"] for node in result["structure"]] == [
        "Preface", "Budget", "Team"]


def test_intros_false_gives_a_parent_no_intro_child():
    from pageindex.flash import page_index_flash
    from pageindex.tree_optimize import flatten

    pdf = Path(__file__).parent.parent / "examples" / "documents" / "attention-residuals.pdf"

    def nodes(**asked):
        tree = page_index_flash(pdf, summary=False, optimize=False, **asked)
        return [node for node, _ in flatten(tree["structure"])]

    titles = [node["title"] for node in nodes()]
    assert "Infrastructure Design (intro)" in titles
    bare = nodes(intros=False)
    assert [node["title"] for node in bare] == [
        title for title in titles if not title.endswith("(intro)")]
    assert all("node_id" in node for node in bare)


def test_no_hierarchy_falls_back_to_page_nodes(tmp_path):
    """Two pages leave one heading after the title claims the other; with no
    hierarchy to infer, the pages themselves are the tree, labelled as such."""
    from pageindex.flash import page_index_flash

    pdf = tmp_path / "two.pdf"
    pdf.write_bytes(_layout_pdf([("Mission", ["The launch is named Skylark."]),
                                 ("Budget", ["The budget is 420 euros."])]))
    result = page_index_flash(str(pdf), summary=False, optimize=False)
    assert result["toc_source"] == "pages"
    assert result["structure"] == [
        {"title": "Page 1", "node_id": "0000", "start_index": 1, "end_index": 1},
        {"title": "Page 2", "node_id": "0001", "start_index": 2, "end_index": 2},
    ]
    assert "page_texts" not in result


def test_flat_fallback_over_limit_skips_model_passes(tmp_path, monkeypatch):
    """A flat tree larger than the managed pipelines accept is returned
    unsummarized: neither optimize nor summary may spend model calls on it."""
    from conftest import build_pdf
    from pageindex.flash import api as flash_api

    monkeypatch.setattr(flash_api, "FLAT_TREE_MAX_NODES", 2)
    monkeypatch.setattr(flash_api, "_optimize", lambda *a, **k: pytest.fail(
        "optimize ran on a refused flat tree"))
    monkeypatch.setattr(flash_api, "_summarize", lambda *a, **k: pytest.fail(
        "summary ran on a refused flat tree"))
    monkeypatch.setattr(flash_api, "_optimize_and_summarize", lambda *a, **k: pytest.fail(
        "optimize and summary ran on a refused flat tree"))
    pdf = tmp_path / "letter.pdf"
    pdf.write_bytes(build_pdf(["Alpha body", "Beta body", "Gamma body"]))
    result = flash_api.page_index_flash(str(pdf), summary=True, summary_model="m")
    assert result["toc_source"] == "pages"
    assert [node["title"] for node in result["structure"]] == [
        "Page 1", "Page 2", "Page 3"]
    assert "page_texts" not in result


def test_textless_pdf_is_unreadable(tmp_path):
    """A PDF with no text on any page has nothing to index: an empty
    structure labelled unreadable, no page nodes."""
    from conftest import build_pdf
    from pageindex.flash import page_index_flash

    pdf = tmp_path / "scan.pdf"
    pdf.write_bytes(build_pdf(["", ""]))
    result = page_index_flash(str(pdf), summary=False, optimize=False)
    assert result["structure"] == []
    assert result["toc_source"] == "unreadable"


def test_flash_rejection_reason():
    from pageindex.flash.api import FLAT_TREE_MAX_NODES, flash_rejection_reason

    node = {"title": "T", "start_index": 1, "end_index": 1, "nodes": []}
    assert flash_rejection_reason(
        {"structure": [node], "toc_source": "detected"}) is None
    assert flash_rejection_reason(
        {"structure": [node] * 2, "toc_source": "pages"}) is None
    unreadable = flash_rejection_reason({"structure": [], "toc_source": "unreadable"})
    assert "no text layer" in unreadable and "standard" not in unreadable
    oversized = {"structure": [node] * (FLAT_TREE_MAX_NODES + 1),
                 "toc_source": "pages"}
    flat = flash_rejection_reason(oversized)
    assert "no layout structure" in flat and 'outline="cloud"' in flat
    assert "could not extract" in flash_rejection_reason({"structure": []})


FLASH_DATA = Path(__file__).parent / "data" / "flash"   # see its make_fixtures.py


def test_page_fallback_covers_every_page(tmp_path):
    """Pages without text still get a node: the flat tree covers the whole
    document, so no page is unreachable."""
    from conftest import build_pdf
    from pageindex.flash import page_index_flash

    pdf = tmp_path / "sparse.pdf"
    pdf.write_bytes(build_pdf(["", "Alpha body", "", "Delta body"]))
    result = page_index_flash(str(pdf), summary=False, optimize=False)
    assert result["toc_source"] == "pages"
    assert [(n["title"], n["start_index"], n["end_index"])
            for n in result["structure"]] == [
        ("Page 1", 1, 1), ("Page 2", 2, 2), ("Page 3", 3, 3), ("Page 4", 4, 4)]
    assert all("nodes" not in n for n in result["structure"])


def test_page_nodes_are_leaves(tmp_path):
    """``get_leaf_nodes`` takes a flat page tree, whose nodes carry no ``nodes`` key."""
    from conftest import build_pdf
    from pageindex import get_leaf_nodes
    from pageindex.flash import page_index_flash

    pdf = tmp_path / "flat.pdf"
    pdf.write_bytes(build_pdf(["Alpha body", "Beta body"]))
    structure = page_index_flash(str(pdf), summary=False, optimize=False)["structure"]
    assert [n["title"] for n in get_leaf_nodes(structure)] == ["Page 1", "Page 2"]


def test_every_page_is_in_a_node(tmp_path):
    """Top-level ranges cover the whole document: a hierarchy that starts after
    page 1 is preceded by a Preface node, as in standard mode."""
    import pypdfium2 as pdfium
    from pageindex.flash import page_index_flash

    memo = tmp_path / "memo.pdf"
    memo.write_bytes(_layout_pdf([("Mission", ["The launch is named Skylark."]),
                                  ("Budget", ["The budget is 420 euros."]),
                                  ("Team", ["The lead is Ada."])]))
    deck = tmp_path / "deck.pdf"
    deck.write_bytes(_deck_pdf())
    for pdf in [memo, deck, *sorted(FLASH_DATA.glob("*.pdf"))]:
        document = pdfium.PdfDocument(str(pdf))
        pages = len(document)
        document.close()
        structure = page_index_flash(str(pdf), summary=False, optimize=False)["structure"]
        covered = {page for node in structure
                   for page in range(node["start_index"], node["end_index"] + 1)}
        assert covered == set(range(1, pages + 1)), pdf.name
        preface, first = structure[0], structure[1]
        assert (preface["title"], preface["node_id"], preface["start_index"]) == (
            "Preface", "0000", 1), pdf.name
        # it runs onto the first section's page unless that heading is known to open it
        assert preface["end_index"] in (first["start_index"] - 1, first["start_index"]), pdf.name
        assert first["node_id"] == "0001", pdf.name


def test_preface_page_is_retrievable(tmp_path, monkeypatch):
    """The page a late-starting hierarchy skips reaches the client's tree text."""
    import pageindex.utils
    from pageindex import PageIndexClient
    from pageindex.flash import api as flash_api

    async def no_summary(*args, **kwargs):
        return None
    monkeypatch.setattr(flash_api, "_optimize", lambda *a, **k: {"merges": 0})
    monkeypatch.setattr(flash_api, "_summarize", no_summary)
    monkeypatch.setattr(flash_api, "_optimize_and_summarize", no_summary)
    monkeypatch.setattr(pageindex.utils, "llm_completion",
                        lambda model, prompt, **kw: "A memo.")
    pdf = tmp_path / "memo.pdf"
    pdf.write_bytes(_layout_pdf([("Mission", ["The launch is named Skylark."]),
                                 ("Budget", ["The budget is 420 euros."]),
                                 ("Team", ["The lead is Ada."])]))
    client = PageIndexClient(storage_path=str(tmp_path / "store"))
    doc_id = client.submit_document(str(pdf), mode="flash")["doc_id"]
    tree = client._api.get_tree(doc_id)
    assert [(node["title"], node["start_index"], node["end_index"]) for node in tree] == [
        ("Preface", 1, 1), ("Budget", 2, 2), ("Team", 3, 3)]
    assert "Skylark" in client.get_page_content(doc_id, "1")[0]["text"]


@pytest.mark.parametrize("name", ["hi_report.pdf", "ar_report.pdf"])
def test_non_latin_document_is_indexed(name):
    """Script never decides whether a document is indexable."""
    from pageindex.flash import page_index_flash
    from pageindex.flash.api import flash_rejection_reason

    result = page_index_flash(str(FLASH_DATA / name), summary=False, optimize=False)
    assert result["structure"]
    assert flash_rejection_reason(result) is None


def test_japanese_headings_are_kept():
    from pageindex.flash.main import extract_toc

    result = extract_toc(str(FLASH_DATA / "ja_report.pdf"), use_embedded_toc=False)
    assert [n["title"] for n in result["structure"]] == [
        "財務ハイライト", "リスク要因", "今後の見通し"]


def test_cross_script_headings_are_kept():
    from pageindex.flash.main import extract_toc

    result = extract_toc(str(FLASH_DATA / "zh_body_en_headings.pdf"),
                         use_embedded_toc=False)
    assert [n["title"] for n in result["structure"]] == [
        "Financial Review", "Risk Factors", "Business Outlook"]


@pytest.mark.parametrize("name", ["hi_report.pdf", "ar_report.pdf"])
def test_non_latin_headings_are_detected(name):
    from pageindex.flash.main import extract_toc

    result = extract_toc(str(FLASH_DATA / name), use_embedded_toc=False)
    assert result["toc_source"] == "detected"
    assert len(result["structure"]) == 3


def test_landscape_deck_title_is_the_slide_heading(tmp_path):
    from pageindex.flash.main import extract_toc

    pdf = tmp_path / "deck.pdf"
    pdf.write_bytes(_deck_pdf())
    assert extract_toc(str(pdf))["doc_title"] == DECK_TITLES[0]


def test_flash_cli_summary_concurrency_reaches_the_indexer(monkeypatch, tmp_path):
    captured = _run_flash_cli(monkeypatch, tmp_path, ["--summary-concurrency", "8"],
                              [{"title": "A", "start_index": 1, "end_index": 1}])
    assert captured["summary_concurrency"] == 8


def test_flash_cli_summary_max_words_reaches_the_indexer(monkeypatch, tmp_path):
    captured = _run_flash_cli(monkeypatch, tmp_path, ["--summary-max-words", "80"],
                              [{"title": "A", "start_index": 1, "end_index": 1}])
    assert captured["summary_max_words"] == 80


def test_flash_cli_summary_reasoning_effort_reaches_the_indexer(monkeypatch, tmp_path):
    captured = _run_flash_cli(monkeypatch, tmp_path, ["--summary-reasoning-effort", "low"],
                              [{"title": "A", "start_index": 1, "end_index": 1}])
    assert captured["summary_reasoning_effort"] == "low"


def test_cli_has_no_mode_but_flash(monkeypatch, tmp_path):
    tree = [{"title": "A", "start_index": 1, "end_index": 1}]
    _run_flash_cli(monkeypatch, tmp_path, ["--mode", "flash"], tree)
    with pytest.raises(SystemExit):
        _run_flash_cli(monkeypatch, tmp_path, ["--mode", "standard"], tree)


def _fields(value):
    """Every ``__slots__`` field, recursively -- Span and Rect define no __eq__."""
    slots = [s for c in type(value).__mro__ for s in getattr(c, "__slots__", ())]
    if slots:
        return {s: _fields(getattr(value, s)) for s in slots if hasattr(value, s)}
    if isinstance(value, (list, tuple)):
        return [_fields(v) for v in value]
    return repr(value)


def test_sequential_parse_defers_only_type3_sized_pages(tmp_path, monkeypatch):
    """Pages are parsed one at a time and closed at once, except pages carrying
    identity-matrix Type-3 glyphs: those are re-extracted after the whole
    document's Type-3 sizes are known. The result must equal the two-pass
    parse that holds every page open and sizes them all at the end."""
    import PyPDF2
    import pypdfium2 as pdfium

    from pageindex.flash.parser_pdfium_charlevel import pipeline as mod

    plain = PyPDF2.PdfReader(str(PDF))
    lectures = PyPDF2.PdfReader(str(PDF.parent / "four-lectures.pdf"))  # Type-3 bitmap fonts
    writer = PyPDF2.PdfWriter()
    for page in (plain.pages[0], lectures.pages[0], plain.pages[1], lectures.pages[1]):
        writer.add_page(page)
    mixed = tmp_path / "mixed.pdf"
    with open(mixed, "wb") as f:
        writer.write(f)

    pdf = pdfium.PdfDocument(str(mixed))
    pdf_doc = mod._PdfDoc(PyPDF2.PdfReader(str(mixed)))
    type3_ext: dict = {}
    firsts = [mod._page_pass1(pdf, pdf_doc, i, type3_ext, {}) for i in range(len(pdf))]
    sizes = mod._type3_size_by_font(type3_ext)
    assert sizes  # the sizing is live, not a no-op
    want = [mod._page_spans(mod._page_pass2(raw, vb, sizes)) for _p, raw, vb, _r in firsts]
    want_meta = [(vb, rot) for _p, _raw, vb, rot in firsts]
    for page, *_ in firsts:
        page.close()
    pdf.close()

    calls = []
    real_pass1 = mod._page_pass1
    monkeypatch.setattr(mod, "_page_pass1",
                        lambda pdf, pdf_doc, i, *a: calls.append(i) or real_pass1(pdf, pdf_doc, i, *a))
    got, meta = mod.parse_charlevel_meta(str(mixed))
    assert calls == [0, 1, 2, 3, 1, 3]  # only the Type-3 pages are extracted twice
    assert meta == want_meta
    assert _fields(got) == _fields(want)


@pytest.mark.parametrize("stray", [")", "{", "}"])
def test_tounicode_parser_gets_past_a_stray_delimiter(stray):
    import subprocess
    import sys

    code = ("from pageindex.flash.parser_pdfium_charlevel.cmap_parse import _parse_tounicode_cmap\n"
            f"print(_parse_tounicode_cmap(b'1 beginbfrange <01> <02> [<0041> {stray} <0042>] endbfrange'))")
    res = subprocess.run([sys.executable, "-c", code], capture_output=True,
                         cwd=Path(__file__).parent.parent, timeout=15)
    assert res.stdout.strip() == b"{1: 'A', 2: 'B'}", res.stderr.decode()


@pytest.fixture
def coarse(monkeypatch):
    from pageindex.flash import coarse_read, parser_pdfium_parallel as mod

    if not coarse_read.SUPPORTED:
        pytest.skip("pypdfium2 4 cannot tell a char's text object")
    monkeypatch.setattr(mod, "_COARSE", True)


@pytest.fixture(params=["char", "coarse"])
def either_read(request, monkeypatch):
    from pageindex.flash import parser_pdfium_parallel as mod

    if request.param == "coarse":
        request.getfixturevalue("coarse")
    else:
        monkeypatch.setattr(mod, "_COARSE", False)


@pytest.mark.parametrize("switch, on", [(None, True), ("1", True), ("0", False)])
def test_the_coarse_read_is_on_unless_switched_off(switch, on):
    import os
    import subprocess
    import sys

    from pageindex.flash.coarse_read import SUPPORTED

    env = {**os.environ, "PAGEINDEX_FLASH_COARSE": switch or ""}
    if switch is None:
        del env["PAGEINDEX_FLASH_COARSE"]
    code = "from pageindex.flash.parser_pdfium_parallel import _COARSE; print(_COARSE)"
    done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True,
                          cwd=Path(__file__).parent.parent)
    assert done.stdout.strip() == str(on and SUPPORTED), done.stderr


@pytest.mark.parametrize("path", [PDF, FLASH_DATA / "ja_report.pdf", FLASH_DATA / "zh_body_en_headings.pdf"],
                         ids=lambda path: path.stem)
def test_coarse_read_gives_the_char_read_outline(path, coarse, monkeypatch):
    from pageindex.flash import parser_pdfium_parallel as mod
    from pageindex.flash.main import extract_toc

    read = extract_toc(str(path), workers=1)["structure"]
    monkeypatch.setattr(mod, "read_page", lambda page: pytest.fail("read coarsely"))
    monkeypatch.setattr(mod, "_COARSE", False)
    assert read == extract_toc(str(path), workers=1)["structure"]


def test_coarse_read_is_the_same_with_workers(coarse, monkeypatch):
    from pageindex.flash import parser_pdfium_parallel as mod
    from pageindex.flash.main import extract_toc

    sequential = extract_toc(str(PDF), workers=1)
    monkeypatch.setattr(mod, "_start_methods", lambda: [("spawn", 1)])
    monkeypatch.setattr(mod, "_sequential", lambda doc_handle: pytest.fail("ran in one process"))
    assert extract_toc(str(PDF), workers=2) == sequential


def test_workers_read_right_to_left_text_char_by_char(coarse, monkeypatch):
    from pageindex.flash import parser_pdfium_parallel as mod
    from pageindex.flash.main import extract_toc

    path = str(FLASH_DATA / "ar_report.pdf")
    monkeypatch.setattr(mod, "_COARSE", False)
    by_char = extract_toc(path, workers=1)
    monkeypatch.setattr(mod, "_COARSE", True)
    monkeypatch.setattr(mod, "_start_methods", lambda: [("spawn", 1)])
    monkeypatch.setattr(mod, "_sequential", lambda doc_handle: pytest.fail("ran in one process"))
    assert extract_toc(path, workers=2) == by_char


def test_coarse_read_leaves_type3_sized_text_to_the_char_read(coarse, monkeypatch):
    from pageindex.flash import parser_pdfium_parallel as mod

    calls = []
    by_char = mod.parse_charlevel_meta
    monkeypatch.setattr(mod, "parse_charlevel_meta", lambda handle: calls.append(handle) or by_char(handle))
    pages, _ = mod.build_pages(str(PDF.parent / "four-lectures.pdf"), workers=1)
    assert len(pages) > 0 and len(calls) == 1


def test_an_open_document_is_read_char_by_char(coarse):
    import pypdfium2 as pdfium
    from pageindex.flash import parser_pdfium_parallel as mod

    pages, _ = mod.build_pages(pdfium.PdfDocument(FLASH_DATA / "ja_report.pdf"))
    assert len(pages) == 4 and all(page.text for page in pages)


def _spans(content):
    import pypdfium2 as pdfium
    from conftest import build_pdf
    from pageindex.flash.coarse_read import read_page

    return read_page(pdfium.PdfDocument(build_pdf([content]))[0])[0]


def test_coarse_read_gives_a_hyphen_that_ends_a_line(coarse):
    """PDFium marks it with U+0002."""
    spans = _spans([(72, 720, 12, "The board met to discuss the devel-"), (72, 706, 12, "opment of the new line.")])
    assert [span.text.strip() for span in spans] == ["The board met to discuss the devel-", "opment of the new line."]


def test_coarse_read_cuts_an_object_at_its_wide_gaps(coarse):
    spans = _spans(b"BT /F1 18 Tf 72 720 Td [(Overview) -14000 (Risk) -300 (Factors)] TJ ET")
    assert [span.text for span in spans if span.text.strip()] == ["Overview", "Risk Factors"]
    assert spans[-1].left_edge() > 390


@pytest.mark.parametrize("x", [-40, 500])
def test_coarse_read_leaves_a_line_that_runs_off_the_page_to_the_char_read(x, coarse):
    from pageindex.flash.coarse_read import NeedsCharRead

    with pytest.raises(NeedsCharRead):
        _spans([(x, 720, 12, "Invisible prefix Visible Heading")])


def test_coarse_read_joins_words_drawn_one_by_one(coarse):
    """Each word an object of its own, the gap between them a space PDFium makes."""
    spans = _spans([(72, 720, 12, "EXHIBIT"), (125.5, 720, 12, "21")])
    assert [span.text for span in spans] == ["EXHIBIT 21"]


def test_coarse_read_starts_a_span_at_its_first_visible_char(coarse):
    """Not at the spaces its text object starts with."""
    spans = [span for span in _spans([(72, 720, 12, " " * 40 + "Outlook")]) if span.text.strip()]
    assert [span.text.strip() for span in spans] == ["Outlook"]
    assert spans[0].left_edge() > 190
