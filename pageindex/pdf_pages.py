"""A PDF's pages as pictures, drawn with the pypdfium2 every install has."""
from __future__ import annotations

import ctypes
import io
import os
import threading
from contextlib import closing

#: PDFium is not thread-safe, not even across documents: hold this in any call to it.
PDFIUM_LOCK = threading.RLock()
if hasattr(os, "register_at_fork"):
    # a forked child lacks the thread that would release it
    os.register_at_fork(after_in_child=PDFIUM_LOCK._at_fork_reinit)

# PageDB's rules for a page better seen than read, near enough: little text, or
# photos or drawings over more than this share of the page. A drawing's is above
# the logo a page's header repeats.
_MIN_CHARS = 200
_PHOTO_SHARE = 0.02
_DRAWING_SHARE = 0.005
_MAX_FORM_DEPTH = 6


def picture_pages(path, folder, max_side: int) -> "list[int]":
    """The pages that are pictures: scans and charts, whose text may be incomplete.
    Each is drawn into ``folder`` under its number, as ``draw`` draws a whole page."""
    from pypdfium2 import PdfiumError
    found = []
    with PDFIUM_LOCK, closing(_open(path)) as pdf:
        for number in range(1, len(pdf) + 1):
            try:
                page = pdf[number - 1]
            except PdfiumError:  # a page the PDF counts and does not have
                continue
            with closing(page):
                if _is_picture(page):
                    folder.mkdir(exist_ok=True)
                    (folder / f"{number}.jpeg").write_bytes(_jpeg(page, max_side))
                    found.append(number)
    return found


def draw(path, number: int, max_side: int, box=None, dpi: "int | None" = None) -> bytes:
    """A page, or its part ``box`` (x0, y0, x1, y1, as fractions from the top left),
    as a JPEG of at most ``max_side`` pixels a side, and ``dpi``."""
    with PDFIUM_LOCK, closing(_open(path)) as pdf:
        with closing(pdf[number - 1]) as page:
            return _jpeg(page, max_side, box, dpi)


def _open(path):
    import pypdfium2 as pdfium
    pdf = pdfium.PdfDocument(path)
    pdf.init_forms()  # or the values filled into a form are left out
    return pdf


def _jpeg(page, max_side: int, box=None, dpi: "int | None" = None) -> bytes:
    x0, y0, x1, y1 = box or (0, 0, 1, 1)
    width, height = page.get_size()
    scale = max_side / max((x1 - x0) * width, (y1 - y0) * height)
    if dpi is not None:
        scale = min(scale, dpi / 72)
    image = page.render(scale=scale, crop=(
        x0 * width, (1 - y1) * height, (1 - x1) * width, y0 * height)).to_pil()
    out = io.BytesIO()
    image.convert("RGB").save(out, "JPEG", quality=75)
    return out.getvalue()


def _is_picture(page) -> bool:
    import pypdfium2.raw as raw
    with closing(page.get_textpage()) as text:
        if len("".join(text.get_text_bounded().split())) < _MIN_CHARS:
            return True
    # The page as its objects are placed on it: before it is turned to be shown.
    left, bottom, right, top = page.get_bbox()
    area = (right - left) * (top - bottom)
    photos = 0.0
    drawn = None  # the box around every drawing
    for kind, item, (x0, y0, x1, y1) in _objects(
            raw, page.raw, raw.FPDFPage_CountObjects, raw.FPDFPage_GetObject):
        x0, y0, x1, y1 = max(x0, left), max(y0, bottom), min(x1, right), min(y1, top)
        if x1 <= x0 or y1 <= y0:
            continue
        if kind == raw.FPDF_PAGEOBJ_IMAGE:
            photos += (x1 - x0) * (y1 - y0)
        elif _is_drawing(raw, item):
            a0, b0, a1, b1 = drawn or (x0, y0, x1, y1)
            drawn = min(a0, x0), min(b0, y0), max(a1, x1), max(b1, y1)
        if photos > _PHOTO_SHARE * area or drawn and (
                (drawn[2] - drawn[0]) * (drawn[3] - drawn[1])
                > _DRAWING_SHARE * area):
            return True
    return False


def _objects(raw, parent, count, get, outer=(1, 0, 0, 1, 0, 0), depth=0):
    """(type, object, its box on the page) of each photo and path, those inside
    forms too, whose own boxes are in the form's space."""
    a, b, c, d, e, f = outer
    for index in range(count(parent)):
        item = get(parent, index)
        kind = raw.FPDFPageObj_GetType(item)
        if kind == raw.FPDF_PAGEOBJ_FORM and depth < _MAX_FORM_DEPTH:
            own = raw.FS_MATRIX()
            raw.FPDFPageObj_GetMatrix(item, own)
            yield from _objects(
                raw, item, raw.FPDFFormObj_CountObjects, raw.FPDFFormObj_GetObject,
                (own.a * a + own.b * c, own.a * b + own.b * d,
                 own.c * a + own.d * c, own.c * b + own.d * d,
                 own.e * a + own.f * c + e, own.e * b + own.f * d + f), depth + 1)
        elif kind in (raw.FPDF_PAGEOBJ_IMAGE, raw.FPDF_PAGEOBJ_PATH):
            left, bottom, right, top = (ctypes.c_float() for _ in range(4))
            if raw.FPDFPageObj_GetBounds(item, left, bottom, right, top):
                corners = [(x * a + y * c + e, x * b + y * d + f)
                           for x in (left.value, right.value)
                           for y in (bottom.value, top.value)]
                xs, ys = zip(*corners)
                yield kind, item, (min(xs), min(ys), max(xs), max(ys))


def _is_drawing(raw, path) -> bool:
    """A curve or a slanted line, which rules, table borders and boxes have none of."""
    x, y = ctypes.c_float(), ctypes.c_float()
    last = None
    for index in range(raw.FPDFPath_CountSegments(path)):
        segment = raw.FPDFPath_GetPathSegment(path, index)
        kind = raw.FPDFPathSegment_GetType(segment)
        if kind == raw.FPDF_SEGMENT_BEZIERTO:
            return True
        raw.FPDFPathSegment_GetPoint(segment, x, y)
        if (kind == raw.FPDF_SEGMENT_LINETO and last is not None
                and abs(x.value - last[0]) > 1 and abs(y.value - last[1]) > 1):
            return True
        last = x.value, y.value
    return False
