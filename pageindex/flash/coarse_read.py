"""A page read by its text objects, not char by char.

Font, size, start and end are asked once an object, and of a char only which
object it belongs to. The objects are joined into spans by the char-level
merger's thresholds (``parser_pdfium_charlevel.merge``), and those that touch
are joined too: some PDFs draw every glyph as an object of its own.
"""

from __future__ import annotations

import ctypes
import math
import re

import pypdfium2.raw as pdfium_c

from .model import Span
from .parser_pdfium_charlevel.char_extract import _off_page
from .parser_pdfium_charlevel.geometry import (
    _IDENT_MTX,
    _compose_mtx,
    _get_font_name,
    _obj_rotation,
    _xf_point,
)
from .parser_pdfium_charlevel.pipeline import _page_spans
from .parser_pdfium_charlevel.text_normalize import (
    NEGATIVE_SPACE_FACTOR,
    NON_SPACE_GAP_FACTOR,
    SPACE_IN_FLOW_MAX_FACTOR,
    TRACKING_SPACE_FACTOR,
    _is_whitespace,
)


class NeedsCharRead(Exception):
    """The document has what only the char-level read gets right: an identity-matrix
    Type-3 font, right-to-left text, a line that runs off the page, or a word with a
    letter PDFium drops."""


_RIGHT_TO_LEFT = re.compile("[\u0590-\u08ff\ufb1d-\ufdff\ufe70-\ufefc]")


def _address(pointer):
    return ctypes.cast(pointer, ctypes.c_void_p).value


SUPPORTED = hasattr(pdfium_c, "FPDFText_GetTextObject")  # not in pypdfium2 4
if SUPPORTED:
    # The object a char belongs to, as an address: no pointer object made per char
    _object_of_char = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int)(
        _address(pdfium_c.FPDFText_GetTextObject))


def read_page(page) -> tuple[list[Span], tuple]:
    """A page's spans, and its view box and rotation."""
    # The CropBox within the MediaBox, inherited ones too
    box = pdfium_c.FS_RECTF()
    pdfium_c.FPDF_GetPageBoundingBox(page.raw, box)
    view = box.left, box.bottom, box.right, box.top
    objects = _objects(page)
    text_page = page.get_textpage()
    try:
        pieces = _give_text(objects, text_page.raw)
    finally:
        text_page.close()
    if _RIGHT_TO_LEFT.search("".join(["".join(piece["chars"]) for piece in pieces])):
        raise NeedsCharRead
    return _page_spans(_join(pieces, view)), (view, page.get_rotation())


def _objects(page) -> dict[int, dict]:
    """The page's text objects by address, in paint order, those of its forms among them."""
    found: dict[int, dict] = {}
    size, matrix = ctypes.c_float(), pdfium_c.FS_MATRIX()
    left, bottom, right, top = (ctypes.c_float() for _ in range(4))
    size_ref, matrix_ref = ctypes.byref(size), ctypes.byref(matrix)
    bounds = [ctypes.byref(edge) for edge in (left, bottom, right, top)]
    name = (ctypes.c_char * 256)()
    names: dict[int, str] = {}

    def walk(count, get, parent, outer, depth):
        for index in range(count):
            raw = get(parent, index)
            if not raw:
                continue
            kind = pdfium_c.FPDFPageObj_GetType(raw)
            if kind == pdfium_c.FPDF_PAGEOBJ_FORM and depth < 10:
                pdfium_c.FPDFPageObj_GetMatrix(raw, matrix_ref)
                walk(pdfium_c.FPDFFormObj_CountObjects(raw), pdfium_c.FPDFFormObj_GetObject, raw,
                     _compose_mtx((matrix.a, matrix.b, matrix.c, matrix.d, matrix.e, matrix.f), outer),
                     depth + 1)
            if kind != pdfium_c.FPDF_PAGEOBJ_TEXT:
                continue
            font = pdfium_c.FPDFTextObj_GetFont(raw)
            if not font or not pdfium_c.FPDFPageObj_GetBounds(raw, *bounds):
                continue
            font_key = _address(font)
            if font_key not in names:
                length = _get_font_name(font, name, 256)
                names[font_key] = name[:length].decode("latin-1").rstrip("\x00") if length > 1 else ""
            pdfium_c.FPDFTextObj_GetFontSize(raw, size_ref)
            pdfium_c.FPDFPageObj_GetMatrix(raw, matrix_ref)
            a, b, c, d, x, y = matrix.a, matrix.b, matrix.c, matrix.d, matrix.e, matrix.f
            l, r, t, u = left.value, right.value, top.value, bottom.value
            if outer is not _IDENT_MTX:
                a, b, c, d, x, y = _compose_mtx((a, b, c, d, x, y), outer)
                corners = [_xf_point(outer, i, j) for i in (l, r) for j in (t, u)]
                l, r = min(p[0] for p in corners), max(p[0] for p in corners)
                u, t = min(p[1] for p in corners), max(p[1] for p in corners)
            scale = math.hypot(c, d) or 1.0
            # As _collect_text_objs has it
            if size.value >= 1.5 or (outer is not _IDENT_MTX and size.value > 0):
                em = size.value * scale
            else:
                em = scale
            found[_address(raw)] = {
                "mtx": (a, b, c, d), "rot": _obj_rotation(a, b, c, d), "x": x, "y": y,
                # In 1/4096 pt, so that an average of equal sizes is that size exactly
                "l": l, "r": r, "t": t, "b": u, "fs": round(em * 4096) / 4096,
                "type3": size.value < 1.5 and scale < 1.5,
                "font_key": font_key, "font_name": names[font_key], "chars": [], "gaps": []}

    walk(pdfium_c.FPDFPage_CountObjects(page.raw), pdfium_c.FPDFPage_GetObject, page.raw, _IDENT_MTX, 0)
    return found


def _give_text(objects: dict[int, dict], text_page) -> list[dict]:
    """The objects with their ``chars`` and where the visible ones start and end, cut at
    their wide gaps. A space PDFium makes of a gap goes to the object before it."""
    unicode_of, handle = pdfium_c.FPDFText_GetUnicode, _address(text_page)
    last, high = None, 0
    for index in range(pdfium_c.FPDFText_CountChars(text_page)):
        code = unicode_of(text_page, index)
        if 0xD800 <= code <= 0xDBFF:  # an astral char takes two places
            high = code
            continue
        if 0xDC00 <= code <= 0xDFFF:
            code = ((high & 0x3FF) << 10) + (code & 0x3FF) + 0x10000 if high else 0xFFFD
        high = 0
        if code == 2 and pdfium_c.FPDFText_IsHyphen(text_page, index) == 1:  # one that ends a line
            code = 0x2D
        if _is_whitespace(code) and pdfium_c.FPDFText_IsGenerated(text_page, index) == 1:
            if last is not None and not _is_whitespace(ord(last["chars"][-1])):
                last["chars"].append(" ")
            continue
        obj = objects.get(_object_of_char(handle, index))
        if obj is not None:
            if not _is_whitespace(code):
                if "first" not in obj:
                    obj["first"] = index
                elif _is_whitespace(ord(obj["chars"][-1])):
                    obj["gaps"].append((len(obj["chars"]), obj["last"], index))
                obj["last"] = index
            obj["chars"].append(chr(code))
            last = obj
    x, y, box = ctypes.c_double(), ctypes.c_double(), pdfium_c.FS_RECTF()
    pieces: list[dict] = []
    for obj in objects.values():
        start = 0
        for at, before, after in obj["gaps"] if not obj["rot"] else ():
            if (pdfium_c.FPDFText_GetLooseCharBox(text_page, before, box)
                    and pdfium_c.FPDFText_GetCharOrigin(text_page, after, x, y)
                    and x.value - box.right > SPACE_IN_FLOW_MAX_FACTOR * obj["fs"]):
                pieces.append({**obj, "chars": obj["chars"][start:at], "last": before})
                start, obj["first"] = at, after
        obj["chars"] = obj["chars"][start:]
        pieces.append(obj)
    for obj in pieces:
        if "last" not in obj or obj["rot"]:
            continue
        # The glyph's advance cell, as the char-level read has it, not its ink
        if pdfium_c.FPDFText_GetLooseCharBox(text_page, obj["last"], box) and box.right > box.left:
            obj["r"] = box.right
            low, top = sorted((box.bottom, box.top))
            if not obj["mtx"][1] and not low - obj["fs"] / 2 <= obj["y"] <= top + obj["fs"] / 2:
                # Vertical writing: a column that runs down from where the object starts
                obj.update(vertical=True, t=obj["y"], b=low)
                continue
        # Not where the object starts: PDFium leaves out some of the spaces it starts with
        if pdfium_c.FPDFText_GetCharOrigin(text_page, obj["first"], x, y):
            obj["x"] = x.value
        if obj["last"] != obj["first"] and pdfium_c.FPDFText_GetCharOrigin(text_page, obj["last"], x, y):
            obj["last_x"] = x.value
    return pieces


def _is_letter_between(dropped: dict, before: dict, after: dict) -> bool:
    """Whether ``dropped`` stands in a word, after ``before`` and ahead of ``after``."""
    em = dropped["fs"]
    return (before["x"] < dropped["x"] < after["x"]
            and dropped["x"] - before["r"] < 0.3 * em and after["x"] - dropped["r"] < 0.3 * em
            and all(obj["font_key"] == dropped["font_key"] and abs(obj["y"] - dropped["y"]) <= 0.1 * em
                    for obj in (before, after)))


def _join(objects, view) -> list[dict]:
    items: list[dict] = []
    current: dict | None = None
    last: dict | None = None     # the last object with a visible glyph
    dropped: dict | None = None  # one since then that has ink, and no char from PDFium
    spaced = False  # whitespace since the last visible glyph
    for obj in objects:
        text = obj["chars"]
        start, end = 0, len(text)
        while start < end and _is_whitespace(ord(text[start])):
            start += 1
        while end > start and _is_whitespace(ord(text[end - 1])):
            end -= 1
        if start == end:
            spaced = spaced or bool(text)
            if not text and obj["r"] > obj["l"] and obj["t"] > obj["b"]:
                dropped = obj
            continue
        if obj["type3"] or (dropped and last and _is_letter_between(dropped, last, obj)):
            raise NeedsCharRead
        last, dropped = obj, None
        em, x, y = obj["fs"], obj["x"], obj["y"]
        off = _off_page({"ox": x, "oy": y}, view)
        if off != _off_page({"ox": obj.get("last_x", x), "oy": y}, view):
            raise NeedsCharRead
        if off:
            continue
        item = {"str": text[start:end], "obj": obj, "font_name": obj["font_name"], "fs": em}
        if obj["rot"] or obj.get("vertical"):
            left, right = (obj["l"], obj["r"]) if obj["rot"] else (x, x + em)
            item.update(left=left, right=right, top=obj["t"], bottom=obj["b"])
            items.append(item)
            current, spaced = None, False
            continue
        item.update(left=x, right=max(x, obj["r"]), top=y + em, bottom=y)
        spaced = spaced or start > 0
        if current is not None:
            gap, height = item["left"] - current["right"], current["fs"]
            rise = abs(y - current["bottom"])
            if (obj["font_key"] == current["obj"]["font_key"] and abs(em - height) <= 1e-6
                    and gap >= NEGATIVE_SPACE_FACTOR * height
                    and (rise <= height and gap <= SPACE_IN_FLOW_MAX_FACTOR * height if spaced
                         else rise <= 0.1 * height and gap <= TRACKING_SPACE_FACTOR * height)):
                if spaced and gap > NON_SPACE_GAP_FACTOR * height:
                    current["str"].append(" ")
                current["str"] += item["str"]
                current["right"] = max(current["right"], item["right"])
                spaced = end < len(text)
                continue
            if rise <= height and gap > TRACKING_SPACE_FACTOR * height:
                # No height, so that it aligns with no other line
                items.append({"str": [" "], "obj": current["obj"], "font_name": current["font_name"],
                              "fs": height, "left": current["right"], "right": item["left"],
                              "top": current["bottom"], "bottom": current["bottom"]})
        items.append(item)
        current, spaced = item, end < len(text)
    return items
