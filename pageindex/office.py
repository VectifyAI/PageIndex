"""Word and PowerPoint files as PDFs, for a local library."""
from __future__ import annotations

import os
import posixpath
import subprocess
import sys
import tempfile
import unicodedata
import warnings
import zipfile
from collections import Counter
from contextlib import contextmanager
from importlib.util import find_spec
from pathlib import Path
from typing import Iterator
from xml.etree import ElementTree

import regex

from .errors import PageIndexAPIError

_CONVERTERS = {".docx": "rdocx", ".pptx": "rpptx"}
SUFFIXES = (".pdf", *_CONVERTERS)

_TIMEOUT = 600.0

# The share of a file's text that may be missing from its PDF, with a warning.
_MAY_LOSE = 0.01

# rpptx looks for no fonts, and has none of its own with these scripts. It reads each
# file it is given whole, and fails on a broken one: only these.
_FONT_FOLDERS = ("/System/Library/Fonts", "/Library/Fonts", "~/Library/Fonts",
                 "/usr/share/fonts", "/usr/local/share/fonts", "~/.local/share/fonts",
                 "~/.fonts", r"${WINDIR}\Fonts",
                 r"${LOCALAPPDATA}\Microsoft\Windows\Fonts")
_FONTS = {"hiragino sans gb.ttc", "stheiti medium.ttc", "applesdgothicneo.ttc",
          "notosanscjk-regular.ttc", "notosanscjk-bold.ttc", "wqy-microhei.ttc",
          "wqy-zenhei.ttc", "msyh.ttc", "msyhbd.ttc", "simsun.ttc", "malgun.ttf",
          "yugothm.ttc"}
_EAST_ASIAN = regex.compile("[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")

# Run in a process of its own, which can crash or hang alone.
_CHILD = ("import sys; source, target, *sys.path = sys.argv[1:]; "
          "from pageindex.office import convert; convert(source, target)")


@contextmanager
def as_pdf(file_path: str) -> Iterator[str]:
    """The path of the file, or of the PDF a Word or PowerPoint file is converted to,
    which is there inside the ``with`` only."""
    stem, suffix = os.path.splitext(os.path.basename(file_path))
    converter = _CONVERTERS.get(suffix.lower())
    if converter is None:
        yield file_path
        return
    if find_spec(converter) is None:
        raise PageIndexAPIError(
            "Failed to submit document: Word and PowerPoint files need "
            "pip install 'pageindex[office]' in local mode.")
    with tempfile.TemporaryDirectory(prefix="pageindex-") as folder:
        target = os.path.join(folder, f"{stem}.pdf")
        _run(file_path, target)
        yield target


def _run(source: str, target: str) -> None:
    try:
        done = subprocess.run(
            [sys.executable, "-X", "utf8", "-c", _CHILD, source, target,
             *map(str, sys.path)],
            capture_output=True, encoding="utf-8", errors="replace", timeout=_TIMEOUT)
    except subprocess.TimeoutExpired:
        raise _refused(source, f"it took over {_TIMEOUT:.0f} seconds") from None
    if done.returncode:
        said = done.stderr.strip().splitlines()
        raise _refused(source, said[-1] if said else f"exit code {done.returncode}")


def convert(source: str, target: str) -> None:
    """Writes the PDF of a Word or PowerPoint file to ``target``, in this process, which a
    converter can crash or hang. For a frozen program, where ``as_pdf`` has no Python to
    start: run it in a process of its own. ``check`` tells what text the PDF lacks."""
    if source.lower().endswith(".docx"):
        from rdocx import Document
        pdf = Document(source).to_pdf(system_fonts=True)
    else:
        from rpptx import Presentation
        pdf = Presentation(source).to_pdf(
            fonts=[(font.stem, font.read_bytes()) for font in _fonts()])
    Path(target).write_bytes(pdf)


def _refused(source: str, reason: str) -> PageIndexAPIError:
    return PageIndexAPIError(
        f"Failed to submit document: {os.path.basename(source)} could not be converted "
        f"to PDF: {reason}. Save it as a PDF and submit that.", status_code=400)


def _fonts() -> list[Path]:
    return sorted(
        path for folder in _FONT_FOLDERS
        for path in Path(os.path.expandvars(os.path.expanduser(folder))).rglob("*")
        if path.name.lower() in _FONTS)


def check(source: str, kept: str) -> None:
    """Raises when ``kept``, the text of the PDF's pages, lacks part of the Word or
    PowerPoint file's. Warns when it lacks next to none, and of pages that may show boxes."""
    paragraphs = _paragraphs(source)
    kept = _letters(kept)
    short = Counter(_letters("\n".join(paragraphs))) - Counter(kept)
    # Text that is only read in another order leaves no letter short.
    lost = [text for text in paragraphs
            if short.keys() & set(_letters(text)) and _is_lost(text, kept)]
    name = os.path.basename(source)
    example = f", such as {' '.join(max(lost, key=len).split())[:60]!r}" if lost else ""
    # A repeated text that is lost once is seen in the letters alone.
    if (max(short.total(), len(_letters("\n".join(lost))))
            > _MAY_LOSE * len(_letters("\n".join(paragraphs)))):
        raise _refused(source, f"part of its text would be lost{example}")
    if lost:
        warnings.warn(
            f"{name}: a little of its text is missing from the PDF it was converted to"
            f"{example}. To keep all of it, save it as a PDF and submit that.",
            stacklevel=5)
    if any(map(_EAST_ASIAN.search, paragraphs)) and not _fonts():
        warnings.warn(
            f"{name}: found no Chinese, Japanese or Korean font on this machine, so the "
            "pictures of its pages may show boxes for characters. Its text is kept. "
            "Install one, such as Debian's fonts-noto-cjk, before submitting.",
            stacklevel=5)


def _words(text: str) -> list[str]:
    return regex.findall(r"[\p{L}\p{N}]+", regex.sub(
        r"\p{M}+", "", unicodedata.normalize("NFKC", text)).casefold())


def _letters(text: str) -> str:
    return "".join(_words(text))


def _is_lost(paragraph: str, kept: str) -> bool:
    """Whether most of it is missing: a page break in it costs one piece."""
    words = _words(paragraph)
    if "".join(words) in kept:
        return False
    pieces = [word[at:at + 4] for word in words
              for at in range(0, len(word), 4)]
    return 2 * sum(piece not in kept for piece in pieces) > len(pieces)


def _paragraphs(source: str) -> list[str]:
    """The text of each paragraph that the file shows on its pages or slides."""
    found: list[list[str]] = []

    def walk(element, paragraph: list[str] | None) -> None:
        tag = _tag(element)
        if tag in ("Fallback", "del", "moveFrom") or tag == "r" and any(
                _tag(child) == "vanish" for child in element.iter()):
            return
        if tag == "p":
            # An equation is drawn as symbols, in an order of their own.
            if any(_tag(child) == "oMath" for child in element.iter()):
                return
            found.append(paragraph := [])
        if tag == "t" and paragraph is not None:
            paragraph.append(element.text or "")
        for child in element:
            walk(child, paragraph)

    with zipfile.ZipFile(source) as file:
        for part in _parts(file):
            walk(ElementTree.fromstring(file.read(part)), None)
    return ["".join(paragraph) for paragraph in found]


def _parts(file: zipfile.ZipFile) -> list[str]:
    """The parts with the text of the pages, or of the slides that are in the deck, and of
    their SmartArt: a removed slide's parts may still be in the file."""
    if "ppt/presentation.xml" not in file.namelist():
        return [name for name in file.namelist() if regex.fullmatch(
            r"word/(document\d*|footnotes|endnotes|diagrams/data\d*)\.xml", name)]
    targets = {name: target for name, _, target in _links(file, "ppt/presentation.xml")}
    slides = [targets[value]
              for slide in ElementTree.fromstring(file.read("ppt/presentation.xml")).iter()
              if _tag(slide) == "sldId"
              for key, value in slide.items() if key.endswith("}id")]
    return slides + [target for slide in slides for _, kind, target in _links(file, slide)
                     if kind.endswith("/diagramData")]


def _links(file: zipfile.ZipFile, part: str) -> list[tuple[str, str, str]]:
    """The id, the type and the target part of each relationship of a part."""
    folder, name = posixpath.split(part)
    return [(link.get("Id", ""), link.get("Type", ""), posixpath.normpath(
                posixpath.join("/", folder, link.get("Target", ""))).lstrip("/"))
            for link in ElementTree.fromstring(file.read(f"{folder}/_rels/{name}.rels"))]


def _tag(element) -> str:
    return element.tag.rpartition("}")[2] if isinstance(element.tag, str) else ""
