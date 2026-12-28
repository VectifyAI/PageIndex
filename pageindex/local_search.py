"""What Keyword Search takes beside PageDB's index: a question's words that count, and
the passages of the pages found that have them, by SQLite's FTS5."""
from __future__ import annotations

import re
import sqlite3
import unicodedata
from contextlib import closing
from string import punctuation
from typing import Iterable

# Characters of the languages written without spaces, each a word of its own here.
_UNSPACED = "\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uff66-\uff9f"
_UNITS = re.compile(rf"[{_UNSPACED}]|[^\W{_UNSPACED}]+")
_LIGATURES = re.compile("[\ufb00-\ufb06]")  # ff, fi, fl, ffi, ffl and st, each one character
#: Words nearly every page has.
_COMMON = frozenset(
    "the and of a to in for on by as with that is at are from or an this which was its "
    "were not be these has than have what how who do does when where did".split())
_PASSAGE_WORDS = 24
_UNSPACED_PASSAGE_WORDS = 64  # the most FTS5 gives
_PASSAGE_CHARACTERS = 200


def _is_common(word: str) -> bool:
    """Not in capitals: WHO is a name."""
    return word.lower() in _COMMON and not (len(word) > 1 and word.isupper())


def without_common_words(question: str) -> str:
    return " ".join(word for word in question.split()
                    if not _is_common(word.strip(punctuation)))


def passages(question: str, pages: "dict[int, str]") -> "dict[int, str]":
    """Where each of these pages, a text by its number, has the question's words. Its
    beginning, when PageDB found it by a form of them that FTS5 does not match:
    traditional characters for simplified, or part of a Korean word."""
    length = _UNSPACED_PASSAGE_WORDS if _is_unspaced(question) else _PASSAGE_WORDS
    with closing(_index(pages)) as db:
        found = dict(_matches(
            db, f"page, snippet(pages, 0, '', '', '…', {length})", question))
    return {page: _joined(found[page]) if page in found
            else " ".join(text.split())[:_PASSAGE_CHARACTERS]
            for page, text in pages.items()}


def _index(pages: "dict[int, str]") -> sqlite3.Connection:
    db = sqlite3.connect(":memory:")
    diacritics = 2 if sqlite3.sqlite_version_info >= (3, 27) else 1  # 2 is new in 3.27
    db.execute("CREATE VIRTUAL TABLE pages USING fts5("
               "text, page UNINDEXED, "
               f"tokenize = 'porter unicode61 remove_diacritics {diacritics}')")
    db.executemany("INSERT INTO pages VALUES (?, ?)", (
        (re.sub(f"([{_UNSPACED}])", r" \1 ", _spelled_out(text)), page)
        for page, text in pages.items()))
    return db


def _matches(db: sqlite3.Connection, columns: str, question: str) -> "Iterable[tuple]":
    terms: "list[str]" = []
    for word in re.findall(r"\w+", _spelled_out(question)):
        units = _UNITS.findall(word)
        terms += [f'"{unit}"' for unit in units if len(units) == 1 or not _is_unspaced(unit)
                  if not _is_common(unit)]
        # Neighbours as phrases, of two scripts too ("A股", "5月"): a whole run of
        # characters is seldom repeated.
        terms += [f'"{a} {b}"' for a, b in zip(units, units[1:])]
    return db.execute(f"SELECT {columns} FROM pages WHERE pages MATCH ?",
                      (" OR ".join(terms),)) if terms else ()


def _spelled_out(text: str) -> str:
    """With the letters of each ligature. Not all of ``text`` in NFKC: 10⁸ would be 108."""
    return _LIGATURES.sub(lambda match: unicodedata.normalize("NFKC", match[0]), text)


def _is_unspaced(text: str) -> bool:
    return re.search(f"[{_UNSPACED}]", text) is not None


def _joined(snippet: str) -> str:
    """Without the spaces the index put around characters."""
    return " ".join(re.sub(f" ?([{_UNSPACED}]) ?", r"\1", snippet).split())
