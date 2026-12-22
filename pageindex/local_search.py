"""Search by words over pages read into memory: SQLite's FTS5 ranks them (BM25) by
the rules PageDB's own index has, and finds Chinese and Japanese, which that
index does not."""
from __future__ import annotations

import re
import sqlite3
from contextlib import closing
from typing import Iterable

#: (document id, page number, score, passage): a higher score is a better match.
Hit = tuple[str, int, float, str]

# Characters of the languages written without spaces, each a word of its own here.
_UNSPACED = "\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uff66-\uff9f"
_UNITS = re.compile(rf"[{_UNSPACED}]|[^\W{_UNSPACED}]+")
#: Words nearly every page has, which PageDB leaves out of a question too.
_COMMON = frozenset(
    "the and of a to in for on by as with that is at are from or an this which was its "
    "were not be these has than have what how who do does when where did".split())
_PASSAGE_WORDS = 24
_UNSPACED_PASSAGE_WORDS = 64  # the most FTS5 gives


def is_unspaced(text: str) -> bool:
    return re.search(f"[{_UNSPACED}]", text) is not None


def search(questions: "list[str]", pages: "Iterable[tuple[str, int, str]]") -> "list[list[Hit]]":
    """The (document id, page number, text) ``pages`` with each question's words,
    best first."""
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE VIRTUAL TABLE pages USING fts5("
                   "text, doc_id UNINDEXED, page UNINDEXED, "
                   "tokenize = 'porter unicode61 remove_diacritics 2')")
        db.executemany("INSERT INTO pages VALUES (?, ?, ?)", (
            (re.sub(f"([{_UNSPACED}])", r" \1 ", text), doc_id, page)
            for doc_id, page, text in pages))
        return [_hits(db, question) for question in questions]


def _hits(db, question: str) -> "list[Hit]":
    terms: "list[str]" = []
    for word in re.findall(r"\w+", question):
        units = _UNITS.findall(word)
        terms += [f'"{unit}"' for unit in units if len(units) == 1 or not is_unspaced(unit)
                  if unit.lower() not in _COMMON]
        # Neighbours as phrases, of two scripts too ("A股", "5月"): a whole run of
        # characters is seldom repeated.
        terms += [f'"{a} {b}"' for a, b in zip(units, units[1:])]
    if not terms:
        return []
    length = _UNSPACED_PASSAGE_WORDS if is_unspaced(question) else _PASSAGE_WORDS
    return [(doc_id, page, -rank, _passage(text)) for doc_id, page, rank, text in db.execute(
        "SELECT doc_id, page, rank, snippet(pages, 0, '', '', '…', ?) FROM pages "
        "WHERE pages MATCH ? ORDER BY rank", (length, " OR ".join(terms)))]


def _passage(text: str) -> str:
    """A snippet without the spaces the index put around characters."""
    return " ".join(re.sub(f" ?([{_UNSPACED}]) ?", r"\1", text).split())
