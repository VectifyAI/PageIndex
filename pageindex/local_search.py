"""Keyword search over the local library: BM25 on the pages' text and the documents' names,
by PageDB, in any language (Chinese, Japanese, Korean and Thai among them). PageDB keeps the index
in the collection, up to date at each search; here is how documents are ranked by it (``rank``).
Documents kept as JSON, by stores made before PageDB, are not searched: they have no PDF to go
into PageDB.

A question can also be expanded, given a model to ask (``Expand``): in each of KINDS at once, the
search run again as each comes back with its phrases. Measured on page-search-benchmark (80
questions over 39 10-Ks), evidence pages among the first 10 go from 82% with the question's words
alone to 90% with the four, gpt-6-luna with reasoning off answering in about 1.4 seconds.
"""
from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait

_STOP = set("""a an the of in on at to for from by with and or is are was were be been being what which
who whom whose how why when where does do did has have had its it this that these those as than then not no
according""".split())

# A document scores half by its name and half by its best page. On page-search-benchmark's 39
# 10-Ks, named as AAPL_2024_10K.pdf, the right filing comes first for 91% of 80 questions; for
# about half by the best page alone.
NAME_WEIGHT = 0.5
# Any one word is a match, so a small library would come back whole. A document below this share
# of the first one's score is left out.
MIN_SHARE = 0.25
MATCHED_PAGES = 3  # a document's best pages told with it
MAX_PAGE_HITS = 5000  # pages looked at to rank documents by their best one
PREVIEW_CHARS = 300


def words(text: str) -> list[str]:
    """The words of a question that count, lowercased, without the commonest."""
    return [w for w in re.findall(r"\w+(?:[.'&-]\w+)*", text.lower()) if w not in _STOP]


def rank(names: dict[str, float], pages: list[tuple[str, int, float]],
         limit: int) -> list[tuple[str, float, tuple[int, ...]]]:
    """Documents ranked by BM25, half by their names (``names``: document to score) and half by
    their best page (``pages``: document, page, score, best first), each half as a share of the
    best document's, as BM25 scores of names and of pages are not on one scale. Each with its
    score, from 0 to 1, and its MATCHED_PAGES best pages, best first: none when only its name
    matched. Those far below the first (MIN_SHARE) are left out."""
    best: dict[str, list[tuple[float, int]]] = {}
    for doc, page, score in pages:
        if len(best.setdefault(doc, [])) < MATCHED_PAGES:
            best[doc].append((score, page))
    by_name = _shares(names)
    by_pages = _shares({d: found[0][0] for d, found in best.items()})
    scores = {d: NAME_WEIGHT * by_name.get(d, 0) + (1 - NAME_WEIGHT) * by_pages.get(d, 0)
              for d in {**by_pages, **by_name}}
    least = MIN_SHARE * max(scores.values(), default=0)
    ranked = sorted((d for d in scores if scores[d] >= least and scores[d] > 0),
                    key=lambda d: (-scores[d], d))[:limit]
    return [(d, scores[d], tuple(page for _, page in best.get(d, ()))) for d in ranked]


def _shares(scores: dict[str, float]) -> dict[str, float]:
    """Each score as a share of the highest."""
    top = max(scores.values(), default=0)
    return {d: score / top for d, score in scores.items()} if top > 0 else {}


class Search:
    """Keyword search of one store's PageDB collection; finds nothing when it has none."""

    def __init__(self, collection):
        self._collection = collection

    def pages(self, doc_id: str, terms: list[str], first: int, last: int, limit: int) -> list[int]:
        """The document's pages from first to last that BM25 ranks first, most likely first."""
        if not terms or self._collection is None:
            return []
        found = self._collection.bm25_search_pages(" ".join(terms), doc_ids=[doc_id],
                                                   first=max(first, 1), last=last, limit=limit)
        return [hit.page for hit in found]

    def documents(self, doc_ids: list[str], terms: list[str], limit: int) -> list[tuple[str, tuple[int, ...]]]:
        """Of these documents, those ``rank`` puts first, each with its best pages."""
        if not terms or not doc_ids or self._collection is None:
            return []
        query = " ".join(terms)
        names = dict(self._collection.bm25_search_names(query, doc_ids=doc_ids, limit=len(doc_ids)))
        pages = [(h.doc_id, h.page, h.score) for h in self._collection.bm25_search_pages(
            query, doc_ids=doc_ids, limit=MAX_PAGE_HITS)]
        return [(d, found) for d, _, found in rank(names, pages, limit)]

    def preview(self, doc_id: str) -> str:
        """The start of the document's first page; "" when it has no text."""
        if self._collection is None:
            return ""
        from pagedb import NotFoundError
        try:
            text = self._collection.read_page(doc_id, 1, "text")
        except NotFoundError:
            return ""
        return " ".join((text or "").split())[:PREVIEW_CHARS]


# ── expansion ──

Expand = Callable[[str, str], str]
"""Asks a small, quick model: (system prompt, prompt) to its reply, JSON with "terms"."""

EXPAND_SYSTEM = ('BM25 query expansion for searching documents. JSON {"terms": [...]}: up to 8 short '
                 "phrases. Only the JSON.")
KINDS = {
    "terms": "Exact terms and line items the document would use.",
    "headings": "Section and table headings.",
    "facts": "Facts needed to answer, with years.",
    "names": "Names, products, segments, regions, units.",
}
MAX_TERMS = 8
HEDGE = 1.2  # a call not back by then is sent again beside it
DEADLINE = 2.0  # what is not back by then is left out

_pool = ThreadPoolExecutor(max_workers=32, thread_name_prefix="pageindex-expand")


def _phrases(raw: str) -> list[str]:
    found = re.search(r"\{.*\}", raw or "", re.S)
    try:
        terms = json.loads(found.group(0)).get("terms", []) if found else []
    except (ValueError, AttributeError):
        return []
    return [t for t in terms if isinstance(t, str)][:MAX_TERMS] if isinstance(terms, list) else []


def _hedged(ask: Expand, prompt: str) -> list[str]:
    first = _pool.submit(ask, EXPAND_SYSTEM, prompt)
    done, _ = wait([first], timeout=HEDGE)
    calls = [first] if done else [first, _pool.submit(ask, EXPAND_SYSTEM, prompt)]
    while calls:
        done, _ = wait(calls, return_when=FIRST_COMPLETED)
        for call in done:
            calls.remove(call)
            if call.exception() is None:
                return _phrases(call.result())
    return []


def expanding(ask: Expand, questions: list[str], document: str | None,
              on_back: Callable[[int, list[str]], None]) -> None:
    """Expands each question in every one of KINDS at once, calling on_back(question's index,
    phrases) in this thread as each comes back, until all are back or DEADLINE."""
    start = time.monotonic()
    about = f"Document: {document}. " if document else ""
    calls: dict[Future, int] = {}
    for i, question in enumerate(questions):
        for prompt in KINDS.values():
            calls[_pool.submit(_hedged, ask, f"{about}{prompt} Query: {question}")] = i
    pending = set(calls)
    while pending:
        left = DEADLINE - (time.monotonic() - start)
        if left <= 0:
            return
        done, pending = wait(pending, timeout=left, return_when=FIRST_COMPLETED)
        for call in done:
            phrases = call.result() if call.exception() is None else []
            if phrases:
                on_back(calls[call], phrases)
