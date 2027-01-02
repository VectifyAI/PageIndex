"""Relevance Search over a local library: the PageIndex API scores the pages it
is sent, 0 to 1 for each question, and keeps none of them. Which ones are listed is
decided here, as the API does for the documents it stores."""
from __future__ import annotations

import json
from typing import Any, Iterable, Iterator

from .cloud_api import CloudAPI

_MORE = 10

# What one request takes: the API refuses a body over 32 MiB.
_MAX_BYTES = 30_000_000
_MAX_PAGES = 5000


def scores(api: CloudAPI, questions: "list[str]", pages: "Iterable[dict]",
           ) -> "tuple[dict[int, list[float]], list[int]]":
    """Each page by its number, with its score for each question, and those that could not
    be judged. They go in as many requests as they need: each is judged on its own."""
    scored: "dict[int, list[float]]" = {}
    failed: "list[int]" = []
    for batch in _batches(pages, _MAX_PAGES):
        answer = api.score_pages(b'{"questions": %b, "pages": [%b]}' % (
            json.dumps(questions).encode(), b",".join(batch)))
        scored.update((row["page"], row["scores"]) for row in answer["pages"])
        failed += answer["failed_pages"]
    return scored, failed


def listed(relevance: "dict[Any, float]", top_k: "int | None") -> "tuple[list, list]":
    """The keys to list, best first: ``top_k``, or those likely to answer and the next
    best. Relevance counts to one decimal, as it is shown."""
    order = sorted(relevance, key=lambda key: -relevance[key])
    if top_k is not None:
        return order[:top_k], []
    shown = {key: round(relevance[key], 1) for key in order}
    likely = [key for key in order if shown[key] >= 0.3]
    if len(likely) < 3 and not any(shown[key] >= 0.5 for key in likely):
        likely = [key for key in order if shown[key] >= 0.2]
    return likely, [key for key in order[len(likely):] if shown[key] > 0][:_MORE]


def _batches(items: "Iterable[dict]", most: int) -> "Iterator[list[bytes]]":
    batch: "list[bytes]" = []
    size = 0
    for item in items:
        part = json.dumps(item, ensure_ascii=False).encode("utf-8", "replace")
        if batch and (len(batch) == most or size + len(part) > _MAX_BYTES):
            yield batch
            batch, size = [], 0
        batch.append(part)
        size += len(part) + 1
    if batch:
        yield batch
