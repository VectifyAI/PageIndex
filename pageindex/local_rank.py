"""Local BM25-style ranker over a PageIndex document store.

Scores name, description, outline titles/summaries, and (for smaller
candidate sets) page text. No embeddings and no extra LLM calls.
Filename tokens also match as substrings so ``ImmediatePythonclass.pdf``
ranks for ``python`` without a usable description.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Optional

_TOKEN = re.compile(r"[a-z0-9]+")
_CAMEL = re.compile(r"([a-z])([A-Z])")
_STOP = frozenset({
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "with",
    "by", "from", "at", "as", "is", "are", "was", "were", "be", "been",
    "this", "that", "it", "its", "into", "than", "then", "so", "if", "not",
    "no", "nor", "but", "your", "you", "we", "our", "their", "they",
    "pdf", "doc", "document",
})
_FIELD_WEIGHTS = {
    "name": 5.0,
    "description": 2.0,
    "titles": 3.5,
    "summaries": 1.5,
    "pages": 1.0,
}
# Max docs that get pages.json loaded for BM25 restaging. Never load every
# pages.json for a folder query — small folders used to take that path and
# peak at hundreds of MB on Dictionary-sized OCR dumps.
_PAGE_RESTAGE = 8
# Skip page-text scoring when pages.json alone would dominate RAM.
_PAGE_JSON_MAX_BYTES = 1_500_000
_K1 = 1.4
_B = 0.75

# (storage, doc_id, mtime, with_pages) -> field token map
_CACHE: dict[tuple[str, str, float, bool], dict[str, Any]] = {}


def tokenize(text: str) -> list[str]:
    """Lowercased alphanumerics, camelCase split, stopwords dropped."""
    if not text:
        return []
    spaced = _CAMEL.sub(r"\1 \2", str(text))
    tokens = _TOKEN.findall(spaced.lower().replace("_", " "))
    return [tok for tok in tokens if len(tok) >= 2 and tok not in _STOP]


def _walk_outline(nodes: Iterable[Any]) -> tuple[list[str], list[str]]:
    titles: list[str] = []
    summaries: list[str] = []
    for node in nodes or []:
        if not isinstance(node, dict):
            continue
        title = node.get("title")
        if title:
            titles.append(str(title))
        summary = node.get("summary")
        if summary:
            summaries.append(str(summary))
        child_titles, child_summaries = _walk_outline(node.get("nodes") or [])
        titles.extend(child_titles)
        summaries.extend(child_summaries)
    return titles, summaries


def _store(client) -> Any:
    api = getattr(client, "_api", None)
    store = getattr(api, "_store", None)
    if store is None:
        raise TypeError("local ranker requires a local PageIndex client")
    return store


def _mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def _fields_for(client, doc: dict[str, Any], *, with_pages: bool) -> dict[str, Any]:
    store = _store(client)
    doc_id = str(doc.get("id") or "")
    doc_dir = store._docs / doc_id
    stamp = max(_mtime(doc_dir / "tree.json"), _mtime(doc_dir / "doc.json"),
                _mtime(doc_dir / "pages.json") if with_pages else 0.0)
    key = (str(store._root), doc_id, stamp, with_pages)
    cached = _CACHE.get(key)
    if cached is not None:
        return cached

    name = str(doc.get("name") or "")
    description = str(doc.get("description") or "")
    tree = store.get_tree(doc_id) or []
    titles, summaries = _walk_outline(tree)
    pages_text = ""
    if with_pages:
        pages_path = doc_dir / "pages.json"
        try:
            pages_size = pages_path.stat().st_size
        except OSError:
            pages_size = 0
        # Oversized OCR dumps (e.g. multi-thousand-page dictionaries) are
        # scored on outline/name only — materializing them for BM25 is a DoS.
        if 0 < pages_size <= _PAGE_JSON_MAX_BYTES:
            pages = store.get_pages(doc_id) or []
            pages_text = "\n".join(
                str(page.get("markdown") or "") for page in pages)
    fields = {
        "name": tokenize(name),
        "description": tokenize(description),
        "titles": tokenize(" ".join(titles)),
        "summaries": tokenize(" ".join(summaries)),
        "pages": tokenize(pages_text) if with_pages else [],
        "raw_name": name.lower(),
        "raw_blob": " ".join([name, description, *titles]).lower(),
    }
    if len(_CACHE) > 4000:
        _CACHE.clear()
    _CACHE[key] = fields
    return fields


def _df(docs_fields: list[dict[str, Any]], field: str) -> Counter:
    counts: Counter = Counter()
    for fields in docs_fields:
        counts.update(set(fields[field]))
    return counts


def _avgdl(docs_fields: list[dict[str, Any]], field: str) -> float:
    lengths = [len(fields[field]) or 1 for fields in docs_fields]
    return (sum(lengths) / len(lengths)) if lengths else 1.0


def _bm25(query: Counter, doc_tf: list[str], df: Counter, n_docs: int,
          avgdl: float) -> float:
    tf_map = Counter(doc_tf)
    dl = sum(tf_map.values()) or 1
    score = 0.0
    for term in query:
        tf = tf_map.get(term, 0)
        if tf == 0:
            continue
        n_qi = df.get(term, 0) or 1
        idf = math.log(1.0 + (n_docs - n_qi + 0.5) / (n_qi + 0.5))
        denom = tf + _K1 * (1.0 - _B + _B * dl / (avgdl or 1.0))
        score += idf * tf * (_K1 + 1.0) / denom
    return score


def _substring_bonus(query_tokens: list[str], fields: dict[str, Any]) -> float:
    bonus = 0.0
    raw_name = fields["raw_name"]
    raw_blob = fields["raw_blob"]
    seen = set()
    for term in query_tokens:
        if term in seen or len(term) < 4:
            continue
        seen.add(term)
        if term in raw_name:
            bonus += 2.5
        elif term in raw_blob:
            bonus += 0.6
    return bonus


def _score_docs(query_tokens: list[str], docs_fields: list[dict[str, Any]],
                field_names: tuple[str, ...]) -> list[float]:
    query = Counter(query_tokens)
    n_docs = len(docs_fields) or 1
    scores = [0.0] * len(docs_fields)
    for field in field_names:
        weight = _FIELD_WEIGHTS[field]
        df = _df(docs_fields, field)
        avgdl = _avgdl(docs_fields, field)
        for index, fields in enumerate(docs_fields):
            scores[index] += weight * _bm25(
                query, fields[field], df, n_docs, avgdl)
    for index, fields in enumerate(docs_fields):
        scores[index] += _substring_bonus(query_tokens, fields)
    return scores


def _normalize(scores: list[float]) -> list[float]:
    peak = max(scores) if scores else 0.0
    if peak <= 0:
        return [0.0] * len(scores)
    return [round(score / peak, 4) for score in scores]


def rank_documents(
    client,
    query: str,
    documents: list[dict[str, Any]],
    *,
    offset: int = 0,
    limit: int = 10,
) -> tuple[list[dict[str, Any]], int]:
    """Rank ``documents`` (meta dicts with ``id``) for ``query``.

    Returns ``(page, total)``. Each page entry is the original meta plus
    ``relevance`` in ``0..1``. Zero-score documents stay last in the
    original newest-first order.
    """
    query_tokens = tokenize(query)
    if not documents:
        return [], 0
    if not query_tokens:
        page = documents[offset:offset + limit]
        return [{**doc, "relevance": 0.0} for doc in page], len(documents)

    # Always score metadata/outline first. Page text is only loaded for the
    # top-_PAGE_RESTAGE candidates — never for every doc in a small folder.
    fields_list = [_fields_for(client, doc, with_pages=False)
                   for doc in documents]
    cheap_fields = ("name", "description", "titles", "summaries")
    scores = _score_docs(query_tokens, fields_list, cheap_fields)

    if any(score > 0 for score in scores):
        order = sorted(range(len(documents)), key=lambda i: scores[i],
                       reverse=True)
    else:
        # Body-only terms: cheap scores are all zero; still probe the first
        # restage window in the caller's newest-first order.
        order = list(range(len(documents)))
    restage = order[:_PAGE_RESTAGE]
    if restage:
        page_fields = [_fields_for(client, documents[i], with_pages=True)
                       for i in restage]
        page_scores = _score_docs(
            query_tokens, page_fields,
            cheap_fields + ("pages",))
        for local, index in enumerate(restage):
            scores[index] = page_scores[local]

    ranked_idx = sorted(
        range(len(documents)),
        key=lambda i: (scores[i], -i),
        reverse=True,
    )
    relevance = _normalize([scores[i] for i in ranked_idx])
    ranked = [{**documents[index], "relevance": relevance[pos]}
              for pos, index in enumerate(ranked_idx)]
    return ranked[offset:offset + limit], len(ranked)


def clear_cache() -> None:
    _CACHE.clear()
