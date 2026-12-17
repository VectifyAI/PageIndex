"""Local BM25-style ranker over a PageIndex document store.

Scores name, description, outline titles/summaries, and page text. No
embeddings and no extra LLM calls. Page BM25 is added to the full-candidate
score. It does not replace that score. Shallower titles outweigh deep
headings. Filename tokens also match as substrings so
``ImmediatePythonclass.pdf`` ranks for ``python`` without a usable
description.

Cheap-field tokens are cached per document in a compact ``tokens.json``
sidecar: a document-level term-frequency map plus the raw name/blob the
substring bonus needs. The sidecar is built when present and otherwise
computed and persisted lazily on first search, so documents indexed before
the sidecar existed are still scored instead of being skipped. Page counts
never go in that file. Books at or under the page-file cap still scan
``pages.json`` for the restage window. Larger books use ``page_terms.json``,
a document-level count map built once with the same tokenizer, so search
does not parse the page array. Those hits have no ``matched_pages`` hint.
Under-cap hits still carry a capped ``matched_pages`` spec.

A camelCase query word stays one token. ``asyncio.TaskGroup`` is
``asyncio`` and ``taskgroup``, not the fragment ``group``. Document text
still splits, which is how a plain word matches a camelCase filename.

When every cheap score is zero, oversized books are still scored from
``page_terms.json``, so a headword that is only in the body can rank.
That path scores by term frequency, without the usual length penalty, so
two mentions in a shorter book do not outrank five in a long dictionary.
Under-cap ``pages.json`` files are not parsed on that path.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Optional

# Unicode word characters minus underscore: keeps Cyrillic and accented
# Latin in tokens. CJK has no spaces, so a CJK run stays one token.
_TOKEN = re.compile(r"[^\W_]+")
_CAMEL = re.compile(r"([a-z])([A-Z])")
# A whole camelCase word, so a query can keep ``TaskGroup`` intact.
_CAMEL_WORD = re.compile(r"[A-Za-z0-9]*[a-z][A-Z][A-Za-z0-9]*")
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
    "titles": 3.5,       # outline depth 0 and 1
    "titles_deep": 1.5,  # outline depth 2 and below
    "summaries": 1.5,
    "pages": 1.0,
}
_CHEAP_FIELDS = ("name", "description", "titles", "titles_deep", "summaries")
# Whole-query phrase, larger than the per-term filename substring (2.5).
_PHRASE_NAME_BONUS = 4.0
_PHRASE_TITLE_BONUS = 1.5
# Max docs that get pages.json loaded for BM25 restaging. Never load every
# pages.json for a folder query — small folders used to take that path and
# peak at hundreds of MB on Dictionary-sized OCR dumps.
_PAGE_RESTAGE = 8
# Above this size, do not json.loads pages.json. A page_terms.json count
# map is built once and reused. The cap itself stays put.
_PAGE_JSON_MAX_BYTES = 1_500_000
# 2: Unicode tokenizer. Version-1 maps were built by the ASCII-only
# pattern and hold no non-Latin terms, so they must not be reused.
_PAGE_TERMS_VERSION = 2
_K1 = 1.4
_B = 0.75
# A headword that matches no title is a body-only hit. The usual length
# penalty lets two mentions in a shorter textbook outrank five in a
# long dictionary. On that path, score by term frequency.
_BODY_ONLY_B = 0.0
# Sidecar format version. Bump when the tokens.json shape changes so a
# stale sidecar is rebuilt rather than misread.
# 2: shallow vs deep titles, prefix_summary in the summary bag, raw_titles.
# 3: Unicode tokenizer. Version-2 maps were built by the ASCII-only
# pattern and hold no non-Latin terms, so they must not be reused.
_SIDECAR_VERSION = 3
# Cap matched_pages per hit so a broad query does not hand the agent a
# 150-page range; the top 5-8 highest-scoring pages are the useful hint.
_MATCHED_PAGES_CAP = 8

# (storage, doc_id, mtime, with_pages) -> field term-frequency map
_CACHE: dict[tuple[str, str, float, bool], dict[str, Any]] = {}


def _fold_plural(token: str) -> str:
    """queue/queues and box/boxes share a form. No general stemmer.

    Same s/es idea as the section highlighter: a longer token ending in
    ``s`` or in ``xes``/``zes``/``ches``/``shes``/``sses`` folds to the
    shorter form. ``queues`` drops ``s`` (not ``es``); ``boxes`` drops ``es``.
    """
    if len(token) <= 3:
        return token
    if len(token) > 4 and (
        token.endswith("xes") or token.endswith("zes")
        or token.endswith("ches") or token.endswith("shes")
        or token.endswith("sses")
    ):
        return token[:-2]
    if len(token) > 4 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    """Lowercased word tokens of any script, camelCase split, stopwords
    dropped."""
    if not text:
        return []
    spaced = _CAMEL.sub(r"\1 \2", str(text))
    tokens = _TOKEN.findall(spaced.lower().replace("_", " "))
    return [_fold_plural(tok) for tok in tokens
            if len(tok) >= 2 and tok not in _STOP]


def tokenize_query(text: str) -> list[str]:
    """Query tokens. A camelCase word stays whole.

    ``asyncio.TaskGroup`` becomes ``asyncio`` and ``taskgroup``. The split
    pieces ``task`` and ``group`` are not query terms, so a book about
    human groups cannot outrank the identifier. Document text still uses
    :func:`tokenize`, which does split.
    """
    if not text:
        return []
    flattened = _CAMEL_WORD.sub(lambda match: match.group(0).lower(), str(text))
    return tokenize(flattened)


def _walk_outline(nodes: Iterable[Any], depth: int = 0
                  ) -> tuple[list[str], list[str], list[str]]:
    """High titles (depth 0–1), deep titles, and summary text.

    ``prefix_summary`` is indexed with ``summary``. Deep headings stay in
    their own bag so a chapter title outranks a nested mention.
    """
    high: list[str] = []
    deep: list[str] = []
    summaries: list[str] = []
    for node in nodes or []:
        if not isinstance(node, dict):
            continue
        title = node.get("title")
        if title:
            (high if depth <= 1 else deep).append(str(title))
        for key in ("summary", "prefix_summary"):
            text = node.get(key)
            if text:
                summaries.append(str(text))
        child_high, child_deep, child_summaries = _walk_outline(
            node.get("nodes") or [], depth + 1)
        high.extend(child_high)
        deep.extend(child_deep)
        summaries.extend(child_summaries)
    return high, deep, summaries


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


# ── token sidecar (tokens.json) ──

def _load_sidecar(store, doc_id: str, cheap_stamp: float) -> Optional[dict]:
    """The persisted sidecar for ``doc_id`` when it is current, else None.

    Current means the right version and built from the same tree/doc mtimes
    the caller sees, so an edited or re-indexed document rebuilds instead of
    serving a stale map."""
    data = store.get_tokens(doc_id)
    if not isinstance(data, dict):
        return None
    if data.get("version") != _SIDECAR_VERSION:
        return None
    stamp = data.get("src_stamp")
    if not isinstance(stamp, (int, float)) or isinstance(stamp, bool):
        return None
    if abs(float(stamp) - cheap_stamp) > 1e-6:
        return None
    if not isinstance(data.get("fields"), dict):
        return None
    return data


def _build_sidecar(store, doc_id: str, cheap_stamp: float) -> dict:
    """Compute and persist a document's cheap-field term-frequency map.

    Reads doc.json and tree.json only — never pages.json — so building it
    is cheap even for a huge book. A write failure degrades to an
    in-memory map; the sidecar is a cache, not a requirement."""
    meta = store.get_meta(doc_id) or {}
    tree = store.get_tree(doc_id) or []
    high_titles, deep_titles, summaries = _walk_outline(tree)
    all_titles = high_titles + deep_titles
    name = str(meta.get("name") or "")
    description = str(meta.get("description") or "")
    sidecar: dict[str, Any] = {
        "version": _SIDECAR_VERSION,
        "src_stamp": cheap_stamp,
        "fields": {
            "name": Counter(tokenize(name)),
            "description": Counter(tokenize(description)),
            "titles": Counter(tokenize(" ".join(high_titles))),
            "titles_deep": Counter(tokenize(" ".join(deep_titles))),
            "summaries": Counter(tokenize(" ".join(summaries))),
        },
        "raw_name": name.lower(),
        "raw_blob": " ".join([name, description, *all_titles]).lower(),
        "raw_titles": [title.lower() for title in all_titles],
        "page_count": meta.get("pageNum") or 0,
    }
    try:
        store.save_tokens(doc_id, sidecar)
    except OSError:
        pass
    return sidecar


def _count_page_terms(pages_path: Path) -> Counter:
    """Term counts for one pages.json. Does not json.loads the array."""
    decoder = json.JSONDecoder()
    with pages_path.open("r", encoding="utf-8") as handle:
        text = handle.read()
    index = text.find("[")
    index = index + 1 if index >= 0 else 0
    counts: Counter = Counter()
    length = len(text)
    while index < length:
        while index < length and text[index] in " \t\r\n,":
            index += 1
        if index >= length or text[index] == "]":
            break
        obj, index = decoder.raw_decode(text, index)
        if isinstance(obj, dict):
            counts.update(tokenize(str(obj.get("markdown") or "")))
    return counts


def _stamp_matches(payload: dict, size: int, mtime_ns: int) -> Counter | None:
    if payload.get("version") != _PAGE_TERMS_VERSION:
        return None
    if payload.get("size") != size or payload.get("mtime_ns") != mtime_ns:
        return None
    terms = payload.get("terms")
    if not isinstance(terms, dict):
        return None
    counts: Counter = Counter()
    for key, value in terms.items():
        if (
            not isinstance(key, str)
            or isinstance(value, bool)
            or not isinstance(value, int)
            or value <= 0
        ):
            return None
        counts[key] = value
    return counts


def _page_term_counts(store: Any, doc_id: str, pages_path: Path) -> Counter:
    """Document-level page counts. Builds page_terms.json once, then reuses it."""
    try:
        stat = pages_path.stat()
    except OSError:
        return Counter()
    size = stat.st_size
    mtime_ns = getattr(stat, "st_mtime_ns", int(stat.st_mtime * 1e9))
    payload = store.get_page_terms(doc_id)
    if isinstance(payload, dict):
        loaded = _stamp_matches(payload, size, mtime_ns)
        if loaded is not None:
            return loaded
    try:
        counts = _count_page_terms(pages_path)
    except (OSError, ValueError, json.JSONDecodeError):
        return Counter()
    try:
        store.save_page_terms(doc_id, {
            "version": _PAGE_TERMS_VERSION,
            "size": size,
            "mtime_ns": mtime_ns,
            "terms": dict(counts),
        })
    except OSError:
        pass
    return counts


def _fields_for(client, doc: dict[str, Any], *, with_pages: bool) -> dict[str, Any]:
    store = _store(client)
    doc_id = str(doc.get("id") or "")
    doc_dir = store._docs / doc_id
    tree_mtime = _mtime(doc_dir / "tree.json")
    doc_mtime = _mtime(doc_dir / "doc.json")
    pages_mtime = _mtime(doc_dir / "pages.json") if with_pages else 0.0
    cheap_stamp = max(tree_mtime, doc_mtime)
    key = (str(store._root), doc_id, max(tree_mtime, doc_mtime, pages_mtime),
           with_pages)
    cached = _CACHE.get(key)
    if cached is not None:
        return cached

    # Lazy fallback: documents indexed before the sidecar existed get it
    # built and persisted here on first search rather than skipped.
    sidecar = _load_sidecar(store, doc_id, cheap_stamp)
    if sidecar is None:
        sidecar = _build_sidecar(store, doc_id, cheap_stamp)
    fields_map = sidecar.get("fields") or {}
    fields: dict[str, Any] = {
        "name": fields_map.get("name") or {},
        "description": fields_map.get("description") or {},
        "titles": fields_map.get("titles") or {},
        "titles_deep": fields_map.get("titles_deep") or {},
        "summaries": fields_map.get("summaries") or {},
        "pages": {},
        "raw_name": str(sidecar.get("raw_name") or ""),
        "raw_blob": str(sidecar.get("raw_blob") or ""),
        "raw_titles": [str(title) for title in (sidecar.get("raw_titles") or [])],
    }
    if with_pages:
        pages_path = doc_dir / "pages.json"
        try:
            pages_size = pages_path.stat().st_size
        except OSError:
            pages_size = 0
        # At or under the cap, parse the page array (matched_pages needs it).
        # Over the cap, use the document-level count map and do not parse it.
        if pages_size > _PAGE_JSON_MAX_BYTES:
            fields["pages"] = _page_term_counts(store, doc_id, pages_path)
        elif 0 < pages_size <= _PAGE_JSON_MAX_BYTES:
            pages = store.get_pages(doc_id) or []
            texts: list[str] = []
            page_tfs: dict[Any, Counter] = {}
            for page in pages:
                markdown = str(page.get("markdown") or "")
                texts.append(markdown)
                page_index = page.get("page_index")
                toks = tokenize(markdown)
                if toks and page_index is not None:
                    page_tfs[page_index] = Counter(toks)
            fields["pages"] = Counter(tokenize("\n".join(texts)))
            # Per-page maps stay in memory for the restage window only; they
            # are never written to the sidecar, keeping it compact.
            fields["_page_tfs"] = page_tfs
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
    lengths = []
    for fields in docs_fields:
        value = fields[field]
        # A field is a term-frequency map; its length for BM25 is the total
        # token count (sum of counts), not the number of distinct terms.
        total = sum(value.values()) if isinstance(value, dict) else len(value)
        lengths.append(total or 1)
    return (sum(lengths) / len(lengths)) if lengths else 1.0


def _bm25(query: Counter, doc_tf: Any, df: Counter, n_docs: int,
          avgdl: float, *, b: float = _B) -> float:
    dl = (sum(doc_tf.values()) if isinstance(doc_tf, dict)
          else sum(Counter(doc_tf).values())) or 1
    score = 0.0
    for term in query:
        tf = doc_tf.get(term, 0)
        if tf == 0:
            continue
        n_qi = df.get(term, 0) or 1
        idf = math.log(1.0 + (n_docs - n_qi + 0.5) / (n_qi + 0.5))
        denom = tf + _K1 * (1.0 - b + b * dl / (avgdl or 1.0))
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


def _phrase_bonus(query: str, fields: dict[str, Any]) -> float:
    """Boost when the whole query sits in the filename, else in one title."""
    phrase = " ".join((query or "").lower().split())
    if len(phrase) < 4:
        return 0.0
    if phrase in str(fields.get("raw_name") or ""):
        return _PHRASE_NAME_BONUS
    for title in fields.get("raw_titles") or []:
        if phrase in title:
            return _PHRASE_TITLE_BONUS
    return 0.0


def _score_docs(query_tokens: list[str], docs_fields: list[dict[str, Any]],
                field_names: tuple[str, ...], *, query: str = "") -> list[float]:
    query_counts = Counter(query_tokens)
    n_docs = len(docs_fields) or 1
    scores = [0.0] * len(docs_fields)
    for field in field_names:
        weight = _FIELD_WEIGHTS[field]
        df = _df(docs_fields, field)
        avgdl = _avgdl(docs_fields, field)
        for index, fields in enumerate(docs_fields):
            scores[index] += weight * _bm25(
                query_counts, fields[field], df, n_docs, avgdl)
    for index, fields in enumerate(docs_fields):
        scores[index] += _substring_bonus(query_tokens, fields)
        scores[index] += _phrase_bonus(query, fields)
    return scores


def _normalize(scores: list[float]) -> list[float]:
    peak = max(scores) if scores else 0.0
    if peak <= 0:
        return [0.0] * len(scores)
    return [round(score / peak, 4) for score in scores]


def _pages_spec(fields: dict[str, Any], query_tokens: list[str],
                limit: int) -> Optional[str]:
    """Format the top ``limit`` pages of a restaged document by term match.

    Uses the per-page maps already loaded for restaging (no extra
    pages.json read) and caps the result so a broad query hands the agent a
    short range instead of a 150-page span."""
    page_tfs = fields.get("_page_tfs")
    if not page_tfs:
        return None
    query = Counter(query_tokens)
    scored = []
    for page_index, tf in page_tfs.items():
        hits = sum(tf.get(term, 0) for term in query)
        if hits > 0:
            scored.append((hits, page_index))
    if not scored:
        return None
    scored.sort(key=lambda row: (-row[0], row[1]))
    top = sorted(page_index for _, page_index in scored[:limit])
    from .agent_tools import _format_page_spec  # lazy: avoid an import cycle
    return _format_page_spec(top)


def _oversized_indexes(client, documents: list[dict[str, Any]]) -> list[int]:
    """Documents whose pages.json is over the full-parse cap."""
    store = _store(client)
    indexes = []
    for index, doc in enumerate(documents):
        path = store._docs / str(doc.get("id") or "") / "pages.json"
        try:
            size = path.stat().st_size
        except OSError:
            continue
        if size > _PAGE_JSON_MAX_BYTES:
            indexes.append(index)
    return indexes


def _contribute_page_scores(client, documents, indexes, query_tokens, scores,
                            matched, *, b: float = _B) -> None:
    """Add page BM25 for ``indexes`` onto ``scores``. Oversized books use
    the term-count sidecar; under-cap books in this list are parsed."""
    if not indexes:
        return
    page_fields = [_fields_for(client, documents[i], with_pages=True)
                   for i in indexes]
    query_counts = Counter(query_tokens)
    n_page = len(page_fields) or 1
    page_df = _df(page_fields, "pages")
    page_avg = _avgdl(page_fields, "pages")
    page_weight = _FIELD_WEIGHTS["pages"]
    for local, index in enumerate(indexes):
        scores[index] += page_weight * _bm25(
            query_counts, page_fields[local]["pages"],
            page_df, n_page, page_avg, b=b)
        spec = _pages_spec(page_fields[local], query_tokens, _MATCHED_PAGES_CAP)
        if spec:
            matched[str(documents[index].get("id"))] = spec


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
    ``relevance`` in ``0..1`` and, for restaged documents, ``matched_pages``
    (a capped ``"1-3,7"`` spec of the highest-scoring pages). Hits with
    relevance ``<= 0`` are dropped before ``offset`` and ``limit``.
    ``total`` is how many matches remain, not the size of ``documents``."""
    query_tokens = tokenize_query(query)
    if not documents or not query_tokens:
        return [], 0

    # Always score metadata/outline first, on the full candidate set.
    # Page text is an extra on that score for the top-_PAGE_RESTAGE hits
    # only — never a replacement computed with 8-document IDF. When every
    # cheap score is zero, only oversized books are scored, from
    # page_terms.json, so a body-only headword can still rank.
    fields_list = [_fields_for(client, doc, with_pages=False)
                   for doc in documents]
    scores = _score_docs(
        query_tokens, fields_list, _CHEAP_FIELDS, query=query)

    matched: dict[str, str] = {}
    if any(score > 0 for score in scores):
        order = sorted(range(len(documents)), key=lambda i: scores[i],
                       reverse=True)
        _contribute_page_scores(
            client, documents, order[:_PAGE_RESTAGE], query_tokens, scores,
            matched)
    else:
        # No length penalty: more uses of the word stay ahead of a
        # shorter book that only mentions it.
        _contribute_page_scores(
            client, documents, _oversized_indexes(client, documents),
            query_tokens, scores, matched, b=_BODY_ONLY_B)

    ranked_idx = sorted(
        range(len(documents)),
        key=lambda i: (scores[i], -i),
        reverse=True,
    )
    relevance = _normalize([scores[i] for i in ranked_idx])
    ranked = []
    for position, index in enumerate(ranked_idx):
        score = relevance[position]
        if score <= 0:
            continue
        entry = {**documents[index], "relevance": score}
        spec = matched.get(str(documents[index].get("id")))
        if spec:
            entry["matched_pages"] = spec
        ranked.append(entry)
    return ranked[offset:offset + limit], len(ranked)


def clear_cache() -> None:
    _CACHE.clear()