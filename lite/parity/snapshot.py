"""Canonical JSON snapshots of flash's state, the format the Rust port writes too.

Every object is written field by field under its Python slot names, so the Rust
structs keep those names and a diff points at one field. Objects that several
places hold (a page's blocks in reading order, a line's anchor span, a token's
line) are written once where they live and as indices everywhere else.
"""
from __future__ import annotations

import math

# Lazily filled caches: when they get filled differs by implementation.
SKIP = {
    "Block": {"dominant_style_cache", "dominant_size_cache", "token_text_cache",
              "deaccented_text_cache", "cache_slot", "tokens_cache"},
    "PageView": {"blocks", "neighbor_cache", "text", "annotations", "option_slot"},
}


def slots(obj):
    out = []
    for cls in reversed(type(obj).__mro__):
        s = cls.__dict__.get("__slots__", ())
        out.extend([s] if isinstance(s, str) else s)
    return [s for s in out if s not in ("__weakref__", "__dict__")]


def num(x):
    if isinstance(x, bool):
        return x
    if isinstance(x, float):
        if math.isnan(x):
            return "NaN"
        if math.isinf(x):
            return "inf" if x > 0 else "-inf"
    return x


class Snapshot:
    def __init__(self, pages):
        self.pages = pages
        self.block_at, self.line_at, self.span_at = {}, {}, {}
        for page in pages:
            for block in page.output_slot or []:
                key = [page.page_index, block.orig_index]
                self.block_at[id(block)] = key
                for li, line in enumerate(block.primary_slot):
                    self.line_at[id(line)] = key + [li]
                    for si, span in enumerate(line.primary_slot):
                        self.span_at.setdefault(id(span), key + [li, si])

    # --- references ------------------------------------------------------
    def ref(self, obj):
        name = type(obj).__name__
        table = {"Block": self.block_at, "Line": self.line_at, "Span": self.span_at}.get(name)
        if table is not None and id(obj) in table:
            return {"$" + name.lower(): table[id(obj)]}
        if name == "PageView":
            return {"$page": obj.page_index}
        return None

    # --- values ----------------------------------------------------------
    def value(self, v, owner=None):
        if v is None or isinstance(v, (bool, int, float, str)):
            return num(v)
        if isinstance(v, (list, tuple)):
            return [self.value(x, owner) for x in v]
        if isinstance(v, (set, frozenset)):
            return sorted((self.value(x, owner) for x in v), key=repr)
        if isinstance(v, dict):
            return [[self.value(k, owner), self.value(x, owner)] for k, x in v.items()]
        r = self.ref(v)
        if r is not None:
            return r
        return self.obj(v)

    def page(self, page):
        out = {"$type": "PageView"}
        for s in slots(page):
            if s in SKIP["PageView"] or not hasattr(page, s):
                continue
            v = getattr(page, s)
            if s == "output_slot":
                out[s] = [self.block(b) for b in v or []]
            elif s == "secondary_slot":
                out[s] = [b.orig_index for b in v or []]
            elif s == "lines":
                out[s] = [self.ref(l) or self.obj(l) for l in v or []]
            else:
                out[s] = self.value(v)
        return out

    def block(self, b):
        out = {"$type": "Block"}
        for s in slots(b):
            if s in SKIP["Block"] or not hasattr(b, s):
                continue
            v = getattr(b, s)
            out[s] = [self.obj(line) for line in v] if s == "primary_slot" else self.value(v)
        return out

    def obj(self, o):
        """Lines hold their spans inline; everything else is generic."""
        name = type(o).__name__
        out = {"$type": name}
        for s in slots(o):
            if s in SKIP.get(name, ()) or not hasattr(o, s):
                continue
            v = getattr(o, s)
            if name == "Line" and s == "primary_slot":
                out[s] = [self.obj(sp) for sp in v]
            elif name == "Line" and s == "alignment_slot" and v is not None:
                out[s] = {"$index": next(i for i, sp in enumerate(o.primary_slot) if sp is v)}
            else:
                out[s] = self.value(v)
        return out


def snapshot_pages(pages, doc_stats=None, with_tokens=False):
    snap = Snapshot(pages)
    out = {"pages": [snap.page(p) for p in pages]}
    if doc_stats is not None:
        out["doc_stats"] = snap.value(doc_stats)
    if with_tokens:
        from pageindex.flash.tokens import tokenize_block
        out["tokens"] = [[snap.value(tokenize_block(b)) for b in p.output_slot or []] for p in pages]
    return out
