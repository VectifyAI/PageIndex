//! Style clusters, outline contexts, the numbering trie and the outline
//! state (`style_context.py`). Candidates are named by their arena index.

use crate::hash::HashMap;

use crate::hash::IndexMap;

use super::candidates::*;
use crate::classification::DocumentState;
use crate::model::*;
use crate::py::{self, tuple_eq, tuple_lt};

/// A style cluster's sort key: `(heading_score, heading_order_key)`.
pub type SKey = [f64; 7];

pub fn skey(doc: &DocumentState, c: &HeadingCandidate) -> SKey {
    let o = heading_order_key(doc, c);
    [cand_score(doc, c), o[0], o[1], o[2], o[3], o[4], o[5]]
}

/// A sorted list of `(key, item)`, set-like by key (`SortedKeyList` as used here).
#[derive(Debug, Clone, Default)]
pub struct SortedKeys<const N: usize> {
    pub items: Vec<([f64; N], usize)>,
}

impl<const N: usize> SortedKeys<N> {
    pub fn bisect_left(&self, k: &[f64; N]) -> usize {
        py::bisect_left(self.items.len(), |i| i, |&i| tuple_lt(&self.items[i].0, k))
    }
    pub fn bisect_right(&self, k: &[f64; N]) -> usize {
        py::bisect_right(self.items.len(), |i| i, |&i| tuple_lt(k, &self.items[i].0))
    }
    /// Add unless an item with an equal key is at the insertion point.
    pub fn add_unique(&mut self, k: [f64; N], item: usize) {
        let idx = self.bisect_left(&k);
        if idx >= self.items.len() || !tuple_eq(&self.items[idx].0, &k) {
            let pos = self.bisect_right(&k);
            self.items.insert(pos, (k, item));
        }
    }
    pub fn len(&self) -> usize {
        self.items.len()
    }
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }
}

/// `StyleCluster`.
#[derive(Debug, Clone, Default)]
pub struct StyleCluster {
    /// Signature -> candidate.
    pub state_slot: HashMap<String, CandId>,
    pub secondary_slot: SortedKeys<7>,
    /// Earliest by heading order.
    pub primary_slot: Option<CandId>,
    /// Latest by heading order.
    pub tertiary_slot: Option<CandId>,
}

impl StyleCluster {
    pub fn size(&self) -> usize {
        self.secondary_slot.len()
    }

    pub fn add(&mut self, doc: &DocumentState, arena: &[HeadingCandidate], c: CandId) {
        let h = &arena[c];
        self.state_slot.insert(heading_signature(doc, h), c);
        self.secondary_slot.add_unique(skey(doc, h), c);
        if self.primary_slot.map_or(true, |p| compare_heading_order(doc, h, &arena[p]) < 0.0) {
            self.primary_slot = Some(c);
        }
        if self.tertiary_slot.map_or(true, |t| compare_heading_order(doc, h, &arena[t]) > 0.0) {
            self.tertiary_slot = Some(c);
        }
    }

    /// A matching signature within 20 pages.
    pub fn has_nearby_duplicate(&self, doc: &DocumentState, arena: &[HeadingCandidate], c: CandId) -> bool {
        let h = &arena[c];
        match self.state_slot.get(&heading_signature(doc, h)) {
            Some(&e) => (h.page_index(doc) - arena[e].page_index(doc)).abs() < 20,
            None => false,
        }
    }
}

/// `is_in_oo_range`: within the cluster's heading-order range.
pub fn is_in_oo_range(doc: &DocumentState, arena: &[HeadingCandidate], s: &StyleCluster, c: CandId) -> bool {
    let (Some(lo), Some(hi)) = (s.primary_slot, s.tertiary_slot) else { return false };
    let h = &arena[c];
    compare_heading_order(doc, h, &arena[lo]) >= 0.0 && compare_heading_order(doc, h, &arena[hi]) <= 0.0
}

/// `has_style_neighbor`: a compatible candidate within `tol` of the heading score.
pub fn has_style_neighbor(doc: &DocumentState, arena: &[HeadingCandidate], style: &StyleCluster, c: CandId, tol: f64) -> bool {
    let h = &arena[c];
    let mb = h.block(doc);
    let score = heading_score(mb);
    // 0: go on; 1: stop; 2: stop, matched.
    let fcheck = |item: CandId| -> u8 {
        let it = &arena[item];
        let lb = it.block(doc);
        if (score - heading_score(lb)).abs() >= tol {
            return 1;
        }
        let ok = if (heading_score(mb) - heading_score(lb)).abs() >= tol {
            false
        } else if !h.numbering.is_empty() && !it.numbering.is_empty() {
            h.r#type == it.r#type && h.numbering.len() == it.numbering.len()
        } else if (h.numbering.is_empty() && it.numbering.len() > 1) || (it.numbering.is_empty() && h.numbering.len() > 1) {
            false
        } else {
            let (a, b) = (mb.isolated_centered, lb.isolated_centered);
            if a || b {
                a == b
            } else if dominant_style_of(mb) == dominant_style_of(lb) {
                true
            } else if font_style(first_span_of(mb)) != font_style(first_span_of(lb)) {
                false
            } else {
                (dominant_font_size(mb) - dominant_font_size(lb)).abs() < tol
            }
        };
        if ok {
            2
        } else {
            0
        }
    };
    let mut matched = false;
    let items = &style.secondary_slot.items;
    let idx = style.secondary_slot.bisect_right(&skey(doc, h));
    for i in idx..items.len() {
        let r = fcheck(items[i].1);
        if r != 0 {
            matched = r == 2;
            break;
        }
    }
    if !matched {
        for i in (0..idx).rev() {
            let r = fcheck(items[i].1);
            if r != 0 {
                matched = r == 2;
                break;
            }
        }
    }
    matched
}

/// `OutlineContext`: chapter, appendix, numbered and other clusters.
#[derive(Debug, Clone, Default)]
pub struct OutlineContext {
    /// type 10.
    pub secondary_slot: StyleCluster,
    /// type 8.
    pub primary_slot: StyleCluster,
    /// numbered.
    pub auxiliary_slot: StyleCluster,
    /// everything else.
    pub tertiary_slot: StyleCluster,
}

impl OutlineContext {
    pub fn new(doc: &DocumentState, arena: &[HeadingCandidate], headings: &[CandId]) -> OutlineContext {
        let mut ctx = OutlineContext::default();
        for &h in headings {
            ctx.add(doc, arena, h);
        }
        ctx
    }
    pub fn bucket(&self, arena: &[HeadingCandidate], c: CandId) -> &StyleCluster {
        let h = &arena[c];
        if h.r#type == 10 {
            &self.secondary_slot
        } else if h.r#type == 8 {
            &self.primary_slot
        } else if !h.numbering.is_empty() {
            &self.auxiliary_slot
        } else {
            &self.tertiary_slot
        }
    }
    fn bucket_mut(&mut self, arena: &[HeadingCandidate], c: CandId) -> &mut StyleCluster {
        let h = &arena[c];
        if h.r#type == 10 {
            &mut self.secondary_slot
        } else if h.r#type == 8 {
            &mut self.primary_slot
        } else if !h.numbering.is_empty() {
            &mut self.auxiliary_slot
        } else {
            &mut self.tertiary_slot
        }
    }
    pub fn add(&mut self, doc: &DocumentState, arena: &[HeadingCandidate], c: CandId) {
        self.bucket_mut(arena, c).add(doc, arena, c);
    }
    pub fn has_nearby_duplicate(&self, doc: &DocumentState, arena: &[HeadingCandidate], c: CandId) -> bool {
        self.bucket(arena, c).has_nearby_duplicate(doc, arena, c)
    }
}

/// `has_conflict_in_context`.
pub fn has_conflict_in_context(doc: &DocumentState, arena: &[HeadingCandidate], ctx: &OutlineContext, c: CandId) -> bool {
    let h = &arena[c];
    if h.r#type != 10 && is_in_oo_range(doc, arena, &ctx.secondary_slot, c) {
        return true;
    }
    if h.r#type != 8 && is_in_oo_range(doc, arena, &ctx.primary_slot, c) {
        return true;
    }
    if h.numbering.is_empty() && is_in_oo_range(doc, arena, &ctx.auxiliary_slot, c) {
        return true;
    }
    false
}

/// `is_compatible_with_context`.
pub fn is_compatible_with_context(doc: &DocumentState, arena: &[HeadingCandidate], ctx: &OutlineContext, c: CandId) -> bool {
    if has_conflict_in_context(doc, arena, ctx, c) {
        return false;
    }
    let s = ctx.bucket(arena, c);
    if !s.has_nearby_duplicate(doc, arena, c) && has_style_neighbor(doc, arena, s, c, 1.0) {
        return true;
    }
    if arena[c].numbering.len() == 1 && has_style_neighbor(doc, arena, &ctx.tertiary_slot, c, 1.0) {
        return true;
    }
    false
}

/// A numbering value as a map key (ints and equal floats alike).
fn nkey(v: f64) -> u64 {
    (if v == 0.0 { 0.0f64 } else { v }).to_bits()
}

/// `NumberingTrie`.
#[derive(Debug, Clone, Default)]
pub struct NumberingTrie {
    pub primary_slot: IndexMap<u64, NumberingTrie>,
    pub secondary_slot: i64,
}

pub fn insert_numbering(t: &mut NumberingTrie, num: &[f64], index: usize) {
    if index == num.len() {
        t.secondary_slot += 1;
        return;
    }
    let child = t.primary_slot.entry(nkey(num[index])).or_default();
    insert_numbering(child, num, index + 1);
}

pub fn count_sibling_numberings(t: &NumberingTrie, num: &[f64], index: usize) -> i64 {
    if index as i64 >= num.len() as i64 - 1 {
        return t.primary_slot.values().filter(|r| r.secondary_slot > 0).count() as i64;
    }
    match t.primary_slot.get(&nkey(num[index])) {
        Some(r) => count_sibling_numberings(r, num, index + 1),
        None => 0,
    }
}

/// A cluster: a labeled anchor and the candidates up to the next one.
#[derive(Debug, Clone, Default)]
pub struct Cluster {
    pub labeled_anchor: Option<OutlineNode>,
    pub cluster_candidates: Vec<CandId>,
}

/// `OutlineState`.
#[derive(Debug, Clone)]
pub struct OutlineState {
    /// Font style -> `(size, heading order)` keyed headings.
    pub state_slot: IndexMap<String, SortedKeys<7>>,
    pub cache_slot: NumberingTrie,
    /// First page.
    pub previous_slot: f64,
    /// Last page.
    pub option_slot: f64,
    /// A prominent heading was seen.
    pub measure_slot: bool,
    pub secondary_slot: f64,
    /// Last single-level numbered heading.
    pub auxiliary_slot: Option<CandId>,
    pub tertiary_slot: f64,
    /// Last heading pushed.
    pub primary_slot: Option<CandId>,
}

impl OutlineState {
    pub fn new(doc: &DocumentState, arena: &[HeadingCandidate], clusters: &[Cluster]) -> OutlineState {
        let mut s = OutlineState {
            state_slot: IndexMap::default(),
            cache_slot: NumberingTrie::default(),
            previous_slot: f64::INFINITY,
            option_slot: f64::NEG_INFINITY,
            measure_slot: false,
            secondary_slot: 0.0,
            auxiliary_slot: None,
            tertiary_slot: 0.0,
            primary_slot: None,
        };
        for c in clusters {
            if let Some(a) = c.labeled_anchor {
                apply_heading_to_state(doc, arena, &mut s, a.heading);
            }
            for &h in &c.cluster_candidates {
                apply_heading_to_state(doc, arena, &mut s, h);
            }
        }
        s
    }
}

/// `_apply_heading_to_state`.
fn apply_heading_to_state(doc: &DocumentState, arena: &[HeadingCandidate], state: &mut OutlineState, c: CandId) {
    let h = &arena[c];
    let b = h.block(doc);
    let mut seen: Vec<String> = Vec::new();
    for tl in [h.prefix(doc), h.title(doc)].into_iter().flatten() {
        for tok in tl.iter() {
            if tok.line() != Some(0) {
                break;
            }
            if tok.r#type != 2 {
                continue;
            }
            for a in &tok.anchor_ranges {
                if a.line != Some(0) {
                    break;
                }
                let span = crate::heading_detection::span_at(b, a.anchor_span.unwrap());
                let style = style_key(span);
                if seen.contains(&style) {
                    continue;
                }
                seen.push(style);
                let fs = font_style(span);
                let o = heading_order_key(doc, h);
                let key = [span.font_size, o[0], o[1], o[2], o[3], o[4], o[5]];
                state.state_slot.entry(fs).or_default().add_unique(key, c);
            }
        }
    }
    if h.r#type == 1 && !h.numbering.is_empty() {
        insert_numbering(&mut state.cache_slot, &h.numbering, 0);
    }
    state.previous_slot = py::min(state.previous_slot, h.page_index(doc) as f64);
    state.option_slot = py::max(state.option_slot, h.page_index(doc) as f64);
    if !state.measure_slot {
        state.measure_slot = h.is_prominent;
    }
}
