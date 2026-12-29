//! Body headings found by style cliques, and the partition of candidates
//! around labeled headings (`cliques.py`).

use crate::hash::{HashMap, HashSet};

use super::candidates::*;
use super::style_context::*;
use crate::classification::{tokens_of, DocumentState};
use crate::heading_detection::{is_cover_page, is_sentence_like, span_at, PageNeighborMap};
use crate::model::*;
use crate::py;
use crate::unicode::py_len;

/// `block_style_signature`: dominant style and caps-heavy state.
pub fn block_style_signature(b: &Block) -> String {
    format!("{} {}", dominant_style_of(b), if is_caps_heavy(&b.char_stats) { "true" } else { "false" })
}

/// `matches_nearby_heading`.
pub fn matches_nearby_heading<'a, I: Iterator<Item = &'a HeadingCandidate>>(doc: &DocumentState, b: &Block, sig: &str, sentence_like: bool, cands: I) -> bool {
    for c in cands {
        if c.r#type == 5 || c.is_prominent {
            return false;
        }
        if !c.numbering.is_empty() {
            continue;
        }
        let other = c.block(doc);
        if sig != block_style_signature(other) || (sentence_like && is_sentence_like(other)) {
            continue;
        }
        if info_weight(&b.char_stats) >= py::max(100.0, 4.0 * info_weight(&other.char_stats)) {
            continue;
        }
        return true;
    }
    false
}

/// `can_share_heading_style`.
pub fn can_share_heading_style(blocks: &[Block], h: &Block, other: Option<&Block>, nm: &PageNeighborMap) -> bool {
    let Some(o) = other else { return false };
    if !y_overlaps(h, o) || dominant_style_of(h) != dominant_style_of(o) {
        return false;
    }
    let ha = nm.above(h).map(|i| &blocks[i]);
    let oa = nm.above(o).map(|i| &blocks[i]);
    let hri = nm.right(h);
    let ori = nm.right(o);
    let hr = hri.map(|i| &blocks[i]);
    let or = ori.map(|i| &blocks[i]);
    if ha.map_or(false, |b| b.marker_slot != 0)
        || oa.map_or(false, |b| b.marker_slot != 0)
        || hr.map_or(false, |b| b.marker_slot != 0)
        || or.map_or(false, |b| b.marker_slot != 0)
    {
        return true;
    }
    if hri != ori && hr.map_or(false, |b| b.is_body_paragraph) && or.map_or(false, |b| b.is_body_paragraph) {
        return false;
    }
    true
}

/// `heading_precedes_line`.
fn heading_precedes_line(doc: &DocumentState, c: &HeadingCandidate, page_index: i64, b: &Block) -> bool {
    let pi = c.page_index(doc);
    if pi < page_index {
        return true;
    }
    if pi != page_index {
        return false;
    }
    compare_block_order(c.block(doc), b) < 0.0
}

/// `CliqueFilterContext`.
pub struct CliqueFilterContext {
    /// Candidate blocks.
    pub state_slot: HashSet<At>,
    /// Style signature -> count of unnumbered candidates.
    pub tertiary_slot: HashMap<String, i64>,
    /// In reading order.
    pub candidates: Vec<CandId>,
}

impl CliqueFilterContext {
    pub fn new(doc: &DocumentState, arena: &[HeadingCandidate], candidates: Vec<CandId>) -> CliqueFilterContext {
        let mut s = HashSet::default();
        let mut t: HashMap<String, i64> = HashMap::default();
        for &c in &candidates {
            let h = &arena[c];
            s.insert(h.group_slot);
            if h.has_numbering || !h.numbering.is_empty() {
                continue;
            }
            *t.entry(block_style_signature(h.block(doc))).or_insert(0) += 1;
        }
        CliqueFilterContext { state_slot: s, tertiary_slot: t, candidates }
    }
}

/// `detect_body_headings`.
pub fn detect_body_headings(doc: &DocumentState, arena: &[HeadingCandidate], fc: &CliqueFilterContext) -> Vec<HeadingCandidate> {
    let mut out = Vec::new();
    let cands = &fc.candidates;
    if cands.is_empty() {
        return out;
    }
    let mut before = 0usize;
    for (pp, page) in doc.primary_slot.iter().enumerate() {
        if is_cover_page(doc, page) {
            continue;
        }
        let all = &page.output_slot;
        if all.is_empty() {
            continue;
        }
        // Built on the first block that gets this far (`doc` is borrowed
        // shared, so the page cannot change before then).
        let nm_cell = std::cell::OnceCell::new();
        let nm = || &**nm_cell.get_or_init(|| crate::heading_detection::neighbor_map_of(doc, pp));
        let st = page.primary_slot.as_ref().unwrap();
        for &bi in &page.secondary_slot {
            let block = &all[bi];
            while before < cands.len() && heading_precedes_line(doc, &arena[cands[before]], page.page_index, block) {
                before += 1;
            }
            if fc.state_slot.contains(&(pp, bi)) {
                continue;
            }
            if before == 0 {
                continue;
            }
            let cs = &block.char_stats;
            if block.char_count() <= 0
                || block.skew_frac() > 1.0
                || (block.char_count() <= 1 && cs.secondary_slot != 4)
                || block.line_count() >= 5
                || block.r#type != 0
                || block.marker_slot != 0
                || (cs.primary_slot[2] <= 0 && cs.primary_slot[4] <= 0)
            {
                continue;
            }
            if block.measure_slot {
                continue;
            }
            let v = block.bold_frac();
            if 0.1 < v && v < 0.9 {
                continue;
            }
            let bs = dominant_style_of(block);
            let tokens = tokens_of(block);
            let anchor = tokens.first().filter(|t| !t.anchor_ranges.is_empty()).map(|t| span_at(block, t.anchor_ranges.last().unwrap().anchor_span.unwrap()));
            if !style_key_is(bs, first_span_of(block)) && anchor.map_or(true, |a| !style_key_is(bs, a)) && !style_key_is(bs, last_span(last_line_of(block))) {
                continue;
            }
            if bs == st.auxiliary_slot {
                continue;
            }
            let above = nm().above(block).map(|i| &all[i]);
            if let Some(a) = above {
                if a.bottom_edge() - block.top_edge() < 0.3 * block.avg_font_size() && block.line_count() > 1 {
                    continue;
                }
                if a.r#type == 3 {
                    continue;
                }
            }
            let sig = block_style_signature(block);
            let pred = nm().right(block).map(|i| &all[i]);
            if above.map_or(false, |a| sig == block_style_signature(a)) {
                continue;
            }
            if pred.map_or(false, |p| sig == block_style_signature(p)) {
                continue;
            }
            let o = block.orig_index;
            let prev = if o >= 1 { all.get((o - 1) as usize) } else { None };
            let next = all.get((o + 1) as usize);
            if can_share_heading_style(all, block, prev, nm()) {
                continue;
            }
            if can_share_heading_style(all, block, next, nm()) {
                continue;
            }
            if fc.tertiary_slot.get(&sig).copied().unwrap_or(0) < 3 {
                continue;
            }
            let (mut total, mut g3) = (0i64, 0i64);
            for t in tokens.iter() {
                if t.r#type != 2 || py_len(&t.str) < 5 {
                    continue;
                }
                total += 1;
                if t.primary_slot == 3 {
                    g3 += 1;
                }
            }
            let sentence_like = g3 as f64 >= py::max(2.0, total as f64 / 2.0);
            if !(matches_nearby_heading(doc, block, &sig, sentence_like, cands[..before].iter().rev().map(|&c| &arena[c]))
                || matches_nearby_heading(doc, block, &sig, sentence_like, cands[before..].iter().map(|&c| &arena[c])))
            {
                continue;
            }
            out.push(HeadingCandidate::new(
                doc,
                0,
                (pp, bi),
                nm().closest_body_above(block).map(|a| (pp, a)),
                Vec::new(),
                None,
                Some(Toks::of(&tokens)),
                false,
                false,
            ));
        }
    }
    out
}

/// `partition_candidates`: labeled-compatible candidates join the labeled list.
pub fn partition_candidates(doc: &DocumentState, arena: &[HeadingCandidate], general: &[CandId], mut labeled: Vec<OutlineNode>) -> (Vec<CandId>, Vec<OutlineNode>) {
    let heads: Vec<CandId> = labeled.iter().map(|n| n.heading).collect();
    let mut ctx = OutlineContext::new(doc, arena, &heads);
    let mut remaining = Vec::new();
    for &c in general {
        if is_compatible_with_context(doc, arena, &ctx, c) {
            labeled.push(OutlineNode { heading: c });
            ctx.add(doc, arena, c);
        } else {
            remaining.push(c);
        }
    }
    py::sort_by_key_tuple(&mut labeled, |n| heading_order_key(doc, &arena[n.heading]));
    (remaining, labeled)
}

/// `interleave_clusters`.
pub fn interleave_clusters(doc: &DocumentState, arena: &[HeadingCandidate], general: &[CandId], labeled: &[OutlineNode]) -> Vec<Cluster> {
    let mut out = Vec::new();
    let mut index = 0;
    let mut previous: Option<OutlineNode> = None;
    let mut acc: Vec<CandId> = Vec::new();
    for n in labeled {
        let boundary = &arena[n.heading];
        while index < general.len() && compare_heading_order(doc, &arena[general[index]], boundary) < 0.0 {
            acc.push(general[index]);
            index += 1;
        }
        if !acc.is_empty() || previous.is_some() {
            out.push(Cluster { labeled_anchor: previous, cluster_candidates: std::mem::take(&mut acc) });
        }
        acc = Vec::new();
        previous = Some(*n);
    }
    while index < general.len() {
        acc.push(general[index]);
        index += 1;
    }
    out.push(Cluster { labeled_anchor: previous, cluster_candidates: acc });
    out
}
