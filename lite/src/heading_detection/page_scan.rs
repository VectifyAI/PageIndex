//! The page scan and document-level candidate collection (`page_scan.py`).

use super::candidates::*;
use super::detectors::*;
use super::keyword_tables::*;
use super::style_detectors::*;
use super::text_checks::*;
use crate::classification::{tokens_of, DocumentState};
use crate::labels::{advance_past_line, trie_matches_all};
use crate::model::*;
use crate::outline_assembly::{has_conflict_in_context, HeadingCandidate, OutlineContext, OutlineNode};
use crate::py;
use crate::stats::column_index_of;
use crate::title::is_cover_like_page;
use crate::tokens::{is_char_token, is_word_token, token_numeric_value, trie_full_match};

/// `scan_page_headings`: the page's heading candidates.
pub fn scan_page_headings(ps: &mut PageScanState) -> Vec<HeadingCandidate> {
    let doc = ps.doc();
    if is_cover_page(doc, ps.page()) {
        return Vec::new();
    }
    ps.option_slot.clear();
    ps.measure_slot.clear();
    let blocks = ps.blocks();
    let dsz = doc.secondary_slot.primary_slot;
    let st = ps.stats();
    for bi in 0..blocks.len() {
        let block = &blocks[bi];
        if block.char_count() <= 0 || block.skew_frac() > 1.0 || block.r#type != 0 {
            continue;
        }
        if block.state_slot != 0 {
            continue;
        }
        let ai = ps.above(bi);
        let above = ps.ob(ai);
        if let Some(a) = above {
            if a.secondary_slot.contains(&block.secondary_slot) {
                continue;
            }
        }
        if block.char_count() <= 1 && block.char_stats.secondary_slot != 4 {
            continue;
        }
        let entry = ps.nm().get(block).cloned();
        let has_da_above = entry.as_ref().map_or(false, |e| e.state_slot);
        let rows = block.line_count();
        if has_da_above
            && rows > 1
            && ((0.0 < block.bold_frac() && block.bold_frac() < 1.0) || !style_key_eq(first_span_of(block), last_span(last_line_of(block))))
        {
            if let Some(c) = detect_heading_with_body(ps, bi, 20.0) {
                push_candidate(ps, c);
                continue;
            }
        }
        let tokens = tokens_of(block);
        let first_line = block.line();
        let flt = tokens.slice(0, advance_past_line(tokens, 0, 0));
        if has_da_above
            && !block.measure_slot
            && rows >= 3
            && first_line.bbox_width() <= 0.2 * py::min(block.primary_slot[1].bbox_width(), block.primary_slot[2].bbox_width())
            && matches_abstract(flt)
        {
            let c = make_body_heading_candidate(ps, 5, bi, flt);
            push_candidate(ps, c);
            continue;
        }
        if block.char_count() >= 200 {
            continue;
        }
        if block.char_count() >= 100 && rows > 1 && block.char_stats.primary_slot[6] - first_line.char_stats.primary_slot[6] > 1 {
            continue;
        }
        let size = block.avg_font_size();
        let page_width = ps.page().bounds.bbox_width();
        let lots_caps = block.char_stats.primary_slot[2] as f64 >= py::max(3.0, letter_count(&block.char_stats) as f64 / 2.0);
        if rows > 4 || (rows >= 3 && !(size >= 1.5 * st.primary_slot || lots_caps)) {
            continue;
        }
        if block.weighted_ratio_primary < 0.5 * doc.secondary_slot.auxiliary_slot {
            continue;
        }
        if letter_count(&block.char_stats) <= 0 {
            continue;
        }
        if block.bold_frac() < 0.1 && !lots_caps && size < dsz - 2.0 {
            continue;
        }
        if let Some(c) = detect_chapter_appendix(ps, bi) {
            push_candidate(ps, c);
            continue;
        }
        if passes_neighbor_check(ps, bi) {
            continue;
        }
        let top_gap = above.map_or(f64::INFINITY, |a| a.bottom_edge() - block.top_edge());
        let isolated = !block.measure_slot
            && rows <= 2
            && above.map_or(true, |a| top_gap > 1.5 * block.avg_font_size() || (a.state_slot != 5 && a.state_slot != 11));
        if isolated {
            if matches_references(tokens) {
                let c = make_plain_candidate(ps, 7, bi);
                push_candidate(ps, c);
                continue;
            }
            if has_da_above && trie_matches_all(introduction_section_trie(), tokens) {
                let c = make_plain_candidate(ps, 11, bi);
                push_candidate(ps, c);
                continue;
            }
        }
        let o = block.orig_index;
        let previous_block = if o >= 1 { blocks.get((o - 1) as usize) } else { None };
        let below = blocks.get((o + 1) as usize);
        if !has_da_above
            && (!(heading_score(block) >= st.primary_slot + 1.5)
                || above.map_or(false, |a| a.r#type != 1)
                || previous_block.map_or(false, |p| p.r#type != 1)
                || below.map_or(false, |b| !(b.top_edge() < block.bottom_edge() - size)))
        {
            continue;
        }
        if block.bold_frac() < 0.1 && !lots_caps && *first_span_of(block).font_name == *st.state_slot && size < dsz - 0.5 {
            continue;
        }
        let pi = ps.right(bi);
        let pred = ps.ob(pi);
        if pred.map_or(false, |p| p.skew_frac() > 1.0) {
            continue;
        }
        if top_gap < 0.0 {
            continue;
        }
        let pred_gap = pred.map_or(f64::INFINITY, |p| block.bottom_edge() - p.top_edge());
        if pred_gap < -0.9 * block.bbox_height() {
            continue;
        }
        let line_gap = st.tertiary_slot - st.primary_slot;
        if top_gap < line_gap && size < st.primary_slot - 1.0 {
            continue;
        }
        let right_sib = entry.as_ref().and_then(|e| e.measure_slot);
        let left_sib = entry.as_ref().and_then(|e| e.option_slot);

        if let Some(kind) = detect_numbered_heading(ps, bi, tokens, 20.0) {
            let col_idx = if !block.primary_slot.is_empty() { column_index_of(block) } else { 0 };
            let cols = &ps.page().tertiary_slot;
            let col = if 0 <= col_idx && (col_idx as usize) < cols.len() { Some(&cols[col_idx as usize]) } else { None };
            if size < dsz - 1.0
                && block.bbox_width() < 0.2 * page_width
                && col.map_or(false, |c| c.bbox_width() < 0.2 * page_width && c.bbox_height() > 1.5 * c.bbox_width())
            {
                let first_number = kind.numbering.first().copied().unwrap_or(0.0);
                if let Some(a) = above {
                    if let Some(f) = tokens_of(a).first() {
                        if f.r#type == 1 && token_numeric_value(f) != first_number {
                            continue;
                        }
                    }
                }
                if let Some(p) = pred {
                    if let Some(f) = tokens_of(p).first() {
                        if f.r#type == 1 && token_numeric_value(f) != first_number {
                            continue;
                        }
                    }
                }
            }
            let ftv = tokens.token_at(0);
            let stv = if tokens.length > 1 { tokens.token_at(1) } else { None };
            if kind.numbering.len() <= 1 && (ftv.map_or(false, |t| t.boundary_slot) || stv.map_or(false, is_word_token)) {
                let first_number = kind.numbering.first().copied().unwrap_or(0.0);
                if let Some(a) = above {
                    if is_heading_continuation(a, block, first_number) {
                        continue;
                    }
                }
                if let Some(rs) = right_sib {
                    let rsb = ps.b(rs);
                    if ai != Some(rs) && !center_aligned(block, rsb, 1.0) && {
                        let a = above.expect("above");
                        a.line_count() < 10 || a.char_count() < 300
                    } && is_heading_continuation(rsb, block, first_number)
                    {
                        continue;
                    }
                }
                if let Some(p) = pred {
                    if is_heading_continuation(p, block, first_number) {
                        continue;
                    }
                }
                if let Some(ls) = left_sib {
                    let lsb = ps.b(ls);
                    if pi != Some(ls) && !center_aligned(block, lsb, 1.0) && {
                        let p = pred.expect("predecessor");
                        p.line_count() < 10 || p.char_count() < 300
                    } && is_heading_continuation(lsb, block, first_number)
                    {
                        continue;
                    }
                }
            }
            let second = if tokens.length > 1 { tokens.token_at(1) } else { None };
            let fs = first_span_of(block);
            if block.top_edge() < ps.page().bounds.bbox_height() / 4.0
                && size <= st.primary_slot
                && fs.char_stats.secondary_slot == 1
                && fs.bbox_height() < size - 0.5
                && kind.numbering.len() <= 1
                && second.map_or(false, is_char_token)
            {
                continue;
            }
            push_candidate(ps, kind);
            continue;
        }
        if block.measure_slot {
            continue;
        }
        if block.char_count() >= 120 {
            continue;
        }
        if top_gap <= line_gap - 0.1 {
            continue;
        }
        if let Some(sig) = detect_labeled_heading(ps, bi, tokens) {
            if let Some(a) = ai {
                if has_competing_labeled_heading(ps, &sig, a) {
                    continue;
                }
            }
            if let Some(rs) = right_sib {
                if ai != Some(rs) && has_competing_labeled_heading(ps, &sig, rs) {
                    continue;
                }
            }
            if let Some(p) = pi {
                if has_competing_labeled_heading(ps, &sig, p) {
                    continue;
                }
            }
            if let Some(ls) = left_sib {
                if pi != Some(ls) && has_competing_labeled_heading(ps, &sig, ls) {
                    continue;
                }
            }
            push_candidate(ps, sig);
            continue;
        }
        if isolated {
            let caps_heavy = size + 2.0 * block.bold_frac() >= dsz + 4.0 || is_upper_dominant(&block.char_stats);
            let aoo = ps.ob(ps.closest_body_above(bi));
            let type5 = caps_heavy
                || aoo.map_or(false, |ao| {
                    let p = pred.expect("predecessor");
                    block.bottom_edge() - ao.top_edge() < 3.0 * (block.bottom_edge() - p.top_edge()) || info_weight(&p.char_stats) >= 30.0
                });
            if type5 && matches_abstract(tokens) {
                let c = make_plain_candidate(ps, 5, bi);
                push_candidate(ps, c);
                continue;
            }
            let type6 = caps_heavy
                || above.map_or(false, |a| {
                    x_aligned(block, a, 1.0) && (a.bbox_width() >= page_width / 6.0 || a.bold_frac() > 0.9 || is_upper_dominant(&a.char_stats))
                })
                || pred.map_or(false, |p| {
                    x_aligned(block, p, 1.0)
                        && (p.bbox_width() >= page_width / 6.0
                            || p.bold_frac() > 0.9
                            || is_upper_dominant(&p.char_stats)
                            || (block.previous_slot < 0.1 && p.previous_slot > 0.9))
                });
            if type6 && trie_full_match(section_keywords_trie(), tokens) {
                let c = make_plain_candidate(ps, 6, bi);
                push_candidate(ps, c);
                continue;
            }
        }
        if info_weight(&block.char_stats) <= 3.0 {
            continue;
        }
        if has_substantive_content(block, previous_block, below) {
            continue;
        }
        if let Some(c) = detect_font_heading(ps, bi) {
            push_candidate(ps, c);
        }
    }
    std::mem::take(&mut ps.option_slot)
}

/// `DocCandidateCollector`.
pub struct DocCandidateCollector<'a> {
    /// Labeled outline entries (their headings), in order.
    pub measure_slot: &'a [&'a HeadingCandidate],
    /// Labeled entries consumed so far.
    pub option_slot: usize,
    /// A page has been filtered.
    pub auxiliary_slot: bool,
    /// Highest first number of numbered headings so far.
    pub primary_slot: f64,
    /// Lettered numbering started at 1.
    pub secondary_slot: bool,
    /// Roman numbering started at 1.
    pub tertiary_slot: bool,
    pub state_slot: Vec<HeadingCandidate>,
}

/// `filter_page_candidates`.
pub fn filter_page_candidates(doc: &DocumentState, dc: &mut DocCandidateCollector, page: usize, mut cands: Vec<HeadingCandidate>) {
    let p = &doc.primary_slot[page];
    while dc.option_slot < dc.measure_slot.len() {
        let c = dc.measure_slot[dc.option_slot];
        if c.page_index(doc) > p.page_index {
            break;
        }
        if c.r#type == 2 {
            if !dc.tertiary_slot {
                dc.tertiary_slot = !c.numbering.is_empty() && c.numbering[0] == 1.0;
            }
        } else if c.r#type == 4 {
            if !dc.secondary_slot {
                dc.secondary_slot = !c.numbering.is_empty() && c.numbering[0] == 1.0;
            }
        } else if c.r#type == 1 && !c.numbering.is_empty() {
            dc.primary_slot = py::max(dc.primary_slot, c.numbering[0]);
        }
        dc.option_slot += 1;
    }
    let count = cands.len();
    if count >= 20 {
        return;
    }
    py::sort_by_key_tuple(&mut cands, |c| {
        let b = c.block(doc);
        let col = b.primary_slot.first().map_or(-1, |l| l.measure_slot);
        [col as f64, -b.top_edge(), -b.bottom_edge(), b.left_edge(), b.right_edge()]
    });
    let mut accepted: Vec<HeadingCandidate> = Vec::new();
    let mut title: Option<&Block> = None;
    if !dc.auxiliary_slot && p.auxiliary_slot {
        title = p.output_slot.iter().find(|b| b.r#type == 3);
    }
    let mut min_first = f64::INFINITY;
    let mut total_bottom = f64::INFINITY;
    let mut singles = 0;
    for c in &cands {
        if total_bottom == f64::INFINITY && c.r#type == 5 {
            let b = c.block(doc);
            total_bottom = b.top_edge() + b.avg_font_size();
        }
        if c.r#type == 1 && !c.numbering.is_empty() {
            min_first = py::min(min_first, c.numbering[0]);
            if c.numbering.len() == 1 {
                singles += 1;
            }
        }
    }
    let mut max_first = 0.0f64;
    let stats = p.primary_slot.as_ref().unwrap();
    for index in 0..count {
        let c = &cands[index];
        let next = cands.get(index + 1);
        let b = c.block(doc);
        if !dc.auxiliary_slot && c.r#type != 11 {
            let bottom = b.top_edge();
            if let Some(t) = title {
                if bottom > t.top_edge() && intervals_overlap(b.left_edge(), b.right_edge(), t.left_edge(), t.right_edge()) {
                    continue;
                }
            }
            if bottom > total_bottom {
                continue;
            }
        }
        if c.r#type == 0 {
            if let Some(n) = next {
                let nb = n.block(doc);
                if n.r#type == 5
                    && b.left_edge() <= nb.right_edge()
                    && b.right_edge() >= nb.left_edge()
                    && b.bottom_edge() - nb.top_edge() < 2.0 * b.bbox_height()
                    && tokens_of(b).length > 1
                {
                    continue;
                }
            }
        }
        if c.r#type == 2 {
            if !c.numbering.is_empty() && c.numbering[0] == 1.0 {
                dc.tertiary_slot = true;
            } else if !dc.tertiary_slot {
                continue;
            }
            accepted.push(c.clone());
            continue;
        }
        if c.r#type == 4 {
            if !c.numbering.is_empty() && c.numbering[0] == 1.0 {
                dc.secondary_slot = true;
            } else if !dc.secondary_slot {
                continue;
            }
            accepted.push(c.clone());
            continue;
        }
        if c.r#type != 1 {
            accepted.push(c.clone());
            continue;
        }
        if singles >= 5 {
            continue;
        }
        let first_number = c.numbering.first().copied().unwrap_or(0.0);
        if b.bold_frac() < 0.9 && !is_caps_heavy(&b.char_stats) && b.avg_font_size() < stats.primary_slot + 1.0 {
            if dc.primary_slot <= 0.0 && min_first > 1.0 && c.numbering.len() <= 1 {
                continue;
            }
            if first_number > 3.0 * p.page_index as f64 {
                continue;
            }
        }
        max_first = py::max(max_first, first_number);
        accepted.push(c.clone());
    }
    dc.state_slot.extend(accepted);
    dc.auxiliary_slot = true;
    dc.primary_slot = py::max(dc.primary_slot, max_first);
}

/// `build_doc_heading_candidates`: every page's filtered candidates.
pub fn build_doc_heading_candidates(doc: &DocumentState, labeled: &[&HeadingCandidate]) -> Vec<HeadingCandidate> {
    let mut dc = DocCandidateCollector {
        measure_slot: labeled,
        option_slot: 0,
        auxiliary_slot: false,
        primary_slot: 0.0,
        secondary_slot: false,
        tertiary_slot: false,
        state_slot: Vec::new(),
    };
    let mut saw_body = false;
    for page in 0..doc.primary_slot.len() {
        if !saw_body && is_cover_like_page(doc, &doc.primary_slot[page]) {
            continue;
        }
        saw_body = true;
        let mut ps = PageScanState::new(doc, page);
        let cands = scan_page_headings(&mut ps);
        filter_page_candidates(doc, &mut dc, page, cands);
    }
    dc.state_slot
}

/// `find_section_openers`: the first heading of each page, clique filtered.
/// Retypes the blocks: 12 for a nearby duplicate, 7 (used as heading) for an opener.
pub fn find_section_openers(doc: &mut DocumentState, arena: &mut Vec<HeadingCandidate>, start_page_idx: usize) -> Vec<OutlineNode> {
    let mut items: Vec<usize> = Vec::new();
    {
        let d: &DocumentState = doc;
        for index in start_page_idx..d.primary_slot.len() {
            let ps = PageScanState::new(d, index);
            let mut current = None;
            if !ps.page().auxiliary_slot {
                let page_h = ps.page().bounds.bbox_height();
                for bi in 0..ps.blocks().len() {
                    let b = ps.b(bi);
                    if b.char_count() <= 0 || b.skew_frac() > 1.0 || b.r#type != 0 {
                        continue;
                    }
                    if b.is_body_paragraph || b.top_edge() < 0.5 * page_h {
                        break;
                    }
                    if b.marker_slot != 0 {
                        break;
                    }
                    if let Some(c) = try_classify_heading(&ps, bi) {
                        current = Some(c);
                        break;
                    }
                    if b.line_count() > 2 {
                        break;
                    }
                }
            }
            if let Some(c) = current {
                arena.push(c);
                items.push(arena.len() - 1);
            }
        }
    }
    if items.len() <= 1 {
        return Vec::new();
    }
    let d: &DocumentState = doc;
    let bundle = OutlineContext::new(d, arena, &items);
    let mut accepted = OutlineContext::new(d, arena, &[]);
    let mut out = Vec::new();
    let mut retype: Vec<((usize, usize), i64)> = Vec::new();
    for &c in &items {
        if accepted.has_nearby_duplicate(d, arena, c) {
            retype.push((arena[c].group_slot, 12));
            continue;
        }
        if has_conflict_in_context(d, arena, &bundle, c) {
            continue;
        }
        accepted.add(d, arena, c);
        out.push(OutlineNode { heading: c });
        retype.push((arena[c].group_slot, 7));
    }
    for (at, t) in retype {
        let b = doc.block_mut(at);
        b.r#type = t;
        if t == 7 {
            b.used_as_heading = true;
        }
    }
    out
}
