//! Outline state updates, sub-headings and outline validation (`selection.py`).

use super::candidates::*;
use super::style_context::*;
use crate::classification::{tokens_of, DocumentState};
use crate::heading_detection::span_at;
use crate::model::*;
use crate::py;
use crate::tokens::is_word_token;

/// `min_font_distance`: to another heading of the same font style, on the heading's first line.
pub fn min_font_distance(doc: &DocumentState, arena: &[HeadingCandidate], state: &OutlineState, c: CandId) -> f64 {
    let h = &arena[c];
    let b = h.block(doc);
    let mut min_value = f64::INFINITY;
    for tl in [h.prefix(doc), h.title(doc)].into_iter().flatten() {
        for tok in tl.iter() {
            if tok.r#type != 2 {
                continue;
            }
            for a in &tok.anchor_ranges {
                if a.line != Some(0) {
                    return min_value;
                }
                let span = span_at(b, a.anchor_span.unwrap());
                let Some(tree) = state.state_slot.get(&font_style(span)) else { continue };
                for (key, item) in &tree.items {
                    if *item == c {
                        continue;
                    }
                    let diff = (span.font_size - key[0]).abs();
                    if diff < min_value {
                        min_value = diff;
                    }
                    if diff <= 0.0 {
                        return 0.0;
                    }
                }
            }
        }
    }
    min_value
}

fn first_title_style(doc: &DocumentState, h: &HeadingCandidate) -> String {
    match h.title(doc).and_then(|t| t.first()) {
        Some(f) => style_key(span_at(h.block(doc), f.anchor_ranges[0].anchor_span.unwrap())),
        None => String::new(),
    }
}

/// `should_reject_heading`: true to reject the heading in the current state.
pub fn should_reject_heading(doc: &DocumentState, arena: &[HeadingCandidate], state: &OutlineState, c: CandId) -> bool {
    let h = &arena[c];
    let b = h.block(doc);
    let last = state.primary_slot.map(|p| &arena[p]);
    if last.map_or(false, |l| l.is_prominent) && h.r#type == 0 {
        let mut count = 0;
        for t in tokens_of(b).iter() {
            if is_word_token(t) || t.r#type == 1 {
                count += 1;
                if count >= 3 {
                    break;
                }
            }
        }
        if count >= 3 {
            return true;
        }
    }
    if h.r#type == 1 && h.numbering.len() <= 1 {
        let siblings = if h.numbering.is_empty() { 0 } else { count_sibling_numberings(&state.cache_slot, &h.numbering, 0) };
        if siblings <= 1 {
            return true;
        }
    }
    let reject = if matches!(h.r#type, 1 | 5 | 9 | 10 | 7) {
        false
    } else {
        let d = min_font_distance(doc, arena, state, c);
        if d <= 0.9 {
            false
        } else if d >= f64::INFINITY {
            true
        } else {
            !(is_caps_heavy(&b.char_stats)
                && h.tertiary_slot.map_or(false, |a| b.bottom_edge() - doc.block(a).top_edge() < 5.0 * b.bbox_height()))
        }
    };
    if reject {
        return true;
    }
    if h.r#type == 1 {
        let first = h.numbering[0];
        if (first < state.secondary_slot && first < state.tertiary_slot) || (state.secondary_slot > 0.0 && first > state.secondary_slot + 2.0) {
            return true;
        }
        if h.numbering.len() == 1 {
            if let Some(ai) = state.auxiliary_slot {
                if first == state.tertiary_slot {
                    return true;
                }
                let a = &arena[ai];
                let existing = a.block(doc);
                if first_title_style(doc, h) != first_title_style(doc, a)
                    && ((dominant_font_size(b) - dominant_font_size(existing)).abs() > 0.5
                        || round_half_up_to_int(b.bold_frac()) != round_half_up_to_int(existing.bold_frac()))
                {
                    return true;
                }
            }
        }
    }
    if let Some(l) = last {
        if h.r#type == 4
            && l.r#type == 4
            && !l.numbering.is_empty()
            && !h.numbering.is_empty()
            && (l.numbering[0] > h.numbering[0] || (h.numbering.len() == 1 && l.numbering[0] == h.numbering[0]))
        {
            return true;
        }
        if l.r#type == 8 && h.numbering.is_empty() {
            let ct = h.title(doc).filter(|t| t.length > 0);
            let lt = l.title(doc).filter(|t| t.length > 0);
            let (cn, ln) = (ct.map_or(0, |t| t.length), lt.map_or(0, |t| t.length));
            if cn == ln {
                let mut same = true;
                for i in 0..cn {
                    let (x, y) = (ct.unwrap().token_at(i).unwrap(), lt.unwrap().token_at(i).unwrap());
                    if x.folded() != y.folded() {
                        same = false;
                        break;
                    }
                }
                if same {
                    return true;
                }
            }
        }
    }
    false
}

/// `push_heading_to_state`.
pub fn push_heading_to_state(arena: &[HeadingCandidate], state: &mut OutlineState, c: CandId) {
    let h = &arena[c];
    if h.r#type == 1 {
        let first = h.numbering[0];
        state.secondary_slot = py::max(state.secondary_slot, first);
        state.tertiary_slot = py::max(state.tertiary_slot, first);
        if h.numbering.len() == 1 {
            state.auxiliary_slot = Some(c);
        }
    } else if h.r#type == 8 || h.r#type == 9 {
        state.tertiary_slot = 0.0;
    }
    state.primary_slot = Some(c);
}

/// `extract_sub_headings`: a cluster's leading sub-headings; those emitted
/// leave `cands`.
pub fn extract_sub_headings(
    doc: &DocumentState,
    arena: &[HeadingCandidate],
    state: &mut OutlineState,
    parent: Option<OutlineNode>,
    cands: &mut Vec<CandId>,
) -> Vec<OutlineNode> {
    if cands.is_empty() {
        return Vec::new();
    }
    let first = &arena[cands[0]];
    let first_pi = first.page_index(doc);
    let first_roi = first.block(doc).reading_order_index;
    let mut page_index = parent.map_or(0, |p| arena[p.heading].page_index(doc) - 1);
    let mut acc = 0.0f64;
    let end_pg = first_pi.min(doc.primary_slot.len() as i64);
    while page_index < end_pg {
        let hp = &doc.primary_slot[page_index as usize];
        if hp.state_slot {
            for b in &hp.output_slot {
                if page_index >= first_pi - 1 && b.reading_order_index >= first_roi {
                    break;
                }
                if b.is_body_paragraph {
                    acc += info_weight(&b.char_stats);
                    if acc >= 1000.0 {
                        return Vec::new();
                    }
                }
            }
        }
        page_index += 1;
    }
    let mut out: Vec<OutlineNode> = Vec::new();
    let mut parent_anchor = parent.filter(|p| arena[p.heading].r#type == 5);
    let mut seen: Vec<String> = Vec::new();
    let mut style = StyleCluster::default();
    let mut saw_numbered = false;
    let mut index = 0;
    while index < cands.len() {
        let ci = cands[index];
        let c = &arena[ci];
        if !(c.r#type == 5 || c.r#type == 6 || (c.r#type == 11 && c.has_numbering && parent_anchor.is_some() && index <= 1)) {
            if let Some(&ni) = cands.get(index + 1) {
                let n = &arena[ni];
                if n.r#type == 5 && n.page == c.page && n.tertiary_slot == c.tertiary_slot {
                    index += 1;
                    continue;
                }
            }
            break;
        }
        let sig = heading_signature(doc, c);
        if seen.contains(&sig) {
            index += 1;
            continue;
        }
        if should_reject_heading(doc, arena, state, ci) {
            index += 1;
            continue;
        }
        push_heading_to_state(arena, state, ci);
        seen.push(sig);
        if c.has_numbering {
            saw_numbered = true;
        } else if saw_numbered {
            break;
        }
        let Some(pa) = parent_anchor else {
            let node = OutlineNode { heading: ci };
            parent_anchor = Some(node);
            out.push(node);
            style.add(doc, arena, ci);
            index += 1;
            continue;
        };
        if c.page_index(doc) > arena[pa.heading].page_index(doc) {
            break;
        }
        if !has_style_neighbor(doc, arena, &style, ci, 1.0) {
            break;
        }
        let node = OutlineNode { heading: ci };
        parent_anchor = Some(node);
        out.push(node);
        style.add(doc, arena, ci);
        index += 1;
    }
    if (out.len() >= 3 || (out.len() == 2 && arena[out[0].heading].has_numbering && arena[out[1].heading].has_numbering))
        && arena[out[0].heading].r#type != 5
    {
        return Vec::new();
    }
    cands.retain(|c| !out.iter().any(|n| n.heading == *c));
    out
}

/// `extract_top_level_headings`: the first of each run of prominent headings.
pub fn extract_top_level_headings(arena: &[HeadingCandidate], nodes: &[OutlineNode]) -> Vec<OutlineNode> {
    let mut out = Vec::new();
    let mut saw = false;
    for n in nodes {
        if arena[n.heading].is_prominent {
            if !saw {
                out.push(*n);
            }
            saw = true;
        } else {
            saw = false;
        }
    }
    out
}

/// `is_outline_valid`.
pub fn is_outline_valid(doc: &DocumentState, arena: &[HeadingCandidate], nodes: &[OutlineNode]) -> bool {
    let top = extract_top_level_headings(arena, nodes);
    if top.len() < 3 {
        return false;
    }
    if top.len() >= 5 {
        return true;
    }
    let mut last_page = 1i64;
    for n in &top {
        let line = arena[n.heading].page_index(doc);
        if (line - last_page) as f64 > 0.5 * doc.primary_slot.len() as f64 {
            return false;
        }
        last_page = line;
    }
    true
}

/// `is_chapter_outline_valid`.
pub fn is_chapter_outline_valid(doc: &DocumentState, arena: &[HeadingCandidate], nodes: &[OutlineNode]) -> bool {
    let pages: Vec<i64> = nodes.iter().filter(|n| arena[n.heading].r#type == 8).map(|n| arena[n.heading].page_index(doc)).collect();
    let chapters = pages.len() as i64;
    let mut span: i64 = pages.windows(2).map(|w| w[1] - w[0]).sum();
    let n = doc.primary_slot.len() as i64;
    if let Some(&l) = pages.last() {
        span += n - l + 1;
    }
    chapters >= 3 && span as f64 >= 0.7 * n as f64 && (span as f64 / chapters.max(1) as f64) < 100.0
}
