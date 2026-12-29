//! Outline assembly, the validation helpers and the output list (`assembly.py`).

use serde_json::{json, Value};

use super::candidates::*;
use super::cliques::*;
use super::selection::*;
use super::style_context::*;
use crate::classification::{tokens_of, DocumentState};
use crate::heading_detection::{build_doc_heading_candidates, detect_heading_with_body, detect_numbered_heading, similar_style, PageScanState};
use crate::model::*;
use crate::py;
use crate::tokens::token_numeric_value;
use crate::unicode::trim_ws;

/// `mark_outline_block_types`.
pub fn mark_outline_block_types(doc: &mut DocumentState, arena: &[HeadingCandidate], nodes: &[OutlineNode]) {
    for n in nodes {
        let h = &arena[n.heading];
        doc.block_mut(h.group_slot).r#type = if h.has_numbering { 8 } else { 7 };
    }
}

/// `compute_max_heading_gap(nodes, other_number)["max_gap"]`.
pub fn compute_max_heading_gap(doc: &DocumentState, arena: &[HeadingCandidate], nodes: &[OutlineNode], mut other: f64) -> f64 {
    if nodes.is_empty() {
        return 0.0;
    }
    let mut gap = 0.0f64;
    for n in nodes {
        let h = &arena[n.heading];
        let pos = h.page_index(doc) as f64 + h.auxiliary_slot;
        gap = py::max(gap, pos - other);
        other = pos;
    }
    gap
}

/// `has_table_or_prominent`.
pub fn has_table_or_prominent(arena: &[HeadingCandidate], nodes: &[OutlineNode]) -> bool {
    nodes.iter().any(|n| arena[n.heading].r#type == 5 || arena[n.heading].is_prominent)
}

/// `continues_heading`: a copy of the block on the pages before is a heading.
fn continues_heading(doc: &DocumentState, at: At) -> bool {
    let mut copy = doc.block(at).repeat_of;
    while let Some((p, o)) = copy {
        let b = &doc.primary_slot[(p - 1) as usize].output_slot[o as usize];
        if b.used_as_heading {
            return true;
        }
        copy = b.repeat_of;
    }
    false
}

fn tail_strs(doc: &DocumentState, h: &HeadingCandidate) -> Vec<String> {
    h.prefix(doc).map(|t| t.iter().skip(1).map(|x| x.str.clone()).collect()).unwrap_or_default()
}

/// `next_numbered_heading`: the heading numbered after single-level `heading`.
fn next_numbered_heading(doc: &DocumentState, heading: &HeadingCandidate) -> Option<HeadingCandidate> {
    let number = heading.numbering[0] + 1.0;
    let separator = tail_strs(doc, heading);
    let hb = heading.block(doc);
    for pp in heading.page..doc.primary_slot.len() {
        let page = &doc.primary_slot[pp];
        for &bi in &page.secondary_slot {
            let block = &page.output_slot[bi];
            if !matches!(block.r#type, 0 | 7) || (pp == heading.page && block.reading_order_index <= hb.reading_order_index) {
                continue;
            }
            let tokens = tokens_of(block);
            let Some(first) = tokens.first() else { continue };
            if token_numeric_value(first) != number || !similar_style(block, hb) {
                continue;
            }
            let ps = PageScanState::new(doc, pp);
            let followers = [detect_heading_with_body(&ps, bi, number + 1.0), detect_numbered_heading(&ps, bi, tokens, number + 1.0)];
            for f in followers.into_iter().flatten() {
                if f.numbering == [number] && tail_strs(doc, &f) == separator {
                    return Some(f);
                }
            }
        }
    }
    None
}

/// `continue_numbering`: bring in the heading after an accepted "19."-or-later one.
fn continue_numbering(
    doc: &DocumentState,
    arena: &mut Vec<HeadingCandidate>,
    clusters: &mut Vec<Cluster>,
    start: usize,
    heading: CandId,
    previous: Option<CandId>,
    as_anchor: bool,
) {
    let h = &arena[heading];
    if h.r#type != 1 || h.numbering.len() != 1 || h.numbering[0] < 19.0 {
        return;
    }
    match previous {
        Some(p) if arena[p].numbering == [h.numbering[0] - 1.0] => {}
        _ => return,
    }
    let Some(follower) = next_numbered_heading(doc, h) else { return };
    arena.push(follower);
    let fid = arena.len() - 1;
    let arena: &[HeadingCandidate] = arena;
    let f = &arena[fid];
    let seen: Vec<String> =
        clusters[..start + 1].iter().filter_map(|c| c.labeled_anchor).map(|a| deaccented_text(arena[a.heading].block(doc))).collect();
    let mut index = start;
    while index + 1 < clusters.len() && compare_heading_order(doc, &arena[clusters[index + 1].labeled_anchor.unwrap().heading], f) <= 0.0 {
        index += 1;
        let g = arena[clusters[index].labeled_anchor.unwrap().heading].group_slot;
        if g != f.group_slot && !seen.contains(&deaccented_text(doc.block(g))) {
            return;
        }
    }
    if let Some(a) = clusters[index].labeled_anchor {
        if arena[a.heading].group_slot == f.group_slot {
            clusters[index].labeled_anchor = Some(OutlineNode { heading: fid });
            return;
        }
    }
    let fk = heading_order_key(doc, f);
    let cands = &clusters[index].cluster_candidates;
    let position = py::bisect_left(cands.len(), |i| heading_order_key(doc, &arena[cands[i]]), |k| py::tuple_lt(k, &fk));
    let same_block = position < cands.len() && arena[cands[position]].group_slot == f.group_slot;
    if as_anchor {
        let tail: Vec<CandId> = cands[position + same_block as usize..].to_vec();
        clusters[index].cluster_candidates.truncate(position);
        clusters.insert(index + 1, Cluster { labeled_anchor: Some(OutlineNode { heading: fid }), cluster_candidates: tail });
    } else if same_block {
        clusters[index].cluster_candidates[position] = fid;
    } else {
        clusters[index].cluster_candidates.insert(position, fid);
    }
}

/// `assemble_outline`: the outline, from the section openers (`labeled`) and
/// every page's heading candidates.
pub fn assemble_outline(doc: &mut DocumentState, arena: &mut Vec<HeadingCandidate>, labeled: Vec<OutlineNode>) -> Vec<OutlineNode> {
    let mut labeled = labeled;
    let mut general: Vec<CandId> = {
        let d: &DocumentState = doc;
        let heads: Vec<&HeadingCandidate> = labeled.iter().map(|n| &arena[n.heading]).collect();
        let found = build_doc_heading_candidates(d, &heads);
        found
            .into_iter()
            .map(|c| {
                arena.push(c);
                arena.len() - 1
            })
            .collect()
    };
    let clusters = {
        let d: &DocumentState = doc;
        if !labeled.is_empty() || !general.is_empty() {
            let mut combined = general.clone();
            combined.extend(labeled.iter().map(|n| n.heading));
            py::sort_by_key_tuple(&mut combined, |&c| heading_order_key(d, &arena[c]));
            let fc = CliqueFilterContext::new(d, arena, combined);
            let filtered = detect_body_headings(d, arena, &fc);
            for c in filtered {
                arena.push(c);
                general.push(arena.len() - 1);
            }
            py::sort_by_key_tuple(&mut general, |&c| heading_order_key(d, &arena[c]));
        }
        if !labeled.is_empty() {
            let (remaining, l) = partition_candidates(d, arena, &general, labeled);
            labeled = l;
            interleave_clusters(d, arena, &remaining, &labeled)
        } else {
            vec![Cluster { labeled_anchor: None, cluster_candidates: general }]
        }
    };
    let mut clusters = clusters;
    let mut state = OutlineState::new(doc, arena, &clusters);
    if !state.measure_slot && state.option_slot <= state.previous_slot {
        return Vec::new();
    }
    let mut out: Vec<OutlineNode> = Vec::new();
    let mut ci = 0;
    while ci < clusters.len() {
        let anchor = clusters[ci].labeled_anchor;
        if let Some(a) = anchor {
            let previous = state.auxiliary_slot;
            push_heading_to_state(arena, &mut state, a.heading);
            let at = arena[a.heading].group_slot;
            doc.block_mut(at).used_as_heading = true;
            out.push(a);
            continue_numbering(doc, arena, &mut clusters, ci, a.heading, previous, true);
        }
        let mut cands = std::mem::take(&mut clusters[ci].cluster_candidates);
        let subs = extract_sub_headings(doc, arena, &mut state, anchor, &mut cands);
        clusters[ci].cluster_candidates = cands;
        out.extend(subs);
        let mut k = 0;
        while k < clusters[ci].cluster_candidates.len() {
            let c = clusters[ci].cluster_candidates[k];
            k += 1;
            let at = arena[c].group_slot;
            if continues_heading(doc, at) || should_reject_heading(doc, arena, &state, c) {
                continue;
            }
            let previous = state.auxiliary_slot;
            push_heading_to_state(arena, &mut state, c);
            doc.block_mut(at).used_as_heading = true;
            out.push(OutlineNode { heading: c });
            continue_numbering(doc, arena, &mut clusters, ci, c, previous, false);
        }
        ci += 1;
    }
    out
}

/// `_heading_appears_at_page_top`: no flowing content above the heading on its page.
fn heading_appears_at_page_top(doc: &DocumentState, h: &HeadingCandidate) -> bool {
    let page = &doc.primary_slot[h.page];
    let hb = h.block(doc);
    let gi = hb.reading_order_index;
    for &bi in &page.secondary_slot {
        let b = &page.output_slot[bi];
        if bi == h.group_slot.1 || b.reading_order_index >= gi {
            continue;
        }
        if b.char_count() <= 0 {
            continue;
        }
        if matches!(b.r#type, 1 | 2 | 12) {
            continue;
        }
        return false;
    }
    true
}

/// `outline_to_dict_tree`: the headings at one level, each running to the next.
pub fn outline_to_dict_tree(doc: &DocumentState, arena: &[HeadingCandidate], nodes: &[OutlineNode], total_pages: usize) -> Vec<Value> {
    let mut rows: Vec<(String, i64, i64, bool)> = Vec::new();
    for n in nodes {
        let h = &arena[n.heading];
        let prefix = h.prefix(doc).map(|t| trim_ws(&t.to_string_py()).to_string()).unwrap_or_default();
        let text = h.title(doc).map(|t| trim_ws(&t.to_string_py()).to_string()).unwrap_or_default();
        let title = if prefix.is_empty() { text } else { format!("{} {}", prefix, text) };
        if !title.is_empty() {
            let pi = h.page_index(doc);
            rows.push((title, pi, pi, heading_appears_at_page_top(doc, h)));
        }
    }
    let n = rows.len();
    for i in 0..n {
        let boundary = if i + 1 < n {
            let nx = &rows[i + 1];
            if nx.3 {
                nx.1 - 1
            } else {
                nx.1
            }
        } else {
            total_pages as i64
        };
        rows[i].2 = rows[i].1.max(boundary);
    }
    rows.into_iter()
        .enumerate()
        .map(|(i, (title, s, e, _))| json!({"title": title, "node_id": format!("{:04}", i), "start_index": s, "end_index": e}))
        .collect()
}
