//! Heading detectors and acceptance gates (`detectors.py`).

use super::candidates::*;
use super::keyword_tables::*;
use super::span_at;
use super::text_checks::*;
use crate::classification::tokens_of;
use crate::labels::{skip_bracketed_word};
use crate::model::*;
use crate::outline_assembly::HeadingCandidate;
use crate::stats::column_index_of;
use crate::tokens::{is_word_token, token_numeric_value, trie_prefix_match, TokenView};
use crate::unicode::py_len;

/// `detect_numbered_heading`: "1.2.3" / "[1]" prefixes with numbers below `limit`.
pub fn detect_numbered_heading(ps: &PageScanState, bi: usize, tokens: TokenView, limit: f64) -> Option<HeadingCandidate> {
    let block = ps.b(bi);
    let mut items: Vec<f64> = Vec::new();
    for (index, token) in tokens.iter().enumerate() {
        let index = index as i64;
        if token.r#type == 1 {
            if items.len() >= 4 {
                break;
            }
            let val = token_numeric_value(token);
            if val.is_nan() || val <= 0.0 || val >= limit {
                break;
            }
            if py_len(&token.str) >= 3 {
                break;
            }
            items.push(val.trunc());
            if !token.boundary_slot {
                continue;
            }
            let at = tokens.token_at(index + 1);
            if index + 2 < tokens.length
                && at.is_some()
                && (is_word_token(at.unwrap()) || at.unwrap().r#type == 6)
                && tokens.token_at(index + 2).map_or(false, |t| t.r#type == 1)
            {
                break;
            }
            if items.len() > 1
                || heading_score(block) > ps.stats().primary_slot + 1.0
                || (!block.measure_slot
                    && at.map_or(false, |a| {
                        matches!(a.primary_slot, 2 | 4) || a.secondary_slot == 2 || a.r#type == 4 || a.str == "." || a.str == "|"
                    }))
            {
                return make_numbered_candidate(ps, bi, items, tokens.slice(0, index + 1), tokens.slice(index + 1, 0));
            }
            return None;
        }
        if matches!(token.str.as_str(), "." | "．" | "｡" | "。") || token.r#type == 4 {
            match tokens.token_at(index - 1) {
                Some(p) if p.r#type == 1 => {}
                _ => break,
            }
            if !token.boundary_slot {
                continue;
            }
            return make_numbered_candidate(ps, bi, items, tokens.slice(0, index + 1), tokens.slice(index + 1, 0));
        }
        if items.is_empty() || token.r#type != 2 {
            break;
        }
        if !matches!(token.primary_slot, 2 | 4) {
            break;
        }
        if items.len() > 1 || py_len(&token.str) >= 3 || tokens.length - index >= 3 {
            return make_numbered_candidate(ps, bi, items, tokens.slice(0, index), tokens.slice(index, 0));
        }
        return None;
    }
    None
}

/// `"一二三四五六七八九十".find(s)` as a code-point index.
fn cjk_find(s: &str) -> i64 {
    const CJK: &str = "一二三四五六七八九十";
    match CJK.find(s) {
        Some(byte) => CJK[..byte].chars().count() as i64,
        None => -1,
    }
}

/// `detect_labeled_heading`: Roman, CJK, letter and mixed numbering.
pub fn detect_labeled_heading(ps: &PageScanState, bi: usize, tokens: TokenView) -> Option<HeadingCandidate> {
    let block = ps.b(bi);
    if tokens.length <= 1 {
        return None;
    }
    let first = tokens.token_at(0)?;
    let second = tokens.token_at(1)?;
    if let Some(roman) = roman_numeral(&first.str) {
        if is_word_token(second) && ".．｡。:)".contains(second.str.as_str()) {
            let prefix = tokens.slice(0, 2);
            return Some(make_heading_candidate(ps, 2, bi, vec![roman], Some(prefix), Some(tokens.slice(prefix.length, 0)), false));
        }
    }
    let cjk = cjk_find(&first.str);
    if cjk >= 0 && is_word_token(second) {
        let prefix = tokens.slice(0, 2);
        let rest = tokens.slice(prefix.length, 0);
        if rest.length <= 0 {
            return None;
        }
        return Some(make_heading_candidate(ps, 3, bi, vec![(cjk + 1) as f64], Some(prefix), Some(rest), false));
    }
    if tokens.length <= 1
        || (block.char_stats.secondary_slot == 3 && (block.line_count() > 1 || is_punct_category(block.char_stats.tertiary_slot)))
    {
        return None;
    }
    let letter = letter_to_ordinal(&first.str)?;
    if !(second.str == "." || second.str == ")") {
        let fa = first.anchor_ranges[0].anchor_span.unwrap();
        let sa = second.anchor_ranges[0].anchor_span.unwrap();
        let (fsp, ssp) = (span_at(block, fa), span_at(block, sa));
        if !first.boundary_slot
            || fa == sa
            || ssp.left_edge() < fsp.right_edge() + fsp.bbox_width()
            || heading_score(block) < ps.stats().primary_slot + 1.0
            || (letter_count(&block.char_stats) as f64 / tokens.length as f64) < 2.0
        {
            return None;
        }
    }
    let mut items = vec![letter];
    let prefix = tokens.slice(0, if is_word_token(second) { 2 } else { 1 });
    let mut rest = tokens.slice(prefix.length, 0);
    if second.str == "." && !second.boundary_slot && rest.length >= 2 {
        if let Some(fr) = rest.first() {
            if fr.r#type == 1 {
                let h = token_numeric_value(fr);
                if h.is_nan() || h <= 0.0 || h >= 20.0 {
                    return None;
                }
                items.push(h.trunc());
                rest = rest.slice(1, 0);
                if rest.length > 0 && rest.first().map_or(false, is_word_token) {
                    rest = rest.slice(1, 0);
                }
            }
        }
    }
    if rest.length <= 0 {
        return None;
    }
    let prefix = tokens.slice(0, tokens.length - rest.length);
    Some(make_heading_candidate(ps, 4, bi, items, Some(prefix), Some(rest), false))
}

/// `detect_chapter_appendix`: "Chapter X", "Appendix X".
pub fn detect_chapter_appendix(ps: &PageScanState, bi: usize) -> Option<HeadingCandidate> {
    let b = ps.b(bi);
    let score = heading_score(b);
    if score <= ps.stats().primary_slot + 0.1 {
        return None;
    }
    let dsz = ps.doc().secondary_slot.primary_slot;
    let flag = b.isolated_centered
        || (score > dsz + 0.1 && (b.bold_frac() > 0.9 || is_upper_dominant(&b.char_stats) || score > 1.5 * dsz));
    let tokens = tokens_of(b);
    if flag {
        if let Some(m) = trie_prefix_match(chapter_words_trie(), tokens) {
            let value = token_to_number(tokens.token_at(m.length))?;
            let prefix = tokens.slice(0, skip_bracketed_word(tokens, m.length + 1));
            return Some(make_heading_candidate(ps, 8, bi, vec![value], Some(prefix), Some(tokens.slice(prefix.length, 0)), false));
        }
        if let Some(m) = trie_prefix_match(appendix_section_trie(), tokens) {
            let prefix = tokens.slice(0, skip_bracketed_word(tokens, m.length));
            return Some(make_heading_candidate(ps, 9, bi, Vec::new(), Some(prefix), Some(tokens.slice(prefix.length, 0)), false));
        }
    }
    if let Some(m) = trie_prefix_match(appendix_keywords_trie(), tokens) {
        let next = tokens.token_at(m.length);
        let val = token_to_number(next).or_else(|| next.and_then(|n| letter_to_ordinal(&n.str)));
        if !flag && val.is_none() {
            return None;
        }
        let items = val.map(|v| vec![v]).unwrap_or_default();
        let prefix = tokens.slice(0, skip_bracketed_word(tokens, m.length + if val.is_some() { 1 } else { 0 }));
        return Some(make_heading_candidate(ps, 10, bi, items, Some(prefix), Some(tokens.slice(prefix.length, 0)), false));
    }
    None
}

/// `detect_box_heading`: "Box N".
pub fn detect_box_heading(ps: &PageScanState, bi: usize) -> Option<HeadingCandidate> {
    let tokens = tokens_of(ps.b(bi));
    let m = trie_prefix_match(box_keyword_trie(), tokens)?;
    let rest = tokens.slice(m.length, 0);
    if rest.length <= 0 || rest.token_at(0).unwrap().r#type != 1 {
        return None;
    }
    let val = token_numeric_value(rest.token_at(0).unwrap());
    if val.is_nan() || val <= 0.0 {
        return None;
    }
    let prefix = tokens.slice(0, skip_bracketed_word(tokens, m.length + 1));
    Some(make_heading_candidate(ps, 12, bi, vec![val.trunc()], Some(prefix), Some(tokens.slice(prefix.length, 0)), false))
}

/// `classify_heading`: the detectors in turn, then a plain candidate.
pub fn classify_heading(ps: &PageScanState, bi: usize) -> HeadingCandidate {
    let tokens = tokens_of(ps.b(bi));
    let h = detect_chapter_appendix(ps, bi)
        .or_else(|| detect_box_heading(ps, bi))
        .or_else(|| detect_numbered_heading(ps, bi, tokens, 20.0))
        .or_else(|| detect_labeled_heading(ps, bi, tokens));
    if let Some(h) = h {
        return h;
    }
    let t = if matches_references(tokens) {
        7
    } else if matches_abstract(tokens) {
        5
    } else {
        0
    };
    make_plain_candidate(ps, t, bi)
}

/// `is_acceptable_heading`.
pub fn is_acceptable_heading(ps: &PageScanState, cand: &HeadingCandidate) -> bool {
    let bi = cand.group_slot.1;
    let h = ps.b(bi);
    let doc = ps.doc();
    let page = ps.page();
    let st = ps.stats();
    if h.bbox_height() >= 2.0 * h.bbox_width() || info_weight(&h.char_stats) <= 3.0 || h.line_count() > 5 || h.char_count() >= 300 {
        return false;
    }
    let page_height = page.bounds.bbox_height();
    if h.bottom_edge() > 0.95 * page_height {
        return false;
    }
    let score = heading_score(h);
    let dg = doc.secondary_slot.primary_slot;
    if score <= st.primary_slot + 0.5 && score <= dg + 0.5 && !cand.is_prominent {
        return false;
    }
    let width = page.bounds.bbox_width();
    if (h.left_edge() > 0.55 * width && score <= dg + 5.0)
        || h.left_edge() > 0.75 * width
        || (h.left_edge() > 0.4 * width && h.center_x() > 0.6 * width && st.secondary_slot > crate::py::min(1000.0, doc.secondary_slot.secondary_slot))
    {
        return false;
    }
    let ci = column_index_of(h);
    let col = if 0 <= ci && (ci as usize) < page.tertiary_slot.len() { Some(&page.tertiary_slot[ci as usize]) } else { None };
    if let Some(c) = col {
        if h.bbox_width() < 0.2 * width && c.bbox_width() < 0.2 * width && c.bbox_height() > 1.5 * c.bbox_width() {
            return false;
        }
    }
    let neighbor = ps.ob(ps.right(bi));
    let gap = neighbor.map_or(f64::INFINITY, |n| h.bottom_edge() - n.top_edge());
    let line_gap = st.tertiary_slot - st.primary_slot;
    if gap < 0.9 * line_gap {
        return false;
    }
    let above = ps.ob(ps.above(bi));
    let above_gap = above.map_or(f64::INFINITY, |a| a.bottom_edge() - h.top_edge());
    if above_gap < 0.9 * line_gap {
        return false;
    }
    let prev = ps.state_slot.map(|p| &doc.primary_slot[p]);
    if let Some(pp) = prev {
        if !pp.measure_slot
            && (pp.primary_slot.as_ref().unwrap().secondary_slot < clamp(doc.secondary_slot.secondary_slot, 200.0, 500.0) || !pp.state_slot)
            && score > dg + 0.5
        {
            return true;
        }
    }
    let drn = doc.secondary_slot.measure_slot;
    let pln = prev.map_or(f64::NAN, |p| p.primary_slot.as_ref().unwrap().option_slot);
    let pph = prev.map_or(f64::NAN, |p| p.bounds.bbox_height());
    let centered = h.isolated_centered;
    if (pln <= drn && (score <= dg + 1.5 || (score <= dg + 5.0 && !centered))) || h.weighted_ratio_primary < 0.5 * doc.secondary_slot.auxiliary_slot {
        return false;
    }
    let body = ps.ob(ps.closest_body_above(bi));
    if let Some(bn) = body {
        if h.bottom_edge() - bn.top_edge() > 2.0 * h.bbox_height() && bn.marker_slot != 0 {
            return false;
        }
    }
    let blocks = ps.blocks();
    let o = h.orig_index;
    let pb = if o >= 1 && ((o - 1) as usize) < blocks.len() { Some(&blocks[(o - 1) as usize]) } else { None };
    let nb = if ((o + 1) as usize) < blocks.len() { Some(&blocks[(o + 1) as usize]) } else { None };
    if has_substantive_content(h, pb, nb) {
        return false;
    }
    (pln > drn + 0.1 * pph
        && (score > dg + 2.0 || (pln > drn + 0.2 * pph && body.is_some() && neighbor.is_some() && gap > neighbor.unwrap().avg_font_size())))
        || (centered && neighbor.map_or(true, |n| n.marker_slot == 0))
        || score > 1.5 * dg
        || (cand.numbering.len() == 1 && cand.numbering[0] == 1.0 && above.is_none())
}

/// `try_classify_heading`.
pub fn try_classify_heading(ps: &PageScanState, bi: usize) -> Option<HeadingCandidate> {
    let c = classify_heading(ps, bi);
    if matches!(c.r#type, 8 | 9 | 10) {
        return Some(c);
    }
    if c.r#type == 12 {
        return None;
    }
    if is_acceptable_heading(ps, &c) {
        Some(c)
    } else {
        None
    }
}

/// `is_too_wide_for_heading`.
pub fn is_too_wide_for_heading(ps: &PageScanState, b: &Block) -> bool {
    let width = b.bbox_width();
    let doc = ps.doc();
    if width > 0.7 * ps.page().bounds.bbox_width() / 2.0 || width > 0.7 * doc.secondary_slot.option_slot {
        return true;
    }
    let mut count = 0;
    let pi = ps.page().page_index;
    for h in (pi - 1)..(pi + 2) {
        if 0 < h && h <= doc.primary_slot.len() as i64 {
            let page = &doc.primary_slot[(h - 1) as usize];
            if width > 0.7 * page.primary_slot.as_ref().unwrap().previous_slot {
                count += 1;
            }
        }
    }
    count >= 2
}

/// `passes_neighbor_check`: true when the caller should reject the block.
pub fn passes_neighbor_check(ps: &PageScanState, bi: usize) -> bool {
    let b = ps.b(bi);
    if is_too_wide_for_heading(ps, b) {
        return false;
    }
    let blocks = ps.blocks();
    let o = b.orig_index;
    let prev = if o >= 1 && ((o - 1) as usize) < blocks.len() { Some(&blocks[(o - 1) as usize]) } else { None };
    let overlap = prev.map_or(false, |p| y_overlaps(b, p));
    if overlap && is_too_wide_for_heading(ps, prev.unwrap()) {
        return false;
    }
    let next = if ((o + 1) as usize) < blocks.len() { Some(&blocks[(o + 1) as usize]) } else { None };
    let next_overlap = next.map_or(false, |n| y_overlaps(b, n));
    if next_overlap && is_too_wide_for_heading(ps, next.unwrap()) {
        return false;
    }
    if !overlap && !next_overlap {
        return false;
    }
    let ri = ps.right(bi);
    let r = ps.ob(ri);
    if let Some(r) = r {
        if is_too_wide_for_heading(ps, r) {
            return false;
        }
        if !r.is_body_paragraph && r.line_count() > 3 && r.bbox_height() > 0.8 * r.bbox_width() {
            return true;
        }
    }
    let ai = ps.closest_body_above(bi);
    let threshold = 4.0 * avg_char_width_line(b.line());
    if let Some(a) = ps.ob(ai) {
        if ri != ai && x_aligned(b, a, threshold) && a.state_slot == 0 && is_too_wide_for_heading(ps, a) {
            return false;
        }
    }
    if let Some(k) = ps.ob(ps.body_above(bi)) {
        if x_aligned(b, k, threshold) && k.state_slot == 0 && is_too_wide_for_heading(ps, k) {
            return false;
        }
    }
    true
}

/// `has_competing_labeled_heading`.
pub fn has_competing_labeled_heading(ps: &PageScanState, cand: &HeadingCandidate, other: usize) -> bool {
    let cb = ps.b(other);
    if cb.r#type != 0 || cb.char_count() >= 500 {
        return false;
    }
    let block = ps.b(cand.group_slot.1);
    if !similar_style(block, cb) || (block.top_edge() - cb.top_edge()).abs() >= 5.0 * block.bbox_height() {
        return false;
    }
    let Some(oc) = detect_labeled_heading(ps, other, tokens_of(cb)) else { return false };
    if cand.r#type != oc.r#type {
        return false;
    }
    (oc.numbering[0] - cand.numbering[0]).abs() >= 1.0
}

pub fn is_year_string(text: &str) -> bool {
    let v = to_number(text);
    !v.is_nan() && 1700.0 < v && v < 2100.0
}

/// `is_bibliography_entry(block)`.
pub fn is_bibliography_entry(block: &Block) -> bool {
    let mut other_number = 0i64;
    for line in &block.primary_slot {
        let v = numbering_value(line);
        if !v.is_nan() && 0.0 < v && v <= 9999.0 {
            other_number += 1;
        }
    }
    if other_number < 2 && block.char_count() as f64 / (other_number.max(1)) as f64 > 300.0 {
        return false;
    }
    let (mut year, mut digit, mut word, mut paw, mut ws) = (0i64, 0i64, 0i64, 0i64, 0i64);
    let tokens = tokens_of(block);
    for t in tokens.iter() {
        if is_word_token(t) {
            if t.r#type == 3 && ws == 1 {
                paw += 1;
            }
            ws = 0;
        } else if t.r#type == 1 {
            let k = token_numeric_value(t);
            if 0.0 < k && k < 1000.0 {
                digit += 1;
            } else if is_year_string(&t.str) {
                year += 1;
            }
        } else if t.r#type == 2 {
            word += 1;
            ws += 1;
        }
    }
    if (word as f64) < 0.1 * tokens.length as f64 {
        return false;
    }
    let on = other_number as f64;
    digit as f64 >= 1.5 * on || year as f64 >= 0.5 * on || paw as f64 >= 0.5 * on
}
