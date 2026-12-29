//! Font- and style-based heading detectors (`style_detectors.py`).

use super::candidates::*;
use super::detectors::{detect_labeled_heading, detect_numbered_heading, is_bibliography_entry};
use super::keyword_tables::*;
use super::span_at;
use super::text_checks::{matches_abstract, vertically_close};
use crate::classification::tokens_of;
use crate::labels::{is_uppercase_dominant, trie_matches_all};
use crate::model::*;
use crate::outline_assembly::HeadingCandidate;
use crate::py;
use crate::tokens::{is_trimmable_token, is_word_token, last_token_anchor, trie_prefix_match};
use crate::unicode::py_len;

/// `is_sentence_like`: mixed-case body text rather than a heading.
pub fn is_sentence_like(b: &Block) -> bool {
    let tokens = tokens_of(b);
    if tokens.length < 3 || is_caps_heavy(&b.char_stats) {
        return false;
    }
    let upper = b.char_stats.primary_slot[2];
    if upper <= 2 || (upper as f64) < tokens.length as f64 / 10.0 {
        return false;
    }
    let mut m = 0;
    for t in tokens.iter() {
        let n = py_len(&t.str);
        if t.r#type != 2 || n <= 2 || t.primary_slot == 4 {
            continue;
        }
        if t.primary_slot == 2 {
            m += 1;
        } else if n >= 5 {
            return false;
        }
    }
    m >= 3
}

fn is_comma(s: &str) -> bool {
    matches!(s, "," | "﹐" | "，" | "、" | "﹑" | "､")
}

/// `detect_font_heading`: the font- and position-based fallback.
pub fn detect_font_heading(ps: &PageScanState, bi: usize) -> Option<HeadingCandidate> {
    let b = ps.b(bi);
    let doc = ps.doc();
    let dsz = doc.secondary_slot.primary_slot;
    let above = ps.ob(ps.above(bi));
    let top_gap = above.map_or(f64::INFINITY, |a| a.bottom_edge() - b.top_edge());
    let pred = ps.ob(ps.right(bi));
    let pred_gap = pred.map_or(f64::INFINITY, |p| b.bottom_edge() - p.top_edge());
    let keyword_match = ps.ob(ps.body_above(bi));
    let aoi = ps.closest_body_above(bi);
    let above_or_overlap = ps.ob(aoi);
    let page_width = ps.page().bounds.bbox_width();

    if !(vertically_close(keyword_match, b)
        || vertically_close(above_or_overlap, b)
        || (b.bottom_edge() >= 0.8 * ps.page().bounds.bbox_height()
            && b.avg_font_size() >= dsz + 1.0
            && b.bold_frac() > 0.9
            && above.map_or(true, |a| a.r#type == 1)))
    {
        return None;
    }
    let page = ps.stats();
    let far = 10.0 * py::min(b.avg_font_size(), page.tertiary_slot);
    if top_gap < f64::INFINITY && top_gap > far && above.unwrap().state_slot == 0 {
        return None;
    }
    if pred.map_or(false, |p| p.state_slot != 0) {
        return None;
    }
    let mut inner_reject = false;
    if above.map_or(false, |a| a.state_slot != 0) {
        inner_reject = pred_gap > 5.0 * page.tertiary_slot
            || pred.map_or(false, |p| {
                !p.is_body_paragraph
                    || p.bbox_width() < page_width / 5.0
                    || (p.char_count() as f64) < 0.5 * b.char_count() as f64
                    || p.weighted_ratio_secondary < 0.33
                    || (p.char_count() < 500 && p.weighted_ratio_secondary < 0.5 && alignment_code(p) != 1.0)
                    || (p.char_count() < 250 && p.weighted_ratio_secondary < 0.5)
            });
    }
    let aux = doc.secondary_slot.auxiliary_slot;
    if inner_reject
        || pred.map_or(false, |p| {
            p.weighted_ratio_primary < 0.67 * aux
                || (b.char_count() < 30 && p.char_count() < 300 && p.weighted_ratio_primary < 0.8 * aux)
        })
    {
        return None;
    }
    if let Some(l) = tokens_of(b).last() {
        if is_comma(&l.str) {
            return None;
        }
    }
    // Branch 1: tall first line, big font.
    if pred_gap < f64::INFINITY
        && pred_gap > 0.0
        && b.style_slot >= dsz + 2.0
        && b.avg_font_size() >= dsz + 1.5
        && b.avg_font_size() >= page.primary_slot + 0.5
        && above.map_or(true, |a| b.style_slot >= a.style_slot && b.avg_font_size() >= a.avg_font_size())
        && pred.map_or(false, |p| b.style_slot >= p.style_slot && b.avg_font_size() >= p.avg_font_size())
    {
        return Some(make_plain_candidate(ps, 0, bi));
    }
    let caps_heavy = is_caps_heavy(&b.char_stats);
    let dom = dominant_style_of(b);
    if (ps.page().style_slot.contains(dom)
        && !caps_heavy
        && (page.auxiliary_slot == dom
            || (b.bold_frac() < 0.9 && b.previous_slot < 0.9 && alignment_code(b) != 3.0 && !is_sentence_like(b))))
        || (above.is_some() && pred.map_or(false, |p| b.avg_font_size() <= p.avg_font_size() && top_gap < pred_gap / 4.0))
    {
        return None;
    }
    // Branch 3: medium-confidence font size.
    if pred_gap < f64::INFINITY
        && pred_gap > 0.0
        && b.avg_font_size() >= dsz + 0.5
        && pred.map_or(false, |p| {
            b.style_slot >= p.style_slot
                && b.avg_font_size() >= p.avg_font_size()
                && p.avg_font_size() >= page.primary_slot - 0.5
                && b.bbox_width() < 0.95 * p.bbox_width()
                && p.bbox_width() >= 0.25 * page_width
        })
    {
        return Some(make_plain_candidate(ps, 0, bi));
    }
    let line_height = page.tertiary_slot - page.primary_slot;
    // Branch 4: moderate gap, larger font.
    if pred_gap > line_height
        && pred_gap < 5.0 * line_height
        && above.map_or(true, |a| b.avg_font_size() >= a.avg_font_size() + 0.5)
        && pred.map_or(false, |p| {
            b.avg_font_size() >= p.avg_font_size() + 0.5
                && b.avg_font_size() >= dsz - 0.5
                && b.bbox_width() < 0.95 * p.bbox_width()
                && p.is_body_paragraph
                && p.avg_font_size() >= page.primary_slot - 0.5
                && p.char_stats.secondary_slot != 1
        })
    {
        return Some(make_plain_candidate(ps, 0, bi));
    }
    let cs = &b.char_stats.primary_slot;
    let letters = cs[6];
    let num = (letters + cs[8]) as f64;
    let ratio = if cs[10] != 0 {
        num / cs[10] as f64
    } else if num > 0.0 {
        f64::INFINITY
    } else {
        f64::NAN
    };
    if letters > 1 && ratio > 0.3 {
        return None;
    }
    let symbol_count = punct_count(&b.char_stats);
    let letter_total = letter_count(&b.char_stats);
    let symbol_ratio = if letter_total != 0 {
        symbol_count as f64 / letter_total as f64
    } else if symbol_count > 0 {
        f64::INFINITY
    } else {
        f64::NAN
    };
    if (symbol_count >= 5 && symbol_ratio > 0.2) || top_gap < 0.2 * b.avg_font_size() || top_gap < py::min(b.avg_font_size(), 0.7 * pred_gap) {
        return None;
    }
    let centered = b.char_stats.secondary_slot == 2;
    let neg = if caps_heavy { -0.2 * last_span(last_line_of(b)).bbox_height() } else { 0.0 };
    let tol = py::max(1.0, b.bbox_width() / 10.0);
    let neighbor_heading_cue = pred_gap < f64::INFINITY
        && pred_gap > neg
        && b.avg_font_size() >= page.primary_slot - 0.1
        && pred.map_or(false, |p| {
            b.avg_font_size() >= p.avg_font_size() - 0.1
                && b.avg_font_size() >= dsz - 0.5
                && ((p.is_body_paragraph && b.bbox_width() < 0.95 * p.bbox_width() && x_aligned(b, p, tol) && pred_gap < 6.0 * b.bbox_height())
                    || (top_gap < f64::INFINITY
                        && above.map_or(false, |a| {
                            a.is_body_paragraph && b.bbox_width() < 0.95 * a.bbox_width() && x_aligned(b, a, tol) && top_gap < 6.0 * b.bbox_height()
                        })))
                && (centered || caps_heavy)
                && ((b.bold_frac() > p.bold_frac()
                    && b.bold_frac() > 0.5
                    && (!first_span_of(p).primary_slot || above.map_or(false, |a| b.bold_frac() > a.bold_frac())))
                    || caps_heavy)
        });
    let difference_style = pred.map_or(false, |p| {
        p.is_body_paragraph
            && p.avg_font_size() > page.primary_slot - 0.5
            && pred_gap > 0.0
            && pred_gap < 3.0 * b.bbox_height()
            && dom != dominant_style_of(p)
    });
    let style_change_cue = match pred {
        Some(p) => {
            difference_style
                && above.map_or(false, |a| {
                    a.is_body_paragraph
                        && top_gap > 0.0
                        && top_gap < 3.0 * b.bbox_height()
                        && centered
                        && dominant_style_of(a) == dominant_style_of(p)
                })
        }
        None => false,
    };
    if neighbor_heading_cue || style_change_cue {
        return Some(make_plain_candidate(ps, 0, bi));
    }
    let topnum = above.map_or(true, |a| a.r#type == 1);
    let pstyle = page.auxiliary_slot.as_str();
    let c1 = topnum && centered && difference_style && pred_gap < b.bbox_height() && pred.map_or(false, |p| dominant_style_of(p) == pstyle);
    let c2 = topnum
        && centered
        && match (pred, above_or_overlap) {
            (Some(p), Some(ao)) => {
                ps.right(bi) != aoi
                    && p.bottom_edge() - ao.top_edge() < p.avg_font_size()
                    && dominant_style_of(ao) == pstyle
                    && dom != pstyle
                    && (b.avg_font_size() >= p.avg_font_size() + 0.5 || (caps_heavy && !is_upper_dominant(&p.char_stats)))
            }
            _ => false,
        };
    let c3 = above.map_or(false, |a| {
        (a.used_as_heading || ps.measure_slot.contains(&(a.orig_index as usize)))
            && (a.avg_font_size() >= b.avg_font_size() + 0.5 || (is_upper_dominant(&a.char_stats) && !caps_heavy))
            && centered
            && difference_style
            && pred.map_or(false, |p| dominant_style_of(p) == pstyle)
    });
    if c1 || c2 || c3 {
        return Some(make_plain_candidate(ps, 0, bi));
    }
    None
}

/// `detect_heading_with_body`: a run-in heading on the first line(s) of a paragraph.
pub fn detect_heading_with_body(ps: &PageScanState, bi: usize, limit: f64) -> Option<HeadingCandidate> {
    let b = ps.b(bi);
    let doc = ps.doc();
    if b.line_count() < 2 {
        return None;
    }
    let tokens = tokens_of(b);
    let first_line = b.line();
    let second_line = &b.primary_slot[1];
    let mut split: i64 = 0;
    let mut letters = 0i64;
    let font: &str = first_line.primary_slot.first().map(|s| &*s.font_name).unwrap_or("");
    let anchor_span = |t: &crate::tokens::Token| span_at(b, t.anchor_ranges[0].anchor_span.unwrap());
    if first_line.bold_frac() > 0.0 && first_line.bold_frac() < 1.0 {
        for (index, t) in tokens.iter().enumerate() {
            if t.line() != Some(0) || !anchor_span(t).primary_slot {
                break;
            }
            if t.r#type == 2 && py_len(&t.str) > 1 {
                letters += 1;
            }
            split = index as i64 + 1;
        }
    } else if *last_span(last_line_of(b)).font_name != *font {
        let mut other = 0usize;
        for (li, l) in b.primary_slot.iter().enumerate() {
            if li != 0 && *l.primary_slot[0].font_name == *font {
                other += 1;
            }
        }
        if other as f64 > b.line_count() as f64 / 4.0 {
            return None;
        }
        for (index, t) in tokens.iter().enumerate() {
            let line = t.line();
            if *anchor_span(t).font_name != *font || (line != Some(0) && line != Some(1)) {
                break;
            }
            if t.r#type == 2 && (py_len(&t.str) > 1 || t.primary_slot == 4) {
                letters += 1;
            }
            split = index as i64 + 1;
        }
    }
    if split <= 0 || split >= tokens.length {
        return None;
    }
    let mut token = tokens.token_at(split - 1);
    let mut next = tokens.token_at(split);
    for _ in 0..2 {
        let (Some(t), Some(n)) = (token, next) else { return None };
        let la = last_token_anchor(t);
        if !(is_word_token(n) && la.line == n.line() && (!t.boundary_slot || n.boundary_slot)) {
            break;
        }
        split += 1;
        token = next;
        next = tokens.token_at(split);
        if token.is_none() || next.is_none() {
            return None;
        }
    }
    if letters <= 0 {
        return None;
    }
    let prefix = tokens.slice(0, split);
    let first = prefix.token_at(0);
    let first_anchor = first.map(anchor_span);
    if let Some(fa) = first_anchor {
        if !fa.primary_slot && !fa.measure_slot && b.previous_slot > 0.5 {
            return None;
        }
        if !fa.primary_slot && fa.font_size < b.avg_font_size() + 1.0 {
            let rest = tokens.slice(split, 0);
            if rest.length <= 0 || rest.token_at(0).map_or(false, |t| t.primary_slot == 3) {
                return None;
            }
        }
    }
    if let Some(m) = trie_prefix_match(keywords_section_trie(), prefix) {
        if m.length >= letters {
            return None;
        }
    }
    let kind = detect_numbered_heading(ps, bi, prefix, limit);
    let remake = |k: &HeadingCandidate| {
        make_heading_candidate(ps, k.r#type, bi, k.numbering.clone(), k.prefix(doc), k.title(doc), true)
    };
    if let Some(k) = &kind {
        if k.numbering.len() > 1 {
            return Some(remake(k));
        }
        let kt = k.title(doc).unwrap();
        if trie_matches_all(introduction_section_trie(), kt) || (is_uppercase_dominant(kt) && !is_bibliography_entry(b)) {
            return Some(remake(k));
        }
    }
    if prefix.length > 3 {
        if let Some(sig) = detect_labeled_heading(ps, bi, prefix) {
            return Some(make_heading_candidate(
                ps,
                sig.r#type,
                bi,
                sig.numbering.clone(),
                sig.prefix(doc),
                Some(trim_trailing_punct(sig.title(doc).unwrap())),
                true,
            ));
        }
    }
    if matches_abstract(prefix) {
        return Some(make_body_heading_candidate(ps, 5, bi, prefix));
    }
    if trie_matches_all(introduction_section_trie(), prefix) {
        return Some(make_body_heading_candidate(ps, 11, bi, prefix));
    }
    if first_line.avg_font_size() < doc.secondary_slot.primary_slot - 2.0 {
        return None;
    }
    if let Some(t) = token {
        if is_word_token(t) && !is_trimmable_token(t) {
            return None;
        }
    }
    if !is_upper_dominant(&b.char_stats) && b.is_body_paragraph && info_weight(&b.char_stats) >= 100.0 {
        let vf = CharStats::new(&prefix.to_string_py());
        if is_upper_dominant(&vf) && vf.primary_slot[2] <= b.char_stats.primary_slot[3] {
            if let Some(k) = &kind {
                return Some(remake(k));
            }
            if trie_matches_all(section_keywords_trie(), prefix) {
                return Some(make_body_heading_candidate(ps, 6, bi, prefix));
            }
            return Some(make_body_heading_candidate(ps, 0, bi, prefix));
        }
    }
    let above = ps.ob(ps.above(bi));
    let gap = above.map_or(f64::INFINITY, |a| a.bottom_edge() - first_line.top_edge());
    let intersection = first_line.bottom_edge() - second_line.top_edge();
    let per_char = avg_char_width_line(first_line);
    let mut centered = false;
    if let Some(fa) = first_anchor {
        if fa.measure_slot
            && next.map_or(false, |n| !anchor_span(n).measure_slot)
            && (gap > 1.1 * intersection
                || tokens_of(above.unwrap()).last().map_or(false, is_word_token)
                || last_line_of(above.unwrap()).right_edge() < first_line.right_edge() - 8.0 * per_char)
            && (first_line.right_edge() > second_line.right_edge() - 4.0 * per_char
                || first_line.char_stats.tertiary_slot != 6
                || second_line.char_stats.secondary_slot == 3)
        {
            for pt in prefix.iter() {
                if pt.primary_slot == 2 {
                    centered = true;
                    break;
                }
                if pt.r#type == 2 || pt.boundary_slot {
                    break;
                }
            }
        }
    }
    if centered && token.map_or(false, is_trimmable_token) && next.map_or(false, |n| n.primary_slot == 2) {
        if trie_matches_all(section_keywords_trie(), prefix) {
            return Some(make_body_heading_candidate(ps, 6, bi, prefix));
        }
        if letters > 1 {
            return Some(make_body_heading_candidate(ps, 0, bi, prefix));
        }
    }
    None
}
