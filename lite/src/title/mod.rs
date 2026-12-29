//! Document-title detection (`pageindex/flash/title`): title-like block
//! groups on the early pages, scored by a product of layout factors.

use crate::hash::HashSet;
use std::sync::OnceLock;

use crate::classification::{dict_trie, dict_words, tokens_of, DocumentState};
use crate::model::*;
use crate::phases::PageView;
use crate::py;
use crate::tokens::tokenizer::clamp_value;
use crate::tokens::{is_word_token, jenkins_hash, last_token_anchor, trie_prefix_match, tries::de_norm, BuiltTrie, Token};
use crate::unicode::{py_len, trim_ws};

/// `TITLE_LABEL_TRIE`.
pub fn title_label_trie() -> &'static BuiltTrie {
    static T: OnceLock<BuiltTrie> = OnceLock::new();
    T.get_or_init(|| dict_trie("title"))
}

/// `INSTITUTION_WORDS`: the raw dictionary words.
pub fn institution_words() -> &'static HashSet<String> {
    static S: OnceLock<HashSet<String>> = OnceLock::new();
    S.get_or_init(|| dict_words("institution_words").into_iter().map(String::from).collect())
}

/// `TitleCandidate`: page position, blocks (positions in `output_slot`), score.
#[derive(Debug, Clone)]
pub struct TitleCandidate {
    pub page: usize,
    pub output_slot: Vec<usize>,
    pub score: f64,
}

impl TitleCandidate {
    /// `to_string`: the blocks' token texts, trimmed, joined by spaces.
    pub fn to_string(&self, doc: &DocumentState) -> String {
        let mut s = String::new();
        for &bi in &self.output_slot {
            if !s.is_empty() {
                s.push(' ');
            }
            s.push_str(trim_ws(&tokens_of(&doc.primary_slot[self.page].output_slot[bi]).to_string_py()));
        }
        s
    }
}

/// `is_cover_like_page`.
pub fn is_cover_like_page(doc: &DocumentState, page: &PageView) -> bool {
    if page.measure_slot {
        return false;
    }
    let ps = page.primary_slot.as_ref().unwrap();
    let threshold = 0.5 * py::min(doc.secondary_slot.secondary_slot, 5e3);
    if page.page_index <= 1 && ps.secondary_slot < threshold {
        return true;
    }
    let early = 1.0 + py::min(15.0, doc.primary_slot.len() as f64 / 5.0);
    (page.page_index as f64) < early && ps.secondary_slot < 0.8 * threshold
}

/// `is_title_candidate_block`.
pub fn is_title_candidate_block(b: &Block) -> bool {
    letter_count(&b.char_stats) > 0 && b.skew_frac() < 1.0 && b.r#type == 0 && b.char_count() < 400 && b.bbox_height() < 2.0 * b.bbox_width()
}

/// `TitleSearchState`.
pub struct TitleSearchState {
    /// Blocks already in a scored group.
    pub primary_slot: HashSet<(usize, usize)>,
    pub secondary_slot: Option<TitleCandidate>,
}

/// `is_superscript_adjacent(token, other)` within one block.
fn is_superscript_adjacent(b: &Block, t: &Token, o: &Token) -> bool {
    let ca = last_token_anchor(t);
    let cr = ca.anchor_span.unwrap();
    let rr = o.anchor_ranges[0].anchor_span.unwrap();
    let c = crate::heading_detection::span_at(b, cr);
    let r = crate::heading_detection::span_at(b, rr);
    rr != cr && ca.line == o.line() && r.bbox_height() < c.bbox_height() && r.bottom_edge() > c.bottom_edge() + 0.1 * c.bbox_height()
}

/// `score_title_candidate`: score the group starting at reading position `index`.
pub fn score_title_candidate(doc: &DocumentState, state: &mut TitleSearchState, pp: usize, index: usize) {
    let page = &doc.primary_slot[pp];
    let ps = page.primary_slot.as_ref().unwrap();
    let ds = &doc.secondary_slot;
    let blocks = &page.secondary_slot;
    let bl = |i: usize| &page.output_slot[blocks[i]];
    let tb = bl(index);
    let mut group = vec![blocks[index]];
    if index + 1 < blocks.len() {
        let nx = bl(index + 1);
        let ts = heading_score(tb);
        let height = tb.avg_font_size();
        if ((ts - heading_score(nx)).abs() < 0.1 && dominant_style_of(tb) == dominant_style_of(nx) && tb.bottom_edge() - nx.top_edge() < height)
            || (ts > ds.primary_slot + 5.0
                && ts > ps.primary_slot + 1.0
                && (height - nx.avg_font_size()).abs() < 0.1
                && tb.bottom_edge() - nx.top_edge() < 0.5 * height)
        {
            let tol = 0.1 * height;
            let a = alignment_code(tb);
            let na = alignment_code(nx);
            if (left_aligned(tb, nx, tol) && (a == 1.0 || a == 2.0) && (na == 1.0 || na == 2.0))
                || (right_aligned(tb, nx, tol) && (a == 1.0 || a == 4.0) && (na == 1.0 || na == 4.0))
                || (center_aligned(tb, nx, tol) && tb.alignment_slot && nx.alignment_slot)
            {
                group.push(blocks[index + 1]);
            }
        }
    }
    for &g in &group {
        state.primary_slot.insert((pp, g));
    }
    let previous_block = if index >= 1 { Some(bl(index - 1)) } else { None };
    let mut max_hs = 0.0f64;
    let mut max_width = 0.0f64;
    let (mut consecutive, mut max_consecutive, mut bracket_count, mut total_tokens, mut email_count) = (0i64, 0i64, 0i64, 0i64, 0i64);
    let mut right_pen = 1.0f64;
    for &g in &group {
        let b = &page.output_slot[g];
        max_hs = py::max(max_hs, heading_score(b));
        max_width = py::max(max_width, b.bbox_width());
        let tv = tokens_of(b);
        for (i, t) in tv.iter().enumerate() {
            let i = i as i64;
            total_tokens += 1;
            if is_word_token(t) {
                consecutive += 1;
                max_consecutive = max_consecutive.max(consecutive);
                if t.boundary_slot {
                    bracket_count += 1;
                }
                if t.str == "@" && i + 3 < tv.length {
                    let (n1, d, af) = (tv.token_at(i + 1), tv.token_at(i + 2), tv.token_at(i + 3));
                    if let (Some(n1), Some(d), Some(af)) = (n1, d, af) {
                        if n1.r#type == 2 && d.str == "." && af.r#type == 2 {
                            email_count += 1;
                        }
                    }
                }
            } else {
                consecutive = 0;
            }
        }
        if alignment_code(b) == 4.0 {
            let lc = b.line_count();
            right_pen /= if lc == 0 { 1.0 } else { lc as f64 };
        }
    }
    if total_tokens <= 0 {
        return;
    }
    let tt = total_tokens as f64;
    let len_value = clamp_value(tt * tt / 16.0, 0.5, 1.0);
    let pw = page.bounds.bbox_width();
    let mut wr = if pw != 0.0 {
        max_width / pw
    } else if max_width > 0.0 {
        f64::INFINITY
    } else {
        f64::NAN
    };
    wr *= wr;
    let bracket = bracket_count as f64 / tt;
    let bracket_factor = py::max(0.1, 1.0 - 9.0 * bracket * bracket) / (1i64.max(max_consecutive - 2)) as f64;
    let n_pages = doc.primary_slot.len() as f64;
    let page_pos = py::max(0.1, 1.0 - 2.0 * (page.page_index - 1) as f64 / py::max(1.0, n_pages));
    let pdr = ps.secondary_slot / py::max(1e-6, ds.secondary_slot);
    let density = py::max(0.5, 1.0 - pdr * pdr) * (1.0 + clamp_value((0.25 - pdr) / 0.15, 0.0, 1.0));
    let g0 = &page.output_slot[group[0]];
    let top = if page.bounds.top_edge() != 0.0 { py::max(0.1, g0.top_edge() / page.bounds.top_edge()) } else { 0.1 };
    let mut abbrev = 0i64;
    for &g in &group {
        let b = &page.output_slot[g];
        let mut previous: Option<&Token> = None;
        for t in tokens_of(b).iter() {
            if let Some(p) = previous {
                if py_len(&t.str) <= 1 && is_superscript_adjacent(b, p, t) {
                    abbrev += 1;
                }
            }
            previous = Some(t);
        }
    }
    let factor = clamp_value(1.0 / (1i64.max(abbrev)) as f64, 0.3, 1.0);
    let norm = jenkins_hash(&deaccented_text(g0));
    let rc = doc.tertiary_slot.get(&norm).copied().unwrap_or(0);
    let ratio = rc as f64 / py::max(1.0, n_pages);
    let adj = tt - 3.0;
    let recurrence = 1.0 - 0.5 * clamp_value(ratio / 0.3, 0.0, 1.0) * (1.0 / py::max(1.0, adj * adj));
    let mut institution = 1.0;
    if is_cover_like_page(doc, page) {
        let mut hits = 0i64;
        for &g in &group {
            for t in tokens_of(&page.output_slot[g]).iter() {
                if institution_words().contains(&de_norm(&t.str, true)) {
                    hits += 1;
                }
            }
        }
        institution = 1.0 / (1 + hits) as f64;
    }
    let mut label = 1.0;
    if let Some(pb) = previous_block {
        let pt = tokens_of(pb);
        if pt.length <= 3 && trie_prefix_match(title_label_trie(), pt).is_some() {
            label = 3.0;
        }
    }
    let email = 1.0 / (((1 + email_count) * (1 + email_count)) as f64);
    let score = max_hs * len_value * wr * right_pen * bracket_factor * page_pos * density * top * factor * recurrence * institution * label * email;
    if state.secondary_slot.as_ref().map_or(true, |c| score > c.score) {
        state.secondary_slot = Some(TitleCandidate { page: pp, output_slot: group, score });
    }
}

/// `detect_title`.
pub fn detect_title(doc: &DocumentState) -> Option<TitleCandidate> {
    let mut state = TitleSearchState { primary_slot: HashSet::default(), secondary_slot: None };
    let ds = &doc.secondary_slot;
    let mut has_seen_da = false;
    let n = doc.primary_slot.len();
    for pp in 0..n {
        let page = &doc.primary_slot[pp];
        let ps = page.primary_slot.as_ref().unwrap();
        if is_cover_like_page(doc, page) || (page.page_index <= 1 && n >= 10 && ps.secondary_slot < 0.8 * ds.secondary_slot) {
            for idx in 0..page.secondary_slot.len() {
                let bi = page.secondary_slot[idx];
                let block = &page.output_slot[bi];
                if !is_title_candidate_block(block) || state.primary_slot.contains(&(pp, bi)) {
                    continue;
                }
                let score = heading_score(block);
                let (d, p) = (ds.primary_slot, ps.primary_slot);
                if (score > d + 0.1 && score > p + 0.1)
                    || (score > d + 2.0 && score > p - 0.1)
                    || (score > d - 0.1 && score > p - 0.1 && block.isolated_centered)
                    || (score > d - 0.1 && score > p - 0.1 && page.page_index <= 1 && ps.secondary_slot < 500.0)
                {
                    score_title_candidate(doc, &mut state, pp, idx);
                }
            }
        } else {
            let mut local_done = false;
            for idx in 0..page.secondary_slot.len() {
                let bi = page.secondary_slot[idx];
                let block = &page.output_slot[bi];
                if state.primary_slot.contains(&(pp, bi)) {
                    continue;
                }
                let score = heading_score(block);
                let (d, p) = (ds.primary_slot, ps.primary_slot);
                let size_trigger = is_title_candidate_block(block)
                    && ((score > d + 0.1 && score > p + 0.1)
                        || (score > d + 2.0 && score > p - 0.1)
                        || (block.isolated_centered && score > p - 0.1)
                        || (page.page_index == 1 && score > p + 2.0));
                if size_trigger {
                    score_title_candidate(doc, &mut state, pp, idx);
                } else if block.is_body_paragraph && !block.isolated_centered {
                    if !has_seen_da {
                        if block.bottom_edge() - page.bounds.bottom_edge() < 2.0 * page.bounds.bbox_height() / 3.0 {
                            has_seen_da = false;
                        } else if block.line_count() >= 3 && alignment_code(block) == 4.0 {
                            has_seen_da = true;
                        } else {
                            let tokens = tokens_of(block);
                            let mut dp = 0i64;
                            for t in tokens.iter() {
                                if is_word_token(t) || t.r#type == 1 {
                                    dp += 1;
                                }
                            }
                            has_seen_da = dp as f64 >= tokens.length as f64 / 3.0;
                        }
                        has_seen_da = !has_seen_da;
                    }
                    if has_seen_da {
                        local_done = true;
                        break;
                    }
                    local_done = true;
                    has_seen_da = true;
                }
            }
            if local_done {
                break;
            }
            if ds.secondary_slot < 400.0 {
                break;
            }
        }
    }
    state.secondary_slot
}
