//! Page scan state and heading-candidate constructors (`candidates.py`).

use crate::hash::HashSet;

use super::neighbors::PageNeighborMap;
use super::span_at;
use super::text_checks::matches_references;
use crate::classification::{tokens_of, DocumentState};
use crate::labels::extract_structural_number;
use crate::model::*;
use crate::outline_assembly::{HeadingCandidate, Toks};
use crate::phases::PageView;
use crate::stats::PageStats;
use crate::tokens::{is_trimmable_token, token_numeric_value, TokenView};

/// `neighbor_map_of`: the neighbor map of page `pos`. Python caches it per
/// page by a key of everything it reads, so it is always what a fresh build
/// gives; so does this cache, keyed the same way.
pub fn neighbor_map_of(doc: &DocumentState, pos: usize) -> std::sync::Arc<PageNeighborMap> {
    doc.neighbor_maps.get(pos, &doc.primary_slot[pos])
}

/// `PageScanState`.
pub struct PageScanState<'d> {
    /// The document.
    pub secondary_slot: &'d DocumentState,
    /// The page position.
    pub primary_slot: usize,
    /// The previous page position.
    pub state_slot: Option<usize>,
    /// The page's neighbor map, built on first use: many scans never ask,
    /// and the shared borrow of the document keeps the page as it was.
    pub tertiary_slot: std::cell::OnceCell<std::sync::Arc<PageNeighborMap>>,
    pub option_slot: Vec<HeadingCandidate>,
    /// Blocks already pushed.
    pub measure_slot: HashSet<usize>,
}

impl<'d> PageScanState<'d> {
    pub fn new(doc: &'d DocumentState, page: usize) -> PageScanState<'d> {
        let p = &doc.primary_slot[page];
        PageScanState {
            secondary_slot: doc,
            primary_slot: page,
            state_slot: if p.page_index >= 2 { Some((p.page_index - 2) as usize) } else { None },
            tertiary_slot: std::cell::OnceCell::new(),
            option_slot: Vec::new(),
            measure_slot: HashSet::default(),
        }
    }
    #[inline]
    pub fn page(&self) -> &'d PageView {
        &self.secondary_slot.primary_slot[self.primary_slot]
    }
    #[inline]
    pub fn stats(&self) -> &'d PageStats {
        self.page().primary_slot.as_ref().unwrap()
    }
    /// The page's neighbor map.
    #[inline]
    pub fn nm(&self) -> &PageNeighborMap {
        self.tertiary_slot.get_or_init(|| neighbor_map_of(self.secondary_slot, self.primary_slot))
    }
    #[inline]
    pub fn doc(&self) -> &'d DocumentState {
        self.secondary_slot
    }
    /// Block `i` of the page.
    #[inline]
    pub fn b(&self, i: usize) -> &'d Block {
        &self.page().output_slot[i]
    }
    #[inline]
    pub fn blocks(&self) -> &'d [Block] {
        &self.page().output_slot
    }
    pub fn above(&self, i: usize) -> Option<usize> {
        self.nm().above(self.b(i))
    }
    pub fn right(&self, i: usize) -> Option<usize> {
        self.nm().right(self.b(i))
    }
    pub fn body_above(&self, i: usize) -> Option<usize> {
        self.nm().body_above(self.b(i))
    }
    pub fn closest_body_above(&self, i: usize) -> Option<usize> {
        self.nm().closest_body_above(self.b(i))
    }
    pub fn ob(&self, i: Option<usize>) -> Option<&'d Block> {
        i.map(|i| self.b(i))
    }
}

pub fn push_candidate(ps: &mut PageScanState, c: HeadingCandidate) {
    ps.measure_slot.insert(c.group_slot.1);
    ps.option_slot.push(c);
}

/// `make_heading_candidate`, with the spatial promotion rule.
pub fn make_heading_candidate(
    ps: &PageScanState,
    r#type: i64,
    bi: usize,
    numbering: Vec<f64>,
    tokens: Option<TokenView>,
    title_tokens: Option<TokenView>,
    mut has_numbering: bool,
) -> HeadingCandidate {
    let block = ps.b(bi);
    let right = ps.ob(ps.right(bi));
    if !has_numbering && right.is_some() && block.previous_slot > 0.9 && title_tokens.is_some() {
        let rn = right.unwrap();
        if let Some(last) = title_tokens.unwrap().last() {
            if is_trimmable_token(last) {
                let mh = last_line_of(block);
                if mh.bbox_width() > 0.7 * rn.bbox_width() && (mh.right_edge() - rn.right_edge()).abs() < 2.0 * avg_char_width_line(mh) {
                    has_numbering = true;
                }
            }
        }
    }
    let prominent = r#type == 7 || (!numbering.is_empty() && title_tokens.map(matches_references).unwrap_or(false));
    let anchor = ps.closest_body_above(bi).map(|a| (ps.primary_slot, a));
    HeadingCandidate::new(
        ps.doc(),
        r#type,
        (ps.primary_slot, bi),
        anchor,
        numbering,
        tokens.map(|t| Toks::of(&t)),
        title_tokens.map(|t| Toks::of(&t)),
        has_numbering,
        prominent,
    )
}

/// `make_plain_candidate`: the whole block as the title.
pub fn make_plain_candidate(ps: &PageScanState, r#type: i64, bi: usize) -> HeadingCandidate {
    make_heading_candidate(ps, r#type, bi, Vec::new(), None, Some(tokens_of(ps.b(bi))), false)
}

/// `make_body_heading_candidate`.
pub fn make_body_heading_candidate(ps: &PageScanState, r#type: i64, bi: usize, tokens: TokenView) -> HeadingCandidate {
    make_heading_candidate(ps, r#type, bi, Vec::new(), None, Some(trim_trailing_punct(tokens)), true)
}

/// `trim_trailing_punct`.
pub fn trim_trailing_punct(tokens: TokenView) -> TokenView {
    let mut end = tokens.length;
    while end > 0 {
        match tokens.token_at(end - 1) {
            Some(t) if is_trimmable_token(t) => end -= 1,
            _ => break,
        }
    }
    tokens.slice(0, end)
}

/// `make_numbered_candidate`: after the reject guards.
pub fn make_numbered_candidate(ps: &PageScanState, bi: usize, numbering: Vec<f64>, tokens: TokenView, title_tokens: TokenView) -> Option<HeadingCandidate> {
    let block = ps.b(bi);
    if title_tokens.length <= 0 {
        return None;
    }
    let ft = title_tokens.first();
    if title_tokens.length == 1 {
        if let Some(f) = ft {
            if f.primary_slot != 2 && f.primary_slot != 4 && f.secondary_slot != 2 && !block.isolated_centered {
                return None;
            }
        }
    }
    if numbering.len() == 1 && numbering[0] == 1.0 && block.top_edge() < 0.3 * ps.page().bounds.bbox_height() && ps.right(bi).is_none() {
        if let Some(last) = title_tokens.last() {
            if !last.anchor_ranges.is_empty() && last.anchor_ranges.last().unwrap().line == Some(block.line_count() - 1) {
                return None;
            }
        }
    }
    let mut reject = false;
    if block.line_count() > 1 {
        let second_line = &block.primary_slot[1];
        if let (Some(fnt), Some(ftt)) = (tokens.first(), title_tokens.first()) {
            let left = span_at(block, fnt.anchor_ranges[0].anchor_span.unwrap()).left_edge();
            let title_left = span_at(block, ftt.anchor_ranges[0].anchor_span.unwrap()).left_edge();
            if !(left < title_left && second_line.left_edge() > (left + title_left) / 2.0) {
                let all = tokens_of(block);
                let trailing = all.slice(di_count(all, 0), 0);
                match extract_structural_number(trailing, true) {
                    None => reject = false,
                    Some(t) if t.length <= 0 => reject = false,
                    Some(t) => {
                        if block.measure_slot {
                            reject = true;
                        } else if numbering.len() == 1 && t.length <= 2 {
                            reject = match t.token_at(0) {
                                Some(tf) => {
                                    let v = token_numeric_value(tf);
                                    !v.is_nan() && v == numbering[0] + 1.0
                                }
                                None => false,
                            };
                        }
                    }
                }
            }
        }
    }
    if reject {
        return None;
    }
    Some(make_heading_candidate(ps, 1, bi, numbering, Some(tokens), Some(title_tokens), false))
}

/// `_di_count`: leading tokens on line `line`.
pub fn di_count(tokens: TokenView, line: usize) -> i64 {
    let mut n = 0;
    for i in 0..tokens.length {
        match tokens.token_at(i) {
            Some(t) if t.line() == Some(line) => n += 1,
            _ => break,
        }
    }
    n
}

/// `_number_at_token_index`.
pub fn number_at_token_index(tokens: TokenView, index: i64) -> i64 {
    if tokens.length < index + 2 {
        return 0;
    }
    let Some(t) = tokens.token_at(index) else { return 0 };
    if t.r#type != 1 {
        return 0;
    }
    let Some(n) = tokens.token_at(index + 1) else { return 0 };
    if !matches!(n.str.as_str(), "." | "．" | "｡" | "。" | ")" | "]" | "）" | "］" | "】") {
        return 0;
    }
    let v = token_numeric_value(t);
    if v.is_nan() || v <= 0.0 || v >= 1000.0 {
        return 0;
    }
    v as i64
}
