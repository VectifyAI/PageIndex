//! Heading candidates and outline nodes, their order and signatures
//! (`outline_assembly/candidates.py`).

use crate::classification::{tokens_of, DocumentState};
use crate::model::*;
use crate::py;
use crate::stats::{column_index_of, dominant_script_family, tally_scripts, ScriptHistogram};
use crate::tokens::{is_char_token, TokenView};
use crate::unicode::lower;

/// A block: `(page position, position in output_slot)`.
pub type At = (usize, usize);
/// A candidate: its index in the run's candidate arena.
pub type CandId = usize;

/// A token view over a candidate block's tokens, stored by its bounds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Toks {
    pub start: i64,
    pub end: i64,
    pub dir: i64,
}

impl Toks {
    pub fn of(v: &TokenView) -> Toks {
        Toks { start: v.start, end: v.end, dir: v.dir }
    }
    pub fn view<'a>(&self, b: &'a Block) -> TokenView<'a> {
        TokenView::new(b.tokens_cache.as_deref().expect("tokens cached"), self.start, self.end, self.dir)
    }
}

/// `HeadingCandidate`.
#[derive(Debug, Clone)]
pub struct HeadingCandidate {
    pub r#type: i64,
    /// Page position in the document.
    pub page: usize,
    /// The block.
    pub group_slot: At,
    /// Anchor: the closest body block above.
    pub tertiary_slot: Option<At>,
    pub numbering: Vec<f64>,
    /// Numbering prefix tokens.
    pub secondary_slot: Option<Toks>,
    /// Title tokens.
    pub primary_slot: Option<Toks>,
    pub has_numbering: bool,
    pub is_prominent: bool,
    /// Dominant script family of the prefix and title.
    pub state_slot: i64,
    /// Vertical position on the page, a fraction from the top.
    pub auxiliary_slot: f64,
}

/// `_viewport_y_fraction`.
fn viewport_y_fraction(vb: [f64; 4], rot: i64, user_x: f64, user_y: f64) -> f64 {
    let [x_min, y_min, x_max, y_max] = vb;
    let cx = (x_max + x_min) / 2.0;
    let cy = (y_max + y_min) / 2.0;
    let rotation = rot.rem_euclid(360);
    let (xs, ys, sign): (f64, f64, i64) = match rotation {
        90 => (1.0, 0.0, 0),
        180 => (0.0, 1.0, -1),
        270 => (-1.0, 0.0, 0),
        _ => (0.0, -1.0, 1),
    };
    let (offset, height) = if sign == 0 { ((cx - x_min).abs(), (x_max - x_min).abs()) } else { ((cy - y_min).abs(), (y_max - y_min).abs()) };
    let vy = xs * user_x + ys * user_y + (offset - xs * cx - ys * cy);
    vy / if height == 0.0 { 1.0 } else { height }
}

impl HeadingCandidate {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        doc: &DocumentState,
        r#type: i64,
        group_slot: At,
        anchor: Option<At>,
        numbering: Vec<f64>,
        tokens: Option<Toks>,
        title_tokens: Option<Toks>,
        has_numbering: bool,
        prominent: bool,
    ) -> HeadingCandidate {
        let page = &doc.primary_slot[group_slot.0];
        let b = doc.block(group_slot);
        let mut acc = ScriptHistogram::default();
        for t in [tokens, title_tokens].into_iter().flatten() {
            for tok in t.view(b).iter() {
                tally_scripts(&mut acc, &tok.str);
            }
        }
        let y = match page.viewport_box {
            Some(vb) => viewport_y_fraction(vb, page.rot, b.left_edge(), b.top_edge()),
            None => {
                let h = page.bounds.bbox_height();
                (page.bounds.top_edge() - b.top_edge()) / if h == 0.0 { 1.0 } else { h }
            }
        };
        HeadingCandidate {
            r#type,
            page: group_slot.0,
            group_slot,
            tertiary_slot: anchor,
            numbering,
            secondary_slot: tokens,
            primary_slot: title_tokens,
            has_numbering,
            is_prominent: prominent,
            state_slot: dominant_script_family(&acc),
            auxiliary_slot: y,
        }
    }

    pub fn page_index(&self, doc: &DocumentState) -> i64 {
        doc.primary_slot[self.page].page_index
    }
    pub fn block<'a>(&self, doc: &'a DocumentState) -> &'a Block {
        doc.block(self.group_slot)
    }
    pub fn prefix<'a>(&self, doc: &'a DocumentState) -> Option<TokenView<'a>> {
        self.secondary_slot.map(|t| t.view(doc.block(self.group_slot)))
    }
    pub fn title<'a>(&self, doc: &'a DocumentState) -> Option<TokenView<'a>> {
        self.primary_slot.map(|t| t.view(doc.block(self.group_slot)))
    }
}

/// `OutlineNode`: a heading of the outline.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OutlineNode {
    pub heading: CandId,
}

/// Sign of `cmp_reading_order`.
pub fn cmp_reading_order(a: &Block, b: &Block) -> f64 {
    if a.top_edge() != b.top_edge() {
        return b.top_edge() - a.top_edge();
    }
    if a.bottom_edge() != b.bottom_edge() {
        return b.bottom_edge() - a.bottom_edge();
    }
    if a.left_edge() != b.left_edge() {
        return a.left_edge() - b.left_edge();
    }
    a.right_edge() - b.right_edge()
}

/// `_compare_block_order` / `compare_block_order`: column, then reading order.
pub fn compare_block_order(a: &Block, b: &Block) -> f64 {
    let (ca, cb) = (column_index_of(a), column_index_of(b));
    if ca != cb {
        return (ca - cb) as f64;
    }
    cmp_reading_order(a, b)
}

/// `compare_heading_order`: page, then block order.
pub fn compare_heading_order(doc: &DocumentState, a: &HeadingCandidate, b: &HeadingCandidate) -> f64 {
    let (pa, pb) = (a.page_index(doc), b.page_index(doc));
    if pa != pb {
        return (pa - pb) as f64;
    }
    compare_block_order(a.block(doc), b.block(doc))
}

pub type OrderKey = [f64; 6];

/// `heading_order_key`.
pub fn heading_order_key(doc: &DocumentState, c: &HeadingCandidate) -> OrderKey {
    let b = c.block(doc);
    [c.page_index(doc) as f64, column_index_of(b) as f64, -b.top_edge(), -b.bottom_edge(), b.left_edge(), b.right_edge()]
}

/// Python `str()` of a numbering value (an int, or a float when fractional).
pub fn num_str(v: f64) -> String {
    if v.fract() == 0.0 && v.is_finite() && v.abs() < 1e16 {
        format!("{}", v as i64)
    } else {
        format!("{:?}", v)
    }
}

/// `heading_signature`.
pub fn heading_signature(doc: &DocumentState, c: &HeadingCandidate) -> String {
    if !c.numbering.is_empty() {
        let parts: Vec<String> = c.numbering.iter().map(|&v| num_str(v)).collect();
        return format!("{}|{}", c.r#type, parts.join(","));
    }
    let mut s = format!("{}|", c.r#type);
    if let Some(t) = c.title(doc) {
        for tok in t.iter() {
            if is_char_token(tok) {
                s.push_str(&lower(&tok.str));
            }
        }
    }
    s
}

/// `heading_score` of the candidate's block.
#[inline]
pub fn cand_score(doc: &DocumentState, c: &HeadingCandidate) -> f64 {
    heading_score(c.block(doc))
}

pub fn first_span_style(b: &Block) -> String {
    font_style(first_span_of(b))
}

/// `Span.font_style`: "<fontName> B" or "<fontName> R".
pub fn font_style(s: &Span) -> String {
    format!("{} {}", s.font_name, if s.primary_slot { 'B' } else { 'R' })
}

/// The tokens of a block as a view (cached by clustering).
#[inline]
pub fn toks(b: &Block) -> TokenView<'_> {
    tokens_of(b)
}

pub use py::tuple_lt;
