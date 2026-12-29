//! Blocks (`model/block.py`).

use crate::hash::IndexMap;

use super::char_stats::{info_weight, is_punct_category, is_upper_dominant, letter_count, merge_char_stats, punct_count, CharStats};
use super::rects::{center_aligned, left_aligned, rect_union, right_aligned, Bounded, Rect, EMPTY_RECT};
use super::span_line::{style_key_into, text_of_line, Line, Span};
use crate::py;
use crate::tokens::Tokens;
use crate::unicode::strip_diacritics;

/// A float dict key compared by value (`size_char_counts`); never NaN or -0.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FloatKey(pub f64);
impl Eq for FloatKey {}
impl std::hash::Hash for FloatKey {
    fn hash<H: std::hash::Hasher>(&self, h: &mut H) {
        let x = if self.0 == 0.0 { 0.0f64 } else { self.0 };
        x.to_bits().hash(h)
    }
}

/// A vertically contiguous group of lines (a paragraph, a heading run).
#[derive(Debug, Clone)]
pub struct Block {
    /// The bounding box.
    pub secondary_slot: Rect,
    /// The lines, owned.
    pub primary_slot: Vec<Line>,
    pub char_stats: CharStats,
    /// Every added line was center-aligned with the block so far.
    pub alignment_slot: bool,
    /// Weighted bold fraction.
    pub weighted_ratio_tertiary: f64,
    /// Weighted italic fraction.
    pub previous_slot: f64,
    pub weighted_skew: f64,
    pub weighted_font_size: f64,
    /// Weighted line coverage (by char weight).
    pub weighted_ratio_primary: f64,
    /// Area-weighted line coverage.
    pub weighted_ratio_secondary: f64,
    /// Tallest line span height.
    pub style_slot: f64,
    /// Chars per style key, insertion ordered.
    pub style_char_counts: IndexMap<String, i64>,
    /// Chars per font size rounded half-up to 0.1.
    pub size_char_counts: IndexMap<FloatKey, i64>,
    pub reading_order_index: i64,
    /// Position in the page's `output_slot`.
    pub orig_index: i64,
    #[allow(non_snake_case)]
    pub r#type: i64,
    pub isolated_centered: bool,
    pub is_body_paragraph: bool,
    pub measure_slot: bool,
    pub used_as_heading: bool,
    /// `(page index, orig_index)` of the block on the previous page this repeats.
    pub repeat_of: Option<(i64, i64)>,
    pub state_slot: i64,
    pub marker_slot: i64,
    /// Cached alignment code (`alignment_code`), 0 until computed.
    pub metric_slot: std::cell::Cell<f64>,
    /// `tokenize_block` cache (not snapshotted); cleared by `add_line`.
    pub tokens_cache: Option<Tokens>,
}

impl Bounded for Block {
    #[inline]
    fn rect(&self) -> &Rect {
        &self.secondary_slot
    }
}

impl Default for Block {
    fn default() -> Self {
        Block::new()
    }
}

impl Block {
    pub fn new() -> Block {
        Block {
            secondary_slot: EMPTY_RECT,
            primary_slot: Vec::new(),
            char_stats: CharStats::default(),
            alignment_slot: true,
            weighted_ratio_tertiary: 0.0,
            previous_slot: 0.0,
            weighted_skew: 0.0,
            weighted_font_size: 0.0,
            weighted_ratio_primary: 0.0,
            weighted_ratio_secondary: 0.0,
            style_slot: 0.0,
            style_char_counts: IndexMap::default(),
            size_char_counts: IndexMap::default(),
            reading_order_index: 0,
            orig_index: 0,
            r#type: 0,
            isolated_centered: false,
            is_body_paragraph: false,
            measure_slot: false,
            used_as_heading: false,
            repeat_of: None,
            state_slot: 0,
            marker_slot: 0,
            metric_slot: std::cell::Cell::new(0.0),
            tokens_cache: None,
        }
    }

    #[inline]
    pub fn line_count(&self) -> usize {
        self.primary_slot.len()
    }
    /// The first line.
    #[inline]
    pub fn line(&self) -> &Line {
        &self.primary_slot[0]
    }
    #[inline]
    pub fn char_count(&self) -> i64 {
        self.char_stats.auxiliary_slot
    }
    #[inline]
    pub fn avg_font_size(&self) -> f64 {
        self.weighted_font_size
    }
    #[inline]
    pub fn bold_frac(&self) -> f64 {
        self.weighted_ratio_tertiary
    }
    #[inline]
    pub fn skew_frac(&self) -> f64 {
        self.weighted_skew
    }

    /// `Block.add_line`.
    pub fn add_line(&mut self, line: Line) -> &mut Block {
        self.alignment_slot = self.alignment_slot && (self.primary_slot.is_empty() || center_aligned(self, &line, 1.0));
        let w = info_weight(&self.char_stats);
        let added = info_weight(&line.char_stats);
        let total = w + added;
        if total > 0.0 {
            self.weighted_ratio_tertiary = (self.weighted_ratio_tertiary * w + line.bold_frac() * added) / total;
            self.previous_slot = (self.previous_slot * w + line.weighted_ratio_secondary * added) / total;
            self.weighted_skew = (self.weighted_skew * w + line.skew_frac() * added) / total;
            self.weighted_font_size = (self.weighted_font_size * w + line.avg_font_size() * added) / total;
            self.weighted_ratio_primary = (self.weighted_ratio_primary * w + line.cache_slot * added) / total;
        }
        merge_char_stats(&mut self.char_stats, &line.char_stats);
        if line.char_count() <= 0 {
            self.primary_slot.push(line);
            return self;
        }
        let before = self.area();
        self.style_slot = py::max(self.style_slot, line.previous_slot);
        self.secondary_slot = rect_union(&self.secondary_slot, &line.secondary_slot);
        let after = self.area();
        if after > 0.0 {
            self.weighted_ratio_secondary = (self.weighted_ratio_secondary * before + line.cache_slot * line.area()) / after;
        }
        let mut sty = String::new();
        for span in &line.primary_slot {
            style_key_into(span, &mut sty);
            match self.style_char_counts.get_mut(sty.as_str()) {
                Some(c) => *c += span.char_count(),
                None => {
                    self.style_char_counts.insert(sty.clone(), span.char_count());
                }
            }
            let size_key = (span.font_size * 10.0 + 0.5).floor() / 10.0;
            *self.size_char_counts.entry(FloatKey(size_key)).or_insert(0) += span.char_count();
        }
        self.tokens_cache = None;
        self.metric_slot.set(0.0);
        self.primary_slot.push(line);
        self
    }
}

/// `argmax_key`: the first key with the largest value.
pub fn argmax_key<'a, K, I: IntoIterator<Item = (&'a K, &'a i64)>>(items: I) -> Option<&'a K>
where
    K: 'a,
{
    let mut best = None;
    let mut bv = f64::NEG_INFINITY;
    for (k, v) in items {
        let v = *v as f64;
        if v <= bv {
            continue;
        }
        best = Some(k);
        bv = v;
    }
    best
}

pub fn last_line_of(b: &Block) -> &Line {
    b.primary_slot.last().expect("block has lines")
}

pub fn first_span_of(b: &Block) -> &Span {
    &b.line().primary_slot[0]
}

/// `dominant_style_of` (uncached).
pub fn dominant_style_of(b: &Block) -> &str {
    argmax_key(&b.style_char_counts).map(|s| s.as_str()).unwrap_or("")
}

/// `dominant_font_size` (uncached).
pub fn dominant_font_size(b: &Block) -> f64 {
    argmax_key(&b.size_char_counts).map(|k| k.0).unwrap_or(0.0)
}

/// `heading_score`: dominant font size, plus 2 when caps heavy, plus 1 when mostly bold.
pub fn heading_score(b: &Block) -> f64 {
    dominant_font_size(b) + (if is_caps_heavy(&b.char_stats) { 2.0 } else { 0.0 }) + (if b.weighted_ratio_tertiary > 0.5 { 1.0 } else { 0.0 })
}

pub fn is_caps_heavy(cs: &CharStats) -> bool {
    is_upper_dominant(cs) || cs.primary_slot[2] as f64 >= py::max(2.0, cs.auxiliary_slot as f64)
}

pub fn case_signal(cs: &CharStats) -> i64 {
    if is_upper_dominant(cs)
        && !is_punct_category(cs.secondary_slot)
        && letter_count(cs) as f64 > 3.0 * cs.auxiliary_slot as f64 / 4.0
        && punct_count(cs) < 5
    {
        return 1;
    }
    if cs.primary_slot[3] > 0 {
        return -1;
    }
    0
}

/// `alignment_code`, cached on the block.
pub fn alignment_code(b: &Block) -> f64 {
    if b.metric_slot.get() != 0.0 || b.primary_slot.is_empty() {
        return b.metric_slot.get();
    }
    let (mut left, mut right, mut any) = (true, true, true);
    for l in &b.primary_slot {
        let tol = py::max(1.0, l.bbox_width() / 20.0);
        let la = left_aligned(&*b, l, tol);
        let ra = right_aligned(&*b, l, tol);
        if !la {
            left = false;
        }
        if !ra {
            right = false;
        }
        if !(la || ra) {
            any = false;
        }
    }
    let code = if left && !right {
        2.0
    } else if right && !left {
        4.0
    } else if any {
        1.0
    } else if b.alignment_slot {
        3.0
    } else {
        5.0
    };
    b.metric_slot.set(code);
    code
}

/// `block_text`: lines' trimmed texts joined by spaces (fills the lines' text caches).
pub fn block_text(b: &Block) -> String {
    let n = b.primary_slot.len();
    let mut s = String::new();
    for (i, l) in b.primary_slot.iter().enumerate() {
        s.push_str(text_of_line(l));
        if i + 1 < n {
            s.push(' ');
        }
    }
    s
}

pub fn deaccented_text(b: &Block) -> String {
    strip_diacritics(&block_text(b))
}
