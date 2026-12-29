//! The line tokenizer (`tokens/tokenizer.py`).

use super::token_types::*;
use crate::model::*;
use crate::unicode::{nfc, py_len};

/// The tokenizer state machine over one block's lines.
pub struct LineTokenizer<'a> {
    lines: &'a [Line],
    /// Finished tokens.
    pub tertiary_slot: Vec<Token>,
    /// The last anchor span.
    pub secondary_slot: Option<SpanRef>,
    /// The current line.
    pub cache_slot: Option<usize>,
    /// First char offset of the open anchor range, -1 none.
    pub auxiliary_slot: i64,
    /// Last char offset of the open anchor range.
    pub option_slot: i64,
    /// Anchor ranges of the in-flight token.
    pub marker_slot: Vec<TokenAnchor>,
    /// In-flight token text.
    pub primary_slot: String,
    /// Whitespace seen since the last character.
    pub previous_slot: bool,
    /// Last char category.
    pub state_slot: u8,
    /// First char category.
    pub style_slot: u8,
    /// Kind accumulator.
    pub measure_slot: i64,
}

impl<'a> LineTokenizer<'a> {
    pub fn new(lines: &'a [Line]) -> Self {
        LineTokenizer {
            lines,
            tertiary_slot: Vec::new(),
            secondary_slot: None,
            cache_slot: None,
            auxiliary_slot: -1,
            option_slot: -1,
            marker_slot: Vec::new(),
            primary_slot: String::new(),
            previous_slot: false,
            state_slot: 0,
            style_slot: 0,
            measure_slot: 0,
        }
    }

    fn span(&self, r: SpanRef) -> &'a Span {
        &self.lines[r.0].primary_slot[r.1]
    }

    fn close_anchor_range(&mut self) {
        // Most tokens have one anchor: a first push would reserve room for
        // four (224 bytes), which over a document's millions of tokens is
        // most of the memory the pipeline holds.
        if self.marker_slot.capacity() == 0 {
            self.marker_slot.reserve_exact(1);
        }
        self.marker_slot.push(TokenAnchor {
            line: self.cache_slot,
            anchor_span: self.secondary_slot,
            start_offset: self.auxiliary_slot,
            primary_slot: self.option_slot,
        });
        self.auxiliary_slot = -1;
        self.option_slot = -1;
    }

    fn close_token(&mut self, boundary: bool) {
        if self.auxiliary_slot >= 0 {
            self.close_anchor_range();
        }
        self.tertiary_slot.push(Token {
            r#type: self.measure_slot,
            str: std::mem::take(&mut self.primary_slot),
            anchor_ranges: std::mem::take(&mut self.marker_slot),
            boundary_slot: boundary,
            primary_slot: self.style_slot,
            secondary_slot: self.state_slot,
            folded_cache: std::cell::OnceCell::new(),
        });
        self.measure_slot = 0;
        self.style_slot = 0;
        self.state_slot = 0;
    }

    fn accumulate_char(&mut self, ch: char, cat: u8) {
        if self.state_slot == 5 && py_len(&self.primary_slot) == 1 {
            self.primary_slot.insert(0, ch);
            self.style_slot = cat;
        } else {
            if self.primary_slot.is_empty() {
                self.style_slot = cat;
            }
            self.primary_slot.push(ch);
            self.state_slot = cat;
        }
        let fam = SCRIPT_FAMILY_MAP[cat as usize];
        if self.measure_slot == 0 {
            self.measure_slot = fam;
        } else if self.measure_slot == 1 && fam != 1 {
            self.measure_slot = 2;
        }
        self.previous_slot = false;
    }

    fn advance_char(&mut self, ch: char, n: i64) {
        let cat = char_category(ch);
        if cat == 10 {
            self.previous_slot = true;
            return;
        }
        if self.previous_slot && !self.primary_slot.is_empty() && !(cat == 5 && is_word_category(self.state_slot)) {
            self.close_token(true);
        }
        if self.primary_slot.is_empty() && self.tertiary_slot.len() >= 2 && cat == 3 {
            let k = self.tertiary_slot.len();
            let (t, e) = (&self.tertiary_slot[k - 2], &self.tertiary_slot[k - 1]);
            if t.secondary_slot == 3 && !t.boundary_slot && e.str == "-" && last_token_anchor(e).line != self.cache_slot {
                self.tertiary_slot.pop();
                let w = self.tertiary_slot.pop().unwrap();
                self.measure_slot = w.r#type;
                self.primary_slot = w.str;
                self.marker_slot = w.anchor_ranges;
                self.style_slot = w.primary_slot;
                self.state_slot = w.secondary_slot;
                self.previous_slot = false;
                self.accumulate_char(ch, cat);
                self.auxiliary_slot = n;
                self.option_slot = n;
                return;
            }
        }
        if !self.primary_slot.is_empty() {
            if can_extend_token(self.state_slot, cat, ch) {
                self.accumulate_char(ch, cat);
                if self.auxiliary_slot < 0 {
                    self.auxiliary_slot = n;
                }
                self.option_slot = n;
            } else {
                self.close_token(false);
                self.accumulate_char(ch, cat);
                self.auxiliary_slot = n;
                self.option_slot = n;
            }
        } else {
            self.accumulate_char(ch, cat);
            self.auxiliary_slot = n;
            self.option_slot = n;
        }
    }

    /// Walk one line (its index in the block).
    pub fn add_line(&mut self, li: usize) {
        if !self.primary_slot.is_empty() {
            let last_boundary = self.tertiary_slot.last().map(|t| t.boundary_slot);
            let b = self.primary_slot != "-" || last_boundary.is_none() || last_boundary.unwrap();
            self.close_token(b);
        }
        self.cache_slot = Some(li);
        let line = &self.lines[li];
        let mut pending: Option<usize> = None;
        let n = line.primary_slot.len();
        for index in 0..n {
            let span = &line.primary_slot[index];
            if span.char_count() <= 0 {
                continue;
            }
            if pending.is_none() && span.char_count() == 1 && span.char_stats.secondary_slot == 5 {
                pending = Some(index);
                continue;
            }
            if index + 1 < n
                && span.char_count() == 1
                && span.char_stats.secondary_slot == 11
                && span.left_edge() >= line.primary_slot[index + 1].left_edge()
                && span.center_x() < line.primary_slot[index + 1].right_edge()
            {
                continue;
            }
            match self.secondary_slot {
                Some(ar) if !self.primary_slot.is_empty() => {
                    let a = self.span(ar);
                    if span.left_edge() <= a.right_edge() + 0.1 * avg_char_width_span(a)
                        && ((span.bottom_edge() - a.bottom_edge()).abs() < 0.1 || (span.center_y() - a.center_y()).abs() < 0.1)
                        && a.primary_slot == span.primary_slot
                    {
                        self.close_anchor_range();
                        self.secondary_slot = Some((li, index));
                        self.previous_slot = false;
                    } else {
                        let g = GAP_TOLERANCE_GRID[a.char_stats.tertiary_slot as usize][span.char_stats.secondary_slot as usize];
                        let g = if g == 0.0 { 0.12 } else { g };
                        let cur_line = &self.lines[self.cache_slot.unwrap()];
                        let tol = g * avg_char_width_line(cur_line);
                        let close = self.previous_slot
                            || (a.bottom_edge() - span.bottom_edge()).abs() > 1.0
                            || span.left_edge() < a.right_edge() - 1.0
                            || span.left_edge() > a.right_edge() + tol;
                        self.close_token(close);
                        self.secondary_slot = Some((li, index));
                    }
                }
                _ => self.secondary_slot = Some((li, index)),
            }
            for (ci, ch) in span.text.chars().enumerate() {
                let composed = match pending {
                    Some(p) if ci == 0 => {
                        let ps = &line.primary_slot[p];
                        if intervals_overlap(ps.left_edge(), ps.right_edge(), span.left_edge(), span.right_edge()) {
                            let mut s = String::new();
                            s.push(ch);
                            s.push(ps.state_slot.chars().next().unwrap());
                            Some(nfc(&s).chars().next().unwrap())
                        } else {
                            None
                        }
                    }
                    _ => None,
                };
                match composed {
                    Some(c) => self.advance_char(c, 0),
                    None => self.advance_char(ch, ci as i64),
                }
                pending = None;
            }
        }
    }

    pub fn tokens(mut self) -> Tokens {
        if !self.primary_slot.is_empty() {
            self.close_token(true);
        }
        self.tertiary_slot
    }
}

/// Tokens of a block's lines (uncached; see [`tokenize_block`]).
pub fn tokenize_lines(lines: &[Line]) -> Tokens {
    let mut t = LineTokenizer::new(lines);
    for li in 0..lines.len() {
        t.add_line(li);
    }
    t.tokens()
}

/// `tokenize_block`, cached on the block.
pub fn tokenize_block(b: &mut Block) -> &Tokens {
    if b.tokens_cache.is_none() {
        b.tokens_cache = Some(tokenize_lines(&b.primary_slot));
    }
    b.tokens_cache.as_ref().unwrap()
}

pub fn clamp_value(value: f64, lo: f64, hi: f64) -> f64 {
    let m = if hi < value { hi } else { value };
    if lo > m {
        lo
    } else {
        m
    }
}
