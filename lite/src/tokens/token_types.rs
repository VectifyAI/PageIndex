//! Tokens, anchors and token views (`tokens/token_types.py`).

use crate::model::{is_punct_category, is_word_category, to_number};
use crate::stats::char_script_bucket;

/// The 12 character categories mapped to token kinds.
pub const SCRIPT_FAMILY_MAP: [i64; 13] = [0, 1, 2, 2, 2, 2, 3, 4, 5, 6, 7, 7, 8];

/// Gap tolerance (fraction of char width) between last/first char categories.
pub static GAP_TOLERANCE_GRID: [[f64; 12]; 12] = {
    let mut g = [[0.0f64; 12]; 12];
    let mut c = 1;
    while c <= 4 {
        g[c][5] = 0.16;
        g[c][6] = 0.16;
        c += 1;
    }
    g[3][2] = 0.1;
    g[6][2] = 0.1;
    g[6][3] = 0.1;
    g[8][2] = 0.1;
    g[8][3] = 0.1;
    g
};

pub fn can_extend_token(last: u8, cat: u8, ch: char) -> bool {
    if cat == 4 && char_script_bucket(ch) == 5 {
        return false;
    }
    if cat == last && !is_punct_category(cat) {
        return true;
    }
    is_word_category(last) && is_word_category(cat)
}

/// A span reference inside a block: `(line index, span index)`.
pub type SpanRef = (usize, usize);

/// The part of a token one span contributed.
#[derive(Debug, Clone, PartialEq)]
pub struct TokenAnchor {
    /// The line (index in the block), None if the tokenizer had none yet.
    pub line: Option<usize>,
    /// The span the characters came from.
    pub anchor_span: Option<SpanRef>,
    /// First character offset in the span's raw text.
    pub start_offset: i64,
    /// Last character offset.
    pub primary_slot: i64,
}

#[derive(Debug, Clone)]
pub struct Token {
    /// Kind: from `SCRIPT_FAMILY_MAP` (1 number, 2 word, 3 sentence end, ...; 2 also for mixed).
    pub r#type: i64,
    pub str: String,
    pub anchor_ranges: Vec<TokenAnchor>,
    /// Whitespace (or a forced boundary) follows.
    pub boundary_slot: bool,
    /// Category of the first character.
    pub primary_slot: u8,
    /// Category of the last character.
    pub secondary_slot: u8,
    /// Not in Python: `str` lowercased with diacritics stripped, the key of
    /// case-folded tries and of normalized block text, made on first use.
    /// `None` when that is `str` itself (ASCII without capitals, most
    /// tokens), which saves an allocation per token.
    pub folded_cache: std::cell::OnceCell<Option<String>>,
}

impl Token {
    /// `_strip_diacritics(self.str.lower())`, cached.
    #[inline]
    pub fn folded(&self) -> &str {
        let f = self.folded_cache.get_or_init(|| {
            let s = &self.str;
            if s.is_ascii() {
                // ASCII has no diacritics to strip.
                if s.bytes().any(|b| b.is_ascii_uppercase()) {
                    Some(s.to_ascii_lowercase())
                } else {
                    None
                }
            } else {
                Some(crate::unicode::strip_diacritics(&crate::unicode::lower(s)))
            }
        });
        f.as_deref().unwrap_or(&self.str)
    }

    /// The line of the first anchor.
    pub fn line(&self) -> Option<usize> {
        self.anchor_ranges[0].line
    }
}

pub fn last_token_anchor(t: &Token) -> &TokenAnchor {
    t.anchor_ranges.last().unwrap()
}

pub fn first_anchor_span(t: &Token) -> Option<SpanRef> {
    t.anchor_ranges[0].anchor_span
}

pub fn is_char_token(t: &Token) -> bool {
    t.r#type == 1 || t.r#type == 2
}

pub fn is_word_token(t: &Token) -> bool {
    matches!(t.r#type, 3 | 4 | 5)
}

pub fn is_trimmable_token(t: &Token) -> bool {
    t.r#type == 3 || t.r#type == 4 || t.str == ":"
}

pub fn token_numeric_value(t: &Token) -> f64 {
    to_number(&t.str)
}

/// A block's tokens.
pub type Tokens = Vec<Token>;

/// A directional view over a token list (`dir` +1 or -1).
#[derive(Debug, Clone, Copy)]
pub struct TokenView<'a> {
    pub primary_slot: &'a [Token],
    pub start: i64,
    pub end: i64,
    pub dir: i64,
    pub length: i64,
}

impl<'a> TokenView<'a> {
    pub fn new(tokens: &'a [Token], start: i64, end: i64, dir: i64) -> Self {
        let length = if dir != 0 { crate::py::floor_div(end - start, dir) } else { 0 };
        TokenView { primary_slot: tokens, start, end, dir, length }
    }

    pub fn wrap(tokens: &'a [Token]) -> Self {
        TokenView::new(tokens, 0, tokens.len() as i64, 1)
    }

    pub fn token_at(&self, i: i64) -> Option<&'a Token> {
        if i < 0 || i >= self.length {
            return None;
        }
        Some(&self.primary_slot[(self.start + i * self.dir) as usize])
    }

    pub fn iter(&self) -> impl Iterator<Item = &'a Token> + '_ {
        (0..self.length).map(move |i| &self.primary_slot[(self.start + i * self.dir) as usize])
    }

    /// Bounds-clamped directional slice; negative indices count from the end, 0 is "unbounded".
    pub fn slice(&self, a: i64, b: i64) -> TokenView<'a> {
        let d = self.dir;
        let mut s = if a > 0 {
            self.start + a * d
        } else if a < 0 {
            self.end + a * d
        } else {
            self.start
        };
        if s * d < self.start * d {
            s = self.start;
        }
        if s * d > self.end * d {
            s = self.end;
        }
        let mut e = if b > 0 {
            self.start + b * d
        } else if b < 0 {
            self.end + b * d
        } else {
            self.end
        };
        if e * d < s * d {
            e = s;
        }
        if e * d > self.end * d {
            e = self.end;
        }
        TokenView::new(self.primary_slot, s, e, d)
    }

    pub fn reverse(&self) -> TokenView<'a> {
        TokenView::new(self.primary_slot, self.end - self.dir, self.start - self.dir, -self.dir)
    }

    pub fn first(&self) -> Option<&'a Token> {
        self.token_at(0)
    }

    pub fn last(&self) -> Option<&'a Token> {
        if self.length > 0 {
            Some(&self.primary_slot[(self.end - self.dir) as usize])
        } else {
            None
        }
    }

    /// `str(view)`: token texts, a space after each boundary token.
    pub fn to_string_py(&self) -> String {
        let mut s = String::new();
        for t in self.iter() {
            s.push_str(&t.str);
            if t.boundary_slot {
                s.push(' ');
            }
        }
        s
    }
}
