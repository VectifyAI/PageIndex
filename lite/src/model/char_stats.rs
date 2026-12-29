//! Character categories and per-run character statistics (`model/char_stats.py`).

use crate::py;
use crate::unicode::{category, Gc};

/// Tokenizer character category of one character:
/// 0 empty, 1 number, 2 upper/title letter, 3 lowercase, 4 other letter,
/// 5 mark, 6 sentence-end punct, 7 connector/dash, 8 other punct,
/// 9 math symbol, 10 whitespace, 11 other.
pub fn char_category(c: char) -> u8 {
    let cat = category(c);
    match cat {
        Gc::Ll => return 3,
        Gc::Lu | Gc::Lt => return 2,
        Gc::Lo => return 4,
        _ => {}
    }
    if matches!(c, '\t' | '\n' | '\x0b' | '\x0c' | '\r' | '\u{feff}') || matches!(cat, Gc::Zs | Gc::Zl | Gc::Zp) {
        return 10;
    }
    if is_sentence_end(c) {
        return 6;
    }
    if matches!(cat, Gc::Pc | Gc::Pd) || matches!(c, '\u{2212}' | '\u{207b}' | '\u{208b}') {
        return 7;
    }
    match cat {
        Gc::Pc | Gc::Pd | Gc::Ps | Gc::Pe | Gc::Pi | Gc::Pf | Gc::Po => 8,
        Gc::Nd | Gc::Nl | Gc::No => 1,
        Gc::Mn | Gc::Mc | Gc::Me => 5,
        Gc::Sm => 9,
        _ => 11,
    }
}

/// `_SENTENCE_END_CHARS`.
#[inline]
pub fn is_sentence_end(c: char) -> bool {
    matches!(c, '.' | '?' | '!' | '\u{ff61}' | '\u{3002}' | '\u{ff1f}' | '\u{ff01}' | '\u{ff0e}')
}

pub fn is_word_category(n: u8) -> bool {
    n == 3 || n == 2 || n == 1 || n == 5
}

pub fn is_punct_category(n: u8) -> bool {
    n == 7 || n == 8 || n == 6
}

/// `_round_half_up_to_int` for non-negative finite values.
pub fn round_half_up_to_int(value: f64) -> f64 {
    let f = value.floor();
    if value - f < 0.5 {
        f
    } else {
        f + 1.0
    }
}

/// First/last character category, per-category counts and total count.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CharStats {
    /// Category of the first character (0 when empty).
    pub secondary_slot: u8,
    /// Category of the last character (0 when empty).
    pub tertiary_slot: u8,
    /// Count per category 0..12.
    pub primary_slot: [i64; 12],
    /// Total character count.
    pub auxiliary_slot: i64,
}

impl CharStats {
    pub fn new(text: &str) -> CharStats {
        let mut s = CharStats::default();
        for c in text.chars() {
            let cat = char_category(c);
            if s.secondary_slot == 0 {
                s.secondary_slot = cat;
            }
            s.tertiary_slot = cat;
            s.primary_slot[cat as usize] += 1;
            s.auxiliary_slot += 1;
        }
        s
    }
}

/// `merge_char_stats`: merge `b` into `a`.
pub fn merge_char_stats(a: &mut CharStats, b: &CharStats) {
    if a.secondary_slot == 0 {
        a.secondary_slot = b.secondary_slot;
    }
    if b.tertiary_slot != 0 {
        a.tertiary_slot = b.tertiary_slot;
    }
    for i in 0..12 {
        a.primary_slot[i] += b.primary_slot[i];
    }
    a.auxiliary_slot += b.auxiliary_slot;
}

pub fn letter_count(s: &CharStats) -> i64 {
    s.primary_slot[3] + s.primary_slot[2] + s.primary_slot[4]
}

pub fn punct_count(s: &CharStats) -> i64 {
    s.primary_slot[6] + s.primary_slot[7] + s.primary_slot[8]
}

/// `letters + 2*other_letter + 0.5*(non-letter)`.
pub fn info_weight(s: &CharStats) -> f64 {
    (s.primary_slot[3] + s.primary_slot[2] + 2 * s.primary_slot[4]) as f64 + 0.5 * (s.auxiliary_slot - letter_count(s)) as f64
}

pub fn is_upper_dominant(s: &CharStats) -> bool {
    let u = s.primary_slot[2] as f64;
    let l = letter_count(s);
    u > py::max(l as f64 * 3.0 / 4.0, (l - 4) as f64) && u > py::max(3.0, s.auxiliary_slot as f64 / 3.0)
}
