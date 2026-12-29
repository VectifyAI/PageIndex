//! Numbering-prefix detection and numeric parsing (`model/numbering.py`).
//! The regular expressions are matched by hand; each matcher's comment gives
//! the Python pattern and why backtracking cannot change its groups.

use super::rects::Bounded;
use super::span_line::{raw_text_of_line, Line};
use crate::unicode::{is_number, is_ws, nfkc, trim_ws};

/// Groups of `_NUMBERING_PREFIX_RE`:
/// `^(?:([IVX]+|[1-9１-９]\p{Number}?)(?:[.．｡。):]|-\P{Number}|-$|[ws]|$)|(?:([A-Ha-h])|([ivx]))[.．｡。)])`.
/// The follow set never contains I, V, X or a Number, so giving back a
/// character of group 1 can never make the follow match: greedy is exact.
pub struct NumberingMatch {
    pub g1: Option<String>,
    pub g2: Option<char>,
    pub g3: Option<char>,
}

fn follow_ok(c: &[char], i: usize) -> bool {
    let n = c.len();
    if i >= n {
        return true; // $
    }
    let ch = c[i];
    if matches!(ch, '.' | '\u{ff0e}' | '\u{ff61}' | '\u{3002}' | ')' | ':') {
        return true;
    }
    if ch == '-' {
        if i + 1 == n || !is_number(c[i + 1]) {
            return true; // -$ or -\P{Number}
        }
    }
    if is_ws(ch) {
        return true;
    }
    // `$` also matches before a final newline; '\n' is in the ws class anyway.
    false
}

pub fn numbering_prefix(text: &str) -> Option<NumberingMatch> {
    let c: Vec<char> = text.chars().take(4).collect();
    if c.is_empty() {
        return None;
    }
    // Need the full run of [IVX] though: collect lazily beyond 4.
    let first = c[0];
    if matches!(first, 'I' | 'V' | 'X') {
        let all: Vec<char> = text.chars().collect();
        let mut j = 0;
        while j < all.len() && matches!(all[j], 'I' | 'V' | 'X') {
            j += 1;
        }
        if follow_ok(&all, j) {
            return Some(NumberingMatch { g1: Some(all[..j].iter().collect()), g2: None, g3: None });
        }
    } else if ('1'..='9').contains(&first) || ('\u{ff11}'..='\u{ff19}').contains(&first) {
        if c.len() > 1 && is_number(c[1]) && follow_ok(&c, 2) {
            return Some(NumberingMatch { g1: Some(c[..2].iter().collect()), g2: None, g3: None });
        }
        if follow_ok(&c, 1) {
            return Some(NumberingMatch { g1: Some(first.to_string()), g2: None, g3: None });
        }
    }
    let close = |i: usize| c.len() > i && matches!(c[i], '.' | '\u{ff0e}' | '\u{ff61}' | '\u{3002}' | ')');
    if (('A'..='H').contains(&first) || ('a'..='h').contains(&first)) && close(1) {
        return Some(NumberingMatch { g1: None, g2: Some(first), g3: None });
    }
    if matches!(first, 'i' | 'v' | 'x') && close(1) {
        return Some(NumberingMatch { g1: None, g2: None, g3: Some(first) });
    }
    None
}

/// `_BRACKETED_NUM_RE`: `^[\[\(] *([1-9][0-9]?) *[\)\]]`, group 1.
/// Giving back the optional digit leaves a digit where ` *[)\]]` must match.
pub fn bracketed_num(text: &str) -> Option<String> {
    let c: Vec<char> = text.chars().collect();
    let mut i = 0;
    if !matches!(c.first(), Some('[') | Some('(')) {
        return None;
    }
    i += 1;
    while i < c.len() && c[i] == ' ' {
        i += 1;
    }
    if !(i < c.len() && ('1'..='9').contains(&c[i])) {
        return None;
    }
    let start = i;
    i += 1;
    if i < c.len() && c[i].is_ascii_digit() {
        i += 1;
    }
    let end = i;
    while i < c.len() && c[i] == ' ' {
        i += 1;
    }
    if i < c.len() && matches!(c[i], ')' | ']') {
        Some(c[start..end].iter().collect())
    } else {
        None
    }
}

fn all(s: &str, f: impl Fn(char) -> bool) -> bool {
    !s.is_empty() && s.chars().all(f)
}

/// `^[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?$`
fn is_dec(s: &str) -> bool {
    let b = s.as_bytes();
    let mut i = 0;
    if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
        i += 1;
    }
    let d0 = i;
    while i < b.len() && b[i].is_ascii_digit() {
        i += 1;
    }
    if i > d0 {
        if i < b.len() && b[i] == b'.' {
            i += 1;
            while i < b.len() && b[i].is_ascii_digit() {
                i += 1;
            }
        }
    } else {
        if !(i < b.len() && b[i] == b'.') {
            return false;
        }
        i += 1;
        let f0 = i;
        while i < b.len() && b[i].is_ascii_digit() {
            i += 1;
        }
        if i == f0 {
            return false;
        }
    }
    if i < b.len() && (b[i] == b'e' || b[i] == b'E') {
        let save = i;
        i += 1;
        if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
            i += 1;
        }
        let e0 = i;
        while i < b.len() && b[i].is_ascii_digit() {
            i += 1;
        }
        if i == e0 {
            i = save;
        }
    }
    i == b.len()
}

fn radix_to_f64(digits: &str, radix: u32) -> f64 {
    let mut v: u128 = 0;
    let mut overflow = false;
    for ch in digits.chars() {
        let d = ch.to_digit(radix).unwrap() as u128;
        match v.checked_mul(radix as u128).and_then(|x| x.checked_add(d)) {
            Some(x) => v = x,
            None => {
                overflow = true;
                break;
            }
        }
    }
    if !overflow {
        return v as f64; // correctly rounded, as float(int)
    }
    let mut f = 0.0f64;
    for ch in digits.chars() {
        f = f * radix as f64 + ch.to_digit(radix).unwrap() as f64;
    }
    f
}

/// `to_number`: NFKC, trim, then decimal/exponent, hex, octal, binary or Infinity.
pub fn to_number(text: &str) -> f64 {
    let norm = nfkc(text);
    let t = trim_ws(&norm);
    if t.is_empty() {
        return 0.0;
    }
    let unsigned = t.strip_prefix(['+', '-']).unwrap_or(t);
    if unsigned == "Infinity" {
        return if t.starts_with('-') { f64::NEG_INFINITY } else { f64::INFINITY };
    }
    // `get`: no third byte, or one inside a character ("0年"), is no prefix.
    if let Some(rest) = t.get(2..).filter(|rest| !rest.is_empty() && t.starts_with('0')) {
        match t.as_bytes()[1] {
            b'x' | b'X' if all(rest, |c| c.is_ascii_hexdigit()) => return radix_to_f64(rest, 16),
            b'o' | b'O' if all(rest, |c| ('0'..='7').contains(&c)) => return radix_to_f64(rest, 8),
            b'b' | b'B' if all(rest, |c| c == '0' || c == '1') => return radix_to_f64(rest, 2),
            _ => {}
        }
    }
    if is_dec(t) {
        return t.parse::<f64>().unwrap_or(f64::NAN);
    }
    f64::NAN
}

/// `_detect_numbering`: fill the line's numbering cache.
pub fn detect_numbering(line: &Line) {
    if line.state_slot.get() != -1 {
        return;
    }
    line.state_slot.set(0);
    if line.char_count() <= 0 {
        return;
    }
    if line.primary_slot.len() > 1 {
        let s0 = &line.primary_slot[0];
        let c = if line.primary_slot[1].char_count() <= 0 && line.primary_slot.len() > 2 {
            &line.primary_slot[2]
        } else {
            &line.primary_slot[1]
        };
        if s0.bbox_height() < c.bbox_height()
            && s0.bottom_edge() > c.bottom_edge() + 0.05 * c.bbox_height()
            && !to_number(&s0.text).is_nan()
        {
            line.state_slot.set(1);
            let _ = line.style_slot.set(s0.text.clone());
            return;
        }
    }
    let text = raw_text_of_line(line);
    if let Some(m) = numbering_prefix(&text) {
        if let Some(g1) = &m.g1 {
            let f = g1.chars().next().unwrap();
            if ('1'..='9').contains(&f) {
                line.state_slot.set(1);
                let _ = line.style_slot.set(g1.clone());
                return;
            }
            line.state_slot.set(2);
            let _ = line.style_slot.set(g1.clone());
            return;
        }
        if let Some(g3) = m.g3 {
            line.state_slot.set(2);
            let _ = line.style_slot.set(g3.to_string());
            return;
        }
        if let Some(g2) = m.g2 {
            line.state_slot.set(3);
            let _ = line.style_slot.set(g2.to_string());
            return;
        }
    }
    if let Some(g) = bracketed_num(&text) {
        line.state_slot.set(1);
        let _ = line.style_slot.set(g);
    }
}

pub fn numbering_text(line: &Line) -> &str {
    detect_numbering(line);
    line.style_slot.get().map(|s| s.as_str()).unwrap_or("")
}

pub fn numbering_value(line: &Line) -> f64 {
    detect_numbering(line);
    if line.state_slot.get() == 1 {
        to_number(numbering_text(line))
    } else {
        f64::NAN
    }
}

pub fn numbering_kind(line: &Line) -> i64 {
    detect_numbering(line);
    line.state_slot.get()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers() {
        assert_eq!(to_number("12"), 12.0);
        assert_eq!(to_number(" 5. "), 5.0);
        assert_eq!(to_number(".5"), 0.5);
        assert_eq!(to_number("0x1F"), 31.0);
        assert_eq!(to_number("-Infinity"), f64::NEG_INFINITY);
        assert_eq!(to_number(""), 0.0);
        assert!(to_number("1e").is_nan());
        assert!(to_number("abc").is_nan());
        assert_eq!(to_number("１２"), 12.0);
        assert!(to_number("0年度").is_nan());
        assert!(to_number("0x").is_nan());
    }

    #[test]
    fn prefixes() {
        assert_eq!(numbering_prefix("12. Foo").unwrap().g1.as_deref(), Some("12"));
        assert_eq!(numbering_prefix("IV Intro").unwrap().g1.as_deref(), Some("IV"));
        assert!(numbering_prefix("IVa").is_none());
        assert_eq!(numbering_prefix("b) x").unwrap().g2, Some('b'));
        assert_eq!(numbering_prefix("v. x").unwrap().g3, Some('v'));
        assert!(numbering_prefix("1-2").is_none());
        assert_eq!(numbering_prefix("1-a").unwrap().g1.as_deref(), Some("1"));
        assert_eq!(bracketed_num("[12]").as_deref(), Some("12"));
        assert_eq!(bracketed_num("( 3 )").as_deref(), Some("3"));
        assert!(bracketed_num("(1 2)").is_none());
    }
}
