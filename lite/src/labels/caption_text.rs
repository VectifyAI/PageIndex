//! Caption label text and structural numbers (`caption_text.py`).

use std::sync::OnceLock;

use super::caption_regions::CaptionEntry;
use crate::classification::DocumentState;
use crate::model::char_category;
use crate::tokens::{build_trie, BuiltTrie, Token, TokenView, TrieConfig};
use crate::unicode::{is_number, py_len, trim_ws};

/// `PERIOD_CHARS`.
pub fn is_period(s: &str) -> bool {
    matches!(s, "." | "．" | "｡" | "。")
}

/// `STRUCTURAL_NUMBER_RE.match(s)`:
/// `^(?:[A-M]*\p{Number}+[A-Ma-m]?|[A-Ma-m]\p{Number}*|[IVX]+)\Z`.
pub fn is_structural_number(s: &str) -> bool {
    let c: Vec<char> = s.chars().collect();
    let up = |x: char| ('A'..='M').contains(&x);
    let low = |x: char| ('a'..='m').contains(&x);
    // [A-M]* \p{N}+ [A-Ma-m]?
    let mut i = 0;
    while i < c.len() && up(c[i]) {
        i += 1;
    }
    let j0 = i;
    while i < c.len() && is_number(c[i]) {
        i += 1;
    }
    if i > j0 {
        if i == c.len() || (i + 1 == c.len() && (up(c[i]) || low(c[i]))) {
            return true;
        }
    }
    // [A-Ma-m] \p{N}*
    if !c.is_empty() && (up(c[0]) || low(c[0])) && c[1..].iter().all(|&x| is_number(x)) {
        return true;
    }
    // [IVX]+
    !c.is_empty() && c.iter().all(|&x| matches!(x, 'I' | 'V' | 'X'))
}

/// `is_number_separator`.
pub fn is_number_separator(t: Option<&Token>, other_flag: bool) -> bool {
    let Some(t) = t else { return false };
    if t.boundary_slot {
        return false;
    }
    t.r#type == 3 || (other_flag && t.r#type == 4)
}

/// `extract_structural_number`: a leading structural-number prefix, as a slice.
pub fn extract_structural_number(tokens: TokenView, other_flag: bool) -> Option<TokenView> {
    if tokens.length < 1 {
        return None;
    }
    let mut cand = tokens;
    let first = tokens.token_at(0)?;
    let r: Vec<char> = first.str.chars().collect();
    if r.len() == 1 && ('A'..='H').contains(&r[0]) {
        if !is_number_separator(tokens.token_at(1), other_flag) {
            return None;
        }
        cand = tokens.slice(2, 0);
    }
    if cand.length < 1 {
        return None;
    }
    let head = cand.first()?;
    if !is_structural_number(&head.str) {
        return None;
    }
    cand = cand.slice(1, 0);
    while cand.length >= 2 && is_number_separator(cand.token_at(0), other_flag) && is_structural_number(&cand.token_at(1).unwrap().str) {
        cand = cand.slice(2, 0);
    }
    Some(tokens.slice(0, tokens.length - cand.length))
}

/// `format_caption_label`.
pub fn format_caption_label(r#type: i64, num: Option<TokenView>) -> String {
    let mut letter = match r#type {
        4 => "F".to_string(),
        5 => "T".to_string(),
        11 => "Q".to_string(),
        _ => return String::new(),
    };
    if let Some(n) = num {
        letter.push_str(trim_ws(&n.to_string_py()));
    }
    letter
}

/// `REFERENCE_PHRASE_TRIE` (case sensitive).
pub fn reference_phrase_trie() -> &'static BuiltTrie {
    static T: OnceLock<BuiltTrie> = OnceLock::new();
    T.get_or_init(|| build_trie(["lists the", "presents", "show the", "showed the", "shows"], TrieConfig { primary_slot: false, secondary_slot: false }))
}

/// `is_uppercase_dominant`.
pub fn is_uppercase_dominant(tokens: TokenView) -> bool {
    let (mut upper, mut lower) = (0i64, 0i64);
    for t in tokens.iter() {
        if t.r#type != 2 {
            continue;
        }
        if t.primary_slot == 2 {
            upper += 1;
        } else if t.primary_slot == 3 {
            let n = py_len(&t.str);
            if n > 4 && n >= 2 && char_category(t.str.chars().nth(1).unwrap()) != 2 {
                return false;
            }
            lower += 1;
        }
    }
    upper > lower.max(2)
}

/// `skip_bracketed_word`.
pub fn skip_bracketed_word(tokens: TokenView, index: i64) -> i64 {
    match tokens.token_at(index) {
        Some(t) if t.boundary_slot && crate::tokens::is_word_token(t) => index + 1,
        _ => index,
    }
}

/// `token_case_signal`.
pub fn token_case_signal(t: Option<&Token>) -> i64 {
    match t.map(|t| t.primary_slot) {
        Some(7) | Some(6) => 2,
        Some(2) => 1,
        Some(3) => -1,
        _ => 0,
    }
}

/// `caption_outranks`: the first entry ranks before the second.
pub fn caption_outranks(doc: &DocumentState, a: &CaptionEntry, b: &CaptionEntry) -> bool {
    let ba = doc.block(a.group_slot);
    let bb = doc.block(b.group_slot);
    let ua = is_uppercase_dominant(crate::classification::tokens_of(ba));
    let ub = is_uppercase_dominant(crate::classification::tokens_of(bb));
    if ua != ub {
        return ua;
    }
    let ra = a.secondary_slot.view(ba);
    let rb = b.secondary_slot.view(bb);
    let ga = token_case_signal(if ra.length > 0 { ra.first() } else { None });
    let gb = token_case_signal(if rb.length > 0 { rb.first() } else { None });
    if ga != gb {
        return ga > gb;
    }
    if a.page_index != b.page_index {
        return a.page_index < b.page_index;
    }
    ba.reading_order_index < bb.reading_order_index
}
