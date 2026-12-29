//! Text and geometry predicates for heading detection (`text_checks.py`).

use super::keyword_tables::*;
use super::span_at;
use crate::classification::DocumentState;
use crate::labels::{extract_structural_number, trie_matches_all};
use crate::model::*;
use crate::phases::PageView;
use crate::tokens::{is_word_token, token_numeric_value, trie_prefix_match, Token, TokenView};
use crate::unicode::{lower, py_len, strip_diacritics, trim_ws};

/// `token_text_of_block`: the tokens joined with their spacing, trimmed.
pub fn token_text_of_block(b: &Block) -> String {
    trim_ws(&crate::classification::tokens_of(b).to_string_py()).to_string()
}

pub fn similar_style(block: &Block, other: &Block) -> bool {
    (block.bold_frac() - other.bold_frac()).abs() < 0.5 && (block.avg_font_size() - other.avg_font_size()).abs() < 1.0
}

/// `is_heading_continuation`: `block` is the next numbered heading after `other`.
pub fn is_heading_continuation(block: &Block, other: &Block, candidate_number: f64) -> bool {
    if block.r#type != 0 || block.char_count() >= 500 || !similar_style(other, block) {
        return false;
    }
    let text = token_text_of_block(block);
    if block.left_edge() >= other.left_edge() && text.starts_with('•') {
        return true;
    }
    if is_upper_dominant(&other.char_stats)
        && is_upper_dominant(&block.char_stats)
        && !left_aligned(other, block, 1.0)
        && !right_aligned(other, block, 1.0)
        && center_aligned(other, block, 1.0)
    {
        return false;
    }
    if let Some(g1) = numbered_prefix(&text) {
        let matched = to_number(g1);
        return (candidate_number - matched).abs() == 1.0;
    }
    false
}

pub fn matches_abstract(tokens: TokenView) -> bool {
    if trie_matches_all(abstract_keywords_trie(), tokens) {
        return true;
    }
    if tokens.length > 10 {
        return false;
    }
    let mut normalized = String::new();
    let mut n = 0usize;
    for t in tokens.iter() {
        if is_word_token(t) {
            continue;
        }
        if t.r#type != 2 || n + py_len(&t.str) > 20 {
            return false;
        }
        let k = strip_diacritics(&lower(&t.str));
        n += py_len(&k);
        normalized.push_str(&k);
    }
    abstract_keywords_set().contains(&normalized)
}

pub fn matches_references(tokens: TokenView) -> bool {
    let Some(m) = trie_prefix_match(references_trie(), tokens) else {
        if tokens.length <= 15 {
            let mut normalized = String::new();
            let mut n = 0usize;
            for t in tokens.iter() {
                if is_word_token(t) {
                    continue;
                }
                if t.r#type != 2 || n + py_len(&t.str) > 20 {
                    return false;
                }
                let k = lower(&t.str);
                n += py_len(&k);
                normalized.push_str(&k);
            }
            return references_set().contains(&normalized);
        }
        return false;
    };
    if m.length == tokens.length {
        return true;
    }
    let rest = tokens.slice(m.length, 0);
    if rest.length == 1 {
        if let Some(first) = rest.token_at(0) {
            if is_word_token(first) {
                return true;
            }
        }
    }
    trie_matches_all(references_trie(), rest)
}

pub fn vertically_close(block: Option<&Block>, other: &Block) -> bool {
    let Some(block) = block else { return false };
    let d = if block.top_edge() > other.top_edge() { block.bottom_edge() - other.top_edge() } else { other.bottom_edge() - block.top_edge() };
    d < 2.0 * other.avg_font_size() || (x_aligned(block, other, 1.0) && d < 5.0 * other.avg_font_size())
}

/// `is_equation_adjacent_line(line, block)`; `line` is a block.
pub fn is_equation_adjacent_line(line: Option<&Block>, block: &Block) -> bool {
    let Some(line) = line else { return false };
    if line.line_count() != 1 {
        return false;
    }
    if line.left_edge() < block.right_edge() || !y_overlaps(block, line) {
        return false;
    }
    if dead_digit(&block_text(line)) {
        return true;
    }
    let mut tokens = crate::classification::tokens_of(line);
    if tokens.length >= 3 {
        let first = tokens.first().unwrap();
        let last = tokens.last().unwrap();
        if py_len(&first.str) <= 1 && first.r#type != 1 && py_len(&last.str) <= 1 && last.r#type != 1 {
            tokens = tokens.slice(1, tokens.length - 1);
        }
    }
    let tokens = strip_trie_match(tokens, equation_keywords_trie());
    matches!(extract_structural_number(tokens, true), Some(m) if m.length == tokens.length)
}

/// `strip_trie_match`.
pub fn strip_trie_match<'a>(tokens: TokenView<'a>, trie: &crate::tokens::BuiltTrie) -> TokenView<'a> {
    let Some(m) = trie_prefix_match(trie, tokens) else { return tokens };
    if trie.primary_slot {
        return tokens.slice(0, tokens.length - m.length);
    }
    tokens.slice(m.length, 0)
}

/// `has_substantive_content`: a formula-like score of the block's tokens.
pub fn has_substantive_content(block: &Block, other: Option<&Block>, candidate: Option<&Block>) -> bool {
    let mut entry = 0.0f64;
    for token in crate::classification::tokens_of(block).iter() {
        let anchor = span_at(block, token.anchor_ranges[0].anchor_span.unwrap());
        let line = &block.primary_slot[token.line().unwrap()];
        let size = line.previous_slot;
        let flag = anchor.top_edge() < line.bottom_edge() + 0.8 * size || anchor.bottom_edge() > line.top_edge() - 0.8 * size;
        if token.r#type == 1 {
            entry += if flag { 2.0 } else { 1.0 };
            continue;
        }
        if let Some(w) = formula_char_weight(&token.str) {
            entry += (if flag { 3.0 } else { 1.0 }) * w;
            continue;
        }
        if token.r#type == 6 {
            entry += (if flag { 3.0 } else { 1.0 }) * 5.0;
            continue;
        }
        let n = py_len(&token.str);
        if n <= 3 && token.primary_slot != 4 {
            if flag {
                entry += if is_word_token(token) { 5.0 } else { 1.0 };
            }
            continue;
        }
        if flag {
            continue;
        }
        let len_value = (if anchor.primary_slot { 2.0 } else { 1.0 }) * n as f64;
        if token.primary_slot == 4 {
            entry -= 2.0 * len_value;
        } else if token.primary_slot == 2 {
            entry -= len_value;
        } else if token.primary_slot == 3 {
            entry -= 0.5 * len_value;
        }
    }
    if entry < 0.0 {
        return false;
    }
    if entry >= 5.0 {
        return true;
    }
    is_equation_adjacent_line(other, block) || is_equation_adjacent_line(candidate, block)
}

/// `is_cover_page`: title-marked, early, and light or without body text.
pub fn is_cover_page(doc: &DocumentState, page: &PageView) -> bool {
    page.auxiliary_slot
        && (page.page_index as f64) < crate::py::max(2.0, doc.primary_slot.len() as f64 / 2.0)
        && (page.primary_slot.as_ref().unwrap().secondary_slot < clamp(0.5 * doc.secondary_slot.secondary_slot, 200.0, 1000.0) || !page.state_slot)
}

/// `clamp(value, lo, hi)`: NaN propagates, the lower bound wins.
#[inline]
pub fn clamp(value: f64, lo: f64, hi: f64) -> f64 {
    let m = if hi < value { hi } else { value };
    if lo > m {
        lo
    } else {
        m
    }
}

/// `token_to_number`: a digit, Roman or English number.
pub fn token_to_number(tok: Option<&Token>) -> Option<f64> {
    let tok = tok?;
    if tok.r#type == 1 {
        let v = token_numeric_value(tok);
        if !v.is_nan() && v > 0.0 {
            return Some(v);
        }
        return None;
    }
    roman_numeral(&tok.str).or_else(|| english_word_to_number(&lower(&tok.str)))
}

/// `letter_to_ordinal`: 'a'/'A' -> 1 .. 'h' -> 8, by the first UTF-16 unit of the lowercase.
pub fn letter_to_ordinal(s: &str) -> Option<f64> {
    let mut it = s.chars();
    let c = it.next()?;
    if it.next().is_some() {
        return None;
    }
    let low = c.to_lowercase().next().unwrap();
    let mut unit = low as u32;
    if unit > 0xFFFF {
        unit = 0xD800 + ((unit - 0x10000) >> 10);
    }
    let v = unit as i64 - 96;
    if (1..=8).contains(&v) {
        Some(v as f64)
    } else {
        None
    }
}
