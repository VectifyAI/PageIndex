//! Body-paragraph classification and recurring-text recording (`body_text.py`).

use super::keyword_tables::{boilerplate_trie, page_number_only};
use super::{tokens_of, DocumentState};
use crate::model::*;
use crate::phases::PageView;
use crate::py;
use crate::stats::{DocStats, PageStats};
use crate::tokens::{jenkins_hash, trie_prefix_match};
use crate::unicode::{lower, py_len};

/// `record_recurring_text`: count the text under its Jenkins hash (empty text too).
pub fn record_recurring_text(doc: &mut DocumentState, text: &str) {
    *doc.tertiary_slot.entry(jenkins_hash(text)).or_insert(0) += 1;
}

/// `is_body_paragraph` for block `bi` of `page`.
#[inline]
pub fn page_body_paragraph(ds: &DocStats, page: &mut PageView, bi: usize) -> bool {
    let stats = page.primary_slot.as_ref().expect("page stats");
    is_body_paragraph(ds, &page.bounds, stats, &mut page.output_slot[bi])
}

/// `is_body_paragraph(doc_stats, page, block)`: whether the block is a
/// substantive body paragraph. Fills the block's alignment cache when it gets
/// that far, as Python does.
pub fn is_body_paragraph(ds: &DocStats, bounds: &Rect, stats: &PageStats, block: &mut Block) -> bool {
    if block.weighted_ratio_primary < 0.6 {
        return false;
    }
    let width = info_weight(&block.char_stats);
    let lines = block.line_count() as f64;
    let sentence_punct = block.char_stats.primary_slot[6] as f64;
    let dw = if lines != 0.0 {
        width / lines
    } else if width > 0.0 {
        f64::INFINITY
    } else {
        f64::NAN
    };
    if dw < 15.0
        || (lines >= 10.0 && dw < 20.0)
        || (lines >= 10.0 && dw < 25.0 && sentence_punct < lines / 8.0)
        || (lines >= 20.0 && dw < 40.0 && sentence_punct < lines / 20.0)
    {
        return false;
    }
    let block_width = block.bbox_width();
    if lines >= 4.0 {
        let mut short = 0.0;
        for l in &block.primary_slot {
            if l.bbox_width() < 0.75 * block_width && !l.primary_slot[0].state_slot.starts_with('•') {
                short += 1.0;
            }
        }
        if short >= lines / 2.0 && sentence_punct < lines / 8.0 {
            return false;
        }
    }
    if block_width < bounds.bbox_width() / 7.0 {
        return false;
    }
    let chars = block.char_count() as f64;
    if chars < 40.0 || (lines >= 3.0 && alignment_code(block) == 3.0) || (letter_count(&block.char_stats) as f64) < 0.1 * chars {
        return false;
    }
    let size = block.avg_font_size();
    let body_size = py::min(stats.primary_slot, ds.primary_slot);
    let mut min_value = py::min(ds.primary_slot, py::max(bounds.bbox_height(), bounds.bbox_width()) / 60.0);
    min_value = py::min(0.7 * min_value, min_value - 3.0);
    if size < body_size - 2.0 || size < min_value || trie_prefix_match(boilerplate_trie(), tokens_of(block)).is_some_and(|m| m.length > 0) {
        return false;
    }
    if chars >= 250.0 && lines >= 4.0 {
        return true;
    }
    if block_width < bounds.bbox_width() / 5.0 || size < body_size - 0.5 {
        return false;
    }
    if chars >= 100.0 && lines >= 2.0 && sentence_punct >= 2.0 {
        return true;
    }
    if (chars >= 100.0 || block.char_stats.tertiary_slot == 6) && (size >= stats.primary_slot - 0.5 || size > ds.primary_slot - 0.1) {
        return *first_span_of(block).font_name == *stats.state_slot || *last_span(last_line_of(block)).font_name == *stats.state_slot;
    }
    false
}

/// `span_style_text_key`: font name, height rounded half up, bold flag, lowercase text.
pub fn span_style_text_key(span: &Span) -> String {
    use std::fmt::Write;
    // `format!("{} {} {} {}", ...)` without the formatter's per-piece overhead.
    let h = round_half_up_to_int(span.bbox_height());
    let mut s = String::with_capacity(span.font_name.len() + span.text.len() + 12);
    s.push_str(&span.font_name);
    let _ = write!(s, " {} ", h as i64);
    s.push(if span.primary_slot { 'B' } else { 'R' });
    s.push(' ');
    if span.text.is_ascii() {
        s.extend(span.text.bytes().map(|b| b.to_ascii_lowercase() as char));
    } else {
        s.push_str(&lower(&span.text));
    }
    s
}

/// `normalized_block_text`: the tokens lowercased, diacritics stripped, concatenated.
pub fn normalized_block_text(block: &Block) -> String {
    let mut out = String::new();
    for t in tokens_of(block).iter() {
        out.push_str(t.folded());
    }
    out
}

/// `_ROMAN_NUMERALS`.
fn roman(text: &str) -> Option<i64> {
    // `text.upper()` is one of the keys only if every character upper-cases to
    // I, V or X: i, ı, v, x and the capitals themselves.
    let mut s = String::with_capacity(text.len());
    for c in text.chars() {
        s.push(match c {
            'I' | 'i' | 'ı' => 'I',
            'V' | 'v' => 'V',
            'X' | 'x' => 'X',
            _ => return None,
        });
    }
    const R: [&str; 20] = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII", "XIII", "XIV", "XV", "XVI", "XVII", "XVIII", "XIX", "XX"];
    R.iter().position(|&r| r == s).map(|i| i as i64 + 1)
}

/// `span_page_number`: a page number from digits, else a Roman numeral up to XX.
pub fn span_page_number(span: &Span) -> Option<i64> {
    if let Some(g) = page_number_only(&span.text) {
        let n = to_number(g);
        if !n.is_nan() && n > 0.0 && n < 1e6 && n == n.ceil() {
            return Some(n as i64);
        }
        return None;
    }
    roman(&span.text)
}

/// `longest_word_and_number`: the longest word lowercased and stripped (if
/// longer than 3), then the longest number.
pub fn longest_word_and_number(block: &Block) -> Vec<String> {
    let mut word: Option<&crate::tokens::Token> = None;
    let mut number: Option<&str> = None;
    let (mut wl, mut nl) = (0usize, 0usize);
    for t in tokens_of(block).iter() {
        if t.r#type == 2 {
            let l = py_len(&t.str);
            if word.is_none() || l > wl {
                word = Some(t);
                wl = l;
            }
        } else if t.r#type == 1 {
            let l = py_len(&t.str);
            if number.is_none() || l > nl {
                number = Some(&t.str);
                nl = l;
            }
        }
    }
    let mut out = Vec::new();
    if let Some(w) = word {
        if !w.str.is_empty() && wl > 3 {
            out.push(w.folded().to_string());
        }
    }
    if let Some(n) = number {
        if !n.is_empty() {
            out.push(n.to_string());
        }
    }
    out
}
