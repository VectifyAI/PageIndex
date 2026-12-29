//! Span-continuation and line-merge predicates (`clustering/merge_rules.py`).

use crate::model::*;
use crate::py;
use crate::unicode::is_ws;

/// `([.][ws]*){N,}\Z` searched anywhere: the text ends in at least `n` dots,
/// each followed by any run of whitespace.
pub fn trailing_dot_leader(text: &str, n: usize) -> bool {
    let mut it = text.chars().rev().peekable();
    let mut count = 0;
    loop {
        while matches!(it.peek(), Some(&c) if is_ws(c)) {
            it.next();
        }
        if it.peek() == Some(&'.') {
            it.next();
            count += 1;
            if count >= n {
                return true;
            }
        } else {
            return false;
        }
    }
}

pub fn span_continues_line(line: &Line, span: &Span) -> bool {
    if last_span(line).previous_slot != span.previous_slot {
        return false;
    }
    let lc = line.center_y();
    let sc = span.center_y();
    if (lc > span.top_edge() || lc < span.bottom_edge()) && (sc > line.top_edge() || sc < line.bottom_edge()) {
        return false;
    }
    let tol = py::min(5.0, py::max3(0.1, avg_char_width_line(line), avg_char_width_span(span)));
    let mut wide = 2.0 * tol;
    if line.char_stats.tertiary_slot == 5 {
        wide *= 2.0;
    }
    span.left_edge() > line.right_edge() - wide && span.left_edge() < line.right_edge() + tol
}

pub fn vertical_distance_in_line_heights(a: &Line, b: &Line) -> f64 {
    let (ac, bc) = (a.center_y(), b.center_y());
    if ac == bc {
        return 0.0;
    }
    let denom = py::max(a.bbox_height(), b.bbox_height());
    if denom == 0.0 {
        let d = ac - bc;
        return if d.is_nan() { f64::NAN } else { f64::INFINITY };
    }
    (ac - bc).abs() / denom
}

/// 0: the predecessor, 1: the successor, None: neither within `tol`.
pub fn pick_closer_neighbor(pred: Option<&Line>, succ: Option<&Line>, line: &Line, tol: f64) -> Option<u8> {
    if pred.is_none() && succ.is_none() {
        return None;
    }
    let e = pred.map(|p| vertical_distance_in_line_heights(p, line)).unwrap_or(f64::INFINITY);
    let s = succ.map(|p| vertical_distance_in_line_heights(p, line)).unwrap_or(f64::INFINITY);
    if e >= tol && s >= tol {
        return None;
    }
    if e < s {
        pred.map(|_| 0)
    } else {
        succ.map(|_| 1)
    }
}

/// A column's `{left, right}`.
#[derive(Debug, Clone, Copy)]
pub struct ColBounds {
    pub left: f64,
    pub right: f64,
}

/// `should_merge_lines(line, other)`; fills `line`'s numbering and text caches as Python does.
pub fn should_merge_lines(line: &mut Line, other: &Line, cols: &[ColBounds]) -> bool {
    if line.char_count() > 0 && other.char_count() > 0 {
        if magnitude_ratio(line.previous_slot, other.previous_slot) > 2.0 && (line.previous_slot - other.previous_slot).abs() > 10.0 {
            return false;
        }
    }
    let acw_a = avg_char_width_line(line);
    let acw_b = avg_char_width_line(other);
    let pa = if acw_a != 0.0 { 1.0 / acw_a } else { f64::INFINITY };
    let pb = if acw_b != 0.0 { 1.0 / acw_b } else { f64::INFINITY };
    let harmonic = 2.0 / (pa + pb);
    let gap = other.left_edge() - line.right_edge();
    let mut factor = 2.0f64;

    if (line.bold_frac() > 0.0) != (other.bold_frac() > 0.0) {
        factor /= 1.5;
    }
    if line.char_stats.tertiary_slot == 4 || line.char_stats.primary_slot[4] as f64 > line.char_count() as f64 / 2.0 {
        factor /= 2.0;
    }
    if line.char_stats.tertiary_slot == 6 {
        let all_digits = other.char_stats.auxiliary_slot > 0 && other.char_stats.auxiliary_slot == other.char_stats.primary_slot[1];
        if all_digits && trailing_dot_leader(&raw_text_of_line(line), 4) {
            factor *= 3.0;
        }
    }

    let n = cols.len() as i64;
    let (col_left, col_right) = if !cols.is_empty() && 0 <= line.measure_slot && line.measure_slot < n {
        let c = cols[line.measure_slot as usize];
        (c.left, c.right)
    } else {
        (f64::INFINITY, f64::NEG_INFINITY)
    };
    let inside = line.left_edge() >= col_left && line.right_edge() <= col_right && other.left_edge() >= col_left && other.right_edge() <= col_right;
    if (line.char_count() < 40 || inside) && (same_y_extent(&*line, other, 0.1) || same_y_extent(last_span(line), other, 0.1)) {
        factor *= 1.5;
    }
    if line.char_count() < 40 && inside {
        factor *= 2.0;
    }
    let other_col = if 0 <= other.measure_slot && other.measure_slot < n { Some(cols[other.measure_slot as usize]) } else { None };
    if n <= 0
        || ((line.right_edge() - col_right).abs() < 5.0
            && (line.measure_slot >= n - 1 || other_col.is_none() || (other.left_edge() - other_col.unwrap().left).abs() < 5.0))
    {
        factor /= 2.0;
    }
    if line.char_count() <= 8
        && line.bbox_width() <= 10.0 * line.avg_font_size()
        && numbering_kind(line) != 0
        && letter_count(&other.char_stats) > 0
    {
        factor *= if inside { 3.0 } else { 2.0 };
    }
    if line.char_count() <= 10 {
        let first_upper = line.char_stats.secondary_slot == 2;
        let text = text_of_line(line);
        if text.starts_with('[') && text.ends_with(']') {
            factor *= 2.0;
        } else if inside && first_upper && text.ends_with('.') {
            factor *= 2.0;
        }
    }
    if inside && is_upper_dominant(&line.char_stats) && is_upper_dominant(&other.char_stats) {
        factor *= 1.5;
    }
    gap <= factor * harmonic
}
