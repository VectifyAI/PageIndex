//! Spans and lines (`model/span_line.py`).

use super::char_stats::{info_weight, letter_count, merge_char_stats, CharStats};
use super::rects::{rect_union, Bounded, Rect, EMPTY_RECT};
use crate::py;
use crate::unicode::trim_ws;

/// One text-showing item from the reader.
#[derive(Debug, Clone)]
pub struct Span {
    /// The bounding box.
    pub secondary_slot: Rect,
    /// Raw text.
    pub text: String,
    /// Text trimmed of flash's whitespace set.
    pub state_slot: String,
    /// Statistics of the trimmed text.
    pub char_stats: CharStats,
    /// Skew (rotation); `inf` for vertical text.
    pub previous_slot: f64,
    /// Font names are shared (`Arc`) between the spans of a document: a page
    /// repeats a handful of fonts over thousands of spans.
    pub font_family: std::sync::Arc<str>,
    /// Normalized font name.
    pub font_name: std::sync::Arc<str>,
    pub font_size: f64,
    /// Bold.
    pub primary_slot: bool,
    /// Italic (from the font name).
    pub measure_slot: bool,
}

impl Bounded for Span {
    #[inline]
    fn rect(&self) -> &Rect {
        &self.secondary_slot
    }
}

impl Span {
    /// A span from reader fields whose font name and bold/italic flags are final.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        bbox: Rect,
        text: String,
        font_name: std::sync::Arc<str>,
        font_size: f64,
        bold: bool,
        italic: bool,
        skew: f64,
        font_family: std::sync::Arc<str>,
    ) -> Span {
        let state_slot = trim_ws(&text).to_string();
        let char_stats = CharStats::new(&state_slot);
        Span {
            secondary_slot: bbox,
            text,
            state_slot,
            char_stats,
            previous_slot: skew,
            font_family,
            font_name,
            font_size,
            primary_slot: bold,
            measure_slot: italic,
        }
    }

    #[inline]
    pub fn char_count(&self) -> i64 {
        self.char_stats.auxiliary_slot
    }
}

/// Spans on roughly one baseline.
#[derive(Debug, Clone)]
pub struct Line {
    /// The bounding box (union of the boxes of spans with characters).
    pub secondary_slot: Rect,
    /// The spans, in order.
    pub primary_slot: Vec<Span>,
    pub char_stats: CharStats,
    /// Index into `primary_slot` of the first span with a letter.
    pub alignment_slot: Option<usize>,
    /// Weighted bold fraction.
    pub weighted_ratio_primary: f64,
    /// Weighted italic fraction.
    pub weighted_ratio_secondary: f64,
    /// Weighted skew.
    pub weighted_ratio_tertiary: f64,
    /// Weighted average font size.
    pub metric_slot: f64,
    /// Tallest span height.
    pub previous_slot: f64,
    /// Column index from the column pass; -1 unassigned.
    pub measure_slot: i64,
    /// Cached trimmed text (`text_of_line`), unset until asked.
    pub marker_slot: std::cell::OnceCell<String>,
    /// Cached numbering kind: -1 not computed, 0 none, 1 digit, 2 upper, 3 lower.
    pub state_slot: std::cell::Cell<i64>,
    /// Cached numbering text ("" while unset).
    pub style_slot: std::cell::OnceCell<String>,
    /// Span-area coverage ratio of the line box, at most 1.
    pub cache_slot: f64,
}

impl Bounded for Line {
    #[inline]
    fn rect(&self) -> &Rect {
        &self.secondary_slot
    }
}

impl Default for Line {
    fn default() -> Self {
        Line::new()
    }
}

impl Line {
    pub fn new() -> Line {
        Line {
            secondary_slot: EMPTY_RECT,
            primary_slot: Vec::new(),
            char_stats: CharStats::default(),
            alignment_slot: None,
            weighted_ratio_primary: 0.0,
            weighted_ratio_secondary: 0.0,
            weighted_ratio_tertiary: 0.0,
            metric_slot: 0.0,
            previous_slot: 0.0,
            measure_slot: -1,
            marker_slot: std::cell::OnceCell::new(),
            state_slot: std::cell::Cell::new(-1),
            style_slot: std::cell::OnceCell::new(),
            cache_slot: 0.0,
        }
    }

    #[inline]
    pub fn char_count(&self) -> i64 {
        self.char_stats.auxiliary_slot
    }
    #[inline]
    pub fn avg_font_size(&self) -> f64 {
        self.metric_slot
    }
    #[inline]
    pub fn bold_frac(&self) -> f64 {
        self.weighted_ratio_primary
    }
    #[inline]
    pub fn skew_frac(&self) -> f64 {
        self.weighted_ratio_tertiary
    }
    /// The span holding the first letter.
    #[inline]
    pub fn first_letter_span(&self) -> Option<&Span> {
        self.alignment_slot.map(|i| &self.primary_slot[i])
    }
}

/// `append_span`: add a span and update every aggregate.
pub fn append_span(line: &mut Line, span: Span) {
    let w = info_weight(&line.char_stats);
    let added = info_weight(&span.char_stats);
    let total = w + added;
    if total > 0.0 {
        line.weighted_ratio_primary = (line.weighted_ratio_primary * w + (span.primary_slot as i64 as f64) * added) / total;
        line.weighted_ratio_secondary = (line.weighted_ratio_secondary * w + (span.measure_slot as i64 as f64) * added) / total;
        line.weighted_ratio_tertiary = (line.weighted_ratio_tertiary * w + span.previous_slot * added) / total;
        line.metric_slot = (line.metric_slot * w + span.font_size * added) / total;
    }
    merge_char_stats(&mut line.char_stats, &span.char_stats);
    if line.alignment_slot.is_none() && letter_count(&span.char_stats) > 0 {
        line.alignment_slot = Some(line.primary_slot.len());
    }
    let has_chars = span.char_count() > 0;
    let (h, area, rect) = (span.bbox_height(), span.area(), span.secondary_slot);
    line.primary_slot.push(span);
    if !has_chars {
        return;
    }
    let old_area = line.area();
    line.previous_slot = py::max(line.previous_slot, h);
    line.secondary_slot = rect_union(&line.secondary_slot, &rect);
    line.cache_slot = py::min(1.0, (line.cache_slot * old_area + area) / py::max(1.0, line.area()));
    line.marker_slot = std::cell::OnceCell::new();
    line.state_slot.set(-1);
    line.style_slot = std::cell::OnceCell::new();
}

pub fn last_span(line: &Line) -> &Span {
    line.primary_slot.last().expect("line has spans")
}

pub fn avg_char_width_of(width: f64, chars: i64) -> f64 {
    if chars <= 0 {
        0.0
    } else {
        width / chars as f64
    }
}

pub fn avg_char_width_line(l: &Line) -> f64 {
    avg_char_width_of(l.bbox_width(), l.char_count())
}

pub fn avg_char_width_span(s: &Span) -> f64 {
    avg_char_width_of(s.bbox_width(), s.char_count())
}

pub fn raw_text_of_line(line: &Line) -> String {
    let mut s = String::with_capacity(line.primary_slot.iter().map(|sp| sp.text.len()).sum());
    for sp in &line.primary_slot {
        s.push_str(&sp.text);
    }
    s
}

/// Cached trimmed line text.
pub fn text_of_line(line: &Line) -> &str {
    line.marker_slot.get_or_init(|| {
        let raw = raw_text_of_line(line);
        let t = trim_ws(&raw);
        if t.len() == raw.len() {
            raw
        } else {
            t.to_string()
        }
    })
}

/// `_format_half_up_one_decimal`: the exact double rounded half away from
/// zero to one decimal, as `str(Decimal(x).quantize(Decimal("0.1"), ROUND_HALF_UP))`.
pub fn format_half_up_one_decimal(x: f64, out: &mut String) {
    use std::fmt::Write;
    if x.is_nan() {
        out.push_str("NaN");
        return;
    }
    if x.is_infinite() {
        // Python raises InvalidOperation here.
        out.push_str(if x > 0.0 { "Infinity" } else { "-Infinity" });
        return;
    }
    let neg = x.is_sign_negative();
    let a = x.abs();
    let bits = a.to_bits();
    let exp = ((bits >> 52) & 0x7ff) as i64;
    let frac = bits & ((1u64 << 52) - 1);
    let (m, e) = if exp == 0 { (frac, -1074i64) } else { (frac | (1u64 << 52), exp - 1075) };
    // a = m * 2^e; n = round_half_up(10 * a).
    let n: u128 = if m == 0 {
        0
    } else if e >= 0 {
        if e > 70 {
            // Beyond Decimal's 28-digit context: Python raises.
            let _ = write!(out, "{}{:.1}", if neg { "-" } else { "" }, a);
            return;
        }
        (m as u128) * 10 << e
    } else {
        let k = (-e) as u32;
        if k > 120 {
            0
        } else {
            let num = (m as u128) * 10;
            let q = num >> k;
            let r = num - (q << k);
            if r >= (1u128 << (k - 1)) {
                q + 1
            } else {
                q
            }
        }
    };
    if neg {
        out.push('-');
    }
    if let Ok(n) = u64::try_from(n) {
        // The usual case, without `fmt`: the digits of n/10, '.', n%10.
        let mut buf = [0u8; 24];
        let mut i = buf.len();
        buf[i - 1] = b'0' + (n % 10) as u8;
        buf[i - 2] = b'.';
        i -= 2;
        let mut q = n / 10;
        loop {
            i -= 1;
            buf[i] = b'0' + (q % 10) as u8;
            q /= 10;
            if q == 0 {
                break;
            }
        }
        out.push_str(std::str::from_utf8(&buf[i..]).unwrap());
        return;
    }
    let _ = write!(out, "{}.{}", n / 10, n % 10);
}

/// `style_key`: `"<font> <B|R> <size to 0.1>"`.
pub fn style_key(span: &Span) -> String {
    let mut s = String::with_capacity(span.font_name.len() + 8);
    style_key_into(span, &mut s);
    s
}

thread_local! {
    /// Scratch keys for the comparisons below, so they allocate nothing.
    static KEY_SCRATCH: std::cell::RefCell<(String, String)> = const { std::cell::RefCell::new((String::new(), String::new())) };
}

/// `style_key(a) == style_key(b)`, without building the keys when the font
/// or weight already differ, or the sizes are the same double.
pub fn style_key_eq(a: &Span, b: &Span) -> bool {
    if a.font_name != b.font_name || a.primary_slot != b.primary_slot {
        return false;
    }
    if a.font_size.to_bits() == b.font_size.to_bits() {
        return true;
    }
    KEY_SCRATCH.with_borrow_mut(|(x, y)| {
        style_key_into(a, x);
        style_key_into(b, y);
        x == y
    })
}

/// `key == style_key(span)`, without allocating.
pub fn style_key_is(key: &str, span: &Span) -> bool {
    KEY_SCRATCH.with_borrow_mut(|(x, _)| {
        style_key_into(span, x);
        key == x.as_str()
    })
}

/// [`style_key`] written into `out` (cleared first), for lookups that reuse
/// one buffer instead of allocating a key per span.
pub fn style_key_into(span: &Span, out: &mut String) {
    out.clear();
    out.push_str(&span.font_name);
    out.push_str(if span.primary_slot { " B " } else { " R " });
    format_half_up_one_decimal(span.font_size, out);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f(x: f64) -> String {
        let mut s = String::new();
        format_half_up_one_decimal(x, &mut s);
        s
    }

    #[test]
    fn half_up() {
        assert_eq!(f(12.0), "12.0");
        assert_eq!(f(0.25), "0.3");
        assert_eq!(f(0.05), "0.1"); // 0.05 is just above 0.05 as a double
        assert_eq!(f(0.15), "0.1"); // 0.1499999...
        assert_eq!(f(-0.01), "-0.0");
        assert_eq!(f(-0.0), "-0.0");
        assert_eq!(f(0.0), "0.0");
        assert_eq!(f(23.947021484375), "23.9");
        assert_eq!(f(9.95), "9.9"); // 9.949999...
        assert_eq!(f(123456.75), "123456.8");
        assert_eq!(f(1e30), "1000000000000000019884624838656.0");
    }
}
