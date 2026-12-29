//! Page and document layout statistics (`pageindex/flash/stats`).

use crate::hash::IndexMap;

use crate::model::{info_weight, style_key_into, Block, Bounded, Line, Rect};
use crate::py;
use crate::unicode::SCRIPT_BUCKET_TABLE;

// ------------------------------------------------------------------ scripts

/// `char_script_bucket` for one character.
pub fn char_script_bucket(c: char) -> u8 {
    let cp = c as u32;
    if cp > 0xFFFF {
        return 10;
    }
    if c.is_ascii_alphabetic() {
        return 3;
    }
    if cp > 0 && cp < 0x20 {
        return 2;
    }
    if cp < 0x80 {
        return 1;
    }
    let idx = (cp >> 4) as usize;
    SCRIPT_BUCKET_TABLE.get(idx).copied().unwrap_or(0)
}

const SCRIPT_FAMILY_WEIGHTS: [&[(usize, i64)]; 11] = [
    &[(0, 1), (2, 1)],
    &[],
    &[(2, 10)],
    &[(3, 1), (4, -3), (5, -3), (6, -3), (7, -3), (8, -3), (9, -10)],
    &[(4, 1)],
    &[(5, 1), (6, -10), (7, -10)],
    &[(6, 1)],
    &[(7, 1)],
    &[(8, 1)],
    &[(9, 1)],
    &[(10, 1)],
];

#[derive(Debug, Clone, Default)]
pub struct ScriptHistogram {
    /// Characters tallied.
    pub secondary_slot: i64,
    /// Count per script bucket.
    pub primary_slot: [i64; 11],
}

pub fn tally_scripts(h: &mut ScriptHistogram, text: &str) {
    for c in text.chars() {
        h.primary_slot[char_script_bucket(c) as usize] += 1;
        h.secondary_slot += 1;
    }
}

pub fn dominant_script_family(h: &ScriptHistogram) -> i64 {
    let (mut best, mut best_score) = (0i64, 0i64);
    for (fam, weights) in SCRIPT_FAMILY_WEIGHTS.iter().enumerate() {
        if weights.is_empty() {
            continue;
        }
        let score: i64 = weights.iter().map(|&(i, w)| w * h.primary_slot[i]).sum();
        if score > best_score {
            best = fam as i64;
            best_score = score;
        }
    }
    best
}

// ------------------------------------------------------- weighted percentile

/// `weighted_percentile` over `(value, weight)` samples (sorts them in place).
pub fn weighted_percentile(values: &mut Vec<(f64, f64)>, p: f64) -> f64 {
    if values.is_empty() || p < 0.0 || p > 100.0 {
        return f64::NAN;
    }
    if values.iter().any(|v| v.0.is_nan() || v.1.is_nan()) {
        // cmp_to_key(_percentile_sample_cmp): a < b iff cmp(a, b) < 0.
        py::sort_by_lt(values, |a, b| {
            let d = if a.0 != b.0 { a.0 - b.0 } else { a.1 - b.1 };
            d < 0.0
        });
    } else {
        // Without NaN the comparator's sign is tuple order's (a difference of
        // unequal floats has the sign of their order), a strict weak order
        // whose stable sort is unique, so std's stable sort is exact.
        values.sort_by(|a, b| py::tuple_cmp(&[a.0, a.1], &[b.0, b.1]));
    }
    let total = py::sum(values.iter().map(|v| v.1));
    let target = total * p / 100.0;
    let mut acc = 0.0f64;
    let mut prev: Option<f64> = None;
    for &(value, weight) in values.iter() {
        if acc == target {
            return match prev {
                None => value,
                Some(r) => (r + value) / 2.0,
            };
        }
        prev = Some(value);
        acc += weight;
        if acc > target {
            return value;
        }
    }
    prev.unwrap_or(f64::NAN)
}

// ---------------------------------------------------------------- page stats

#[derive(Debug, Clone)]
pub struct PageStats {
    /// Lines counted (skew <= 1).
    pub line_count: i64,
    /// Total line weight.
    pub secondary_slot: f64,
    /// Median vertical gap to the line above in the same horizontal bucket.
    pub tertiary_slot: f64,
    /// Median line width.
    pub previous_slot: f64,
    /// Median line char count.
    pub style_slot: f64,
    /// Median line coverage (area weighted).
    pub cache_slot: f64,
    /// Median line y-center.
    pub option_slot: f64,
    /// Median font size.
    pub primary_slot: f64,
    /// Average character width over spans.
    pub measure_slot: f64,
    /// Dominant font name.
    pub state_slot: String,
    /// Dominant style key.
    pub auxiliary_slot: String,
}

pub fn compute_page_stats(page: &Rect, lines: &[Line]) -> PageStats {
    let mut overlap = Vec::with_capacity(lines.len());
    let mut widths = Vec::with_capacity(lines.len());
    let mut chars_s = Vec::with_capacity(lines.len());
    let mut area_s = Vec::with_capacity(lines.len());
    let mut centers = Vec::with_capacity(lines.len());
    let mut sizes = Vec::with_capacity(lines.len());
    let mut font: IndexMap<&str, f64> = IndexMap::default();
    let mut style: IndexMap<String, f64> = IndexMap::default();
    let mut sty = String::new();
    let mut chars: i64 = 0;
    let mut width = 0.0f64;
    let mut total = 0.0f64;
    let mut valid: i64 = 0;
    let bucket_size = page.bbox_width() / 20.0;
    let mut buckets: [Option<usize>; 21] = [None; 21];

    for (li, line) in lines.iter().enumerate() {
        if line.skew_frac() > 1.0 {
            continue;
        }
        valid += 1;
        for span in &line.primary_slot {
            let w = info_weight(&span.char_stats);
            let w = w * w * span.bbox_height();
            *font.entry(&*span.font_name).or_insert(0.0) += w;
            style_key_into(span, &mut sty);
            match style.get_mut(sty.as_str()) {
                Some(v) => *v += w,
                None => {
                    style.insert(sty.clone(), w);
                }
            }
            chars += span.char_count();
            width += span.bbox_width();
        }
        let lw = info_weight(&line.char_stats);
        total += lw;
        let sample = lw * line.avg_font_size();
        sizes.push((line.avg_font_size(), sample));
        widths.push((line.bbox_width(), sample));
        chars_s.push((line.char_count() as f64, sample));
        area_s.push((line.cache_slot, line.area()));
        centers.push((line.center_y(), sample));

        let (left, right) = (line.left_edge(), line.right_edge());
        if !(left < f64::INFINITY && right > f64::NEG_INFINITY) {
            continue;
        }
        if bucket_size <= 0.0 {
            continue;
        }
        let bl: i64 = if left == f64::NEG_INFINITY { 0 } else { 0i64.max((left / bucket_size).trunc() as i64) };
        let br: i64 = if right == f64::INFINITY { 20 } else { 20i64.min((right / bucket_size).ceil() as i64) };
        let mut best_gap = f64::INFINITY;
        let mut best_prev: Option<usize> = None;
        let mut idx = bl;
        while idx < br {
            let prev = buckets[idx as usize];
            buckets[idx as usize] = Some(li);
            idx += 1;
            let Some(p) = prev else { continue };
            let gap = py::max(lines[p].bottom_edge(), line.top_edge()) - line.bottom_edge();
            if gap < best_gap {
                best_gap = gap;
                best_prev = Some(p);
            }
        }
        if best_gap < f64::INFINITY {
            if let Some(p) = best_prev {
                overlap.push((best_gap, info_weight(&lines[p].char_stats) * lw));
            }
        }
    }

    let mut dominant_font = "";
    let mut dfw = 0.0;
    for (k, &w) in &font {
        if w > dfw {
            dfw = w;
            dominant_font = k;
        }
    }
    let mut dominant_style = "";
    let mut dsw = 0.0;
    for (k, &w) in &style {
        if w > dsw {
            dsw = w;
            dominant_style = k;
        }
    }
    PageStats {
        line_count: valid,
        secondary_slot: total,
        tertiary_slot: weighted_percentile(&mut overlap, 50.0),
        previous_slot: weighted_percentile(&mut widths, 50.0),
        style_slot: weighted_percentile(&mut chars_s, 50.0),
        cache_slot: weighted_percentile(&mut area_s, 50.0),
        option_slot: weighted_percentile(&mut centers, 50.0),
        primary_slot: weighted_percentile(&mut sizes, 50.0),
        measure_slot: if chars != 0 {
            width / chars as f64
        } else if width > 0.0 {
            f64::INFINITY
        } else {
            f64::NAN
        },
        state_slot: dominant_font.to_string(),
        auxiliary_slot: dominant_style.to_string(),
    }
}

// ----------------------------------------------------------------- doc stats

#[derive(Debug, Clone)]
pub struct DocStats {
    /// Dominant script family.
    pub tertiary_slot: i64,
    /// Landscape page count.
    pub style_slot: i64,
    /// Total valid lines.
    pub cache_slot: i64,
    /// Total line weight.
    pub state_slot: f64,
    /// Largest page weight.
    pub previous_slot: f64,
    /// Median page weight.
    pub secondary_slot: f64,
    /// Median line width.
    pub option_slot: f64,
    /// 80th percentile of the page coverage medians.
    pub auxiliary_slot: f64,
    /// Median y-center.
    pub measure_slot: f64,
    /// Median body font size.
    pub primary_slot: f64,
}

/// What `compute_doc_stats` reads of a page.
pub struct StatsView<'a> {
    /// The reader's raw span texts.
    pub text: &'a [String],
    pub bounds: &'a Rect,
    pub primary_slot: &'a PageStats,
}

pub fn compute_doc_stats<'a, I: IntoIterator<Item = StatsView<'a>>>(pages: I) -> DocStats {
    let mut script = ScriptHistogram::default();
    let mut landscape = 0;
    let mut total_lines = 0;
    let mut total_weight = 0.0f64;
    let mut max_weight = 0.0f64;
    let (mut tw, mut widths, mut uppers, mut centers, mut sizes) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for p in pages {
        if script.secondary_slot < 100_000 {
            for t in p.text {
                if script.secondary_slot >= 100_000 {
                    break;
                }
                tally_scripts(&mut script, t);
            }
        }
        if p.bounds.bbox_width() > p.bounds.bbox_height() {
            landscape += 1;
        }
        let s = p.primary_slot;
        total_lines += s.line_count;
        let w = s.secondary_slot;
        total_weight += w;
        max_weight = py::max_nan(max_weight, w);
        if s.line_count <= 0 || w <= 0.0 {
            continue;
        }
        let per = py::min(100.0, w / s.line_count as f64);
        tw.push((w, per));
        widths.push((s.previous_slot, per));
        uppers.push((s.cache_slot, per));
        centers.push((s.option_slot, per));
        sizes.push((s.primary_slot, per));
    }
    DocStats {
        tertiary_slot: dominant_script_family(&script),
        style_slot: landscape,
        cache_slot: total_lines,
        state_slot: total_weight,
        previous_slot: max_weight,
        secondary_slot: weighted_percentile(&mut tw, 50.0),
        option_slot: weighted_percentile(&mut widths, 50.0),
        auxiliary_slot: weighted_percentile(&mut uppers, 80.0),
        measure_slot: weighted_percentile(&mut centers, 50.0),
        primary_slot: weighted_percentile(&mut sizes, 50.0),
    }
}

/// `column_index_of(block)`: the first line's column index.
pub fn column_index_of(b: &Block) -> i64 {
    b.primary_slot.first().map(|l| l.measure_slot).unwrap_or(-1)
}
