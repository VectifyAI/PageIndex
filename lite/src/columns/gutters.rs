//! Gutter candidates and their scores (`columns/gutters.py`).

use crate::clustering::merge_rules::trailing_dot_leader;
use crate::model::*;
use crate::py::{self, max_nan};
use crate::stats::PageStats;

/// A line's edge on a sweep: `is_start` when the line enters.
#[derive(Debug, Clone, Copy)]
pub struct SweepEvent {
    /// Index into the page's lines.
    pub line: usize,
    pub position: f64,
    pub is_start: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct SplitCandidate {
    pub start: f64,
    pub end: f64,
    /// 0: a vertical sweep (row break), 1: horizontal (column break).
    pub direction: i32,
    pub score: f64,
}

/// Thresholds from the page geometry and statistics.
pub struct ColumnDetectionContext<'a> {
    /// The page statistics.
    pub secondary_slot: &'a PageStats,
    /// Maximum recursion depth: floor(2 log2(lines)).
    pub tertiary_slot: i64,
    /// Minimum sub-rect width for a vertical sweep: page width / 6.
    pub state_slot: f64,
    /// Minimum row gap.
    pub auxiliary_slot: f64,
    /// Minimum column gutter: average char width.
    pub option_slot: f64,
    /// Minimum sub-rect height for a horizontal sweep: 1.5 x median font size.
    pub measure_slot: f64,
}

impl<'a> ColumnDetectionContext<'a> {
    pub fn new(page: &Rect, stats: &'a PageStats, n_lines: usize) -> Self {
        ColumnDetectionContext {
            secondary_slot: stats,
            tertiary_slot: if n_lines > 0 { (2.0 * (n_lines as f64).log2()).floor() as i64 } else { 0 },
            state_slot: page.bbox_width() / 6.0,
            auxiliary_slot: max_nan(
                0.5 * stats.primary_slot,
                py::min_nan(1.1 * (stats.tertiary_slot - stats.primary_slot), 3.0 * stats.primary_slot),
            ),
            option_slot: stats.measure_slot,
            measure_slot: 1.5 * stats.primary_slot,
        }
    }
}

pub fn dot_leader(text: &str) -> bool {
    trailing_dot_leader(text, 5)
}

#[allow(clippy::too_many_arguments)]
pub fn collect_gutter_candidates(
    ctx: &ColumnDetectionContext,
    lines: &mut [Line],
    root: &Rect,
    cur: &Rect,
    events: &[SweepEvent],
    direction: i32,
    extent: f64,
    min_gap: f64,
    out: &mut Vec<SplitCandidate>,
) {
    let mut active = 0i64;
    for i in 0..events.len().saturating_sub(1) {
        if events[i].is_start {
            active += 1;
        } else {
            active -= 1;
        }
        if active > 0 {
            continue;
        }
        if let Some(score) = score_gutter_gap(ctx, lines, root, cur, events, direction, extent, min_gap, i) {
            out.push(SplitCandidate { start: events[i].position, end: events[i + 1].position, direction, score });
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn score_gutter_gap(
    ctx: &ColumnDetectionContext,
    lines: &mut [Line],
    root: &Rect,
    cur: &Rect,
    ev: &[SweepEvent],
    dir: i32,
    extent: f64,
    min_gap: f64,
    at: usize,
) -> Option<f64> {
    let key_value = ev[at].position;
    let score_value = ev[at + 1].position;
    let gap = score_value - key_value;
    if gap < min_gap {
        return None;
    }
    // Backward pass: lines closing before the gap.
    let mut measure_item = 0i64;
    let mut preceding_max_width = 0.0f64;
    let mut secondary_item = 0.0f64;
    let mut reference_item = 0.0f64;
    let mut distance_accumulator = 0.0f64;
    let mut width_value = 0.0f64;
    let mut wide_accumulator = 0.0f64;
    let mut min_edge = f64::INFINITY;
    let mut preceding_max_trailing = f64::NEG_INFINITY;
    let mut min_edge_position = f64::INFINITY;
    let mut max_edge = f64::NEG_INFINITY;
    let mut event_count = 0i64;
    let mut lower_accumulator = f64::INFINITY;
    let (mut candidate_item, mut group_value, mut max_char_count, mut state_item) = (0i64, 0i64, 0i64, 0i64);
    let mut s = at as i64;
    while s >= 0 {
        let e = ev[s as usize];
        if e.position < key_value - gap {
            break;
        }
        if e.is_start {
            s -= 1;
            continue;
        }
        let l = &mut lines[e.line];
        measure_item += 1;
        preceding_max_width = py::max(preceding_max_width, l.bbox_width());
        let (lead, trail) = if dir == 1 { (l.bottom_edge(), l.top_edge()) } else { (l.left_edge(), l.right_edge()) };
        min_edge = py::min(min_edge, lead);
        preceding_max_trailing = py::max(preceding_max_trailing, trail);
        let w = info_weight(&l.char_stats);
        secondary_item += w;
        if l.avg_font_size() > reference_item {
            reference_item = l.avg_font_size();
            distance_accumulator = w;
        } else if l.avg_font_size() == reference_item {
            distance_accumulator += w;
        }
        if key_value - e.position < 1.0 {
            width_value += 1.0;
            wide_accumulator = py::max(wide_accumulator, l.bbox_width());
            min_edge_position = py::min(min_edge_position, lead);
            max_edge = py::max(max_edge, trail);
        }
        if numbering_kind(l) == 1 {
            event_count += 1;
            if numbering_value(l) == 1.0 {
                lower_accumulator = py::min(lower_accumulator, l.left_edge());
            }
        }
        if dir == 1 {
            if l.char_count() <= 5 && numbering_kind(l) != 0 {
                candidate_item += 1;
            }
            if l.char_count() <= 10 {
                let first_upper = l.char_stats.secondary_slot == 2;
                let t = text_of_line(l);
                if (t.starts_with('[') && t.ends_with(']')) || (first_upper && t.ends_with('.')) {
                    group_value += 1;
                }
            }
            if dot_leader(text_of_line(l)) {
                state_item += 1;
            }
        }
        max_char_count = max_char_count.max(l.char_count());
        s -= 1;
    }
    let mi = measure_item as f64;
    if candidate_item >= measure_item
        || candidate_item as f64 >= py::max(2.0, mi / 2.0)
        || group_value >= measure_item
        || state_item as f64 >= py::max(2.0, mi / 2.0)
        || (dir == 1 && max_char_count <= 1)
    {
        return None;
    }

    // Forward pass: lines opening after the gap.
    let mut next_gap = 0.0f64;
    let mut following_line_count = 0i64;
    let mut other_gap = f64::INFINITY;
    let mut following_max_trailing = f64::NEG_INFINITY;
    let mut page_gap = 0.0f64;
    let mut following_max_font_size = 0.0f64;
    let mut after = 0.0f64;
    let mut quantity = 0.0f64;
    let mut numbering_score = 0.0f64;
    let mut following_numbering_count = 0i64;
    let mut following_edge_max_width = 0.0f64;
    let mut right_gap = 0.0f64;
    let mut c = at + 1;
    while c < ev.len() {
        let e = ev[c];
        if e.position > score_value + gap {
            break;
        }
        if !e.is_start {
            c += 1;
            continue;
        }
        let l = &mut lines[e.line];
        following_line_count += 1;
        next_gap = py::max(next_gap, l.bbox_width());
        let (lead, trail) = if dir == 1 { (l.bottom_edge(), l.top_edge()) } else { (l.left_edge(), l.right_edge()) };
        other_gap = py::min(other_gap, lead);
        following_max_trailing = py::max(following_max_trailing, trail);
        let w = info_weight(&l.char_stats);
        after += w;
        if l.avg_font_size() > following_max_font_size {
            following_max_font_size = l.avg_font_size();
            page_gap = w;
        } else if l.avg_font_size() == following_max_font_size {
            page_gap += w;
        }
        if e.position - score_value < 1.0 {
            quantity += 1.0;
            following_edge_max_width = py::max(following_edge_max_width, l.bbox_width());
        }
        if numbering_kind(l) == 1 {
            following_numbering_count += 1;
            numbering_score = max_nan(numbering_score, numbering_value(l));
            right_gap = max_nan(right_gap, l.top_edge());
        }
        c += 1;
    }
    if measure_item <= 0 || following_line_count <= 0 {
        return None;
    }

    let root_width = root.bbox_width();
    let height = root.bbox_height();
    let root_center_x = root.center_x();
    let body = ctx.secondary_slot.primary_slot;

    if dir == 1 {
        if width_value <= 1.0
            && quantity <= 1.0
            && !(cur.top_edge() < root.bottom_edge() + 0.3 * height && lower_accumulator < f64::INFINITY && numbering_score <= 4.0)
        {
            return None;
        }
        if (secondary_item <= 100.0 && after <= 100.0)
            && (key_value < root.left + 0.2 * root_width || score_value > root.left + 0.8 * root_width)
        {
            return None;
        }
    }

    let mid = (reference_item + following_max_font_size) / 2.0;
    if dir == 0
        && distance_accumulator >= 0.8 * secondary_item
        && page_gap >= 0.8 * after
        && (((reference_item - following_max_font_size).abs() < 0.1
            && reference_item >= body + 0.5
            && following_max_font_size >= body + 0.5
            && gap < py::max(1.3 * mid, min_gap * 2.0))
            || (reference_item >= body + 2.0 && following_max_font_size >= body + 2.0 && gap < py::max(1.5 * mid, min_gap * 3.0)))
    {
        return None;
    }

    let mut lv = extent * extent * gap;
    if dir == 1 {
        lv *= py::min(width_value, quantity);
        if secondary_item <= 50.0 && measure_item <= 1 {
            lv /= 100.0;
        }
        let ch = cur.bbox_height();
        let threshold = cur.top_edge() - 0.2 * ch;
        if following_numbering_count >= 3 && numbering_score >= 6.0 && right_gap < threshold {
            let denom = numbering_score - following_numbering_count as f64;
            let inv = if denom != 0.0 { 1.0 / denom } else { f64::INFINITY };
            let mut factor = py::max(0.3, py::min(1.0, inv));
            factor *= factor;
            lv *= factor;
        } else if ch > height / 2.0 {
            let mut factor = ch / height;
            factor *= factor;
            lv *= 1.0 + factor;
        }
        lv *= py::max(1.0, 2.0 - (root_center_x - (key_value + score_value) / 2.0).abs() / root_width * 10.0);
    }
    if dir == 0 {
        let cw = cur.bbox_width();
        lv *= py::max(wide_accumulator, following_edge_max_width) / cw * (py::max(preceding_max_width, next_gap) / cw);
        let min_value = py::min(min_edge, other_gap);
        let max_value = py::max(preceding_max_trailing, following_max_trailing);
        if min_value < root_center_x && max_value > root_center_x {
            let l = root_center_x - min_value;
            let v = max_value - root_center_x;
            lv *= 1.0 + py::min(l, v) / py::max(l, v);
        }
        let edge_top = root.primary_slot + 0.2 * height;
        let edge_bot = root.primary_slot + 0.8 * height;
        if key_value < edge_top || score_value > edge_bot {
            lv *= 4.0;
            if (key_value < edge_top && event_count >= 1 && wide_accumulator < root_width / 4.0)
                || (score_value > edge_bot && following_numbering_count >= 1 && following_edge_max_width < root_width / 4.0)
            {
                lv *= 9.0;
            }
        }
        if 2.0 * width_value >= at as f64 && reference_item > following_max_font_size + 0.5 {
            lv *= 100.0;
        }
        if lower_accumulator < f64::INFINITY {
            if lower_accumulator < root_center_x {
                lv *= 100.0;
            }
        } else if event_count >= 2 || following_numbering_count >= 2 {
            lv /= 4.0;
        }
        let size = py::max(reference_item, following_max_font_size);
        if extent >= 0.99 * root_width
            && min_edge_position < root_center_x
            && max_edge > root_center_x
            && reference_item >= following_max_font_size + 0.5
            && gap > size
        {
            lv *= gap / size;
        }
    }
    if secondary_item < 1.0 || after < 1.0 {
        lv *= 10.0;
    }
    Some(max_nan(0.0, lv))
}
