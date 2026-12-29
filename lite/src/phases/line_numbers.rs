//! Line-number column detection and stripping (`phases/line_numbers.py`).

use crate::model::*;
use crate::py;

/// Candidate column of line numbers.
pub struct LineNumberCluster {
    /// Indices of the member lines.
    pub lines: Vec<usize>,
    pub left: f64,
    /// Average char width of the first line.
    pub secondary_slot: f64,
    /// The last number in the sequence.
    pub primary_slot: f64,
    pub is_valid_sequence: bool,
}

fn init_cluster(lines: &[Line], i: usize) -> LineNumberCluster {
    let line = &lines[i];
    let n = to_number(&line.primary_slot[0].state_slot);
    let valid = n > 0.0 && n < 1e4 && !n.is_nan() && n == n.floor();
    LineNumberCluster { lines: vec![i], left: line.left_edge(), secondary_slot: avg_char_width_line(line), primary_slot: n, is_valid_sequence: valid }
}

/// 0: the left neighbour, 1: the right one.
fn nearest(c: &LineNumberCluster, left: Option<&LineNumberCluster>, right: Option<&LineNumberCluster>) -> Option<u8> {
    let d = left.map(|o| c.left - o.left).unwrap_or(f64::INFINITY);
    let cd = right.map(|o| o.left - c.left).unwrap_or(f64::INFINITY);
    let tol = 2.0 * c.secondary_slot;
    if d > tol && cd > tol {
        return None;
    }
    if d < cd {
        left.map(|_| 0)
    } else {
        right.map(|_| 1)
    }
}

fn validate(rect: &Rect, lines: &[Line], c: &LineNumberCluster) -> bool {
    if c.lines.len() < 5 {
        return false;
    }
    let near_edge = c.left < 0.05 * rect.bbox_width();
    let mut empty = 0usize;
    let mut flag = false;
    let (mut top, mut bot) = (f64::NEG_INFINITY, f64::INFINITY);
    let (mut min_gap, mut max_gap) = (f64::INFINITY, f64::NEG_INFINITY);
    let mut prev: Option<&Line> = None;
    for &i in &c.lines {
        let l = &lines[i];
        if l.char_count() - l.char_stats.primary_slot[1] <= 0 {
            empty += 1;
        }
        if let Some(f) = l.first_letter_span() {
            if f.char_stats.secondary_slot == 3 {
                flag = true;
            }
        }
        top = py::max(top, l.top_edge());
        bot = py::min(bot, l.bottom_edge());
        if let Some(p) = prev {
            let g = p.bottom_edge() - l.bottom_edge();
            min_gap = py::min(min_gap, g);
            max_gap = py::max(max_gap, g);
        }
        prev = Some(l);
    }
    let ratio = if min_gap != 0.0 {
        max_gap / min_gap
    } else if max_gap != 0.0 {
        f64::INFINITY.copysign(max_gap)
    } else {
        f64::NAN
    };
    if !near_edge && (empty as f64) < c.lines.len() as f64 / 2.0 && (!flag || ratio > 1.3) {
        return false;
    }
    let (mut total, mut covered) = (0.0f64, 0.0f64);
    for l in lines {
        let w = info_weight(&l.char_stats);
        total += w;
        if l.bottom_edge() < top && l.top_edge() > bot {
            covered += w;
        }
    }
    covered >= 0.8 * total
}

/// `strip_line_numbers`: drop a detected line-number column's spans.
pub fn strip_line_numbers(rect: &Rect, lines: Vec<Line>) -> Vec<Line> {
    // Sorted by `left`, equal keys kept in insertion order.
    let mut tree: Vec<LineNumberCluster> = Vec::new();
    for i in 0..lines.len() {
        let line = &lines[i];
        if line.primary_slot.is_empty() || line.primary_slot[0].state_slot.is_empty() {
            continue;
        }
        if line.left_edge() > 0.15 * rect.bbox_width() {
            continue;
        }
        let c = init_cluster(&lines, i);
        if !c.is_valid_sequence {
            continue;
        }
        let is = py::bisect_left(tree.len(), |k| tree[k].left, |x| *x < c.left);
        let ip = py::bisect_right(tree.len(), |k| tree[k].left, |x| c.left < *x);
        let succ = if is < tree.len() { Some(is) } else { None };
        let pred = if ip > 0 { Some(ip - 1) } else { None };
        match nearest(&c, pred.map(|k| &tree[k]), succ.map(|k| &tree[k])) {
            Some(which) => {
                let m = &mut tree[if which == 0 { pred.unwrap() } else { succ.unwrap() }];
                if m.is_valid_sequence {
                    m.is_valid_sequence = c.primary_slot == m.primary_slot + 1.0;
                }
                m.lines.push(i);
                m.primary_slot = c.primary_slot;
            }
            None => tree.insert(ip, c),
        }
    }
    let mut best: Option<&LineNumberCluster> = None;
    for c in &tree {
        if c.is_valid_sequence && (best.is_none() || c.lines.len() > best.unwrap().lines.len()) {
            best = Some(c);
        }
    }
    let Some(best) = best else { return lines };
    if !validate(rect, &lines, best) {
        return lines;
    }
    let mut affected = vec![false; lines.len()];
    for &i in &best.lines {
        affected[i] = true;
    }
    let mut out = Vec::with_capacity(lines.len());
    for (i, src) in lines.into_iter().enumerate() {
        if !affected[i] {
            out.push(src);
            continue;
        }
        let col = src.measure_slot;
        let mut nl = Line::new();
        for s in src.primary_slot.into_iter().skip(1) {
            append_span(&mut nl, s);
        }
        if nl.char_count() <= 0 {
            continue;
        }
        nl.measure_slot = col;
        out.push(nl);
    }
    out
}
