//! Recursive page splitting and column indexes (`columns/splitting.py`).

use super::gutters::{collect_gutter_candidates, ColumnDetectionContext, SplitCandidate, SweepEvent};
use crate::clustering::ColBounds;
use crate::model::*;
use crate::py;

fn assign_column_index(lines: &mut [Line], events: &[SweepEvent], n: i64) {
    for e in events {
        if e.is_start {
            lines[e.line].measure_slot = n;
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn recursive_split(
    ctx: &ColumnDetectionContext,
    lines: &mut [Line],
    horizontal: &[SweepEvent],
    vertical: &[SweepEvent],
    root: &Rect,
    cur: &Rect,
    depth: i64,
    offset: i64,
) -> Vec<Rect> {
    if depth >= ctx.tertiary_slot {
        assign_column_index(lines, horizontal, offset);
        return vec![*cur];
    }
    let mut cands: Vec<SplitCandidate> = Vec::new();
    if cur.bbox_height() >= ctx.measure_slot {
        collect_gutter_candidates(ctx, lines, root, cur, horizontal, 1, cur.bbox_height(), ctx.option_slot, &mut cands);
    }
    if cur.bbox_width() >= ctx.state_slot {
        collect_gutter_candidates(ctx, lines, root, cur, vertical, 0, cur.bbox_width(), ctx.auxiliary_slot, &mut cands);
    }

    if cands.is_empty() {
        if cur.bbox_width() < 0.8 * root.bbox_width() {
            assign_column_index(lines, horizontal, offset);
            return vec![*cur];
        }
        let mut key_value = 0.0f64;
        let mut active = 0i64;
        let mut measure_item = 0.0f64;
        let mut local = 0i64;
        let mut gaps: Vec<usize> = Vec::new();
        let mut i = 0usize;
        while i + 1 < horizontal.len() {
            let pos = horizontal[i].position;
            let is_start = horizontal[i].is_start;
            let l = &lines[horizontal[i].line];
            if pos > root.left + root.bbox_width() * 5.0 / 6.0 {
                break;
            }
            if is_start {
                active += 1;
                key_value += info_weight(&l.char_stats);
            } else {
                active -= 1;
                key_value -= info_weight(&l.char_stats);
            }
            local = local.max(active);
            measure_item = py::max(measure_item, key_value);
            if is_start || active > 2 || pos < root.left + root.bbox_width() / 6.0 {
                i += 1;
                continue;
            }
            let prev = gaps.last().copied();
            if prev.is_some() && pos < horizontal[prev.unwrap()].position + root.bbox_width() / 10.0 {
                *gaps.last_mut().unwrap() = i;
            } else if local >= 8 && measure_item >= 100.0 {
                gaps.push(i);
            }
            local = 0;
            measure_item = 0.0;
            i += 1;
        }
        if gaps.is_empty() || gaps.len() > 2 || local < 4 || measure_item < 50.0 {
            assign_column_index(lines, horizontal, offset);
            return vec![*cur];
        }
        let mut out = Vec::new();
        let mut cursor = 0usize;
        for k in 0..=gaps.len() {
            let pos = if k < gaps.len() { gaps[k] } else { horizontal.len() };
            for e in &horizontal[cursor.min(pos)..pos] {
                if e.is_start {
                    lines[e.line].measure_slot = offset + out.len() as i64;
                }
            }
            let end = if pos < horizontal.len() { horizontal[pos].position } else { cur.right_edge() };
            out.push(Rect::new(horizontal[cursor].position, end, cur.top, cur.bottom_edge()));
            cursor = pos + 1;
        }
        return out;
    }

    let mut best = cands[0];
    for c in &cands[1..] {
        if best.score < c.score {
            best = *c;
        }
    }

    if best.direction == 0 {
        let (mut ul, mut ur) = (f64::INFINITY, f64::NEG_INFINITY);
        let (mut ll, mut lr) = (f64::INFINITY, f64::NEG_INFINITY);
        let mut uh = Vec::new();
        let mut lh = Vec::new();
        for e in horizontal {
            let l = &lines[e.line];
            if l.top_edge() > best.start {
                uh.push(*e);
                ul = py::min(ul, l.left_edge());
                ur = py::max(ur, l.right_edge());
            } else if l.bottom_edge() < best.end {
                lh.push(*e);
                ll = py::min(ll, l.left_edge());
                lr = py::max(lr, l.right_edge());
            }
        }
        let mut uv = Vec::new();
        let mut lv = Vec::new();
        for e in vertical {
            if e.position > best.start {
                uv.push(*e);
            } else if e.position < best.end {
                lv.push(*e);
            }
        }
        let mut upper = recursive_split(ctx, lines, &uh, &uv, root, &Rect::new(ul, ur, cur.top, best.end), depth + 1, offset);
        let lower = recursive_split(ctx, lines, &lh, &lv, root, &Rect::new(ll, lr, best.start, cur.bottom_edge()), depth + 1, offset + upper.len() as i64);
        upper.extend(lower);
        return upper;
    }

    let (mut lt, mut lb) = (f64::NEG_INFINITY, f64::INFINITY);
    let (mut rt, mut rb) = (f64::NEG_INFINITY, f64::INFINITY);
    let mut le = Vec::new();
    let mut re = Vec::new();
    let mut lvv = Vec::new();
    let mut rvv = Vec::new();
    for e in horizontal {
        if e.position < best.end {
            le.push(*e);
        } else if e.position > best.start {
            re.push(*e);
        }
    }
    for e in vertical {
        let l = &lines[e.line];
        if l.left_edge() < best.end {
            lvv.push(*e);
            lt = py::max(lt, l.top_edge());
            lb = py::min(lb, l.bottom_edge());
        } else if l.right_edge() > best.start {
            rvv.push(*e);
            rt = py::max(rt, l.top_edge());
            rb = py::min(rb, l.bottom_edge());
        }
    }
    let mut left = recursive_split(ctx, lines, &le, &lvv, root, &Rect::new(cur.left, best.start, lt, lb), depth + 1, offset);
    let right = recursive_split(ctx, lines, &re, &rvv, root, &Rect::new(best.end, cur.right_edge(), rt, rb), depth + 1, offset + left.len() as i64);
    left.extend(right);
    left
}

/// `detect_columns`: column rectangles; sets each line's column index.
pub fn detect_columns(ctx: &ColumnDetectionContext, lines: &mut [Line]) -> Vec<Rect> {
    let mut h = Vec::new();
    let mut v = Vec::new();
    let mut bbox = EMPTY_RECT;
    for (i, l) in lines.iter().enumerate() {
        if l.bbox_width() <= 0.0 || l.bbox_height() <= 0.0 {
            continue;
        }
        bbox = rect_union(&bbox, &l.secondary_slot);
        h.push(SweepEvent { line: i, position: l.left_edge(), is_start: true });
        h.push(SweepEvent { line: i, position: l.right_edge(), is_start: false });
        v.push(SweepEvent { line: i, position: l.bottom_edge(), is_start: true });
        v.push(SweepEvent { line: i, position: l.top_edge(), is_start: false });
    }
    py::sort_by_key_tuple(&mut h, |e| [e.position, if e.is_start { 0.0 } else { 1.0 }, lines[e.line].bbox_width()]);
    py::sort_by_key_tuple(&mut v, |e| [e.position, if e.is_start { 0.0 } else { 1.0 }, lines[e.line].bbox_height()]);
    recursive_split(ctx, lines, &h, &v, &bbox, &bbox, 0, 0)
}

pub fn columns_to_x_bounds(cols: &[Rect]) -> Vec<ColBounds> {
    cols.iter().map(|c| ColBounds { left: c.left, right: c.right }).collect()
}
