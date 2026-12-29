//! Initial lines and the line-merging pass (`clustering/build.py`).

use super::merge_rules::{pick_closer_neighbor, should_merge_lines, span_continues_line, ColBounds};
use crate::model::*;
use crate::py;

fn skip_mark_only(span: &Span, page_area: f64) -> bool {
    (span.char_count() - span.char_stats.primary_slot[5]) > 1 && span.area() < page_area * 1e-6
}

/// `build_initial_lines`: group spans in paint order into lines, collapsing
/// overstruck duplicates into a bold span.
pub fn build_initial_lines(spans: Vec<Span>, page_bbox: &Rect) -> Vec<Line> {
    let mut out = Vec::new();
    let mut line = Line::new();
    let mut pending: Option<Span> = None;
    let page_area = page_bbox.area();
    for span in spans {
        if span.text.is_empty() || skip_mark_only(&span, page_area) {
            continue;
        }
        if let Some(p) = pending.as_mut() {
            if p.char_count() > 0
                && p.state_slot == span.state_slot
                && same_x_extent(&*p, &span, 0.1 * p.bbox_width())
                && same_y_extent(&*p, &span, 0.1 * p.bbox_height())
            {
                p.primary_slot = true;
                continue;
            }
            let p = pending.take().unwrap();
            if !(line.primary_slot.is_empty() || span_continues_line(&line, &p)) {
                out.push(std::mem::take(&mut line));
            }
            append_span(&mut line, p);
            pending = Some(span);
        } else {
            pending = Some(span);
        }
    }
    if let Some(p) = pending {
        if !(line.primary_slot.is_empty() || span_continues_line(&line, &p)) {
            out.push(std::mem::take(&mut line));
        }
        append_span(&mut line, p);
        out.push(line);
    }
    out
}

/// `_is_label_stack`: a display-sized label stacked above the text it labels.
fn is_label_stack(a: &Line, b: &Line, body_ma: f64) -> bool {
    if body_ma <= 0.0 {
        return false;
    }
    let overlap = py::min(a.right_edge(), b.right_edge()) - py::max(a.left_edge(), b.left_edge());
    let frac = overlap / py::max(1e-6, py::min(a.bbox_width(), b.bbox_width()));
    let vo = py::min(a.top_edge(), b.top_edge()) - py::max(a.bottom_edge(), b.bottom_edge());
    let vof = vo / py::max(1e-6, py::min(a.bbox_height(), b.bbox_height()));
    if !(frac > 0.5 && vof < 0.5) {
        return false;
    }
    let (upper, lower) = if a.center_y() > b.center_y() { (a, b) } else { (b, a) };
    upper.avg_font_size() >= 2.0 * body_ma && upper.avg_font_size() >= 1.5 * lower.avg_font_size()
}

/// The sorted line index: `(reading-order key, arena id)`, keys unique.
struct Tree {
    items: Vec<([f64; 4], usize)>,
}

impl Tree {
    fn bisect_left(&self, k: &[f64; 4]) -> usize {
        py::bisect_left(self.items.len(), |i| self.items[i].0, |x| py::tuple_lt(x, k))
    }
    fn bisect_right(&self, k: &[f64; 4]) -> usize {
        py::bisect_right(self.items.len(), |i| self.items[i].0, |x| py::tuple_lt(k, x))
    }
    /// `_set_add`: drop a line whose key is already present.
    fn set_add(&mut self, k: [f64; 4], id: usize) {
        let idx = self.bisect_left(&k);
        if idx < self.items.len() && py::tuple_eq(&self.items[idx].0, &k) {
            return;
        }
        let at = self.bisect_right(&k);
        self.items.insert(at, (k, id));
    }
    fn remove(&mut self, id: usize) {
        if let Some(i) = self.items.iter().position(|e| e.1 == id) {
            self.items.remove(i);
        }
    }
}

/// `cluster_lines(container, tol, cols)`: merge nearby compatible lines.
pub fn cluster_lines(lines: &mut Vec<Line>, tol: f64, cols: &[ColBounds]) {
    py::sort_by_key_tuple(lines, left_edge_key);
    let mut sizes: Vec<f64> = lines.iter().flat_map(|l| l.primary_slot.iter()).map(|s| s.font_size).filter(|&f| f > 0.0).collect();
    py::sort_floats(&mut sizes);
    let body_ma = if sizes.is_empty() { 0.0 } else { sizes[sizes.len() / 2] };

    let mut arena: Vec<Option<Line>> = Vec::with_capacity(lines.len() * 2);
    let mut tree = Tree { items: Vec::new() };
    let mut merged: Vec<usize> = Vec::new();

    for cand in lines.drain(..) {
        if last_span(&cand).previous_slot > 1.0 {
            arena.push(Some(cand));
            merged.push(arena.len() - 1);
            continue;
        }
        let key = reading_order_key(&cand);
        let is = tree.bisect_left(&key);
        let succ = if is < tree.items.len() { Some(tree.items[is].1) } else { None };
        let ip = tree.bisect_right(&key);
        let pred = if ip > 0 { Some(tree.items[ip - 1].1) } else { None };
        let pick = pick_closer_neighbor(
            pred.map(|i| arena[i].as_ref().unwrap()),
            succ.map(|i| arena[i].as_ref().unwrap()),
            &cand,
            tol,
        );
        let Some(which) = pick else {
            arena.push(Some(cand));
            tree.set_add(key, arena.len() - 1);
            continue;
        };
        let nid = if which == 0 { pred.unwrap() } else { succ.unwrap() };
        tree.remove(nid);
        let mut neighbor = arena[nid].take().unwrap();
        let nls = last_span(&neighbor);
        let subscript = cand.primary_slot.len() == 1
            && neighbor.primary_slot.len() <= 5
            && nls.char_count() > 0
            && nls.state_slot == cand.primary_slot[0].state_slot
            && same_x_extent(nls, &cand, 0.1 * nls.bbox_width())
            && same_y_extent(nls, &cand, 0.1 * nls.bbox_height());
        if subscript {
            if (nls.left_edge() - cand.left_edge()).abs() < 0.01 && (nls.top_edge() - cand.top_edge()).abs() < 0.01 {
                let k = reading_order_key(&neighbor);
                arena[nid] = Some(neighbor);
                tree.set_add(k, nid);
                continue;
            }
            let mut new_line = Line::new();
            neighbor.primary_slot.last_mut().unwrap().primary_slot = true;
            for s in neighbor.primary_slot.drain(..) {
                append_span(&mut new_line, s);
            }
            let k = reading_order_key(&new_line);
            arena.push(Some(new_line));
            tree.set_add(k, arena.len() - 1);
        } else if should_merge_lines(&mut neighbor, &cand, cols) {
            if is_label_stack(&neighbor, &cand, body_ma) && cand.center_y() > neighbor.center_y() {
                let mut m = Line::new();
                for s in cand.primary_slot {
                    append_span(&mut m, s);
                }
                for s in neighbor.primary_slot.drain(..) {
                    append_span(&mut m, s);
                }
                let k = reading_order_key(&m);
                arena.push(Some(m));
                tree.set_add(k, arena.len() - 1);
            } else {
                for s in cand.primary_slot {
                    append_span(&mut neighbor, s);
                }
                let k = reading_order_key(&neighbor);
                arena[nid] = Some(neighbor);
                tree.set_add(k, nid);
            }
        } else {
            arena[nid] = Some(neighbor);
            merged.push(nid);
            arena.push(Some(cand));
            tree.set_add(key, arena.len() - 1);
        }
    }
    merged.extend(tree.items.iter().map(|e| e.1));
    let mut out: Vec<Line> = merged.into_iter().map(|i| arena[i].take().unwrap()).collect();
    py::sort_by_key_tuple(&mut out, reading_order_key);
    *lines = out;
}
