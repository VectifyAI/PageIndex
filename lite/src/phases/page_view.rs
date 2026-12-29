//! The per-page pipeline and reading order (`phases/page_view.py`).

use std::collections::BTreeSet;

use super::line_numbers::strip_line_numbers;
use crate::clustering::{build_initial_lines, cluster_lines};
use crate::columns::{columns_to_x_bounds, detect_columns, ColumnDetectionContext};
use crate::model::*;
use crate::py;
use crate::stats::{column_index_of, compute_page_stats, PageStats};

/// A page line: owned until block clustering moves it into a block, then a
/// reference to where it lives; lines no block kept stay owned.
#[derive(Debug, Clone)]
pub enum PageLine {
    Owned(Line),
    /// `(index into output_slot, index into the block's lines)`.
    InBlock(usize, usize),
}

/// Per-page state carried through the passes.
#[derive(Debug, Clone)]
pub struct PageView {
    /// The page box, displayed (post-/Rotate) size, origin 0.
    pub bounds: Rect,
    /// The blocks, in clustering order; `Block::orig_index` is the position here.
    pub output_slot: Vec<Block>,
    /// Reading order: indices into `output_slot`.
    pub secondary_slot: Vec<usize>,
    /// A labeled section appears on the page.
    pub measure_slot: bool,
    /// 1-based page number.
    pub page_index: i64,
    /// Page statistics.
    pub primary_slot: Option<PageStats>,
    /// Column rectangles.
    pub tertiary_slot: Vec<Rect>,
    /// Lines in reading order after line clustering.
    pub lines: Vec<PageLine>,
    /// The reader's raw span texts (Python keeps the spans; statistics read only text).
    pub text: Vec<String>,
    pub previous_slot: f64,
    /// References page.
    pub auxiliary_slot: bool,
    /// Has substantive body.
    pub state_slot: bool,
    /// Body style hashes.
    pub style_slot: BTreeSet<String>,
    /// Unrotated view box.
    pub viewport_box: Option<[f64; 4]>,
    pub rot: i64,
}

impl PageView {
    pub fn new(page_num: i64, bbox: Rect) -> PageView {
        PageView {
            bounds: bbox,
            output_slot: Vec::new(),
            secondary_slot: Vec::new(),
            measure_slot: false,
            page_index: page_num,
            primary_slot: None,
            tertiary_slot: Vec::new(),
            lines: Vec::new(),
            text: Vec::new(),
            previous_slot: 0.0,
            auxiliary_slot: false,
            state_slot: false,
            style_slot: BTreeSet::new(),
            viewport_box: None,
            rot: 0,
        }
    }

    /// The page's line, wherever it lives.
    pub fn line(&self, i: usize) -> &Line {
        match &self.lines[i] {
            PageLine::Owned(l) => l,
            PageLine::InBlock(b, li) => &self.output_slot[*b].primary_slot[*li],
        }
    }
}

/// `process_page`.
pub fn process_page(spans: Vec<Span>, page_num: i64, bbox: Rect) -> PageView {
    let mut page = PageView::new(page_num, bbox);
    page.text = spans.iter().map(|s| s.text.clone()).collect();
    let mut lines = build_initial_lines(spans, &bbox);
    cluster_lines(&mut lines, 0.75, &[]);
    let stats = compute_page_stats(&bbox, &lines);
    let cols = {
        let ctx = ColumnDetectionContext::new(&bbox, &stats, lines.len());
        detect_columns(&ctx, &mut lines)
    };
    page.primary_slot = Some(stats);
    let xb = columns_to_x_bounds(&cols);
    page.tertiary_slot = cols;
    cluster_lines(&mut lines, 0.5, &xb);
    let lines = strip_line_numbers(&bbox, lines);
    page.primary_slot = Some(compute_page_stats(&bbox, &lines));
    page.lines = lines.into_iter().map(PageLine::Owned).collect();
    page
}

/// `assign_reading_order(page, blocks)`.
pub fn assign_reading_order(page: &mut PageView, mut blocks: Vec<Block>) {
    for (i, b) in blocks.iter_mut().enumerate() {
        b.orig_index = i as i64;
    }
    let mut order: Vec<usize> = (0..blocks.len()).collect();
    py::sort_by_key_tuple(&mut order, |&i| {
        let b = &blocks[i];
        [column_index_of(b) as f64, -b.top_edge(), -b.bottom_edge(), b.left_edge(), b.right_edge()]
    });
    for idx in 0..order.len() {
        let ci = order[idx];
        blocks[ci].reading_order_index = idx as i64;
        let ri = order.get(idx + 1).copied();
        let c = &blocks[ci];
        let iso = if c.alignment_slot && x_centers_close(&page.bounds, c) {
            match ri {
                None => true,
                Some(r) => {
                    let r = &blocks[r];
                    r.top_edge() > c.bottom_edge() || (!left_aligned(c, r, 1.0) && !right_aligned(c, r, 1.0))
                }
            }
        } else {
            match ri {
                Some(r) if c.alignment_slot => {
                    let r = &blocks[r];
                    !left_aligned(c, r, 1.0)
                        && !right_aligned(c, r, 1.0)
                        && center_aligned(c, r, c.bbox_width() / 10.0)
                        && x_centers_close(&page.bounds, r)
                }
                _ => false,
            }
        };
        blocks[ci].isolated_centered = iso;
    }
    page.output_slot = blocks;
    page.secondary_slot = order;
}
