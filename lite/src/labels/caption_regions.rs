//! Caption detection and caption-region growth (`caption_regions.py`).

use crate::hash::{HashMap, HashSet};

use crate::hash::IndexMap;

use super::caption_text::*;
use crate::classification::{chart_keywords_trie, figure_keywords_trie, table_keywords_trie, tokens_of, DocumentState};
use crate::model::*;
use crate::outline_assembly::{At, Toks};
use crate::py;
use crate::stats::column_index_of;
use crate::tokens::{trie_prefix_match, TokenView};
use crate::unicode::py_len;

/// `CaptionEntry`.
#[derive(Debug, Clone)]
pub struct CaptionEntry {
    /// The label ("F3", "T", ...).
    pub primary_slot: String,
    pub r#type: i64,
    pub page_index: i64,
    /// The caption block.
    pub group_slot: At,
    /// The tokens after the keyword and number.
    pub secondary_slot: Toks,
}

/// `CaptionContext`.
#[derive(Debug, Default)]
pub struct CaptionContext {
    pub auxiliary_slot: Vec<CaptionEntry>,
    /// Some entry carries a structural number.
    pub state_slot: bool,
    /// Page index -> reading positions of its caption blocks.
    pub tertiary_slot: HashMap<i64, HashSet<i64>>,
    /// Reading positions of blocks claimed on the current page.
    pub secondary_slot: HashSet<i64>,
}

/// `CaptionedRegion`.
#[derive(Debug, Clone)]
pub struct CaptionedRegion {
    pub secondary_slot: Rect,
    pub page: usize,
    /// The caption block.
    pub primary_slot: At,
    /// Body blocks (positions in the page's `output_slot`).
    pub output_slot: Vec<usize>,
    /// The block after the region.
    pub state_slot: Option<usize>,
    pub alignment_slot: bool,
    pub r#type: i64,
    pub score: f64,
}

impl Bounded for CaptionedRegion {
    fn rect(&self) -> &Rect {
        &self.secondary_slot
    }
}

impl CaptionedRegion {
    fn new(doc: &DocumentState, page: usize, head: At, bbox: Rect, blocks: Vec<usize>, next: Option<usize>, flag: bool) -> CaptionedRegion {
        let p = &doc.primary_slot[page];
        let mut r = CaptionedRegion {
            secondary_slot: bbox,
            page,
            primary_slot: head,
            output_slot: blocks,
            state_slot: next,
            alignment_slot: flag,
            r#type: doc.block(head).marker_slot,
            score: 0.0,
        };
        let pa = p.bounds.area();
        let mut area_pct = if pa > 0.0 { 100.0 * r.area() / pa } else { 0.0 };
        r.score = if area_pct <= 0.0 {
            0.0
        } else {
            if let Some(n) = r.state_slot.map(|i| &p.output_slot[i]) {
                if n.top_edge() < r.top_edge() && n.right_edge() > r.left_edge() && r.alignment_slot {
                    area_pct /= 5.0;
                }
            }
            if r.r#type == 4 {
                let mut inner = 0.0;
                for &bi in &r.output_slot {
                    let b = &p.output_slot[bi];
                    if b.skew_frac() > 1.0 {
                        continue;
                    }
                    inner += b.area();
                }
                if r.area() > 0.0 {
                    area_pct * py::max(0.1, 1.0 - inner / r.area())
                } else {
                    0.0
                }
            } else {
                let mut count = 1.0;
                for &bi in &r.output_slot {
                    for l in &p.output_slot[bi].primary_slot {
                        for s in &l.primary_slot {
                            count += s.char_count() as f64;
                        }
                    }
                }
                count * area_pct
            }
        };
        r
    }
}

/// `dedupe_caption_entries`: the best entry per label, in page order.
pub fn dedupe_caption_entries(doc: &DocumentState, ctx: &CaptionContext) -> Vec<CaptionEntry> {
    if !ctx.state_slot {
        return ctx.auxiliary_slot.clone();
    }
    let mut by_label: IndexMap<String, &CaptionEntry> = IndexMap::default();
    for c in &ctx.auxiliary_slot {
        if py_len(&c.primary_slot) <= 1 {
            continue;
        }
        let better = match by_label.get(&c.primary_slot) {
            None => true,
            Some(e) => caption_outranks(doc, c, e),
        };
        if better {
            by_label.insert(c.primary_slot.clone(), c);
        }
    }
    let mut out: Vec<CaptionEntry> = by_label.into_values().cloned().collect();
    py::sort_by_key_tuple(&mut out, |c| [c.page_index as f64, doc.block(c.group_slot).reading_order_index as f64]);
    out
}

fn extend_top_to(r: Rect, v: f64) -> Rect {
    Rect::new(r.left, r.right, py::max_nan(r.top, v), r.primary_slot)
}

fn extend_bottom_to(r: Rect, v: f64) -> Rect {
    Rect::new(r.left, r.right, r.top, py::min_nan(r.primary_slot, v))
}

/// `extend_caption_region`: grow a region from the caption, backward or forward.
pub fn extend_caption_region(
    doc: &DocumentState,
    ctx: &CaptionContext,
    entry: &CaptionEntry,
    prior: &[CaptionedRegion],
    page_set: Option<&HashSet<i64>>,
    direction: i64,
) -> Option<CaptionedRegion> {
    let pp = (entry.page_index - 1) as usize;
    let page = &doc.primary_slot[pp];
    let blocks = &page.output_slot;
    let oi = entry.group_slot.1;
    let origin = &blocks[oi];
    let anchor = if direction > 0 { origin.bottom_edge() } else { origin.top_edge() };
    let mut bbox = Rect::new(origin.left_edge(), origin.right_edge(), anchor, anchor);
    let mut body: Vec<usize> = Vec::new();
    let sorted = &page.secondary_slot;
    let n = sorted.len() as i64;
    let mut index = origin.reading_order_index + direction;
    let mut previous = oi;
    let cols = &page.tertiary_slot;
    let col_at = |i: i64| if 0 <= i && (i as usize) < cols.len() { Some(&cols[i as usize]) } else { None };
    let st = page.primary_slot.as_ref().unwrap();
    let origin_col = column_index_of(origin);
    while 0 <= index && index < n {
        let ci = sorted[index as usize];
        let caption = &blocks[ci];
        let cc = column_index_of(caption);
        if cc < 0 {
            break;
        }
        if direction < 0 && cc < origin_col && caption.bottom_edge() < anchor {
            let mut k = cc - 1;
            let mut cr = col_at(k);
            while let Some(c) = cr {
                if !(c.bottom_edge() < bbox.top_edge() || c.right_edge() < bbox.left_edge() || c.left_edge() > bbox.right_edge()) {
                    break;
                }
                k -= 1;
                cr = col_at(k);
            }
            bbox = extend_top_to(bbox, cr.map_or(page.bounds.top_edge(), |c| c.bottom_edge()));
            break;
        }
        if direction > 0 && cc > origin_col && caption.top_edge() > anchor {
            let mut k = cc + 1;
            let mut cr = col_at(k);
            while let Some(c) = cr {
                if !(c.top_edge() > bbox.bottom_edge() || c.right_edge() < bbox.left_edge() || c.left_edge() > bbox.right_edge()) {
                    break;
                }
                k += 1;
                cr = col_at(k);
            }
            bbox = extend_bottom_to(bbox, cr.map_or(page.bounds.bottom_edge(), |c| c.top_edge()));
            break;
        }
        bbox = if direction < 0 { extend_top_to(bbox, caption.bottom_edge()) } else { extend_bottom_to(bbox, caption.top_edge()) };
        if caption.r#type != 0 || ctx.secondary_slot.contains(&caption.reading_order_index) {
            break;
        }
        if page_set.map_or(false, |s| s.contains(&index)) {
            break;
        }
        let size = py::min(doc.secondary_slot.primary_slot, origin.avg_font_size());
        if caption.is_body_paragraph && caption.avg_font_size() > py::min(0.9 * size, size - 1.5) {
            break;
        }
        let next_block = if index + 1 < n { Some(&blocks[sorted[(index + 1) as usize]]) } else { None };
        let prev = &blocks[previous];
        let gap = if direction > 0 { prev.bottom_edge() - caption.top_edge() } else { 0.0 };
        let line_gap = st.tertiary_slot - st.primary_slot;
        if direction > 0 {
            if let Some(nb) = next_block {
                if caption.line_count() <= 4
                    && caption.char_stats.secondary_slot != 3
                    && gap > line_gap
                    && (previous == oi || gap > py::min(3.0 * line_gap, caption.bottom_edge() - nb.top_edge()))
                {
                    let next_item = if index + 2 < n { Some(&blocks[sorted[(index + 2) as usize]]) } else { None };
                    if heading_score(caption) >= heading_score(prev) + 0.5 && (nb.is_body_paragraph || next_item.map_or(false, |x| x.is_body_paragraph)) {
                        break;
                    }
                    let lt = numbering_text(caption.line());
                    if !lt.is_empty()
                        && caption.char_stats.secondary_slot == 2
                        && heading_score(caption) >= size
                        && gap > 2.0 * caption.avg_font_size()
                        && caption.char_count() - py_len(lt) as i64 > 2
                    {
                        break;
                    }
                }
            }
        }
        body.push(ci);
        bbox = rect_union(&bbox, &caption.secondary_slot);
        index += direction;
        previous = ci;
    }
    if direction < 0 && index < 0 {
        bbox = extend_top_to(bbox, page.bounds.top_edge());
    } else if direction > 0 && index >= n {
        bbox = extend_bottom_to(bbox, page.bounds.bottom_edge());
    }
    if direction < 0 {
        let mut f = origin.reading_order_index + 1;
        while f < n {
            let bi = sorted[f as usize];
            let b = &blocks[bi];
            let (cx, cy) = (b.center_x(), b.center_y());
            if cx < bbox.left_edge() || cx > bbox.right_edge() || cy < bbox.bottom_edge() || cy > bbox.top_edge() {
                break;
            }
            body.push(bi);
            bbox = rect_union(&bbox, &b.secondary_slot);
            f += 1;
        }
    }
    let area = bbox.area();
    if area <= 0.0 {
        return None;
    }
    for pr in prior {
        let r = &pr.secondary_slot;
        let ov = py::max(0.0, py::min(bbox.right, r.right) - py::max(bbox.left, r.left))
            * py::max(0.0, py::min(bbox.top, r.top) - py::max(bbox.primary_slot, r.primary_slot));
        if ov >= 0.25 * py::min(area, pr.area()) {
            return None;
        }
    }
    let next = if 0 <= index && index < n { Some(sorted[index as usize]) } else { None };
    let on_set = page_set.map_or(false, |s| s.contains(&index));
    Some(CaptionedRegion::new(doc, pp, entry.group_slot, bbox, body, next, on_set))
}

/// `build_caption_regions`: each deduplicated caption grown both ways, the better kept.
pub fn build_caption_regions(doc: &DocumentState, ctx: &mut CaptionContext) -> Vec<CaptionedRegion> {
    ctx.tertiary_slot.clear();
    ctx.secondary_slot.clear();
    let entries = dedupe_caption_entries(doc, ctx);
    for c in &entries {
        ctx.tertiary_slot.entry(c.page_index).or_default().insert(doc.block(c.group_slot).reading_order_index);
    }
    let mut out = Vec::new();
    let mut page = 0i64;
    let mut prior: Vec<CaptionedRegion> = Vec::new();
    for e in &entries {
        if e.page_index != page {
            prior.clear();
            ctx.secondary_slot.clear();
            page = e.page_index;
        }
        if prior.len() >= 8 {
            continue;
        }
        let page_set = ctx.tertiary_slot.get(&e.page_index);
        let back = extend_caption_region(doc, ctx, e, &prior, page_set, -1);
        let forward = extend_caption_region(doc, ctx, e, &prior, page_set, 1);
        let winner = match (back, forward) {
            (Some(b), f) if f.as_ref().map_or(true, |f| b.score > f.score) => Some(b),
            (_, f) => f,
        };
        if let Some(w) = winner {
            let p = &doc.primary_slot[w.page];
            for &bi in &w.output_slot {
                ctx.secondary_slot.insert(p.output_slot[bi].reading_order_index);
            }
            prior.push(w.clone());
            out.push(w);
        }
    }
    out
}

/// `strip_leading_if_in(tokens, PERIOD_CHARS)`.
fn strip_leading_period(tokens: TokenView) -> TokenView {
    match tokens.first() {
        Some(f) if tokens.length > 0 && is_period(&f.str) => tokens.slice(1, 0),
        _ => tokens,
    }
}

/// `detect_captions`: figure, table and chart labels; marks the caption
/// blocks (`marker_slot`) and their pages (`measure_slot`).
pub fn detect_captions(doc: &mut DocumentState, ctx: &mut CaptionContext) {
    for pp in 0..doc.primary_slot.len() {
        for k in 0..doc.primary_slot[pp].secondary_slot.len() {
            let bi = doc.primary_slot[pp].secondary_slot[k];
            let found = {
                let page = &doc.primary_slot[pp];
                let block = &page.output_slot[bi];
                if block.r#type != 0 {
                    continue;
                }
                let tokens = tokens_of(block);
                let (t, prefix) = if let Some(p) = trie_prefix_match(figure_keywords_trie(), tokens) {
                    (4, p)
                } else if let Some(p) = trie_prefix_match(table_keywords_trie(), tokens) {
                    (5, p)
                } else if let Some(p) = trie_prefix_match(chart_keywords_trie(), tokens) {
                    (11, p)
                } else {
                    continue;
                };
                let mut rem = strip_leading_period(tokens.slice(prefix.length, 0));
                let number = extract_structural_number(rem, true);
                let label = format_caption_label(t, number);
                if let Some(nm) = number {
                    ctx.state_slot = true;
                    rem = rem.slice(nm.length, 0);
                }
                if trie_prefix_match(reference_phrase_trie(), rem).is_some() {
                    continue;
                }
                CaptionEntry { primary_slot: label, r#type: t, page_index: page.page_index, group_slot: (pp, bi), secondary_slot: Toks::of(&rem) }
            };
            doc.primary_slot[pp].measure_slot = true;
            doc.primary_slot[pp].output_slot[bi].marker_slot = found.r#type;
            ctx.auxiliary_slot.push(found);
        }
    }
}
