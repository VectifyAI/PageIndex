//! Per-page block neighborhood maps (`neighbors.py`). Blocks are named by
//! their position in the page's `output_slot` (= `orig_index`).

use super::text_checks::clamp;
use crate::model::*;
use crate::phases::PageView;

/// `BlockNeighborCache`.
#[derive(Debug, Clone, Default)]
pub struct BlockNeighborCache {
    /// A body block's bucket is crossed.
    pub state_slot: bool,
    /// Closest block above.
    pub tertiary_slot: Option<usize>,
    /// Block one column over.
    pub measure_slot: Option<usize>,
    /// Next block below (`neighbor_right`).
    pub auxiliary_slot: Option<usize>,
    /// Earlier body block above.
    pub primary_slot: Option<usize>,
    /// Nearest body block above.
    pub secondary_slot: Option<usize>,
    /// Peer block one column over.
    pub option_slot: Option<usize>,
}

/// `PageNeighborMap`.
#[derive(Debug, Clone)]
pub struct PageNeighborMap {
    /// Bucket width.
    pub tertiary_slot: f64,
    /// Bucket count.
    pub secondary_slot: i64,
    /// Per block (by orig_index).
    pub primary_slot: Vec<Option<BlockNeighborCache>>,
}

/// What [`PageNeighborMap::new`] reads of one block: the key of Python's
/// per-page cache (`id`, `is_body_paragraph`, type in (1, 2, 12), char
/// count, skew, `orig_index`, the four edges). Floats compare with `==` as
/// Python's tuple key does; a NaN never matches, so it only costs a rebuild.
#[derive(Debug, Clone, PartialEq)]
struct NeighborKeyItem {
    body: bool,
    skipped_type: bool,
    chars: i64,
    skew: f64,
    orig_index: i64,
    edges: [f64; 4],
}

fn neighbor_key(page: &PageView) -> (f64, Vec<NeighborKeyItem>) {
    let items = page
        .output_slot
        .iter()
        .map(|b| NeighborKeyItem {
            body: b.is_body_paragraph,
            skipped_type: matches!(b.r#type, 1 | 2 | 12),
            chars: b.char_count(),
            skew: b.skew_frac(),
            orig_index: b.orig_index,
            edges: [b.left_edge(), b.right_edge(), b.top_edge(), b.bottom_edge()],
        })
        .collect();
    (page.bounds.bbox_width(), items)
}

/// The document's neighbor maps, one per page, rebuilt only when what the
/// map reads of the page changed since it was built (`neighbor_map_of`).
#[derive(Debug, Default)]
pub struct NeighborMapCache {
    pages: std::cell::RefCell<Vec<Option<((f64, Vec<NeighborKeyItem>), std::sync::Arc<PageNeighborMap>)>>>,
}

impl NeighborMapCache {
    /// The map of `page`, at position `pos` in the document.
    pub fn get(&self, pos: usize, page: &PageView) -> std::sync::Arc<PageNeighborMap> {
        let key = neighbor_key(page);
        let mut pages = self.pages.borrow_mut();
        if pages.len() <= pos {
            pages.resize_with(pos + 1, || None);
        }
        if let Some((k, m)) = &pages[pos] {
            if *k == key {
                return m.clone();
            }
        }
        let m = std::sync::Arc::new(PageNeighborMap::new(page));
        pages[pos] = Some((key, m.clone()));
        m
    }
}

impl NeighborMapCache {
    /// Bring every page's entry up to date, pages in parallel.
    pub fn refresh_all(&mut self, pages: &mut [PageView], threads: crate::driver::Threads) {
        let slots = self.pages.get_mut();
        slots.resize_with(pages.len().max(slots.len()), || None);
        let mut work: Vec<(&mut PageView, &mut Option<_>)> = pages.iter_mut().zip(slots.iter_mut()).collect();
        threads.for_each_mut(&mut work, |(page, slot)| {
            let key = neighbor_key(page);
            if !matches!(slot, Some((k, _)) if *k == key) {
                let m = std::sync::Arc::new(PageNeighborMap::new(page));
                **slot = Some((key, m));
            }
        });
    }
}

/// `compute_bucket_span`: inclusive bucket range.
pub fn compute_bucket_span(m: &PageNeighborMap, b: &Block) -> (i64, i64) {
    let n = (m.secondary_slot - 1) as f64;
    let s = clamp((b.left_edge() / m.tertiary_slot).floor(), 0.0, n) as i64;
    let e = clamp((b.right_edge() / m.tertiary_slot).ceil(), 0.0, n) as i64;
    (s, e)
}

impl PageNeighborMap {
    fn entry(&self, b: &Block) -> Option<&BlockNeighborCache> {
        let i = b.orig_index as usize;
        self.primary_slot.get(i).and_then(|e| e.as_ref())
    }

    pub fn new(page: &PageView) -> PageNeighborMap {
        let blocks = &page.output_slot;
        let width = crate::py::max(5.0, page.bounds.bbox_width() / 300.0);
        let n = (page.bounds.bbox_width() / width).floor() as i64;
        let mut m = PageNeighborMap { tertiary_slot: width, secondary_slot: n, primary_slot: vec![None; blocks.len().max(1) + 1] };
        let nu = n.max(0) as usize;
        let mut marked = vec![false; nu];
        for b in blocks {
            if !b.is_body_paragraph {
                continue;
            }
            let (s, e) = compute_bucket_span(&m, b);
            for i in s..e {
                if 0 <= i && i < n {
                    marked[i as usize] = true;
                }
            }
        }
        let mut recent_height: Vec<i64> = vec![-1; nu];
        let mut recent_block_index: Vec<i64> = vec![-1; nu.max(1)];
        let mut recent: Vec<Option<usize>> = vec![None; nu];
        let mut pending: Vec<Vec<i64>> = vec![Vec::new(); nu];
        let nb = blocks.len() as i64;
        for cur in blocks {
            if cur.char_count() <= 0 || cur.skew_frac() > 1.0 || matches!(cur.r#type, 1 | 2 | 12) {
                continue;
            }
            let ci = cur.orig_index as usize;
            m.primary_slot[ci] = Some(BlockNeighborCache::default());
            let (left, right) = compute_bucket_span(&m, cur);
            let value = recent_block_index[left as usize];
            let adj_at = if left > 0 && cur.left_edge() < (left as f64 + 0.5) * width {
                left - 1
            } else if left < n - 1 {
                left + 1
            } else {
                left
            };
            let adjacent = recent_block_index[adj_at as usize];
            if value >= 0 || adjacent >= 0 {
                let same = if 0 <= value && value < nb { Some(&blocks[value as usize]) } else { None };
                let adj = if 0 <= adjacent && adjacent < nb { Some(&blocks[adjacent as usize]) } else { None };
                let picked = match same {
                    Some(s) if adj.map_or(true, |a| s.bottom_edge() < a.bottom_edge()) => value,
                    _ => adjacent,
                };
                if 0 <= picked && picked < nb {
                    m.primary_slot[ci].as_mut().unwrap().measure_slot = Some(picked as usize);
                    if let Some(p) = m.primary_slot[picked as usize].as_mut() {
                        p.option_slot = Some(ci);
                    }
                }
            }
            recent_block_index[left as usize] = cur.orig_index;
            for col in left..right {
                if !(0 <= col && col < n) {
                    continue;
                }
                let c = col as usize;
                {
                    let w = m.primary_slot[ci].as_mut().unwrap();
                    w.state_slot = w.state_slot || marked[c];
                    if let Some(r) = recent[c] {
                        if w.primary_slot.map_or(true, |p| blocks[r].bottom_edge() < blocks[p].bottom_edge()) {
                            w.primary_slot = Some(r);
                        }
                    }
                }
                let prev = recent_height[c];
                recent_height[c] = cur.orig_index;
                if prev >= 0 && prev < nb {
                    let pu = prev as usize;
                    {
                        let w = m.primary_slot[ci].as_mut().unwrap();
                        if w.tertiary_slot.map_or(true, |t| blocks[pu].bottom_edge() < blocks[t].bottom_edge()) {
                            w.tertiary_slot = Some(pu);
                        }
                    }
                    if let Some(pc) = m.primary_slot[pu].as_mut() {
                        if pc.auxiliary_slot.map_or(true, |a| cur.top_edge() > blocks[a].top_edge()) {
                            pc.auxiliary_slot = Some(ci);
                        }
                    }
                }
                if cur.is_body_paragraph {
                    for &pi in &pending[c] {
                        if 0 <= pi && (pi as usize) < m.primary_slot.len() {
                            if let Some(pn) = m.primary_slot[pi as usize].as_mut() {
                                if pn.secondary_slot.map_or(true, |s| cur.top_edge() > blocks[s].top_edge()) {
                                    pn.secondary_slot = Some(ci);
                                }
                            }
                        }
                    }
                    recent[c] = Some(ci);
                    pending[c].clear();
                }
                pending[c].push(cur.orig_index);
            }
        }
        m
    }

    /// `neighbor_above`: the closest block above.
    pub fn above(&self, b: &Block) -> Option<usize> {
        self.entry(b).and_then(|e| e.tertiary_slot)
    }
    /// `body_neighbor_above`.
    pub fn body_above(&self, b: &Block) -> Option<usize> {
        self.entry(b).and_then(|e| e.primary_slot)
    }
    /// `neighbor_right`: the next block below.
    pub fn right(&self, b: &Block) -> Option<usize> {
        self.entry(b).and_then(|e| e.auxiliary_slot)
    }
    /// `closest_body_neighbor_above`.
    pub fn closest_body_above(&self, b: &Block) -> Option<usize> {
        self.entry(b).and_then(|e| e.secondary_slot)
    }
    /// The raw entry, `primary_slot[orig_index]` when in range.
    pub fn get(&self, b: &Block) -> Option<&BlockNeighborCache> {
        self.entry(b)
    }
}
