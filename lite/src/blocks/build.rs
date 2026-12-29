//! Lines into blocks, and the heading + body split (`blocks/build.py`).

use super::join_rules::{section_heading_trie, should_join_line_to_block, BlockClusterContext};
use crate::labels::{advance_past_line, trie_matches_all};
use crate::model::*;
use crate::py;
use crate::tokens::{tokenize_lines, TokenView};

/// A block under construction with the page-line indices of its lines.
pub struct ArenaBlock {
    pub block: Block,
    pub ids: Vec<usize>,
}

/// Clustered blocks (in clustering order) and, for every arena slot, the
/// block that ends up owning its lines.
pub struct Clustered {
    pub blocks: Vec<ArenaBlock>,
    /// Lines no output block kept, with their page-line index.
    pub orphans: Vec<(usize, Line)>,
}

/// `split_heading_body_blocks`.
fn split_heading_body_blocks(input: Vec<ArenaBlock>) -> Vec<ArenaBlock> {
    let mut out = Vec::with_capacity(input.len());
    for ab in input {
        let b = &ab.block;
        let first = b.line();
        if b.line_count() <= 1
            || (b.bbox_height() >= 0.6 * b.bbox_width() && b.char_count() < 20 * b.line_count() as i64)
            || (style_key_eq(first_span_of(b), last_span(last_line_of(b))) && first.bbox_width() > 0.5 * b.bbox_width())
        {
            out.push(ab);
            continue;
        }
        let tokens = tokenize_lines(&b.primary_slot);
        let view = TokenView::wrap(&tokens);
        let first_tokens = view.slice(0, advance_past_line(view, 0, 0));
        let split = view.token_at(first_tokens.length);
        let keep = match split {
            None => true,
            Some(t) => t.primary_slot == 3 || !trie_matches_all(section_heading_trie(), first_tokens),
        };
        if keep {
            let mut ab = ab;
            ab.block.tokens_cache = Some(tokens);
            out.push(ab);
            continue;
        }
        let ArenaBlock { block, ids } = ab;
        let mut lines = block.primary_slot.into_iter();
        let mut head = Block::new();
        head.add_line(lines.next().unwrap());
        let mut body = Block::new();
        for l in lines {
            body.add_line(l);
        }
        out.push(ArenaBlock { block: head, ids: vec![ids[0]] });
        out.push(ArenaBlock { block: body, ids: ids[1..].to_vec() });
    }
    out
}

/// The open-block index: `(left-edge key, arena id)`, keys unique.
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
    fn set_add(&mut self, k: [f64; 4], id: usize) {
        let idx = self.bisect_left(&k);
        if idx < self.items.len() && py::tuple_eq(&self.items[idx].0, &k) {
            return;
        }
        let at = self.bisect_right(&k);
        self.items.insert(at, (k, id));
    }
    /// `tree.remove`, ignoring a block not in the tree.
    fn remove(&mut self, id: usize) {
        if let Some(i) = self.items.iter().position(|e| e.1 == id) {
            self.items.remove(i);
        }
    }
}

/// `cluster_lines_into_blocks`: blocks sorted by reading-order key.
pub fn cluster_lines_into_blocks(ctx: &BlockClusterContext, lines: Vec<Line>) -> Clustered {
    let n = lines.len();
    let mut pending: Vec<Option<Line>> = lines.into_iter().map(Some).collect();
    let mut arena: Vec<Option<ArenaBlock>> = Vec::new();
    let mut tree = Tree { items: Vec::new() };
    let mut clustered: Vec<usize> = Vec::new();

    for li in 0..n {
        let mut line = pending[li].take().unwrap();
        let next = if li + 1 < n { pending[li + 1].as_ref() } else { None };
        // The seed block's box: the line's, or the empty box for a line without characters.
        let seed_rect = if line.char_count() > 0 { rect_union(&EMPTY_RECT, &line.secondary_slot) } else { EMPTY_RECT };
        let seed_key = left_edge_key(&seed_rect);

        let mut cands: Vec<usize> = Vec::new();
        let ip = tree.bisect_right(&seed_key);
        let mut k = ip as i64 - 1;
        while k >= 0 {
            let id = tree.items[k as usize].1;
            if arena[id].as_ref().unwrap().block.right_edge() < line.left_edge() {
                break;
            }
            cands.push(id);
            k -= 1;
        }
        let mut k = tree.bisect_left(&seed_key);
        while k < tree.items.len() {
            let id = tree.items[k].1;
            if arena[id].as_ref().unwrap().block.left_edge() > line.right_edge() {
                break;
            }
            cands.push(id);
            k += 1;
        }
        py::sort_by_key_tuple(&mut cands, |&id| {
            let b = &arena[id].as_ref().unwrap().block;
            [b.bottom_edge(), b.top_edge(), b.left_edge(), b.right_edge()]
        });

        let mut joined = false;
        let first = cands.first().copied();
        let first_bottom = first.map(|id| arena[id].as_ref().unwrap().block.bottom_edge()).unwrap_or(f64::NAN);
        let mut line_slot = Some(line);
        for &id in &cands {
            let join = !joined && first.is_some() && {
                let ab = arena[id].as_mut().unwrap();
                should_join_line_to_block(ctx, &mut ab.block, line_slot.as_mut().unwrap(), next, Some(id) == first, first_bottom)
            };
            if join {
                tree.remove(id);
                let ab = arena[id].as_mut().unwrap();
                ab.block.add_line(line_slot.take().unwrap());
                ab.ids.push(li);
                let k = left_edge_key(&ab.block);
                tree.set_add(k, id);
                joined = true;
            } else {
                clustered.push(id);
                tree.remove(id);
            }
        }
        if !joined {
            line = line_slot.take().unwrap();
            let mut b = Block::new();
            b.add_line(line);
            arena.push(Some(ArenaBlock { block: b, ids: vec![li] }));
            tree.set_add(seed_key, arena.len() - 1);
        }
    }
    clustered.extend(tree.items.iter().map(|e| e.1));

    // A block emitted twice (Python appends the same object twice) is cloned;
    // Python's copies would also share later mutations. Not seen in the corpus.
    let mut left = vec![0usize; arena.len()];
    for &id in &clustered {
        left[id] += 1;
    }
    let mut blocks = Vec::with_capacity(clustered.len());
    for &id in &clustered {
        left[id] -= 1;
        if left[id] > 0 {
            let ab = arena[id].as_ref().unwrap();
            blocks.push(ArenaBlock { block: ab.block.clone(), ids: ab.ids.clone() });
        } else {
            blocks.push(arena[id].take().unwrap());
        }
    }
    let mut orphans = Vec::new();
    for ab in arena.into_iter().flatten() {
        for (l, id) in ab.block.primary_slot.into_iter().zip(ab.ids) {
            orphans.push((id, l));
        }
    }
    let mut blocks = split_heading_body_blocks(blocks);
    py::sort_by_key_tuple(&mut blocks, |ab| reading_order_key(&ab.block));
    Clustered { blocks, orphans }
}
