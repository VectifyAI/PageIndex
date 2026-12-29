//! Running header and footer detection (`header_footer.py`).

use crate::hash::{HashMap, HashSet};

use crate::hash::IndexMap;

use super::body_text::*;
use super::keyword_tables::*;
use super::{tokens_of, DocumentState};
use crate::model::*;
use crate::py;
use crate::stats::weighted_percentile;
use crate::tokens::{trie_full_match, trie_prefix_match};
use crate::unicode::py_len;

/// A block: `(page position, position in output_slot)`.
pub type At = (usize, usize);

/// `PageMarkState`: last classified candidate, max heading score, classified chars.
pub struct PageMarkState {
    pub primary_slot: i64,
    pub secondary_slot: f64,
    pub tertiary_slot: i64,
}

/// `record_marked_block`.
fn record_marked_block(state: &mut PageMarkState, idx: usize, block: &Block) {
    state.primary_slot = idx as i64;
    state.secondary_slot = py::max(state.secondary_slot, heading_score(block));
    state.tertiary_slot += block.char_count();
}

/// `HeaderFooterContext`: the state of one pass (1 header, 2 footer).
pub struct HeaderFooterContext {
    pub primary_slot: i64,
    pub previous_slot: &'static str,
    /// Span style/text key -> pages.
    pub option_slot: HashMap<String, i64>,
    /// Page numbers seen on each page.
    pub tertiary_slot: Vec<HashSet<i64>>,
    /// Normalized text -> `(page_index, block)` in page order.
    pub auxiliary_slot: HashMap<String, Vec<(i64, usize)>>,
    /// Longest word or number -> page_index -> `(text key, block)`.
    pub measure_slot: HashMap<String, HashMap<i64, (String, usize)>>,
    /// Candidate blocks of each page.
    pub state_slot: Vec<Vec<usize>>,
}

impl HeaderFooterContext {
    pub fn new(candidate_number: i64) -> HeaderFooterContext {
        HeaderFooterContext {
            primary_slot: candidate_number,
            previous_slot: if candidate_number == 1 { "HEADER" } else { "FOOTER" },
            option_slot: HashMap::default(),
            tertiary_slot: Vec::new(),
            auxiliary_slot: HashMap::default(),
            measure_slot: HashMap::default(),
            state_slot: Vec::new(),
        }
    }
}

/// `is_header_positioned`.
pub fn is_header_positioned(g: i64, other: &Block, candidate: Option<&Block>) -> bool {
    let cond = match candidate {
        None => true,
        Some(c) if g == 1 => other.top_edge() > c.bottom_edge(),
        Some(c) => other.bottom_edge() < c.top_edge(),
    };
    cond && other.line_count() == 1
        && info_weight(&other.char_stats) >= 8.0
        && letter_count(&other.char_stats) >= 5
        && other.char_stats.primary_slot[1] >= 1
}

/// `has_adjacent_page_numbers`: an n±1 / n±2 / n±4 pattern on nearby pages.
fn has_adjacent_page_numbers(ctx: &HeaderFooterContext, page_count: usize, page: i64, n: i64, reference_flag: bool) -> bool {
    let pi = page - 1;
    let pc = page_count as i64;
    let has = |at: i64, v: i64| ctx.tertiary_slot[at as usize].contains(&v);
    let near = |d: i64| (pi - d >= 0 && has(pi - d, n - d)) || (pi + d < pc && has(pi + d, n + d));
    let one = near(1);
    let two = near(2);
    if !one && !two {
        return false;
    }
    if one && two {
        return true;
    }
    let four = near(4);
    if (n as f64) > page as f64 / 2.0 - 30.0 {
        return one || (!reference_flag && two) || (two && four);
    }
    two && four
}

/// `mark_header_footer`.
fn mark_header_footer(doc: &mut DocumentState, at: At, g: i64) {
    let text = deaccented_text(doc.block_mut(at));
    record_recurring_text(doc, &text);
    doc.block_mut(at).r#type = g;
}

/// `block_after`: the next block with letters inward from `bi`.
fn block_after(g: i64, blocks: &[Block], bi: usize) -> Option<usize> {
    if g == 1 {
        (bi + 1..blocks.len()).find(|&k| letter_count(&blocks[k].char_stats) > 0)
    } else {
        (0..bi).rev().find(|&k| letter_count(&blocks[k].char_stats) > 0)
    }
}

/// `block_words`: `normalized_block_text` with a space between tokens.
fn block_words(block: &Block) -> String {
    let mut out = String::new();
    for (i, t) in tokens_of(block).iter().enumerate() {
        if i > 0 {
            out.push(' ');
        }
        out.push_str(t.folded());
    }
    out
}

/// `repeats_into_body`: the blocks inward from these two stay the same on
/// both pages up to a body paragraph.
fn repeats_into_body(g: i64, doc: &mut DocumentState, at: At, other: At) -> bool {
    let step: i64 = if g == 1 { 1 } else { -1 };
    let blocks: Vec<usize> = (0..doc.primary_slot[at.0].output_slot.len()).filter(|&k| doc.block((at.0, k)).char_count() > 0).collect();
    let others: Vec<usize> = (0..doc.primary_slot[other.0].output_slot.len()).filter(|&k| doc.block((other.0, k)).char_count() > 0).collect();
    let mut index = blocks.iter().position(|&k| k == at.1).expect("block on page") as i64;
    let mut other_index = others.iter().position(|&k| k == other.1).expect("block on page") as i64;
    while 0 <= index && (index as usize) < blocks.len() && 0 <= other_index && (other_index as usize) < others.len() {
        let b = blocks[index as usize];
        if normalized_block_text(doc.block((at.0, b))) != normalized_block_text(doc.block((other.0, others[other_index as usize]))) {
            return false;
        }
        if page_body_paragraph(&doc.secondary_slot, &mut doc.primary_slot[at.0], b) {
            return true;
        }
        index += step;
        other_index += step;
    }
    false
}

/// `find_cross_page_match`: the same block on a page nearby, by its exact
/// normalized text, else by its longest word or number and a close text.
fn find_cross_page_match(ctx: &HeaderFooterContext, doc: &mut DocumentState, at: At, text_key: &str, reference: Option<usize>) -> Option<At> {
    let g = ctx.primary_slot;
    let page_index = doc.primary_slot[at.0].page_index;
    let size = doc.primary_slot[at.0].primary_slot.as_ref().expect("page stats").primary_slot;
    let empty = Vec::new();
    let entries = ctx.auxiliary_slot.get(text_key).unwrap_or(&empty);
    for &(epi, ebi) in entries {
        if epi < page_index - 3 || epi == page_index {
            continue;
        }
        if epi > page_index + 3 {
            break;
        }
        let eat = ((epi - 1) as usize, ebi);
        let (block, entry) = (doc.block(at), doc.block(eat));
        let mut d = entry.left_edge() - block.left_edge();
        let top = entry.top_edge() - block.top_edge();
        let right = entry.right_edge() - block.right_edge();
        let bottom = entry.bottom_edge() - block.bottom_edge();
        d = d * d + top * top + right * right + bottom * bottom;
        if !(d >= 100.0
            || (d >= 1.0 && ((page_index == 1 && heading_score(block) >= size + 0.5) || (epi == 1 && heading_score(entry) >= size + 0.5))))
        {
            if repeats_into_body(g, doc, at, eat) {
                if epi == page_index - 1 {
                    let o = doc.block(eat).orig_index;
                    doc.block_mut(at).repeat_of = Some((epi, o));
                }
                continue;
            }
            return Some(eat);
        }
    }
    let block = doc.block(at);
    let refb = reference.map(|r| doc.block((at.0, r)));
    if is_header_positioned(g, block, refb) {
        let n = doc.primary_slot.len() as f64;
        for key in longest_word_and_number(block) {
            let Some(map_value) = ctx.measure_slot.get(&key) else { continue };
            if (map_value.len() as f64) < py::max(4.0, n / 4.0) {
                continue;
            }
            let target = heading_score(block);
            for nearby in page_index - 2..page_index + 3 {
                if nearby == page_index {
                    continue;
                }
                let Some((entry_key, entry_bi)) = map_value.get(&nearby) else { continue };
                let eat = ((nearby - 1) as usize, *entry_bi);
                let es = heading_score(doc.block(eat));
                if (target - es).abs() > 1.0 || (page_index == 1 && target >= size + 0.5) || (nearby == 1 && es >= size + 0.5) {
                    continue;
                }
                let threshold = py_len(text_key).min(py_len(entry_key)) as f64 / 5.0;
                if bounded_edit_distance(text_key, entry_key, threshold) >= threshold {
                    continue;
                }
                return Some(eat);
            }
        }
    }
    None
}

/// `bounded_edit_distance`: the Levenshtein distance in a band, or the limit
/// once the strings differ by that many edits.
pub fn bounded_edit_distance(text: &str, other_text: &str, limit: f64) -> f64 {
    let a: Vec<char> = text.chars().collect();
    let b: Vec<char> = other_text.chars().collect();
    let c: i64 = if limit <= 0.0 { a.len().max(b.len()) as i64 } else { limit.ceil() as i64 };
    if a.is_empty() {
        return (b.len() as i64).min(c) as f64;
    }
    if b.is_empty() {
        return (a.len() as i64).min(c) as f64;
    }
    let (a, b) = if a.len() < b.len() { (b, a) } else { (a, b) };
    let la = a.len() as i64;
    if la - b.len() as i64 >= c {
        return c as f64;
    }
    let mut lo: i64 = 0;
    let mut hi: i64 = 0;
    let mut prev = vec![0i64; a.len() + 1];
    let mut cur = vec![0i64; a.len() + 1];
    for s in 0..=la {
        prev[s as usize] = s;
        if s > c {
            break;
        }
        hi = s;
    }
    for &ch in &b {
        let mut key = la;
        let mut measure = 0i64;
        for j in lo..=(hi + 1).min(la) {
            let ju = j as usize;
            if j == lo {
                cur[ju] = 1 + prev[ju];
            } else if a[ju - 1] == ch {
                cur[ju] = prev[ju - 1];
            } else {
                cur[ju] = 1 + cur[ju - 1].min(prev[ju - 1]);
                if j <= hi {
                    cur[ju] = cur[ju].min(1 + prev[ju]);
                }
            }
            if cur[ju] < c {
                key = key.min(j);
                measure = j;
            }
        }
        if key > measure {
            return c as f64;
        }
        std::mem::swap(&mut prev, &mut cur);
        lo = key;
        hi = measure;
    }
    (prev[hi as usize] + la - hi).min(c) as f64
}

/// `detect_header_footer`: the three-pass running header (1) or footer (2) detector.
pub fn detect_header_footer(doc: &mut DocumentState, ctx: &mut HeaderFooterContext) {
    let g = ctx.primary_slot;
    let n_pages = doc.primary_slot.len();
    // ----- Pass 1: candidates
    let mut links: Vec<At> = Vec::new();
    for pi in 0..n_pages {
        let mut seen_style_keys: HashSet<String> = HashSet::default();
        let mut page_numbers: HashSet<i64> = HashSet::default();
        let mut candidates: Vec<usize> = Vec::new();
        let mut first_ref: Option<usize> = None;
        let page = &doc.primary_slot[pi];
        let nb = page.output_slot.len();
        let order: Box<dyn Iterator<Item = usize>> = if g == 1 { Box::new(0..nb) } else { Box::new((0..nb).rev()) };
        for bi in order {
            let block = &page.output_slot[bi];
            if block.skew_frac() >= 1.0 || block.area() <= 0.0 {
                continue;
            }
            let den = page.bounds.bbox_height();
            let num = if g == 1 { block.top_edge() } else { block.bottom_edge() };
            let relative = if den != 0.0 {
                num / den
            } else if num != 0.0 {
                f64::INFINITY.copysign(num)
            } else {
                f64::NAN
            };
            let mut stop_after = false;
            let pass_value = if (g == 1 && relative < 0.8) || (g == 2 && relative > 0.2) {
                false
            } else {
                let tokens = tokens_of(block);
                if search_trie(copyright_trie(), tokens).is_some() {
                    true
                } else if block.line_count() >= 3
                    || info_weight(&block.char_stats) * (1.0 + block.bold_frac()) >= 200.0
                    || trie_prefix_match(figure_keywords_trie(), tokens).is_some()
                    || trie_prefix_match(chart_keywords_trie(), tokens).is_some()
                {
                    false
                } else if trie_prefix_match(table_keywords_trie(), tokens).is_some() {
                    stop_after = trie_full_match(toc_titles_trie(), tokens);
                    stop_after
                } else {
                    true
                }
            };
            if !pass_value {
                break;
            }
            if letter_count(&block.char_stats) >= 5 && first_ref.is_none() {
                first_ref = Some(bi);
            }
            if block.r#type == 0 && block.char_count() > 0 {
                candidates.push(bi);
                if letter_count(&block.char_stats) >= 5 {
                    let text_key = normalized_block_text(block);
                    ctx.auxiliary_slot.entry(text_key.clone()).or_default().push((page.page_index, bi));
                    if is_header_positioned(g, block, first_ref.map(|r| &page.output_slot[r])) {
                        for key in longest_word_and_number(block) {
                            ctx.measure_slot.entry(key).or_default().entry(page.page_index).or_insert_with(|| (text_key.clone(), bi));
                        }
                    }
                }
                for line in &block.primary_slot {
                    for span in &line.primary_slot {
                        if span.char_count() <= 0 {
                            continue;
                        }
                        let ok = span_style_text_key(span);
                        if block.char_count() >= 4 && !seen_style_keys.contains(&ok) {
                            *ctx.option_slot.entry(ok.clone()).or_insert(0) += 1;
                            seen_style_keys.insert(ok);
                        }
                        if let Some(p) = span_page_number(span) {
                            page_numbers.insert(p);
                        }
                    }
                }
            }
            if stop_after {
                links.push((pi, bi));
                break;
            }
        }
        ctx.tertiary_slot.push(page_numbers);
        ctx.state_slot.push(candidates);
    }

    // ----- Pass 2: per-page rejection sweep
    let mut text_counts: IndexMap<String, i64> = IndexMap::default();
    let mut samples: Vec<(f64, f64)> = Vec::new();
    let style_threshold = py::max(2.0, py::min(n_pages as f64 / 3.0, 5.0));
    for pi in 0..n_pages {
        let candidates = ctx.state_slot[pi].clone();
        let page_index = doc.primary_slot[pi].page_index;
        let mut state = PageMarkState { primary_slot: -1, secondary_slot: 0.0, tertiary_slot: 0 };
        let mut seen_page_number = false;
        let mut first_substantive: Option<usize> = None;
        for (ci, &bi) in candidates.iter().enumerate() {
            let at = (pi, bi);
            let block = doc.block(at);
            if block.char_count() <= 0 {
                continue;
            }
            if block.r#type == g {
                record_marked_block(&mut state, ci, block);
                continue;
            }
            if block.r#type != 0 {
                continue;
            }
            let ct = tokens_of(block);
            if ct.length < 10 && trie_prefix_match(copyright_trie(), ct).is_some() {
                mark_header_footer(doc, at, g);
                record_marked_block(&mut state, ci, doc.block(at));
                continue;
            }
            if letter_count(&block.char_stats) >= 5 {
                if first_substantive.is_none() {
                    first_substantive = Some(bi);
                }
                let pk_hash = normalized_block_text(block);
                if let Some(m) = find_cross_page_match(ctx, doc, at, &pk_hash, first_substantive) {
                    mark_header_footer(doc, at, g);
                    record_marked_block(&mut state, ci, doc.block(at));
                    let other_unmarked = doc.block(m).r#type != g;
                    if other_unmarked {
                        mark_header_footer(doc, m, g);
                    }
                    if py_len(&pk_hash) >= 5 {
                        let previous = text_counts.get(&pk_hash).copied().unwrap_or(0);
                        text_counts.insert(pk_hash, if previous != 0 || other_unmarked { 2 } else { 1 });
                    }
                    continue;
                }
            }
            let block = doc.block(at);
            let mut chars = 0i64;
            for line in &block.primary_slot {
                for span in &line.primary_slot {
                    if span.char_count() <= 0 {
                        continue;
                    }
                    let style_hash = span_style_text_key(span);
                    if (ctx.option_slot.get(&style_hash).copied().unwrap_or(0) as f64) >= style_threshold {
                        chars += span.char_count();
                        continue;
                    }
                    if let Some(p) = span_page_number(span) {
                        if has_adjacent_page_numbers(ctx, n_pages, page_index, p, seen_page_number) {
                            seen_page_number = true;
                            chars += span.char_count();
                        }
                    }
                }
            }
            let under_title = g == 1 && {
                let own = heading_score(block);
                candidates[..ci].iter().any(|&k| {
                    let b = doc.block((pi, k));
                    b.r#type == 0 && letter_count(&b.char_stats) > 0 && heading_score(b) > own + 1.0
                })
            };
            if chars >= block.char_count() && !under_title {
                mark_header_footer(doc, at, g);
                record_marked_block(&mut state, ci, doc.block(at));
                let pk_again = normalized_block_text(doc.block(at));
                if py_len(&pk_again) >= 5 {
                    *text_counts.entry(pk_again).or_insert(0) += 1;
                }
            }
        }
        if state.primary_slot < 0 {
            continue;
        }
        let first_at = (pi, candidates[state.primary_slot as usize]);
        let first_bottom = doc.block(first_at).bottom_edge();
        samples.push((doc.block(first_at).center_y(), state.tertiary_slot as f64));
        for index in 0..state.primary_slot as usize {
            let at = (pi, candidates[index]);
            let page_width = doc.primary_slot[pi].bounds.bbox_width();
            let block = doc.block(at);
            if block.r#type == g {
                continue;
            }
            if g == 1 && block.bottom_edge() < first_bottom {
                continue;
            }
            if block.bbox_width() >= page_width / 2.0 {
                continue;
            }
            if page_body_paragraph(&doc.secondary_slot, &mut doc.primary_slot[pi], at.1) {
                continue;
            }
            let block = doc.block(at);
            if letter_count(&block.char_stats) > 0 && heading_score(block) >= state.secondary_slot + 1.0 {
                continue;
            }
            doc.block_mut(at).r#type = g;
            let text = deaccented_text(doc.block_mut(at));
            record_recurring_text(doc, &text);
        }
    }

    // A block next to the contents link on most pages where the link runs,
    // that also names the document on its first page, joins the running header.
    let followers: Vec<Option<At>> = links
        .iter()
        .filter(|&&at| doc.block(at).r#type == g)
        .map(|&(pi, bi)| block_after(g, &doc.primary_slot[pi].output_slot, bi).map(|k| (pi, k)))
        .collect();
    if !followers.is_empty() {
        let words: Vec<String> = doc.primary_slot[0].output_slot.iter().map(block_words).collect();
        let cover = format!(" {} ", words.join(" "));
        let mut counts: HashMap<String, i64> = HashMap::default();
        for at in followers.iter().flatten() {
            *counts.entry(normalized_block_text(doc.block(*at))).or_insert(0) += 1;
        }
        for &at in followers.iter().flatten() {
            if doc.block(at).r#type == 0 {
                let text = normalized_block_text(doc.block(at));
                if 2 * counts[&text] > followers.len() as i64 && cover.contains(&format!(" {} ", block_words(doc.block(at)))) {
                    mark_header_footer(doc, at, g);
                }
            }
        }
    }

    // ----- Pass 3: cutoff line + top-3 text sweep
    if (samples.len() as f64) < n_pages as f64 / 20.0 {
        return;
    }
    let cutoff = weighted_percentile(&mut samples, if g == 1 { 20.0 } else { 80.0 });
    let mut top: Vec<(String, i64)> = text_counts.into_iter().filter(|&(_, c)| (c as f64) >= n_pages as f64 / 20.0).collect();
    if top.is_empty() {
        return;
    }
    top.sort_by_key(|t| -t.1);
    top.truncate(3);
    let body_size = doc.secondary_slot.primary_slot;
    for pi in 0..n_pages {
        let page_index = doc.primary_slot[pi].page_index;
        for k in 0..ctx.state_slot[pi].len() {
            let at = (pi, ctx.state_slot[pi][k]);
            let block = doc.block(at);
            if g == 1 && block.top_edge() < cutoff {
                break;
            }
            if g == 2 && block.bottom_edge() > cutoff {
                break;
            }
            if block.r#type != 0 {
                continue;
            }
            let rt = tokens_of(block);
            if let Some(stripped) = search_trie(volume_words_trie(), rt) {
                let tail = rt.slice(stripped.end, 0);
                let head = if tail.length > 0 { tail.token_at(0) } else { None };
                if head.is_some_and(|t| t.r#type == 1) {
                    mark_header_footer(doc, at, g);
                }
            }
            let block = doc.block(at);
            if letter_count(&block.char_stats) < 5 {
                continue;
            }
            if page_index <= 1 && heading_score(block) > body_size + 1.0 {
                continue;
            }
            let text_key = normalized_block_text(block);
            for (text_hash, _) in &top {
                let threshold = py_len(&text_key).min(py_len(text_hash)) as f64 / 2.0;
                if bounded_edit_distance(&text_key, text_hash, threshold) >= threshold {
                    continue;
                }
                mark_header_footer(doc, at, g);
            }
        }
    }
}
