//! Side-rail watermarks, boilerplate pages, contents pages and pages built up
//! step by step (`toc_boilerplate.py`).

use crate::hash::{HashMap, HashSet};
use std::sync::OnceLock;

use crate::hash::IndexMap;

use super::body_text::*;
use super::keyword_tables::*;
use super::{tokens_of, DocumentState};
use crate::model::*;
use crate::py;
use crate::tokens::{build_trie, trie_full_match, trie_prefix_match, BuiltTrie, TrieConfig};

/// `mark_watermarks`: skewed blocks at the side rails whose text recurs on
/// three or more of them become type 12.
pub fn mark_watermarks(doc: &mut DocumentState) {
    let mut buckets: IndexMap<String, Vec<(usize, usize)>> = IndexMap::default();
    for (pi, page) in doc.primary_slot.iter().enumerate() {
        for (bi, block) in page.output_slot.iter().enumerate() {
            if block.skew_frac() < 1.0 || letter_count(&block.char_stats) < 5 {
                continue;
            }
            let x = block.center_x();
            let w = page.bounds.bbox_width();
            if 0.1 * w < x && x < 0.9 * w {
                continue;
            }
            buckets.entry(normalized_block_text(block)).or_default().push((pi, bi));
        }
    }
    for group in buckets.values() {
        if group.len() < 3 {
            continue;
        }
        for &at in group {
            doc.block_mut(at).r#type = 12;
        }
    }
}

/// `INSTITUTION_THESIS_TRIE`.
pub fn institution_thesis_trie() -> &'static BuiltTrie {
    static T: OnceLock<BuiltTrie> = OnceLock::new();
    T.get_or_init(|| {
        let mut words = dict_words("institution_words");
        words.extend(dict_words("nk_thesis_words"));
        build_trie(words, TrieConfig { primary_slot: false, secondary_slot: true })
    })
}

/// `PROFESSOR_TITLES_TRIE`.
pub fn professor_titles_trie() -> &'static BuiltTrie {
    static T: OnceLock<BuiltTrie> = OnceLock::new();
    T.get_or_init(|| dict_trie("professor_titles"))
}

/// `is_boilerplate_block`: committee members, affiliations, journal volume lines.
pub fn is_boilerplate_block(block: &Block) -> bool {
    let mut tokens = tokens_of(block);
    if info_weight(&block.char_stats) >= 200.0 || tokens.length >= 100 {
        return false;
    }
    if search_trie(institution_thesis_trie(), tokens).is_some() {
        return true;
    }
    while tokens.length > 0 {
        let Some(first_line) = tokens.token_at(0).and_then(|t| t.line()) else { break };
        let mut line_end = 0;
        while line_end < tokens.length {
            match tokens.token_at(line_end) {
                Some(t) if t.line() == Some(first_line) => line_end += 1,
                _ => break,
            }
        }
        if trie_prefix_match(professor_titles_trie(), tokens.slice(0, line_end)).is_none() {
            return false;
        }
        tokens = tokens.slice(line_end, 0);
    }
    true
}

/// `NumberColumnCluster`: a run of increasing numbers in a column.
#[derive(Debug, Clone, Copy)]
pub struct NumberColumnCluster {
    pub anchor_x: f64,
    pub width: f64,
    /// First number.
    pub secondary_slot: i64,
    /// Last number.
    pub primary_slot: i64,
    pub length: i64,
    /// Increasing.
    pub tertiary_slot: bool,
}

/// `extract_number_column`.
pub fn extract_number_column(block: &mut Block) -> Option<NumberColumnCluster> {
    let (cx, w) = (block.center_x(), block.bbox_width());
    let mk = |first, last, len, inc| NumberColumnCluster { anchor_x: cx, width: w, secondary_slot: first, primary_slot: last, length: len, tertiary_slot: inc };
    let (mut column, mut last, mut len) = (0i64, 0i64, 0i64);
    for line in &mut block.primary_slot {
        let n = to_number(text_of_line(line));
        if n.is_nan() {
            return None;
        }
        if !(n > 0.0 && n < 1e6 && n == n.ceil()) || n >= 1e4 || (last as f64) > n {
            return Some(mk(column, last, len, false));
        }
        if column <= 0 {
            column = n as i64;
        }
        last = n as i64;
        len += 1;
    }
    Some(mk(column, last, len, true))
}

/// `pick_nearer_cluster` over indices into `clusters`.
fn pick_nearer_cluster(clusters: &[NumberColumnCluster], c: &NumberColumnCluster, pred: Option<usize>, succ: Option<usize>) -> Option<usize> {
    let distance = pred.map(|p| c.anchor_x - clusters[p].anchor_x).unwrap_or(f64::INFINITY);
    let candidate = succ.map(|s| clusters[s].anchor_x - c.anchor_x).unwrap_or(f64::INFINITY);
    if distance > c.width && candidate > c.width {
        return None;
    }
    if distance < candidate {
        pred
    } else {
        succ
    }
}

/// `detect_toc_range`: the contents block range of page `pi`, if any.
fn detect_toc_range(doc: &mut DocumentState, pi: usize, previous_toc_page: Option<i64>, links: &HashSet<String>) -> Option<(i64, i64)> {
    let ds = &doc.secondary_slot;
    let page = &mut doc.primary_slot[pi];
    let n = page.output_slot.len();
    let mut lines = 0;
    let mut dot_leader_blocks = 0;
    let mut weight = 0.0f64;
    let mut last_multiline: i64 = -1;
    let mut contents: i64 = -1;
    let mut pre_contents: i64 = -1;
    let mut last_toc: i64 = -1;
    let mut seen_body = false;
    let mut body_stop_y = page.bounds.top_edge();
    let is_last_page = previous_toc_page == Some(page.page_index - 1);
    let page_weight = page.primary_slot.as_ref().expect("page stats").secondary_slot;
    let mut clusters: Vec<NumberColumnCluster> = Vec::new();
    let bisect_left = |cl: &[NumberColumnCluster], x: f64| py::bisect_left(cl.len(), |i| cl[i].anchor_x, |k| *k < x);
    let bisect_right = |cl: &[NumberColumnCluster], x: f64| py::bisect_right(cl.len(), |i| cl[i].anchor_x, |k| x < *k);
    for bi in 0..n {
        let cp = bi as i64;
        let mut is_toc = false;
        {
            let block = &mut page.output_slot[bi];
            for line in &mut block.primary_slot {
                if dot_leader_row(text_of_line(line)) {
                    is_toc = true;
                    if last_toc >= 0 {
                        last_toc = cp;
                    } else {
                        lines += 1;
                        if lines >= 5 || (lines >= 3 && is_last_page) {
                            last_toc = cp;
                        }
                    }
                }
            }
            if let Some(last_line) = block.primary_slot.last_mut() {
                if dot_leader_row(text_of_line(last_line)) {
                    is_toc = true;
                    if last_toc >= 0 {
                        last_toc = cp;
                        continue;
                    }
                    dot_leader_blocks += 1;
                    weight += info_weight(&block.char_stats);
                    if is_last_page && dot_leader_blocks >= 2 && weight >= 0.8 * page_weight {
                        last_toc = cp;
                    }
                }
            }
        }
        if !is_toc && page_body_paragraph(ds, page, bi) {
            seen_body = true;
            body_stop_y = py::min(body_stop_y, page.output_slot[bi].bottom_edge());
        }
        let block = &page.output_slot[bi];
        if block.line_count() > 1 && !is_toc {
            last_multiline = cp;
        }
        if contents < 0
            && block.line_count() <= 1
            && trie_full_match(toc_titles_trie(), tokens_of(block))
            && (block.r#type == 0 || !links.contains(&normalized_block_text(block)))
        {
            contents = cp;
            pre_contents = last_multiline;
            if !seen_body && block.top_edge() > 3.0 * page.bounds.bbox_height() / 4.0 {
                return Some((pre_contents + 1, n as i64 - 1));
            }
        }
        if block.right_edge() < page.bounds.center_x() {
            continue;
        }
        if block.top_edge() > body_stop_y {
            continue;
        }
        let Some(cluster) = extract_number_column(&mut page.output_slot[bi]) else { continue };
        let si = bisect_left(&clusters, cluster.anchor_x);
        let successor = (si < clusters.len()).then_some(si);
        let pi_ = bisect_right(&clusters, cluster.anchor_x);
        let predecessor = (pi_ > 0).then(|| pi_ - 1);
        let new_value = match pick_nearer_cluster(&clusters, &cluster, predecessor, successor) {
            Some(k) => {
                let picked = clusters.remove(k);
                NumberColumnCluster {
                    anchor_x: picked.anchor_x,
                    width: picked.width,
                    secondary_slot: picked.secondary_slot,
                    primary_slot: cluster.primary_slot,
                    length: picked.length + cluster.length,
                    tertiary_slot: picked.tertiary_slot && cluster.tertiary_slot && picked.primary_slot <= cluster.secondary_slot,
                }
            }
            None => cluster,
        };
        let at = bisect_left(&clusters, new_value.anchor_x);
        if !(at < clusters.len() && clusters[at].anchor_x == new_value.anchor_x) {
            clusters.insert(at, new_value);
        }
        if new_value.tertiary_slot
            && (new_value.length >= 10 || (new_value.length >= 5 && is_last_page))
            && (new_value.primary_slot - new_value.secondary_slot) as f64 > 0.01 * new_value.primary_slot as f64
        {
            last_toc = cp;
        }
    }
    if last_toc < 0 {
        return None;
    }
    Some((if pre_contents >= 0 { pre_contents + 1 } else { 0 }, last_toc))
}

/// `running_contents_links`: texts of contents titles marked as running
/// headers or footers on pages that are mostly prose (navigation links).
pub fn running_contents_links(doc: &mut DocumentState) -> HashSet<String> {
    let mut pages: HashMap<String, (i64, i64)> = HashMap::default();
    for pi in 0..doc.primary_slot.len() {
        let page = &doc.primary_slot[pi];
        let titles: HashSet<String> = page
            .output_slot
            .iter()
            .filter(|b| b.r#type != 0 && b.line_count() <= 1 && trie_full_match(toc_titles_trie(), tokens_of(b)))
            .map(normalized_block_text)
            .collect();
        if titles.is_empty() {
            continue;
        }
        let text: Vec<usize> = (0..page.output_slot.len()).filter(|&k| page.output_slot[k].r#type == 0).collect();
        let mut body = 0i64;
        let mut all = 0i64;
        for &k in &text {
            if page_body_paragraph(&doc.secondary_slot, &mut doc.primary_slot[pi], k) {
                body += doc.primary_slot[pi].output_slot[k].char_count();
            }
        }
        for &k in &text {
            all += doc.primary_slot[pi].output_slot[k].char_count();
        }
        let prose = 2 * body > all;
        for title in titles {
            let seen = pages.entry(title).or_insert((0, 0));
            seen.0 += prose as i64;
            seen.1 += 1;
        }
    }
    pages.into_iter().filter(|(_, (p, t))| 2 * p > *t).map(|(k, _)| k).collect()
}

/// `mark_build_steps`: a page holding all the previous page's words in order
/// continues it; each block it repeats gets `repeat_of`, its copy there.
pub fn mark_build_steps(doc: &mut DocumentState) {
    let content: Vec<Vec<usize>> = doc
        .primary_slot
        .iter()
        .map(|p| (0..p.output_slot.len()).filter(|&k| p.output_slot[k].r#type == 0 && letter_count(&p.output_slot[k].char_stats) > 0).collect())
        .collect();
    let mut updates: Vec<(usize, usize, Option<(i64, i64)>)> = Vec::new();
    {
        let pages = &doc.primary_slot;
        let words: Vec<Vec<&str>> = content
            .iter()
            .enumerate()
            .map(|(pi, blocks)| {
                let mut out = Vec::new();
                for &k in blocks {
                    for t in tokens_of(&pages[pi].output_slot[k]).iter() {
                        if t.r#type == 1 {
                            continue;
                        }
                        let key = t.folded();
                        if !key.is_empty() {
                            out.push(key);
                        }
                    }
                }
                out
            })
            .collect();
        for index in 1..content.len() {
            let prev = &words[index - 1];
            if prev.is_empty() {
                continue;
            }
            let mut later = words[index].iter();
            if !prev.iter().all(|w| later.any(|x| x == w)) {
                continue;
            }
            let pp = &pages[index - 1];
            let mut copies: HashMap<String, (i64, i64)> = HashMap::default();
            for &k in &content[index - 1] {
                let b = &pp.output_slot[k];
                copies.insert(normalized_block_text(b), (pp.page_index, b.orig_index));
            }
            for &k in &content[index] {
                let text = normalized_block_text(&pages[index].output_slot[k]);
                updates.push((index, k, copies.get(&text).copied()));
            }
        }
    }
    for (pi, k, r) in updates {
        doc.primary_slot[pi].output_slot[k].repeat_of = r;
    }
}

/// `mark_toc_and_boilerplate`: contents blocks become type 9, boilerplate
/// front-matter pages type 12.
pub fn mark_toc_and_boilerplate(doc: &mut DocumentState) {
    let mut previous_toc_page: Option<i64> = None;
    let links = running_contents_links(doc);
    let n_pages = doc.primary_slot.len();
    let (doc_size, doc_weight) = (doc.secondary_slot.primary_slot, doc.secondary_slot.secondary_slot);
    for pi in 0..n_pages {
        let page = &mut doc.primary_slot[pi];
        let page_index = page.page_index;
        let stats = page.primary_slot.as_ref().expect("page stats");
        let (page_weight, page_size) = (stats.secondary_slot, stats.primary_slot);
        if (page_index - 1) as f64 >= n_pages as f64 / 2.0 && page_weight >= 0.9 * doc_weight {
            continue;
        }
        if page_index > 1 && page_index < 50 && page_weight < py::max(200.0, py::min(0.75 * doc_weight, 1000.0)) {
            let mut total = 0.0f64;
            let mut boiler = 0.0f64;
            let mut boiler_blocks = 0;
            for b in &page.output_slot {
                if b.r#type != 0 || b.skew_frac() >= 1.0 {
                    continue;
                }
                let w = info_weight(&b.char_stats) * heading_score(b);
                total += w;
                if is_boilerplate_block(b) {
                    boiler += w;
                    boiler_blocks += 1;
                }
            }
            if boiler >= 0.8 * total && boiler_blocks >= 3 {
                for b in &mut page.output_slot {
                    b.r#type = 12;
                }
                continue;
            }
        }
        let Some((start, end)) = detect_toc_range(doc, pi, previous_toc_page, &links) else { continue };
        previous_toc_page = Some(page_index);
        let page = &mut doc.primary_slot[pi];
        let mut centered = 0;
        let mut weighted_size = 0.0f64;
        let mut width = 0.0f64;
        let mut walk_break_y = page.bounds.top_edge();
        for idx in start.max(0) as usize..page.output_slot.len() {
            let block = &mut page.output_slot[idx];
            let score = heading_score(block);
            if idx as i64 <= end {
                if block.isolated_centered {
                    centered += 1;
                }
                let hw = info_weight(&block.char_stats);
                weighted_size += block.avg_font_size() * hw;
                width += hw;
                walk_break_y = py::min(walk_break_y, block.bottom_edge());
                block.r#type = 9;
                continue;
            }
            if block.skew_frac() < 1.0 && score > doc_size + 4.0 && score > page_size + 4.0 {
                break;
            }
            if centered <= 1 && block.isolated_centered {
                break;
            }
            if info_weight(&block.char_stats) > 300.0 && block.char_stats.primary_slot[6] > 2 && block.weighted_ratio_secondary > 0.5 {
                break;
            }
            if width > 0.0 {
                let average = weighted_size / width;
                if walk_break_y - block.top_edge() > average && block.skew_frac() < 1.0 && score > average + 1.5 {
                    break;
                }
            }
            walk_break_y = py::min(walk_break_y, block.bottom_edge());
            block.r#type = 9;
        }
    }
}
