//! The per-page steps of `parser_pdfium_parallel.py`: a page's layout from its
//! spans (`_page_view`), the document statistics, and block clustering with
//! reading order (`_cluster`); then the document passes of `_extract_toc`
//! (`classify`).

use crate::blocks::{cluster_lines_into_blocks, BlockClusterContext};
use crate::classification::{
    detect_header_footer, is_body_paragraph, mark_build_steps, mark_toc_and_boilerplate, mark_watermarks, DocumentState, HeaderFooterContext,
};
use crate::model::dominant_style_of;
use crate::input::{DocInput, PageInput};
use crate::model::{Rect, Span};
use crate::phases::{assign_reading_order, process_page, PageLine, PageView};
use crate::stats::{compute_doc_stats, DocStats, StatsView};
use crate::tokens::tokenize_block;

/// The spans of one page, as `Span.__init__` builds them.
pub fn spans_of(page: &PageInput) -> Vec<Span> {
    // Font names repeat: share one `Arc<str>` per distinct name on the page.
    let mut fonts: Vec<std::sync::Arc<str>> = Vec::new();
    let mut intern = |name: &str| -> std::sync::Arc<str> {
        match fonts.iter().find(|f| ***f == *name) {
            Some(f) => f.clone(),
            None => {
                let f: std::sync::Arc<str> = name.into();
                // A bounded scan: pages with very many fonts just stop sharing.
                if fonts.len() < 64 {
                    fonts.push(f.clone());
                }
                f
            }
        }
    };
    page.spans
        .iter()
        .map(|s| {
            let [l, r, t, b] = s.bbox;
            let (font_name, font_family) = (intern(&s.font_name), intern(&s.font_family));
            Span::new(Rect::new(l, r, t, b), s.text.clone(), font_name, s.font_size, s.bold, s.italic, s.skew, font_family)
        })
        .collect()
}

/// `_page_view`: lay out page `index` (0-based).
pub fn page_view(index: usize, page: &PageInput) -> PageView {
    let vb = page.viewport.expect("viewport");
    let (w, h) = ((vb[2] - vb[0]).abs(), (vb[3] - vb[1]).abs());
    let (pw, ph) = if page.rot.rem_euclid(180) == 90 { (h, w) } else { (w, h) };
    let bbox = Rect::new(0.0, pw, ph, 0.0);
    let mut p = process_page(spans_of(page), index as i64 + 1, bbox);
    p.viewport_box = Some(vb);
    p.rot = page.rot;
    p
}

pub fn doc_stats(pages: &[PageView]) -> DocStats {
    compute_doc_stats(pages.iter().map(|p| StatsView {
        text: &p.text,
        bounds: &p.bounds,
        primary_slot: p.primary_slot.as_ref().expect("page stats"),
    }))
}

/// `_cluster`: blocks, reading order, and every block's tokens.
pub fn cluster(page: &mut PageView, ds: &DocStats) {
    let lines: Vec<_> = std::mem::take(&mut page.lines)
        .into_iter()
        .map(|l| match l {
            PageLine::Owned(l) => l,
            PageLine::InBlock(..) => panic!("page already clustered"),
        })
        .collect();
    let n = lines.len();
    let stats = page.primary_slot.take().expect("page stats");
    let cols = std::mem::take(&mut page.tertiary_slot);
    let clustered = {
        let ctx = BlockClusterContext { tertiary_slot: ds, auxiliary_slot: &page.bounds, primary_slot: &stats, state_slot: &cols };
        cluster_lines_into_blocks(&ctx, lines)
    };
    page.primary_slot = Some(stats);
    page.tertiary_slot = cols;
    let mut loc: Vec<Option<PageLine>> = (0..n).map(|_| None).collect();
    let mut blocks = Vec::with_capacity(clustered.blocks.len());
    for (bi, ab) in clustered.blocks.into_iter().enumerate() {
        for (li, &id) in ab.ids.iter().enumerate() {
            loc[id] = Some(PageLine::InBlock(bi, li));
        }
        blocks.push(ab.block);
    }
    for (id, l) in clustered.orphans {
        if loc[id].is_none() {
            loc[id] = Some(PageLine::Owned(l));
        }
    }
    page.lines = loc.into_iter().map(|l| l.expect("every line accounted for")).collect();
    assign_reading_order(page, blocks);
    for b in &mut page.output_slot {
        // Fill the folded-text cache the document passes read for nearly
        // every token, here, where pages run in parallel. A pure cache that
        // no checkpoint shows. (The line-text cache would pay too, but it is
        // Python's lazy attribute and the checkpoints show when it is set.)
        for t in tokenize_block(b) {
            t.folded();
        }
    }
}

/// How many threads the per-page work may use: `page_view` and `cluster`,
/// and the per-page loops of the document passes (body paragraphs, title
/// echoes, neighbor maps, page texts). `1` runs everything in order on the
/// calling thread, `0` uses rayon's global pool (every core), `n` a pool of
/// `n` threads. Each page's work there reads and writes that page alone (and
/// shared read-only statistics), and results are collected in page order, so
/// the output is the same for every thread count. With more than one thread,
/// [`extract_toc_with`] also frees the document state on a background thread.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Threads(pub usize);

impl Default for Threads {
    fn default() -> Self {
        Threads(0)
    }
}

impl Threads {
    /// `LITE_THREADS` from the environment, else every core.
    pub fn from_env() -> Threads {
        Threads(std::env::var("LITE_THREADS").ok().and_then(|s| s.parse().ok()).unwrap_or(0))
    }

    pub fn sequential(self) -> bool {
        self.0 == 1
    }

    /// `f` on every item: in order when sequential, else on the pool. Only
    /// for passes where each item's work reads and writes that item alone.
    pub fn for_each_mut<T: Send>(self, items: &mut [T], f: impl Fn(&mut T) + Sync + Send) {
        use rayon::prelude::*;
        if self.sequential() {
            items.iter_mut().for_each(f);
        } else {
            self.install(|| items.par_iter_mut().for_each(f));
        }
    }

    /// `f` of every item, collected in item order (see [`Threads::for_each_mut`]).
    pub fn map_mut<T: Send, R: Send>(self, items: &mut [T], f: impl Fn(&mut T) -> R + Sync + Send) -> Vec<R> {
        use rayon::prelude::*;
        if self.sequential() {
            items.iter_mut().map(f).collect()
        } else {
            self.install(|| items.par_iter_mut().map(f).collect())
        }
    }

    /// Run `f` in the pool for this thread count (pools are built once per
    /// count and kept for the process).
    fn install<R: Send>(self, f: impl FnOnce() -> R + Send) -> R {
        use std::collections::HashMap;
        use std::sync::{Arc, Mutex, OnceLock};
        if self.0 == 0 {
            return f();
        }
        static POOLS: OnceLock<Mutex<HashMap<usize, Arc<rayon::ThreadPool>>>> = OnceLock::new();
        let pool = POOLS
            .get_or_init(Default::default)
            .lock()
            .unwrap()
            .entry(self.0)
            .or_insert_with(|| Arc::new(rayon::ThreadPoolBuilder::new().num_threads(self.0).build().expect("thread pool")))
            .clone();
        pool.install(f)
    }
}

/// Every page laid out, the document statistics, before clustering.
pub fn layout(doc: &DocInput) -> (Vec<PageView>, DocStats) {
    layout_with(doc, Threads(1))
}

pub fn layout_with(doc: &DocInput, threads: Threads) -> (Vec<PageView>, DocStats) {
    use rayon::prelude::*;
    let pages: Vec<PageView> = if threads.sequential() {
        doc.pages.iter().enumerate().map(|(i, p)| page_view(i, p)).collect()
    } else {
        threads.install(|| doc.pages.par_iter().enumerate().map(|(i, p)| page_view(i, p)).collect())
    };
    let ds = doc_stats(&pages);
    (pages, ds)
}

/// `cluster` on every page.
pub fn cluster_all(pages: &mut [PageView], ds: &DocStats, threads: Threads) {
    threads.for_each_mut(pages, |p| cluster(p, ds));
}

/// `_extract_toc` from `DocumentState` up to `detect_title`: headers, footers,
/// watermarks, contents and boilerplate, build steps, then body paragraphs.
pub fn classify(pages: Vec<PageView>, ds: DocStats) -> DocumentState {
    classify_with(pages, ds, Threads(1))
}

/// [`classify`], the returned state keeping `threads` for the later passes'
/// per-page loops.
pub fn classify_with(pages: Vec<PageView>, ds: DocStats, threads: Threads) -> DocumentState {
    let mut doc = DocumentState::new(pages, ds);
    doc.threads = threads;
    detect_header_footer(&mut doc, &mut HeaderFooterContext::new(1));
    detect_header_footer(&mut doc, &mut HeaderFooterContext::new(2));
    mark_watermarks(&mut doc);
    mark_toc_and_boilerplate(&mut doc);
    mark_build_steps(&mut doc);
    let ds = &doc.secondary_slot;
    threads.for_each_mut(&mut doc.primary_slot, |page| {
        let stats = page.primary_slot.as_ref().expect("page stats");
        for block in &mut page.output_slot {
            if block.r#type != 0 {
                continue;
            }
            block.is_body_paragraph = is_body_paragraph(ds, &page.bounds, stats, block);
            if block.is_body_paragraph {
                page.state_slot = page.state_slot || block.repeat_of.is_none();
                page.style_slot.insert(dominant_style_of(block).to_string());
            }
        }
    });
    doc
}

/// What `extract_toc` returns, page texts aside.
pub struct TocResult {
    pub doc_name: String,
    pub doc_title: Option<String>,
    pub structure: Vec<serde_json::Value>,
    pub has_abstract_or_references_section: bool,
    /// Each page's block texts in reading order, joined by newlines.
    pub page_texts: Vec<String>,
}

impl TocResult {
    /// The result dict, in `extract_toc`'s key order (without `page_texts`).
    pub fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "doc_name": self.doc_name,
            "doc_title": self.doc_title,
            "structure": self.structure,
            "has_abstract_or_references_section": self.has_abstract_or_references_section,
            "toc_source": "detected",
        })
    }
}

/// `_extract_toc` after classification, up to the title: title selection and
/// title-echo marking. Returns the title and the title page position.
pub fn select_title(doc: &mut DocumentState) -> (Option<String>, Option<usize>) {
    use crate::classification::{bounded_edit_distance, normalize_text_key};
    use crate::model::deaccented_text;
    use crate::unicode::{lower, py_len};
    let Some(winner) = crate::title::detect_title(doc) else { return (None, None) };
    let title = winner.to_string(doc);
    doc.primary_slot[winner.page].auxiliary_slot = true;
    for &bi in &winner.output_slot {
        doc.primary_slot[winner.page].output_slot[bi].r#type = 3;
    }
    let title_norm = lower(&normalize_text_key(&title));
    let tn = py_len(&title_norm);
    // Each page's echoes are found and marked from that page alone.
    let threads = doc.threads;
    threads.for_each_mut(&mut doc.primary_slot, |page| {
        for bi in 0..page.output_slot.len() {
            let b = &page.output_slot[bi];
            if b.r#type != 0 {
                continue;
            }
            let normalized = lower(&deaccented_text(b));
            let nn = py_len(&normalized);
            if nn > 20
                && tn > 20
                && (normalized.starts_with(&title_norm) || title_norm.starts_with(&normalized) || title_norm.ends_with(&normalized))
            {
                page.auxiliary_slot = true;
                page.output_slot[bi].r#type = 3;
                continue;
            }
            let threshold = 0.2 * nn.min(tn) as f64;
            if bounded_edit_distance(&normalized, &title_norm, threshold) < threshold {
                page.auxiliary_slot = true;
                page.output_slot[bi].r#type = 3;
            } else if b.is_body_paragraph {
                break;
            }
        }
    });
    (Some(title), Some(winner.page))
}

/// `_extract_toc` from title selection to the caption regions: titles,
/// captions, section openers, caption-region claims. Leaves the state just
/// before `assemble_outline`.
pub fn pre_assembly(doc: &mut DocumentState, arena: &mut Vec<crate::outline_assembly::HeadingCandidate>) -> (Option<String>, Vec<crate::outline_assembly::OutlineNode>) {
    use crate::labels::{build_caption_regions, detect_captions, CaptionContext};
    let (doc_title, title_page) = select_title(doc);
    let mut cc = CaptionContext::default();
    detect_captions(doc, &mut cc);
    let start = title_page.map(|p| doc.primary_slot[p].page_index as usize).unwrap_or(0);
    doc.prewarm_neighbor_maps();
    let openers = crate::heading_detection::find_section_openers(doc, arena, start);
    let regions = build_caption_regions(doc, &mut cc);
    for r in &regions {
        let head = doc.block_mut(r.primary_slot);
        head.state_slot = head.marker_slot;
        for &bi in &r.output_slot {
            doc.primary_slot[r.page].output_slot[bi].measure_slot = true;
        }
    }
    (doc_title, openers)
}

/// `_extract_toc` from `assemble_outline` to the result.
pub fn assemble(
    doc: &mut DocumentState,
    arena: &mut Vec<crate::outline_assembly::HeadingCandidate>,
    openers: Vec<crate::outline_assembly::OutlineNode>,
    doc_name: &str,
    doc_title: Option<String>,
) -> TocResult {
    use crate::outline_assembly::*;
    doc.prewarm_neighbor_maps();
    let mut nodes = assemble_outline(doc, arena, openers);
    let has_abs;
    if is_outline_valid(doc, arena, &nodes) {
        if !is_chapter_outline_valid(doc, arena, &nodes) {
            nodes.clear();
        }
        has_abs = false;
    } else {
        mark_outline_block_types(doc, arena, &nodes);
        let pc = doc.primary_slot.len();
        if pc >= 3 && compute_max_heading_gap(doc, arena, &nodes, 1.0) > 0.85 * pc as f64 {
            nodes.clear();
        }
        has_abs = has_table_or_prominent(arena, &nodes);
    }
    let structure = if nodes.is_empty() { Vec::new() } else { outline_to_dict_tree(doc, arena, &nodes, doc.primary_slot.len()) };
    let threads = doc.threads;
    let page_texts = threads.map_mut(&mut doc.primary_slot, |p| {
        p.secondary_slot.iter().map(|&bi| crate::model::block_text(&p.output_slot[bi])).collect::<Vec<_>>().join("\n")
    });
    TocResult { doc_name: doc_name.to_string(), doc_title, structure, has_abstract_or_references_section: has_abs, page_texts }
}

/// The whole pipeline, spans in to outline out.
pub fn extract_toc(input: &DocInput) -> TocResult {
    extract_toc_with(input, Threads::default())
}

/// [`extract_toc`] with a thread count for the per-page steps.
pub fn extract_toc_with(input: &DocInput, threads: Threads) -> TocResult {
    let (mut pages, ds) = layout_with(input, threads);
    cluster_all(&mut pages, &ds, threads);
    let mut doc = classify_with(pages, ds, threads);
    let mut arena = Vec::new();
    let (title, openers) = pre_assembly(&mut doc, &mut arena);
    let result = assemble(&mut doc, &mut arena, openers, &input.doc_name, title);
    if !threads.sequential() {
        // Freeing the document's millions of small allocations takes a tenth
        // of the run; with threads to spare, do it off the caller's path.
        std::thread::spawn(move || drop((doc, arena)));
    }
    result
}

/// Build every keyword table the pipeline uses (Python builds them at import).
/// Each table is a process-wide `OnceLock`, shared by every document and
/// thread; they are independent, so they are built side by side on rayon's
/// global pool (a caller that races one just waits for it).
pub fn warm_tables() {
    use crate::classification as c;
    use crate::heading_detection as h;
    use rayon::prelude::*;
    use std::hint::black_box;
    let builders: [fn(); 22] = [
        // The two big ones first, so they start at once.
        || { black_box(c::boilerplate_trie()); },
        || { black_box(crate::blocks::section_heading_trie()); },
        || { black_box(c::copyright_trie()); },
        || { black_box(c::volume_words_trie()); },
        || { black_box(c::toc_titles_trie()); },
        || { black_box(c::figure_keywords_trie()); },
        || { black_box(c::table_keywords_trie()); },
        || { black_box(c::chart_keywords_trie()); },
        || { black_box(c::institution_thesis_trie()); },
        || { black_box(c::professor_titles_trie()); },
        || { black_box(h::section_keywords_trie()); },
        || { black_box(h::abstract_keywords_trie()); },
        || { black_box(h::references_trie()); },
        || { black_box(h::chapter_words_trie()); },
        || { black_box(h::appendix_keywords_trie()); },
        || { black_box(h::equation_keywords_trie()); },
        || { black_box(crate::labels::reference_phrase_trie()); },
        || { black_box(crate::title::title_label_trie()); },
        || { black_box(h::abstract_keywords_set()); },
        || { black_box(h::references_set()); },
        || { black_box(crate::title::institution_words()); },
        || { black_box(c::warm_tables()); },
    ];
    builders.par_iter().for_each(|f| f());
}
