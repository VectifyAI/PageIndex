//! Block classification (`pageindex/flash/classification`): running headers
//! and footers, side-rail watermarks, contents pages and boilerplate, pages
//! built up step by step, and body paragraphs.
//!
//! Blocks are named by `(page position, block position in output_slot)`; a
//! block's tokens are the cache `driver::cluster` filled, which nothing in
//! these passes invalidates.

pub mod body_text;
pub mod header_footer;
pub mod keyword_tables;
pub mod toc_boilerplate;

use crate::hash::IndexMap;

pub use body_text::*;
pub use header_footer::*;
pub use keyword_tables::*;
pub use toc_boilerplate::*;

use crate::model::Block;
use crate::phases::PageView;
use crate::stats::DocStats;
use crate::tokens::{Token, TokenView};

/// `DocumentState` (`main.py`): the pages, the document statistics and the
/// recurring-text histogram.
pub struct DocumentState {
    pub primary_slot: Vec<PageView>,
    pub secondary_slot: DocStats,
    /// Jenkins hash of a marked block's text -> times marked, insertion ordered.
    pub tertiary_slot: IndexMap<i64, i64>,
    /// Python's per-page neighbor-map cache.
    pub neighbor_maps: crate::heading_detection::NeighborMapCache,
    /// Threads for the per-page loops of the document passes.
    pub threads: crate::driver::Threads,
}

impl DocumentState {
    pub fn new(pages: Vec<PageView>, ds: DocStats) -> DocumentState {
        DocumentState { primary_slot: pages, secondary_slot: ds, tertiary_slot: IndexMap::default(), neighbor_maps: Default::default(), threads: crate::driver::Threads(1) }
    }

    /// With threads to spare, build every page's neighbor map that is
    /// missing or stale now, in parallel, so the scans that follow find them
    /// cached. Sequential runs leave the maps to be built on first use.
    pub fn prewarm_neighbor_maps(&mut self) {
        if !self.threads.sequential() {
            self.neighbor_maps.refresh_all(&mut self.primary_slot, self.threads);
        }
    }

    #[inline]
    pub fn block(&self, at: (usize, usize)) -> &Block {
        &self.primary_slot[at.0].output_slot[at.1]
    }

    #[inline]
    pub fn block_mut(&mut self, at: (usize, usize)) -> &mut Block {
        &mut self.primary_slot[at.0].output_slot[at.1]
    }
}

/// `tokenize_block` on a block whose tokens are cached.
#[inline]
pub fn tokens_of(b: &Block) -> TokenView<'_> {
    let t: &[Token] = b.tokens_cache.as_deref().expect("tokens cached by driver::cluster");
    TokenView::wrap(t)
}

/// Build every keyword trie these passes use (Python builds them at import).
pub fn warm_tables() {
    for t in [
        copyright_trie(),
        volume_words_trie(),
        toc_titles_trie(),
        figure_keywords_trie(),
        table_keywords_trie(),
        chart_keywords_trie(),
        boilerplate_trie(),
        institution_thesis_trie(),
        professor_titles_trie(),
    ] {
        std::hint::black_box(t);
    }
}
