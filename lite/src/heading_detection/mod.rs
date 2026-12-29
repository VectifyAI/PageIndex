//! Per-page heading-candidate detection (`pageindex/flash/heading_detection`):
//! numbering, chapter and appendix keywords, neighbor geometry, font and
//! style signals, then page-level filtering before outline assembly.

pub mod candidates;
pub mod detectors;
pub mod keyword_tables;
pub mod neighbors;
pub mod page_scan;
pub mod style_detectors;
pub mod text_checks;

pub use candidates::*;
pub use detectors::*;
pub use keyword_tables::*;
pub use neighbors::*;
pub use page_scan::*;
pub use style_detectors::*;
pub use text_checks::*;

use crate::model::{Block, Span};
use crate::tokens::SpanRef;

/// The span a token anchor names, in its block.
#[inline]
pub fn span_at(b: &Block, r: SpanRef) -> &Span {
    &b.primary_slot[r.0].primary_slot[r.1]
}
