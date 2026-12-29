//! Data model: rectangles, spans, lines, blocks, character categories and
//! alignment predicates (`pageindex/flash/model`). Fields keep the Python slot
//! names, so a snapshot diff points at one field; each says what it holds.

pub mod block;
pub mod char_stats;
pub mod numbering;
pub mod rects;
pub mod span_line;

pub use block::*;
pub use char_stats::*;
pub use numbering::*;
pub use rects::*;
pub use span_line::*;
