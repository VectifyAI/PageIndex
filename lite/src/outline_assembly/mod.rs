//! Outline assembly (`pageindex/flash/outline_assembly`): candidates grouped
//! by numbering, style and document order around the section openers, then
//! the flat outline. Candidates live in a per-run arena and are named by
//! index; outline nodes name their heading.

pub mod assembly;
pub mod candidates;
pub mod cliques;
pub mod selection;
pub mod style_context;

pub use assembly::*;
pub use candidates::*;
pub use cliques::*;
pub use selection::*;
pub use style_context::*;
