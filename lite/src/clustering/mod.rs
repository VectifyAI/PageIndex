//! Line clustering (`pageindex/flash/clustering`): spans into initial lines in
//! paint order, then nearby compatible lines merged through a reading-order index.

pub mod build;
pub mod merge_rules;

pub use build::{build_initial_lines, cluster_lines};
pub use merge_rules::*;
