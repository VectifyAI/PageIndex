//! Block clustering (`pageindex/flash/blocks`): lines in reading order extend
//! nearby compatible blocks or open new ones; two-line "heading + body"
//! blocks whose first line is a section keyword are split.

pub mod build;
pub mod join_rules;

pub use build::{cluster_lines_into_blocks, ArenaBlock, Clustered};
pub use join_rules::{section_heading_trie, should_join_line_to_block, BlockClusterContext};
