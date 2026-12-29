//! Column detection by sweep-line gutter scoring and recursive splitting
//! (`pageindex/flash/columns`).

pub mod gutters;
pub mod splitting;

pub use gutters::{ColumnDetectionContext, SplitCandidate, SweepEvent};
pub use splitting::{columns_to_x_bounds, detect_columns, recursive_split};
