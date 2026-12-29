//! Per-page pipeline (`pageindex/flash/phases`): initial lines, two clustering
//! passes around column detection, line-number stripping, page statistics,
//! and reading order.

pub mod line_numbers;
pub mod page_view;

pub use line_numbers::strip_line_numbers;
pub use page_view::{assign_reading_order, process_page, PageLine, PageView};
