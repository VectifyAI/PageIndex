//! PageIndex Lite: a flat outline of a PDF from its layout statistics, without
//! a model and without the PDF's bookmarks. A port of `pageindex.flash`, which
//! stays the reference: `parity/` checks this crate against it field by field.
//!
//! The input is each page's text spans (see [`input`]); the reader that makes
//! them is not part of this crate. Modules mirror the Python packages:
//! [`model`], [`stats`], [`clustering`], [`columns`], [`phases`], [`blocks`],
//! [`tokens`], [`labels`], [`classification`], [`title`],
//! [`heading_detection`], [`outline_assembly`]; [`driver`] runs the per-page
//! steps of `parser_pdfium_parallel.py` and the document passes of `main.py`,
//! and [`snapshot`] writes the parity checkpoints.

pub mod blocks;
pub mod classification;
pub mod clustering;
pub mod columns;
pub mod driver;
pub mod hash;
pub mod heading_detection;
pub mod input;
pub mod labels;
pub mod model;
pub mod num;
pub mod outline_assembly;
pub mod phases;
pub mod py;
pub mod snapshot;
pub mod stats;
pub mod title;
pub mod tokens;
pub mod unicode;
