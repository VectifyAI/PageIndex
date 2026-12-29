//! PageIndex Lite's PDF reader: every page's text runs, read by Farser, as
//! the span input of the outline algorithm.

pub mod spans;

pub use farser::{read_loaded_pages, PageItems, PdfError as Error, ReadOptions};

/// How the outline reads a PDF: the runs as painted, invisible text kept (an
/// OCR layer is the text of a scan), each box ending at its last painted
/// glyph, as PDFium's does.
pub const READ: ReadOptions = ReadOptions {
    lean: false,
    merge_lines: false,
    include_invisible: true,
    painted_width: true,
};
