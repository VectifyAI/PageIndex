//! The input: every page's spans as a PDF reader gives them, in paint order.
//! `parity/dump.py` writes this from the Python reader as `input.json`.

use serde::Deserialize;

/// `[left, right, top, bottom]` in PDF points, y growing upward.
pub type RectInput = [f64; 4];

#[derive(Debug, Clone, Deserialize)]
pub struct SpanInput {
    #[serde(deserialize_with = "crate::num::de_f64x4")]
    pub bbox: RectInput,
    pub text: String,
    /// Already normalized: subset prefix dropped, aliases applied.
    pub font_name: String,
    #[serde(deserialize_with = "crate::num::de_f64")]
    pub font_size: f64,
    /// Final: the reader's flag or the font name says bold.
    pub bold: bool,
    pub italic: bool,
    #[serde(deserialize_with = "crate::num::de_f64")]
    pub skew: f64,
    pub font_family: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct PageInput {
    /// The unrotated view box `[x0, y0, x1, y1]`, if the reader gave one.
    #[serde(deserialize_with = "crate::num::de_opt_f64x4")]
    pub viewport: Option<[f64; 4]>,
    /// The page's /Rotate, in degrees.
    pub rot: i64,
    pub spans: Vec<SpanInput>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct DocInput {
    pub doc_name: String,
    pub pages: Vec<PageInput>,
}

impl DocInput {
    pub fn from_json(text: &str) -> serde_json::Result<Self> {
        serde_json::from_str(text)
    }
}
