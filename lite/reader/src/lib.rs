// Rust 1.95 introduced collapsible_match for `if` inside match arms.
// The content-stream parsers use this pattern extensively. Allow crate-wide.
#![allow(clippy::collapsible_match)]

//! PageIndex Lite's PDF reader.
//!
//! A pure-Rust reader for every page's positioned, styled text runs, built
//! on a vendored copy of the text extractor of pdf-inspector (Firecrawl,
//! MIT; VectifyAI fork). See `VENDORED.md` for what was taken and changed.
//!
//! ```no_run
//! let pages = lite_reader::read_pages_from_path("document.pdf").unwrap();
//! for page in &pages {
//!     println!("page {}: {} items", page.page, page.items.len());
//! }
//! ```

pub mod adobe_korea1;
mod bidi;
mod bidi_mirroring;
pub mod extractor;
mod form_bbox_repair;
pub mod glyph_names;
mod mac_glyph_order;
mod overlong_numerals;
pub mod spans;
mod struct_names;
pub mod text_utils;
pub mod tounicode;
pub mod types;
mod xref_repair;

pub use extractor::geometry::PageRotation;
pub use extractor::page_box::PageBox;
pub use extractor::{
    extract_text, extract_text_with_positions, extract_text_with_positions_and_rotations_mem,
    extract_text_with_positions_and_rotations_mem_in_frame,
    extract_text_with_positions_and_rotations_mem_with_options, extract_text_with_positions_mem,
    extract_text_with_positions_mem_in_frame, extract_text_with_positions_mem_with_options,
    extract_text_with_positions_pages, extract_text_with_positions_pages_with_password,
    PositionFrame, PositionOptions,
};
pub use types::{BoldSource, ItemType, PdfLine, PdfRect, TextItem};

use lopdf::Document;
use std::path::Path;
use tounicode::FontCMaps;

/// The error every reader function returns.
pub type Error = PdfError;

// =========================================================================
// read_pages: every page's text runs, as painted
// =========================================================================

/// One page's text, as [`read_pages`] returns it.
///
/// Coordinates are raw PDF user space (points, `y` growing upward), the
/// frame the extractor itself works in, with one exception: on a page whose
/// text predominantly runs vertically the extractor turns the frame so the
/// dominant runs read along `+x`, and `frame_rotation` says which way (see
/// [`PageRotation`]); [`PageItems::unturn`] takes such a page back to plain
/// user space. `page_box` and `rotate` are not turned.
#[derive(Debug, Clone)]
pub struct PageItems {
    /// 1-based page number.
    pub page: u32,
    /// The visible page box (`CropBox ∩ MediaBox`, inherited) in raw user
    /// space, `/Rotate` not applied; `PageBox::LETTER` when the page has none.
    pub page_box: PageBox,
    /// Whether the page declared a box at all (`page_box` is Letter if not).
    pub page_box_declared: bool,
    /// The page's inheritable `/Rotate`, in degrees clockwise: 0, 90, 180 or 270.
    pub rotate: u16,
    /// How the extractor turned the page's frame for predominantly vertical
    /// text; `Upright` for nearly every page.
    pub frame_rotation: PageRotation,
    /// The page's text runs in paint (content-stream) order: one item per
    /// shown string, or per TJ-array piece the extractor split at a wide
    /// gap, Form XObject text inline where the form is painted. Not sorted
    /// into reading order and not merged into lines. Only `ItemType::Text`
    /// items: no image placeholders, links or form fields.
    pub items: Vec<TextItem>,
}

impl PageItems {
    /// Take a turned page (`frame_rotation != Upright`) back to plain user
    /// space: boxes un-turned and `rotation` re-based to the page's `+x`
    /// axis. A no-op on an upright page.
    pub fn unturn(&mut self) {
        let turn = self.frame_rotation;
        if turn == PageRotation::Upright {
            return;
        }
        for item in &mut self.items {
            turn.unrotate_box(&mut item.x, &mut item.y, &mut item.width, &mut item.height);
            item.rotation = (item.rotation - turn.baseline_rebase_degrees()).rem_euclid(360.0);
        }
        self.frame_rotation = PageRotation::Upright;
    }
}

/// Switches of [`read_pages_with`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ReadOptions {
    /// Read style from the font descriptor and name only, never parsing an
    /// embedded font program for it: faster, but bold, italic and weight
    /// miss what only the program says. Off by default (full style).
    pub lean: bool,
    /// Return the extractor's merged line items (adjacent runs joined, word
    /// spaces inserted, lines ordered top to bottom) instead of the runs as
    /// painted. Off by default.
    pub merge_lines: bool,
    /// Keep invisible (`Tr 3`) text, e.g. an OCR layer. Off by default.
    pub include_invisible: bool,
}

/// Every page's text items, with full style, in paint order. See
/// [`PageItems`].
pub fn read_pages(pdf: &[u8]) -> Result<Vec<PageItems>, Error> {
    read_pages_with(pdf, ReadOptions::default())
}

/// [`read_pages`] for a file on disk.
pub fn read_pages_from_path<P: AsRef<Path>>(path: P) -> Result<Vec<PageItems>, Error> {
    let buffer = read_file(path.as_ref())?;
    read_pages(&buffer)
}

/// [`read_pages`] with options.
pub fn read_pages_with(pdf: &[u8], options: ReadOptions) -> Result<Vec<PageItems>, Error> {
    validate_pdf_bytes(pdf)?;
    let (doc, _) = load_document_from_mem(pdf)?;
    read_loaded_pages(&doc, options)
}

/// [`read_pages_with`] on a loaded document.
pub fn read_loaded_pages(doc: &Document, options: ReadOptions) -> Result<Vec<PageItems>, Error> {
    let font_cmaps = FontCMaps::from_doc(doc);
    let selected: Vec<(u32, lopdf::ObjectId)> = doc.get_pages().into_iter().collect();
    let extraction = extractor::TextExtractionOptions {
        include_invisible: options.include_invisible,
        lean: options.lean,
        paint_order: !options.merge_lines,
        ..extractor::TextExtractionOptions::default()
    };
    extractor::extract_pages(doc, &font_cmaps, &selected, extraction)
        .into_iter()
        .zip(&selected)
        .map(|(page, &(page_num, page_id))| {
            let page = page?;
            let mut items = page.items;
            items.retain(|item| matches!(item.item_type, ItemType::Text));
            Ok(PageItems {
                page: page_num,
                page_box: page.page_box.unwrap_or(PageBox::LETTER),
                page_box_declared: page.page_box.is_some(),
                rotate: match extractor::display_frame::page_rotate(doc, page_id) {
                    extractor::display_frame::PageRotate::Rotate0 => 0,
                    extractor::display_frame::PageRotate::Rotate90 => 90,
                    extractor::display_frame::PageRotate::Rotate180 => 180,
                    extractor::display_frame::PageRotate::Rotate270 => 270,
                },
                frame_rotation: page.coords_rotated,
                items,
            })
        })
        .collect()
}

// =========================================================================
// Document loading (vendored from pdf-inspector's lib.rs)
// =========================================================================

/// Load a PDF from disk, returning the parsed document and page count.
///
/// `Document::load_metadata` for page count + `Document::load` for content
/// are combined here, but lopdf loads the full doc in `load()` so we extract
/// page count from it directly to avoid the metadata-only round-trip.
pub(crate) fn load_document_from_path<P: AsRef<Path>>(
    path: P,
) -> Result<(Document, u32), PdfError> {
    load_document_from_path_with_password(path, None)
}

/// Load a PDF file, decrypting with `password` if the file is encrypted.
pub(crate) fn load_document_from_path_with_password<P: AsRef<Path>>(
    path: P,
    password: Option<&str>,
) -> Result<(Document, u32), PdfError> {
    let buffer = read_file(path.as_ref())?;
    load_document_from_mem_with_password(&buffer, password)
}

/// Load a PDF from a memory buffer.
pub(crate) fn load_document_from_mem(buffer: &[u8]) -> Result<(Document, u32), PdfError> {
    load_document_from_mem_with_password(buffer, None)
}

/// Load a PDF from a memory buffer, decrypting with `password` if encrypted.
pub(crate) fn load_document_from_mem_with_password(
    buffer: &[u8],
    password: Option<&str>,
) -> Result<(Document, u32), PdfError> {
    load_document_from_mem_with_repairs(buffer, password)
        .map(|(doc, page_count, _)| (doc, page_count))
}

/// Repairs applied to a document's objects once it is loaded, beyond the
/// container repairs the loader tries when a file does not parse.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct LoadRepairs {
    /// Form XObjects whose zero-area `/BBox` was widened
    /// (see `form_bbox_repair`).
    pub(crate) widened_form_bboxes: usize,
    /// `/BBox` numerals too large for any parser, saturated in the file's
    /// bytes before it was read (see `overlong_numerals`).
    pub(crate) saturated_bbox_numerals: usize,
}

/// [`load_document_from_mem_with_password`], also reporting the repairs
/// applied to the loaded objects.
pub(crate) fn load_document_from_mem_with_repairs(
    buffer: &[u8],
    password: Option<&str>,
) -> Result<(Document, u32, LoadRepairs), PdfError> {
    // Drop anything before the `%PDF-` header. Cross-reference offsets are
    // header-relative in every major reader (mupdf, pdfium, poppler, pdf.js;
    // lopdf slices at `%PDF-` internally as well), so this keeps them exact
    // for lopdf and for the repair candidates below. A file whose offsets are
    // off by a constant anyway — they count the leading bytes, or a
    // version-like mention in the leading bytes was taken for the header — is
    // recovered by lopdf's cross-reference reconstruction, the same path every
    // reader takes for it.
    let buffer = strip_leading_bytes_before_header(buffer);

    // Fix malformed struct element names before parsing. Some PDF generators
    // write bare names (/S Code) instead of proper PDF names (/S /Code), which
    // causes lopdf to silently drop the entire object.
    let fixed = struct_names::fix_bare_struct_names(buffer);
    let buf = fixed.as_ref();

    match load_document_bytes(buf, password) {
        Ok(doc) => {
            let (doc, saturated) = reload_after_saturating_bbox_numerals(doc, buf, password);
            finish_loaded_document(doc, saturated)
        }
        Err(first_err) => {
            for repaired in repair_pdf_container_candidates(buf) {
                match load_document_bytes(&repaired, password) {
                    Ok(doc) => {
                        log::debug!("loaded PDF after repairing malformed container bytes");
                        let (doc, saturated) =
                            reload_after_saturating_bbox_numerals(doc, &repaired, password);
                        return finish_loaded_document(doc, saturated);
                    }
                    Err(e) => {
                        if is_encrypted_lopdf_error(&e) {
                            return Err(e.into());
                        }
                    }
                }
            }
            Err(first_err.into())
        }
    }
}

/// The document loaded again from `bytes` with the `/BBox` numerals of its
/// unloaded objects saturated (see `overlong_numerals`), when that brings
/// objects in — otherwise `doc` as it came — and then with the `/BBox`
/// arrays its object streams could not yield recovered into it; with the
/// count of numerals saturated either way.
fn reload_after_saturating_bbox_numerals(
    doc: Document,
    bytes: &[u8],
    password: Option<&str>,
) -> (Document, usize) {
    let (mut doc, count) = match overlong_numerals::saturate_overlong_bbox_numerals(bytes, &doc) {
        Some((rewritten, count)) => match load_document_bytes(&rewritten, password) {
            Ok(reloaded) if reloaded.objects.len() > doc.objects.len() => {
                log::debug!("loaded PDF after saturating {count} /BBox numeral(s) no parser holds");
                (reloaded, count)
            }
            _ => (doc, 0),
        },
        None => (doc, 0),
    };
    let in_object_streams =
        overlong_numerals::recover_referenced_bboxes_in_object_streams(&mut doc);
    if in_object_streams > 0 {
        log::debug!(
            "recovered /BBox array(s) from object streams after saturating {in_object_streams} \
             numeral(s) no parser holds"
        );
    }
    (doc, count + in_object_streams)
}

/// A loaded document with zero pages is unusable by every caller, and with
/// the decompression bound in place it can also mean the page tree lived in
/// an object stream lopdf skipped for exceeding the bound. Fail the load
/// either way rather than letting a pageless document masquerade as a
/// successful parse.
fn finish_loaded_document(
    mut doc: Document,
    saturated_bbox_numerals: usize,
) -> Result<(Document, u32, LoadRepairs), PdfError> {
    let page_count = doc.get_pages().len() as u32;
    if page_count == 0 {
        return Err(PdfError::Parse(
            "document has no readable pages".to_string(),
        ));
    }
    // lopdf drops the contents of object streams it could not expand (over
    // the decompression bound, or unparseable) without any signal on the
    // returned document. The only trace either loader path leaves is a
    // deficit between the xref size (`max_id`) and the objects actually
    // loaded — which free xref entries also contribute to, so this is a
    // heuristic: surface large deficits for diagnosability, worded so a
    // legitimately sparse xref isn't reported as data loss. The document is
    // still usable either way; unloaded objects resolve as not-found.
    let expected = doc.max_id as usize;
    let loaded = doc.objects.len();
    let missing = expected.saturating_sub(loaded);
    if missing > 1000 && missing.saturating_mul(64) > expected {
        log::warn!(
            "loaded {loaded} of {expected} xref object slots; the rest are free \
             xref entries or object streams skipped over the \
             {MAX_STREAM_DECOMPRESSED_BYTES}-byte decompression bound, and will \
             resolve as not-found"
        );
    }
    let repairs = LoadRepairs {
        widened_form_bboxes: form_bbox_repair::widen_degenerate_form_bboxes(&mut doc),
        saturated_bbox_numerals,
    };
    Ok((doc, page_count, repairs))
}

/// Per-stream decompression budget applied while loading (object streams and
/// xref streams), and the bound within which the detector reads a font's
/// ToUnicode CMap (`detector::font_decoder`), object streams are read again
/// for overlong numerals (`overlong_numerals`), and a CID font's embedded
/// program is read to tell whether its subset was renumbered
/// (`tounicode::try_remap_subset_cmap`): none of those streams costs more
/// than a stream the loader materializes, and changing the bound changes
/// them all. Some tagged PDFs pack their structure tree into object
/// streams that inflate to hundreds of MB each from a ~20MB file; lopdf
/// materializes every object stream eagerly at load, so without a bound one
/// such document exhausts memory before any of our code runs. lopdf skips an
/// object stream that would exceed the bound (its objects resolve as
/// not-found), which the zero-page check in `load_document_from_mem_with_password`
/// turns into a load error instead of a silently wrong answer.
pub(crate) const MAX_STREAM_DECOMPRESSED_BYTES: usize = 8 * 1024 * 1024;

fn bounded_load_options() -> lopdf::LoadOptions {
    lopdf::LoadOptions {
        max_decompressed_size: Some(MAX_STREAM_DECOMPRESSED_BYTES),
        ..Default::default()
    }
}

fn load_document_bytes(buf: &[u8], password: Option<&str>) -> Result<Document, lopdf::Error> {
    match Document::load_mem_with_options(buf, bounded_load_options()) {
        // Some encrypted PDFs load structurally but leave their streams
        // encrypted (`is_encrypted()` stays true); reading them yields garbage
        // until we re-load with a password. Others fail load_mem outright with
        // an encryption error. Handle both by re-loading with the password.
        Ok(doc) if doc.is_encrypted() => decrypt_document_bytes(buf, password),
        Ok(doc) => Ok(doc),
        Err(ref e) if is_encrypted_lopdf_error(e) => decrypt_document_bytes(buf, password),
        Err(e) => Err(e),
    }
}

/// Re-load an encrypted PDF, decrypting with `password`. Falls back to the
/// empty password (owner-only encryption, the common "protected" case) when a
/// non-empty password was supplied but rejected.
fn decrypt_document_bytes(buf: &[u8], password: Option<&str>) -> Result<Document, lopdf::Error> {
    let pw = password.unwrap_or("");
    let with_password = |pw: &str| lopdf::LoadOptions {
        password: Some(pw.to_string()),
        ..bounded_load_options()
    };
    match Document::load_mem_with_options(buf, with_password(pw)) {
        Ok(doc) => Ok(doc),
        Err(inner) if !pw.is_empty() => {
            Document::load_mem_with_options(buf, with_password("")).map_err(|_| inner)
        }
        Err(inner) => Err(inner),
    }
}

fn repair_pdf_container_candidates(buf: &[u8]) -> Vec<Vec<u8>> {
    let mut candidates = Vec::new();

    add_repair_candidate(&mut candidates, append_missing_eof_marker(buf), buf);
    add_repair_candidate(&mut candidates, recover_startxref_pointer(buf), buf);
    add_repair_candidate(
        &mut candidates,
        xref_repair::rebuild_short_xref_entries(buf),
        buf,
    );

    candidates
}

/// Some PDF writers emit a `startxref` pointer that doesn't actually point
/// at the cross-reference table — a single corrupted byte in the offset is
/// enough. lopdf trusts that pointer outright and fails to load rather than
/// searching for the real table, unlike pypdf/pdfium which both recover by
/// locating it directly. This finds the real (classic, non-stream) `xref`
/// table by scanning for the keyword — validating that a plausible
/// subsection header follows, not just any standalone "xref" token, since
/// this crate processes untrusted input and a coincidental match inside
/// unrelated stream/string content must not get "repaired" against a bogus
/// offset (lopdf would then load successfully against garbage instead of
/// returning a clean error) — and appends a corrected trailing
/// `startxref`/`%%EOF` block. lopdf's own `get_xref_start` always uses the
/// *last* `%%EOF` in the final 512 bytes of the buffer, so ours
/// transparently supersedes the broken one without needing to touch
/// anything already in the file.
///
/// Doesn't cover cross-reference *streams* (`N 0 obj << /Type /XRef ...`,
/// used by some PDF 1.5+ writers instead of a classic table) — recovering
/// those needs the containing object's number, not just a byte offset.
fn recover_startxref_pointer(buf: &[u8]) -> Option<Vec<u8>> {
    let xref_pos = find_last_valid_xref_table_start(buf)?;

    let mut repaired = Vec::with_capacity(buf.len() + 32);
    repaired.extend_from_slice(buf);
    if !repaired.ends_with(b"\n") {
        repaired.push(b'\n');
    }
    repaired.extend_from_slice(format!("startxref\n{xref_pos}\n%%EOF\n").as_bytes());
    Some(repaired)
}

/// Finds the last standalone `xref` token in `buf` that is immediately
/// followed by a plausible classic cross-reference subsection header
/// (`<start-id> <count>`, e.g. "0 6") — the shape every real classic xref
/// table starts with. A single reverse byte scan: O(n) even on a
/// pathological buffer with many non-matching or non-standalone "xref"
/// occurrences, unlike repeatedly re-searching a shrinking prefix.
fn find_last_valid_xref_table_start(buf: &[u8]) -> Option<usize> {
    const KEYWORD: &[u8] = b"xref";
    if buf.len() < KEYWORD.len() {
        return None;
    }
    let mut pos = buf.len() - KEYWORD.len();
    loop {
        if &buf[pos..pos + KEYWORD.len()] == KEYWORD {
            let before_ok = pos == 0 || buf[pos - 1].is_ascii_whitespace();
            let after_ok = buf
                .get(pos + KEYWORD.len())
                .is_none_or(|c| c.is_ascii_whitespace());
            if before_ok && after_ok && looks_like_xref_subsection_header(buf, pos + KEYWORD.len())
            {
                return Some(pos);
            }
        }
        if pos == 0 {
            return None;
        }
        pos -= 1;
    }
}

/// Checks that `buf[pos..]` starts (after whitespace) with two
/// whitespace-separated runs of ASCII digits — `<start-id> <count>`, the
/// first subsection header of a classic PDF cross-reference table.
fn looks_like_xref_subsection_header(buf: &[u8], pos: usize) -> bool {
    fn skip_ws(buf: &[u8], mut pos: usize) -> usize {
        while buf.get(pos).is_some_and(u8::is_ascii_whitespace) {
            pos += 1;
        }
        pos
    }
    fn skip_digits(buf: &[u8], mut pos: usize) -> usize {
        while buf.get(pos).is_some_and(u8::is_ascii_digit) {
            pos += 1;
        }
        pos
    }

    let pos = skip_ws(buf, pos);
    let after_first_digits = skip_digits(buf, pos);
    if after_first_digits == pos {
        return false; // no start-id
    }
    let sep = skip_ws(buf, after_first_digits);
    if sep == after_first_digits {
        return false; // start-id and count must be whitespace-separated
    }
    let after_count = skip_digits(buf, sep);
    if after_count == sep {
        return false; // no count
    }
    // The count run must end at whitespace/buffer-end, not run into trailing
    // garbage (e.g. a coincidental "xref\n0 6garbage" in stream content).
    buf.get(after_count).is_none_or(u8::is_ascii_whitespace)
}

fn add_repair_candidate(
    candidates: &mut Vec<Vec<u8>>,
    candidate: Option<Vec<u8>>,
    original: &[u8],
) {
    let Some(candidate) = candidate else {
        return;
    };
    if candidate.as_slice() == original {
        return;
    }
    if candidates.iter().any(|existing| existing == &candidate) {
        return;
    }
    candidates.push(candidate);
}

fn append_missing_eof_marker(buf: &[u8]) -> Option<Vec<u8>> {
    if contains_recent_eof_marker(buf) {
        return None;
    }

    let mut end = buf.len();
    while end > 0 && buf[end - 1].is_ascii_whitespace() {
        end -= 1;
    }

    if !buf[..end].ends_with(b"%%EO") {
        return None;
    }

    let mut repaired = Vec::with_capacity(end + 2);
    repaired.extend_from_slice(&buf[..end]);
    repaired.extend_from_slice(b"F\n");
    Some(repaired)
}

fn contains_recent_eof_marker(buf: &[u8]) -> bool {
    let start = buf.len().saturating_sub(1024);
    buf[start..].windows(b"%%EOF".len()).any(|w| w == b"%%EOF")
}

/// Core processing pipeline operating on a pre-loaded document.

#[derive(Debug, thiserror::Error)]
pub enum PdfError {
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
    #[error("PDF parsing error: {0}")]
    Parse(String),
    #[error("PDF is encrypted")]
    Encrypted,
    #[error("Invalid PDF structure")]
    InvalidStructure,
    #[error("Not a PDF: {0}")]
    NotAPdf(String),
}

impl From<lopdf::Error> for PdfError {
    fn from(e: lopdf::Error) -> Self {
        match e {
            lopdf::Error::IO(io_err) => PdfError::Io(io_err),
            lopdf::Error::Decryption(_)
            | lopdf::Error::InvalidPassword
            | lopdf::Error::AlreadyEncrypted
            | lopdf::Error::UnsupportedSecurityHandler(_) => PdfError::Encrypted,
            lopdf::Error::Unimplemented(msg) if msg.contains("encrypted") => PdfError::Encrypted,
            lopdf::Error::Parse(ref pe) if pe.to_string().contains("invalid file header") => {
                PdfError::NotAPdf("invalid PDF file header".to_string())
            }
            lopdf::Error::MissingXrefEntry
            | lopdf::Error::Xref(_)
            | lopdf::Error::IndirectObject { .. }
            | lopdf::Error::ObjectIdMismatch
            | lopdf::Error::InvalidObjectStream(_)
            | lopdf::Error::InvalidOffset(_) => PdfError::InvalidStructure,
            other => PdfError::Parse(other.to_string()),
        }
    }
}

/// Check whether a `lopdf::Error` represents an encryption-related failure.
pub(crate) fn is_encrypted_lopdf_error(e: &lopdf::Error) -> bool {
    matches!(
        e,
        lopdf::Error::Decryption(_)
            | lopdf::Error::InvalidPassword
            | lopdf::Error::AlreadyEncrypted
            | lopdf::Error::UnsupportedSecurityHandler(_)
    ) || matches!(e, lopdf::Error::Unimplemented(msg) if msg.contains("encrypted"))
}

// ---------------------------------------------------------------------------
// PDF validation helpers
// ---------------------------------------------------------------------------

/// Strip UTF-8 BOM and leading ASCII whitespace from a byte slice.
fn strip_bom_and_whitespace(bytes: &[u8]) -> &[u8] {
    let b = if bytes.starts_with(&[0xEF, 0xBB, 0xBF]) {
        &bytes[3..]
    } else {
        bytes
    };
    let start = b
        .iter()
        .position(|&c| !c.is_ascii_whitespace())
        .unwrap_or(b.len());
    &b[start..]
}

/// Case-insensitive prefix check on byte slices.
fn starts_with_ci(haystack: &[u8], needle: &[u8]) -> bool {
    if haystack.len() < needle.len() {
        return false;
    }
    haystack[..needle.len()]
        .iter()
        .zip(needle)
        .all(|(a, b)| a.eq_ignore_ascii_case(b))
}

/// Try to identify what kind of file the bytes represent.
fn detect_file_type_hint(bytes: &[u8]) -> String {
    if bytes.is_empty() {
        return "file is empty".to_string();
    }

    let trimmed = strip_bom_and_whitespace(bytes);

    // HTML
    if starts_with_ci(trimmed, b"<!doctype html")
        || starts_with_ci(trimmed, b"<html")
        || starts_with_ci(trimmed, b"<head")
        || starts_with_ci(trimmed, b"<body")
    {
        return "file appears to be HTML".to_string();
    }

    // XML (but not HTML)
    if trimmed.starts_with(b"<?xml") || trimmed.starts_with(b"<") {
        if starts_with_ci(trimmed, b"<?xml") {
            return "file appears to be XML".to_string();
        }
        if trimmed.starts_with(b"<") && !trimmed.starts_with(b"<%") {
            return "file appears to be XML".to_string();
        }
    }

    // JSON
    if trimmed.starts_with(b"{") || trimmed.starts_with(b"[") {
        return "file appears to be JSON".to_string();
    }

    // PNG
    if bytes.starts_with(&[0x89, 0x50, 0x4E, 0x47]) {
        return "file appears to be a PNG image".to_string();
    }

    // JPEG
    if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        return "file appears to be a JPEG image".to_string();
    }

    // ZIP / Office documents
    if bytes.starts_with(&[0x50, 0x4B, 0x03, 0x04]) {
        return "file appears to be a ZIP archive (possibly an Office document)".to_string();
    }

    // If it looks like mostly printable ASCII/UTF-8, call it plain text
    let sample = &bytes[..bytes.len().min(512)];
    let printable = sample
        .iter()
        .filter(|&&b| b.is_ascii_graphic() || b.is_ascii_whitespace())
        .count();
    if printable > sample.len() * 3 / 4 {
        return "file appears to be plain text".to_string();
    }

    "file is not a PDF".to_string()
}

/// The `%PDF` header must *start* within this many bytes of the buffer.
///
/// mupdf, pdfium and poppler all accept a header that is not at offset 0
/// (leading bytes before the header, e.g. an echoed multipart envelope or a
/// UTF-8 BOM); this mirrors that tolerance with a bounded search.
const PDF_HEADER_SEARCH_WINDOW: usize = 1024;

/// Longest header the locator inspects: `%PDF-M.N` plus its line ending.
const PDF_HEADER_PROBE_LEN: usize = 9;

/// Byte offset of the `%PDF-` header within the first
/// [`PDF_HEADER_SEARCH_WINDOW`] bytes of `buffer`.
///
/// Candidates are ranked by how much they look like a real header line, and
/// by buffer order within a rank: a canonical `%PDF-M.N` line (starting a
/// line and ending at a line break) first, then `%PDF-` followed by a version
/// digit, then any other `%PDF-`. A version-like mention inside leading text
/// (`X-Note: %PDF-1.4`, say) therefore does not outrank the actual header.
/// lopdf's own header parser requires the literal `%PDF-`, so a bare `%PDF`
/// is not a candidate.
fn pdf_header_offset(buffer: &[u8]) -> Option<usize> {
    // Only the start of the marker is bounded by the window; let the marker
    // itself run past it.
    let probe_end = (PDF_HEADER_SEARCH_WINDOW + PDF_HEADER_PROBE_LEN).min(buffer.len());
    let probe = &buffer[..probe_end];

    let mut best: Option<(u8, usize)> = None;
    for (offset, window) in probe
        .windows(b"%PDF-".len())
        .enumerate()
        .take(PDF_HEADER_SEARCH_WINDOW)
    {
        if window != b"%PDF-" {
            continue;
        }
        let version = &probe[offset + b"%PDF-".len()..];
        let at_line_start = offset == 0 || matches!(probe[offset - 1], b'\r' | b'\n');
        let rank = if at_line_start && is_canonical_pdf_version_line(version) {
            return Some(offset);
        } else if version.first().is_some_and(u8::is_ascii_digit) {
            1
        } else {
            2
        };
        if best.is_none_or(|(best_rank, _)| rank < best_rank) {
            best = Some((rank, offset));
        }
    }
    best.map(|(_, offset)| offset)
}

/// `M.N` immediately followed by a line ending (or the end of the probe),
/// i.e. the bytes after `%PDF-` on a canonical header line.
fn is_canonical_pdf_version_line(version: &[u8]) -> bool {
    matches!(version, [major, b'.', minor, rest @ ..]
        if major.is_ascii_digit()
            && minor.is_ascii_digit()
            && rest.first().is_none_or(|b| matches!(b, b'\r' | b'\n')))
}

/// Return `buffer` starting at its `%PDF-` header, dropping any leading bytes.
///
/// Returns `buffer` unchanged when no header is found so the loader reports
/// its own error.
fn strip_leading_bytes_before_header(buffer: &[u8]) -> &[u8] {
    match pdf_header_offset(buffer) {
        Some(offset) if offset > 0 => {
            log::debug!("dropping {offset} leading bytes before the %PDF- header");
            &buffer[offset..]
        }
        _ => buffer,
    }
}

/// Validate that a byte buffer looks like a PDF (has `%PDF-` magic).
///
/// The header must start within the first [`PDF_HEADER_SEARCH_WINDOW`] bytes;
/// see [`pdf_header_offset`]. Leading bytes before it are tolerated here and
/// dropped by the loader.
pub(crate) fn validate_pdf_bytes(buffer: &[u8]) -> Result<(), PdfError> {
    if pdf_header_offset(buffer).is_some() {
        Ok(())
    } else {
        Err(PdfError::NotAPdf(detect_file_type_hint(buffer)))
    }
}

/// Attach `path` to an IO error so a missing input is distinguishable from
/// a missing built-in resource. Relative paths also name the working
/// directory they were resolved against.
pub(crate) fn io_error_at(path: &Path, err: std::io::Error) -> PdfError {
    let location = if path.is_absolute() {
        path.display().to_string()
    } else if let Ok(cwd) = std::env::current_dir() {
        format!("{} (working directory {})", path.display(), cwd.display())
    } else {
        path.display().to_string()
    };
    PdfError::Io(std::io::Error::new(
        err.kind(),
        format!("{location}: {err}"),
    ))
}

/// Read a whole file, reporting `path` in the error.
pub(crate) fn read_file(path: &Path) -> Result<Vec<u8>, PdfError> {
    std::fs::read(path).map_err(|err| io_error_at(path, err))
}

/// Validate that a file on disk looks like a PDF.
///
/// Reads only the header search window and delegates to [`validate_pdf_bytes`].
pub(crate) fn validate_pdf_file<P: AsRef<Path>>(path: P) -> Result<(), PdfError> {
    use std::io::Read;
    let path = path.as_ref();
    let mut file = std::fs::File::open(path).map_err(|err| io_error_at(path, err))?;
    let mut buf = [0u8; PDF_HEADER_SEARCH_WINDOW + PDF_HEADER_PROBE_LEN];
    let n = file.read(&mut buf).map_err(|err| io_error_at(path, err))?;
    validate_pdf_bytes(&buf[..n])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_file_error_names_the_path() {
        let err = validate_pdf_file("this-file-does-not-exist.pdf").unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("this-file-does-not-exist.pdf"),
            "missing-file error should name the path, got {msg}"
        );
        assert!(
            msg.contains("working directory"),
            "relative path should name the working directory, got {msg}"
        );
    }

    #[test]
    fn pdf_header_offset_finds_header_at_start() {
        assert_eq!(pdf_header_offset(b"%PDF-1.4\n%%EOF"), Some(0));
    }

    #[test]
    fn pdf_header_offset_skips_bom_and_whitespace() {
        let mut buf = vec![0xEF, 0xBB, 0xBF, b'\n', b'\t'];
        buf.extend_from_slice(b"%PDF-1.7\n");
        assert_eq!(pdf_header_offset(&buf), Some(5));
    }

    #[test]
    fn pdf_header_offset_finds_header_after_leading_bytes() {
        // Leading bytes before the header, e.g. an echoed multipart envelope.
        let prefix = b"--boundary\r\nContent-Type: application/pdf\r\n\r\n";
        let mut buf = prefix.to_vec();
        buf.extend_from_slice(b"%PDF-1.5\n%%EOF");
        assert_eq!(pdf_header_offset(&buf), Some(prefix.len()));
    }

    #[test]
    fn pdf_header_offset_ignores_bare_marker_in_leading_text() {
        let buf = b"filename=\"%PDF.pdf\"\r\n\r\n%PDF-1.6\n";
        let expected = buf.len() - b"%PDF-1.6\n".len();
        assert_eq!(pdf_header_offset(buf), Some(expected));
        assert_eq!(pdf_header_offset(b"xx%PDF\n1 0 obj"), None);
    }

    #[test]
    fn pdf_header_offset_accepts_dash_without_version_digit() {
        assert_eq!(pdf_header_offset(b"%PDF-\n1 0 obj"), Some(0));
    }

    #[test]
    fn pdf_header_offset_accepts_header_at_window_edge() {
        let mut buf = vec![b' '; PDF_HEADER_SEARCH_WINDOW - 1];
        buf.extend_from_slice(b"%PDF-1.4\n");
        assert_eq!(pdf_header_offset(&buf), Some(PDF_HEADER_SEARCH_WINDOW - 1));
    }

    #[test]
    fn pdf_header_offset_rejects_header_beyond_window() {
        let mut buf = vec![b' '; PDF_HEADER_SEARCH_WINDOW];
        buf.extend_from_slice(b"%PDF-1.4\n");
        assert_eq!(pdf_header_offset(&buf), None);
        assert_eq!(pdf_header_offset(b""), None);
        assert_eq!(pdf_header_offset(b"just some text"), None);
    }

    #[test]
    fn pdf_header_offset_ranks_canonical_header_lines_first() {
        // dashed-only at 0, version digit at 7, canonical lines at 19 and 28.
        let buf = b"%PDF-x\n%PDF-1 note\n%PDF-1.4\n%PDF-2.0\r\n";
        assert_eq!(pdf_header_offset(buf), Some(19));
        // A canonical-looking version mid-line is only a version-digit match.
        let buf = b"X-Note: %PDF-1.4\n%PDF-1.7\n";
        assert_eq!(pdf_header_offset(buf), Some(17));
        assert_eq!(pdf_header_offset(b"%PDF-x\n%PDF-1 note\n"), Some(7));
        assert_eq!(pdf_header_offset(b"%PDF-x\n"), Some(0));

        // Many version-like mentions never outrank the real header line.
        let mut buf = b"x: %PDF-1\n".repeat(50);
        buf.extend_from_slice(b"%PDF-1.4\n");
        assert_eq!(
            pdf_header_offset(&buf),
            Some(buf.len() - b"%PDF-1.4\n".len())
        );
    }

    #[test]
    fn strip_leading_bytes_before_header_slices_to_header() {
        let buf = b"junk\r\n%PDF-1.4\n%%EOF";
        assert_eq!(strip_leading_bytes_before_header(buf), b"%PDF-1.4\n%%EOF");
        let clean = b"%PDF-1.4\n%%EOF";
        assert_eq!(strip_leading_bytes_before_header(clean), clean);
        let none = b"not a pdf";
        assert_eq!(strip_leading_bytes_before_header(none), none);
    }

    #[test]
    fn validate_pdf_bytes_accepts_leading_bytes_and_rejects_text() {
        assert!(validate_pdf_bytes(b"--b\r\n\r\n%PDF-1.4\n").is_ok());
        match validate_pdf_bytes(b"This is plain text mentioning %PDF, not a PDF.") {
            Err(PdfError::NotAPdf(hint)) => assert!(hint.contains("plain text"), "{hint}"),
            other => panic!("expected NotAPdf, got {other:?}"),
        }
    }

    // -- recover_startxref_pointer / find_last_valid_xref_table_start ------
    //
    // Direct unit tests on the byte-level scan, addressing review feedback
    // on #230: a coincidental standalone "xref" token that isn't actually
    // followed by a subsection header (start-id + count) must not be
    // treated as a real table — accepting it would let lopdf "succeed"
    // against a bogus offset and silently return garbled/empty content
    // instead of a clean error.

    #[test]
    fn find_xref_rejects_standalone_token_without_subsection_header() {
        // "xref" appears as a real standalone word, but nothing that looks
        // like "<start-id> <count>" follows it.
        let buf = b"Please refer to the xref appendix for details.";
        assert_eq!(find_last_valid_xref_table_start(buf), None);
    }

    #[test]
    fn find_xref_accepts_real_classic_table_header() {
        let buf = b"garbage\nxref\n0 6\n0000000000 65535 f \n%%EOF";
        let pos = find_last_valid_xref_table_start(buf).expect("should find the real table");
        assert_eq!(&buf[pos..pos + 4], b"xref");
        assert_eq!(&buf[pos..], b"xref\n0 6\n0000000000 65535 f \n%%EOF");
    }

    #[test]
    fn find_xref_skips_coincidental_match_and_finds_real_table_before_it() {
        // A coincidental "xref" (no subsection header) appears *after* the
        // real table in the buffer — the scan must not stop at the first
        // (rightmost) standalone token it finds; it must keep looking
        // backward until one actually validates.
        let buf = b"xref\n0 3\n0000000000 65535 f \ntrailer\nsee the xref\n";
        let pos = find_last_valid_xref_table_start(buf).expect("should find the real table");
        assert_eq!(pos, 0);
    }

    #[test]
    fn find_xref_rejects_substring_of_startxref() {
        // "xref" is a substring of "startxref" but isn't a standalone
        // token there (not preceded by whitespace) — must not match, even
        // though a number immediately follows it.
        let buf = b"startxref\n1234\n%%EOF";
        assert_eq!(find_last_valid_xref_table_start(buf), None);
    }

    #[test]
    fn find_xref_rejects_count_run_with_trailing_garbage() {
        // "xref\n0 6garbage" has the right shape (digits, whitespace,
        // digits) but the count run doesn't end at whitespace/EOF — it
        // runs straight into non-digit garbage, so this must not be
        // accepted as a real subsection header.
        let buf = b"xref\n0 6garbage\n%%EOF";
        assert_eq!(find_last_valid_xref_table_start(buf), None);
    }

    #[test]
    fn recover_startxref_pointer_returns_none_without_a_valid_table() {
        let buf = b"Please refer to the xref appendix for details.";
        assert!(recover_startxref_pointer(buf).is_none());
    }
}
