//! Integration tests for the vendored positioned-text extractor (the
//! position-API subset of upstream's integration tests).

use lite_reader::types::ItemType;
use lite_reader::types::TextLine;
use lite_reader::{
    extract_text, extract_text_with_positions,
    extract_text_with_positions_and_rotations_mem_in_frame,
    extract_text_with_positions_and_rotations_mem_with_options, extract_text_with_positions_mem,
    extract_text_with_positions_mem_with_options, BoldSource, PdfError, PositionFrame,
    PositionOptions, TextItem,
};
use std::collections::HashSet;

/// The `/F1` font object of the PDFs the builders below write unless told
/// otherwise: Helvetica under its standard encoding.
const HELVETICA_FONT: &str = "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>";

fn make_text_pdf(content: &str, media_box: &str) -> Vec<u8> {
    make_text_pdf_with_boxes(content, media_box, None)
}

/// Like [`make_text_pdf`], optionally declaring a `/CropBox` on the page.
fn make_text_pdf_with_boxes(content: &str, media_box: &str, crop_box: Option<&str>) -> Vec<u8> {
    make_text_pdf_with_rotate(content, media_box, crop_box, None, None, HELVETICA_FONT)
}

/// Like [`make_text_pdf_with_boxes`], optionally declaring a `/Rotate` on
/// the page (`page_rotate`) and on the `/Pages` node (`pages_rotate`), with
/// `font_body` as the `/F1` font object.
fn make_text_pdf_with_rotate(
    content: &str,
    media_box: &str,
    crop_box: Option<&str>,
    page_rotate: Option<i64>,
    pages_rotate: Option<i64>,
    font_body: &str,
) -> Vec<u8> {
    let mut pdf = b"%PDF-1.4\n".to_vec();
    let mut offsets = vec![0usize];
    let crop_entry = crop_box
        .map(|b| format!(" /CropBox [{b}]"))
        .unwrap_or_default();
    let page_rotate_entry = page_rotate
        .map(|r| format!(" /Rotate {r}"))
        .unwrap_or_default();
    let pages_rotate_entry = pages_rotate
        .map(|r| format!(" /Rotate {r}"))
        .unwrap_or_default();

    fn add_object(pdf: &mut Vec<u8>, offsets: &mut Vec<usize>, id: usize, body: &str) {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{id} 0 obj\n").as_bytes());
        pdf.extend_from_slice(body.as_bytes());
        pdf.extend_from_slice(b"\nendobj\n");
    }

    add_object(
        &mut pdf,
        &mut offsets,
        1,
        "<< /Type /Catalog /Pages 2 0 R >>",
    );
    add_object(
        &mut pdf,
        &mut offsets,
        2,
        &format!("<< /Type /Pages /Kids [3 0 R] /Count 1{pages_rotate_entry} >>"),
    );
    add_object(
        &mut pdf,
        &mut offsets,
        3,
        &format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [{media_box}]{crop_entry}{page_rotate_entry} /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>"
        ),
    );

    add_object(
        &mut pdf,
        &mut offsets,
        4,
        &format!(
            "<< /Length {} >>\nstream\n{}\nendstream",
            content.len(),
            content
        ),
    );
    add_object(&mut pdf, &mut offsets, 5, font_body);

    let xref_start = pdf.len();
    pdf.extend_from_slice(format!("xref\n0 {}\n", offsets.len()).as_bytes());
    pdf.extend_from_slice(b"0000000000 65535 f \n");
    for offset in offsets.iter().skip(1) {
        pdf.extend_from_slice(format!("{offset:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{}\n%%EOF",
            offsets.len(),
            xref_start
        )
        .as_bytes(),
    );

    pdf
}

fn make_minimal_text_pdf() -> Vec<u8> {
    make_text_pdf(
        "BT /F1 12 Tf 100 700 Td (Hello World) Tj 0 -14 Td (Second Line) Tj 0 -14 Td (Third Line) Tj ET",
        "0 0 612 792",
    )
}

fn truncate_eof_marker(mut pdf: Vec<u8>) -> Vec<u8> {
    assert!(pdf.ends_with(b"%%EOF"));
    pdf.pop();
    pdf
}

// Helper to create test TextItems
fn make_text_item(text: &str, x: f32, y: f32, font_size: f32, page: u32) -> TextItem {
    use lite_reader::types::ItemType;
    TextItem {
        text: text.to_string(),
        x,
        y,
        width: text.len() as f32 * font_size * 0.5,
        height: font_size,
        font: "Helvetica".to_string(),
        font_tag: String::new(),
        legacy_symbol_rewrite: false,
        font_size,
        page,
        is_bold: false,
        is_italic: false,
        font_weight: None,
        bold_source: None,
        fixed_pitch: None,
        fill_color: None,
        stroke_color: None,
        render_mode: None,
        is_underline: false,
        is_strikeout: false,
        layout_strikeout: false,
        rotation: 0.0,
        advance_known: true,
        item_type: ItemType::Text,
        mcid: None,
        baseline_shift: 0.0,
    }
}

// ============================================================================
// Detection Config Tests
// ============================================================================

// ============================================================================
// PdfType Tests
// ============================================================================

// ============================================================================
// TextItem Tests
// ============================================================================

#[test]
fn test_text_item_creation() {
    let item = make_text_item("Hello", 100.0, 700.0, 12.0, 1);
    assert_eq!(item.text, "Hello");
    assert_eq!(item.x, 100.0);
    assert_eq!(item.y, 700.0);
    assert_eq!(item.font_size, 12.0);
    assert_eq!(item.page, 1);
}

#[test]
fn test_text_item_clone() {
    let item = make_text_item("Test", 50.0, 600.0, 14.0, 2);
    let cloned = item.clone();
    assert_eq!(item.text, cloned.text);
    assert_eq!(item.x, cloned.x);
    assert_eq!(item.y, cloned.y);
}

// ============================================================================
// TextLine Tests
// ============================================================================

#[test]
fn test_text_line_text_method() {
    let items = vec![
        make_text_item("Hello", 100.0, 700.0, 12.0, 1),
        make_text_item("World", 160.0, 700.0, 12.0, 1),
    ];
    let line = TextLine {
        items,
        y: 700.0,
        page: 1,
        adaptive_threshold: 0.10,
    };
    assert_eq!(line.text(), "Hello World");
}

#[test]
fn test_text_line_single_item() {
    let items = vec![make_text_item("Single", 100.0, 700.0, 12.0, 1)];
    let line = TextLine {
        items,
        y: 700.0,
        page: 1,
        adaptive_threshold: 0.10,
    };
    assert_eq!(line.text(), "Single");
}

#[test]
fn test_text_line_empty() {
    let line = TextLine {
        items: vec![],
        y: 700.0,
        page: 1,
        adaptive_threshold: 0.10,
    };
    assert_eq!(line.text(), "");
}

// ============================================================================
// Group Into Lines Tests
// ============================================================================

// ============================================================================
// MarkdownOptions Tests
// ============================================================================

// ============================================================================
// Markdown Conversion Tests
// ============================================================================

// ============================================================================
// Markdown From Items Tests
// ============================================================================

// ============================================================================
// Markdown From Lines Tests
// ============================================================================

// ============================================================================
// Error Handling Tests
// ============================================================================

#[test]
fn test_extract_text_nonexistent_file() {
    let result = extract_text("/nonexistent/file.pdf");
    assert!(result.is_err());
}

#[test]
fn test_extract_text_with_positions_nonexistent_file() {
    let result = extract_text_with_positions("/nonexistent/file.pdf");
    assert!(result.is_err());
}

// ============================================================================
// List Pattern Tests
// ============================================================================

// ============================================================================
// Code Detection Tests
// ============================================================================

// ============================================================================
// Monospace Font Detection Tests
// ============================================================================

// ============================================================================
// Header Level Detection Tests
// ============================================================================

// ============================================================================
// Clean Markdown Tests
// ============================================================================

// ============================================================================
// NotAPdf Detection Tests
// ============================================================================

/// Helper: assert that an error is NotAPdf and its message contains the given substring.
fn assert_not_a_pdf(result: Result<impl std::fmt::Debug, PdfError>, expected_hint: &str) {
    match result {
        Err(PdfError::NotAPdf(msg)) => {
            assert!(
                msg.to_lowercase().contains(&expected_hint.to_lowercase()),
                "Expected hint '{}' in NotAPdf message, got: '{}'",
                expected_hint,
                msg,
            );
        }
        other => panic!(
            "Expected Err(NotAPdf) containing '{}', got: {:?}",
            expected_hint, other,
        ),
    }
}

#[test]
fn test_extract_text_mem_uses_container_repair() {
    let pdf = truncate_eof_marker(make_minimal_text_pdf());

    let text = lite_reader::extractor::extract_text_mem(&pdf)
        .expect("plain text extraction should use shared repair loader");

    assert!(text.contains("Hello World"));
}

#[test]
fn test_not_a_pdf_extract_text_with_positions_mem() {
    // Verify extract_text_with_positions_mem is also guarded
    let html = b"<!DOCTYPE html><html><body>content</body></html>";
    let result = lite_reader::extractor::extract_text_with_positions_mem(html);
    assert_not_a_pdf(result, "HTML");
}

#[test]
fn test_not_a_pdf_extract_text_mem() {
    // Verify extract_text_mem is also guarded
    let xml = b"<?xml version=\"1.0\"?><data/>";
    let result = lite_reader::extractor::extract_text_mem(xml);
    assert_not_a_pdf(result, "XML");
}

// ============================================================================
// Snapshot Regression Tests (PDF fixtures)
// ============================================================================

// ============================================================================
// Right-to-left text fixtures (generated by examples/rtl_fixtures.rs)
// ============================================================================

/// The positioned items of a one-page fixture, top line first, with each
/// item's box as `(text, left, right)`.
fn rtl_fixture_lines(fixture: &str) -> Vec<(String, f32, f32)> {
    let mut items = extract_text_with_positions(format!("tests/fixtures/{fixture}.pdf"))
        .unwrap_or_else(|e| panic!("extracting {fixture}: {e}"));
    items.retain(|item| matches!(item.item_type, ItemType::Text));
    items.sort_by(|a, b| b.y.total_cmp(&a.y).then(a.x.total_cmp(&b.x)));
    items
        .into_iter()
        .map(|item| (item.text, item.x, item.x + item.width))
        .collect()
}

/// One merged item per line, reading in logical order, whose box spans the
/// glyphs painted for that line (extents as the generator laid them out).
fn assert_rtl_fixture_lines(fixture: &str, expected: &[(&str, f32, f32)], right_tolerance: f32) {
    let lines = rtl_fixture_lines(fixture);
    let texts: Vec<&str> = lines.iter().map(|(t, _, _)| t.as_str()).collect();
    let expected_texts: Vec<&str> = expected.iter().map(|(t, _, _)| *t).collect();
    assert_eq!(texts, expected_texts, "{fixture}: line texts");
    for ((text, left, right), (_, expected_left, expected_right)) in lines.iter().zip(expected) {
        assert!(
            (left - expected_left).abs() <= 0.6,
            "{fixture}: left edge of {text:?} is {left}, expected {expected_left}"
        );
        assert!(
            (right - expected_right).abs() <= right_tolerance,
            "{fixture}: right edge of {text:?} is {right}, expected {expected_right}"
        );
    }
}

// דוח שנתי 2024
const RTL_HEADING: &str = "\u{05D3}\u{05D5}\u{05D7} \u{05E9}\u{05E0}\u{05EA}\u{05D9} 2024";
// מספר העובדים גדל ב-12% לעומת השנה הקודמת.
const RTL_PERCENT_LINE: &str = "\u{05DE}\u{05E1}\u{05E4}\u{05E8} \u{05D4}\u{05E2}\u{05D5}\u{05D1}\u{05D3}\u{05D9}\u{05DD} \u{05D2}\u{05D3}\u{05DC} \u{05D1}-12% \u{05DC}\u{05E2}\u{05D5}\u{05DE}\u{05EA} \u{05D4}\u{05E9}\u{05E0}\u{05D4} \u{05D4}\u{05E7}\u{05D5}\u{05D3}\u{05DE}\u{05EA}.";
// התקן (IFRS 16) אומץ בשנת 2019.
const RTL_BRACKET_LINE: &str = "\u{05D4}\u{05EA}\u{05E7}\u{05DF} (IFRS 16) \u{05D0}\u{05D5}\u{05DE}\u{05E5} \u{05D1}\u{05E9}\u{05E0}\u{05EA} 2019.";
// הוועדה בחנה את הנתונים במהלך הרבעון השלישי.
const RTL_PARAGRAPH_1: &str = "\u{05D4}\u{05D5}\u{05D5}\u{05E2}\u{05D3}\u{05D4} \u{05D1}\u{05D7}\u{05E0}\u{05D4} \u{05D0}\u{05EA} \u{05D4}\u{05E0}\u{05EA}\u{05D5}\u{05E0}\u{05D9}\u{05DD} \u{05D1}\u{05DE}\u{05D4}\u{05DC}\u{05DA} \u{05D4}\u{05E8}\u{05D1}\u{05E2}\u{05D5}\u{05DF} \u{05D4}\u{05E9}\u{05DC}\u{05D9}\u{05E9}\u{05D9}.";
// הממצאים הוצגו להנהלה, ולאחר דיון אושרו ההמלצות.
const RTL_PARAGRAPH_2: &str = "\u{05D4}\u{05DE}\u{05DE}\u{05E6}\u{05D0}\u{05D9}\u{05DD} \u{05D4}\u{05D5}\u{05E6}\u{05D2}\u{05D5} \u{05DC}\u{05D4}\u{05E0}\u{05D4}\u{05DC}\u{05D4}, \u{05D5}\u{05DC}\u{05D0}\u{05D7}\u{05E8} \u{05D3}\u{05D9}\u{05D5}\u{05DF} \u{05D0}\u{05D5}\u{05E9}\u{05E8}\u{05D5} \u{05D4}\u{05D4}\u{05DE}\u{05DC}\u{05E6}\u{05D5}\u{05EA}.";
// היישום יחל בתחילת השנה הבאה.
const RTL_PARAGRAPH_3: &str = "\u{05D4}\u{05D9}\u{05D9}\u{05E9}\u{05D5}\u{05DD} \u{05D9}\u{05D7}\u{05DC} \u{05D1}\u{05EA}\u{05D7}\u{05D9}\u{05DC}\u{05EA} \u{05D4}\u{05E9}\u{05E0}\u{05D4} \u{05D4}\u{05D1}\u{05D0}\u{05D4}.";

/// Hebrew stored in visual order, one show operator per word painted left
/// to right, with Latin digits and punctuation from a second font and a
/// right-aligned paragraph. Every line reads back in logical order: the
/// number keeps its digits, the percent sign and the hyphen sit where they
/// were written, the bracket pair around the Latin phrase is turned back,
/// and the sentence period follows the year.
#[test]
fn rtl_visual_word_runs_read_in_logical_order() {
    assert_rtl_fixture_lines(
        "rtl_hebrew_visual_words",
        &[
            (RTL_HEADING, 438.27, 540.0),
            (RTL_PERCENT_LINE, 289.81, 540.0),
            (RTL_BRACKET_LINE, 364.03, 540.0),
            (RTL_PARAGRAPH_1, 289.61, 540.0),
            (RTL_PARAGRAPH_2, 272.10, 540.0),
            (RTL_PARAGRAPH_3, 371.87, 540.0),
        ],
        0.6,
    );
}

/// The same lines with their runs shown in reading order — right to left
/// across the line, one text object per run — while each run's glyphs stay
/// in visual order: the page reads exactly as the left-to-right emission
/// does, though its show operators walk the other way.
#[test]
fn rtl_visual_word_runs_shown_in_reading_order_read_alike() {
    assert_rtl_fixture_lines(
        "rtl_hebrew_visual_words_in_reading_order",
        &[
            (RTL_HEADING, 438.27, 540.0),
            (RTL_PERCENT_LINE, 289.81, 540.0),
            (RTL_BRACKET_LINE, 364.03, 540.0),
            (RTL_PARAGRAPH_1, 289.61, 540.0),
            (RTL_PARAGRAPH_2, 272.10, 540.0),
            (RTL_PARAGRAPH_3, 371.87, 540.0),
        ],
        0.6,
    );
}

// הספרייה פתוחה בכָל ימות השבוע (one vowel point, kept after its base)
// הקוראים מוזמנים להשאיל ספרים
// ההרשמה נעשית בדלפק הכניסה

/// Hebrew positioned one glyph per show operator, painted left to right,
/// with declared glyph widths narrower than the painted advances: letters
/// cluster into words by the line's own gap distribution instead of taking
/// a word space after every wide letter, and the embedded numbers keep
/// their digits together. The boxes end short of the last glyph by the
/// width mismatch.
#[test]
fn rtl_glyph_by_glyph_text_clusters_into_words() {
    assert_rtl_fixture_lines(
        "rtl_hebrew_glyph_by_glyph",
        &[
            // שוק העבודה השתנה בעשור האחרון
            (
                "\u{05E9}\u{05D5}\u{05E7} \u{05D4}\u{05E2}\u{05D1}\u{05D5}\u{05D3}\u{05D4} \u{05D4}\u{05E9}\u{05EA}\u{05E0}\u{05D4} \u{05D1}\u{05E2}\u{05E9}\u{05D5}\u{05E8} \u{05D4}\u{05D0}\u{05D7}\u{05E8}\u{05D5}\u{05DF}",
                361.91,
                540.0,
            ),
            // בשנת 2023 נוספו 1,250 משרות חדשות
            (
                "\u{05D1}\u{05E9}\u{05E0}\u{05EA} 2023 \u{05E0}\u{05D5}\u{05E1}\u{05E4}\u{05D5} 1,250 \u{05DE}\u{05E9}\u{05E8}\u{05D5}\u{05EA} \u{05D7}\u{05D3}\u{05E9}\u{05D5}\u{05EA}",
                342.17,
                540.0,
            ),
            // הדוח המלא זמין באתר (PDF)
            (
                "\u{05D4}\u{05D3}\u{05D5}\u{05D7} \u{05D4}\u{05DE}\u{05DC}\u{05D0} \u{05D6}\u{05DE}\u{05D9}\u{05DF} \u{05D1}\u{05D0}\u{05EA}\u{05E8} (PDF)",
                391.86,
                540.0,
            ),
        ],
        2.0,
    );
}

/// Hebrew and Arabic lines with Latin phrases, Latin and Arabic-Indic
/// digits, and a Latin sentence quoting a Hebrew word: each line reads in
/// its own base direction with the embedded runs the other way round.
#[test]
fn rtl_mixed_direction_lines_read_in_their_own_direction() {
    assert_rtl_fixture_lines(
        "rtl_mixed_direction",
        &[
            // המסמך נכתב על ידי Open Data Team בשנת 2025
            (
                "\u{05D4}\u{05DE}\u{05E1}\u{05DE}\u{05DA} \u{05E0}\u{05DB}\u{05EA}\u{05D1} \u{05E2}\u{05DC} \u{05D9}\u{05D3}\u{05D9} Open Data Team \u{05D1}\u{05E9}\u{05E0}\u{05EA} 2025",
                283.24,
                540.0,
            ),
            // التقرير السنوي 2024
            (
                "\u{0627}\u{0644}\u{062A}\u{0642}\u{0631}\u{064A}\u{0631} \u{0627}\u{0644}\u{0633}\u{0646}\u{0648}\u{064A} 2024",
                408.34,
                540.0,
            ),
            // بلغ عدد الطلاب ١٢٥٠ في عام ٢٠٢٤
            (
                "\u{0628}\u{0644}\u{063A} \u{0639}\u{062F}\u{062F} \u{0627}\u{0644}\u{0637}\u{0644}\u{0627}\u{0628} \u{0661}\u{0662}\u{0665}\u{0660} \u{0641}\u{064A} \u{0639}\u{0627}\u{0645} \u{0662}\u{0660}\u{0662}\u{0664}",
                343.07,
                540.0,
            ),
            (
                "The word \u{05E9}\u{05DC}\u{05D5}\u{05DD} means peace",
                72.0,
                227.57,
            ),
        ],
        0.6,
    );
}

/// Arabic shaped into presentation forms and stored in visual order, the
/// font mapping its glyphs to the presentation-form code points: the text
/// comes back as base letters in reading order, the lam-alef ligature as
/// its two letters, with Arabic-Indic digits, the percent sign, a Latin
/// word in brackets and a time.
#[test]
fn rtl_arabic_presentation_forms_read_as_letters() {
    let expected = [
        // كتاب جديد للطلاب
        (
            "\u{0643}\u{062A}\u{0627}\u{0628} \u{062C}\u{062F}\u{064A}\u{062F} \u{0644}\u{0644}\u{0637}\u{0644}\u{0627}\u{0628}",
            451.16,
            540.0,
        ),
        // النسبة ٢٥٪ من المجموع
        (
            "\u{0627}\u{0644}\u{0646}\u{0633}\u{0628}\u{0629} \u{0662}\u{0665}\u{066A} \u{0645}\u{0646} \u{0627}\u{0644}\u{0645}\u{062C}\u{0645}\u{0648}\u{0639}",
            426.70,
            540.0,
        ),
        // الاجتماع (Zoom) في الساعة 10:30
        (
            "\u{0627}\u{0644}\u{0627}\u{062C}\u{062A}\u{0645}\u{0627}\u{0639} (Zoom) \u{0641}\u{064A} \u{0627}\u{0644}\u{0633}\u{0627}\u{0639}\u{0629} 10:30",
            375.20,
            540.0,
        ),
    ];
    assert_rtl_fixture_lines("rtl_arabic_presentation_forms", &expected, 0.6);
    for (text, _, _) in rtl_fixture_lines("rtl_arabic_presentation_forms") {
        assert!(
            !text
                .chars()
                .any(|c| matches!(c, '\u{FB50}'..='\u{FDFF}' | '\u{FE70}'..='\u{FEFE}')),
            "presentation forms must be normalized: {text:?}"
        );
    }
}

// ============================================================================
// Symbolic fonts and base encodings (generated by examples/symbolic_font_fixtures.rs)
// ============================================================================

/// The text items of a one-page fixture, top line first.
fn fixture_line_texts(fixture: &str) -> Vec<String> {
    let mut items = extract_text_with_positions(format!("tests/fixtures/{fixture}.pdf"))
        .unwrap_or_else(|e| panic!("extracting {fixture}: {e}"));
    items.retain(|item| matches!(item.item_type, ItemType::Text));
    items.sort_by(|a, b| b.y.total_cmp(&a.y).then(a.x.total_cmp(&b.x)));
    items.into_iter().map(|item| item.text).collect()
}

/// Two lines of 4.7 pt type on a 4.5 pt pitch — a stacked table header —
/// each shown glyph by glyph, keep their own lines and read in order; a
/// fixed 5 pt window put them in one line and interleaved their glyphs
/// along the baseline. The same lines shown as whole strings read the same,
/// as they always did, and the control pair 6 pt apart is unchanged.
#[test]
fn small_stacked_lines_shown_glyph_by_glyph_keep_their_own_lines() {
    let expected = ["Apples Picked", "Oranges Sold", "Water Usage", "Energy Mix"];
    assert_eq!(fixture_line_texts("stacked_header_glyph_runs"), expected);
    assert_eq!(fixture_line_texts("stacked_header_string_runs"), expected);
}

/// Non-embedded Symbol and ZapfDingbats without an `/Encoding` read through
/// their built-in encodings — Greek letters, angle brackets, an arrow, check
/// marks — instead of as the Latin letters at the same codes. A Symbol font
/// with `/Differences` reads the codes it names through them and the rest
/// through the built-in encoding. A named encoding replaces the built-in
/// one, also when the name is an indirect object; the built-in encoding
/// named outright is the built-in encoding.
#[test]
fn symbol_fonts_decode_through_their_builtin_encodings() {
    assert_eq!(
        fixture_line_texts("symbol_builtin_encoding"),
        [
            "\u{03B1}\u{03B2}\u{03B3}\u{03B4} \u{2329}\u{232A} \u{2192}",
            "\u{2713}\u{2714}",
            "\u{03C9}\u{03B2}",
            "abgd",
            "\u{03B1}\u{03B2}\u{03B3}\u{03B4}",
        ]
    );
}

/// An encoding dictionary that names a `/BaseEncoding` and carries no
/// `/Differences` — inline, as an indirect object, MacRoman — decodes the
/// accented letters that the base encoding places above 0x7F, which
/// StandardEncoding leaves undefined or maps elsewhere; with `/Differences`
/// on top the named codes still win.
#[test]
fn base_encoding_applies_without_differences() {
    assert_eq!(
        fixture_line_texts("base_encoding_without_differences"),
        [
            "A\u{00F1}o caf\u{00E9} se\u{00F1}al \u{00FC}ber fa\u{00E7}ade",
            "A\u{00F1}o caf\u{00E9} se\u{00F1}al \u{00FC}ber fa\u{00E7}ade",
            "A\u{00F1}o caf\u{00E9}",
            "\u{0391}\u{00F1}o caf\u{00E9} se\u{00F1}al \u{00FC}ber fa\u{00E7}ade",
        ]
    );
}

/// Embedded TrueType programs without ToUnicode: a symbolic one decodes
/// through its glyph names (`uniXXXX` and Adobe Glyph List forms) rather
/// than the private-use code points of its (3,0) cmap, and `/Differences`
/// names of the `gNN`/`glyphNN` form resolve to the glyphs they index
/// through the font's (3,1) cmap — unless the program itself names a glyph
/// that way, in which case that glyph is meant.
#[test]
fn embedded_fonts_decode_through_glyph_names_and_indexes() {
    assert_eq!(
        fixture_line_texts("glyph_names_in_embedded_fonts"),
        [
            "\u{03B1}\u{03B2}\u{03B3}\u{03C9}",
            "\u{03B4}\u{03B5}\u{03B6}",
            "\u{03B6}\u{03B5}"
        ]
    );
}

/// `/Differences` names that spell a ligature by its components (`f_t`,
/// `f_f_i`, `T_h`, `t_z`), with a suffix (`a.sc`, `f_i.liga`) or as a `uni`
/// sequence (`uni00660069`) read as the letters they join instead of being
/// dropped as unknown names.
#[test]
fn component_ligature_names_read_as_their_letters() {
    assert_eq!(
        fixture_line_texts("ligature_glyph_names"),
        ["ft ffi Th a fi fi tz"]
    );
}

/// Positioned items expose the marker geometry: unfused runs carry a
/// positive `baseline_shift` and snap to the body baseline via `line_y`.
#[test]
fn test_positions_author_block_superscripts_expose_baseline_shift() {
    let buf = std::fs::read("tests/fixtures/author_block_superscripts.pdf").unwrap();
    let items = extract_text_with_positions_mem(&buf).unwrap();

    let flagged: Vec<&TextItem> = items.iter().filter(|it| it.is_script()).collect();
    let flagged_texts: Vec<&str> = flagged.iter().map(|it| it.text.as_str()).collect();
    for expected in ["1,2,3", "2,4", "2,*", "1,4", "3,4", "*"] {
        assert!(
            flagged_texts.contains(&expected),
            "expected {expected:?} among flagged runs {flagged_texts:?}"
        );
    }
    for item in &flagged {
        assert!(item.baseline_shift > 0.0, "raised marker: {item:?}");
    }
    let marker = flagged.iter().find(|it| it.text == "1,2,3").unwrap();
    let name = items.iter().find(|it| it.text == "Yibo Yan").unwrap();
    assert!(
        (marker.line_y() - name.y).abs() < 0.01,
        "marker snaps to its name's baseline"
    );
    assert!(
        (marker.baseline_shift - 4.3).abs() < 0.05,
        "shift is the raw raise: {}",
        marker.baseline_shift
    );

    // Fused runs carry no shift and no separate item (the name arrives
    // already merged with the body comma before it).
    assert!(items
        .iter()
        .any(|it| it.text.ends_with("Jiahao Huo¹") && !it.is_script()));
    assert!(items
        .iter()
        .any(|it| it.text.starts_with("¹Hong Kong University") && !it.is_script()));
    assert!(items.iter().any(|it| it.text == "See note¹²"));
    assert!(items.iter().any(|it| it.text == "Water is H₂"));
    assert!(!items
        .iter()
        .any(|it| it.text == "12" || it.text == "1" || it.text == "2"));
}

// ============================================================================
// Pages Needing OCR Tests
// ============================================================================

#[test]
fn test_tagged_pdf_text_items_carry_mcid() {
    let buf = std::fs::read("tests/fixtures/firecrawl_docs_tagged.pdf").unwrap();
    let items = lite_reader::extractor::extract_text_with_positions_mem(&buf).unwrap();
    assert!(
        items.iter().any(|i| i.mcid.is_some()),
        "Tagged PDF text items should carry Marked Content IDs"
    );
}

// =========================================================================
// extract_text_in_regions_mem tests
// =========================================================================

fn assert_close(actual: f32, expected: f32) {
    assert!(
        (actual - expected).abs() < 0.75,
        "expected {actual} to be close to {expected}"
    );
}

// =========================================================================
// extract_tables_with_structure_auto_mem tests (TSR + heuristic fallback)
// =========================================================================

// =========================================================================
// extract_pages_markdown_mem tests
// =========================================================================

// ============================================================================
// PROBE: investigate dense-cell text-assignment failure mode (failure mode 2)
// ============================================================================

// ============================================================================
// PROPER TEST: synthetic Type0/Identity-H PDF with malformed ToUnicode CMap
// ============================================================================
//
// Complements the existing real-PDF fixture `shinagawa_identity_h.pdf` by
// building a minimal Type0 / Identity-H font in process. We control:
//   * the byte stream emitted by Tj (a 2-byte CID containing one high byte),
//   * the malformed ToUnicode contents (junk bytes that won't parse), and
//   * the DescendantFonts shape (just enough for `parse_type0_widths` to set
//     `is_cid=true`, which is what the new guard in `extract_text_from_operand`
//     keys off of).
// No fixture file or external license to worry about.

// ============================================================================
// Type0/Identity-H font whose ToUnicode CMap has gaps
// ============================================================================

/// A Type0/Identity-H font added to `doc` as `add_type0_font_with_tounicode_ranges`
/// makes it, under the ToUnicode CMap text `cmap`.
fn add_type0_font_with_tounicode_cmap(
    doc: &mut lopdf::Document,
    cmap: String,
    highest_code: u16,
) -> lopdf::ObjectId {
    use lopdf::{dictionary, Object, Stream};

    let font_file = minimal_truetype_subset(usize::from(highest_code));
    let font_file_id = doc.add_object(Stream::new(
        dictionary! { "Length1" => font_file.len() as i64 },
        font_file,
    ));
    let descriptor_id = doc.add_object(dictionary! {
        "Type" => "FontDescriptor",
        "FontName" => "AAAAAA+Subset",
        "Flags" => 4,
        "FontBBox" => vec![0.into(), 0.into(), 600.into(), 700.into()],
        "ItalicAngle" => 0,
        "Ascent" => 700,
        "Descent" => 0,
        "CapHeight" => 700,
        "StemV" => 80,
        "FontFile2" => font_file_id,
    });
    let cid_font_id = doc.add_object(dictionary! {
        "Type" => "Font",
        "Subtype" => "CIDFontType2",
        "BaseFont" => "AAAAAA+Subset",
        "CIDSystemInfo" => dictionary! {
            "Registry" => Object::string_literal("Adobe"),
            "Ordering" => Object::string_literal("Identity"),
            "Supplement" => 0,
        },
        "FontDescriptor" => descriptor_id,
        "DW" => 600,
        "CIDToGIDMap" => "Identity",
    });
    let cmap_id = doc.add_object(Stream::new(dictionary! {}, cmap.into_bytes()));
    doc.add_object(dictionary! {
        "Type" => "Font",
        "Subtype" => "Type0",
        "BaseFont" => "AAAAAA+Subset",
        "Encoding" => "Identity-H",
        "DescendantFonts" => vec![cid_font_id.into()],
        "ToUnicode" => cmap_id,
    })
}

/// A US-letter page box, in points.
const LETTER_BOX: [i64; 4] = [0, 0, 612, 792];

/// A page of `content` added to `doc` under the page tree `pages_id`, with
/// `media_box`, `crop_box` when given, and the fonts named in `fonts`;
/// returns the page's id.
fn add_page(
    doc: &mut lopdf::Document,
    pages_id: lopdf::ObjectId,
    content: &str,
    media_box: [i64; 4],
    crop_box: Option<[i64; 4]>,
    fonts: &[(&str, lopdf::ObjectId)],
) -> lopdf::ObjectId {
    use lopdf::{dictionary, Object, Stream};

    let boxed = |b: [i64; 4]| -> Object { Object::Array(b.iter().map(|&v| v.into()).collect()) };
    let content_id = doc.add_object(Stream::new(dictionary! {}, content.as_bytes().to_vec()));
    let mut font_dict = lopdf::Dictionary::new();
    for &(name, id) in fonts {
        font_dict.set(name, id);
    }
    let mut page = dictionary! {
        "Type" => "Page",
        "Parent" => pages_id,
        "MediaBox" => boxed(media_box),
        "Resources" => dictionary! { "Font" => font_dict },
        "Contents" => content_id,
    };
    if let Some(crop_box) = crop_box {
        page.set("CropBox", boxed(crop_box));
    }
    doc.add_object(page)
}

/// `doc` finished with the page tree `pages_id` over `kids` and a catalog,
/// serialized.
fn finish_document(
    mut doc: lopdf::Document,
    pages_id: lopdf::ObjectId,
    kids: Vec<lopdf::ObjectId>,
) -> Vec<u8> {
    use lopdf::dictionary;

    let count = kids.len() as i64;
    doc.objects.insert(
        pages_id,
        dictionary! {
            "Type" => "Pages",
            "Kids" => kids.into_iter().map(Into::into).collect::<Vec<lopdf::Object>>(),
            "Count" => count,
        }
        .into(),
    );
    let catalog_id = doc.add_object(dictionary! {
        "Type" => "Catalog",
        "Pages" => pages_id,
    });
    doc.trailer.set("Root", catalog_id);

    let mut bytes = Vec::new();
    doc.save_to(&mut bytes).unwrap();
    bytes
}

// ============================================================================
// Image XObject emission
// ============================================================================

/// Build a minimal PDF containing one Image XObject placed at a known CTM.
/// `image_ctm` is the 6-element matrix applied to the unit square by the
/// `Do` operator (per PDF spec section 8.9.5 "Image Coordinate System").
/// For an axis-aligned image at `(x, y)` with size `w × h`, that's
/// `[w, 0, 0, h, x, y]`.
fn make_pdf_with_image(image_ctm: [f32; 6]) -> Vec<u8> {
    let mut pdf = b"%PDF-1.4\n".to_vec();
    let mut offsets = vec![0usize];

    fn add_object(pdf: &mut Vec<u8>, offsets: &mut Vec<usize>, id: usize, body: &str) {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{id} 0 obj\n").as_bytes());
        pdf.extend_from_slice(body.as_bytes());
        pdf.extend_from_slice(b"\nendobj\n");
    }
    fn add_stream_object(
        pdf: &mut Vec<u8>,
        offsets: &mut Vec<usize>,
        id: usize,
        dict: &str,
        stream_bytes: &[u8],
    ) {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{id} 0 obj\n").as_bytes());
        pdf.extend_from_slice(
            format!("<< {} /Length {} >>\nstream\n", dict, stream_bytes.len()).as_bytes(),
        );
        pdf.extend_from_slice(stream_bytes);
        pdf.extend_from_slice(b"\nendstream\nendobj\n");
    }

    // 1: catalog → 2: pages → 3: page with XObject /Im0 → 4: content stream
    // 5: font → 6: image XObject (1×1 grayscale)
    add_object(
        &mut pdf,
        &mut offsets,
        1,
        "<< /Type /Catalog /Pages 2 0 R >>",
    );
    add_object(
        &mut pdf,
        &mut offsets,
        2,
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
    );
    add_object(
        &mut pdf,
        &mut offsets,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
         /Resources << /Font << /F1 5 0 R >> /XObject << /Im0 6 0 R >> >> \
         /Contents 4 0 R >>",
    );
    let [a, b, c, d, e, f] = image_ctm;
    // BT/ET around a small text item just so the page isn't classified as
    // image-only (which would route to a different code path). Then save
    // graphics state, apply the image CTM, invoke Im0, restore.
    let content = format!(
        "BT /F1 12 Tf 100 700 Td (Hi) Tj ET\nq {} {} {} {} {} {} cm /Im0 Do Q",
        a, b, c, d, e, f
    );
    add_stream_object(&mut pdf, &mut offsets, 4, "", content.as_bytes());
    add_object(
        &mut pdf,
        &mut offsets,
        5,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    );
    // 1×1 grayscale image; the single byte is mid-gray. Contents don't
    // matter to the extractor — it only cares about the XObject's
    // /Subtype and the CTM at the `Do` operator.
    let image_pixel = [128u8];
    add_stream_object(
        &mut pdf,
        &mut offsets,
        6,
        "/Type /XObject /Subtype /Image /Width 1 /Height 1 \
         /ColorSpace /DeviceGray /BitsPerComponent 8",
        &image_pixel,
    );

    let xref_start = pdf.len();
    pdf.extend_from_slice(format!("xref\n0 {}\n", offsets.len()).as_bytes());
    pdf.extend_from_slice(b"0000000000 65535 f \n");
    for offset in offsets.iter().skip(1) {
        pdf.extend_from_slice(format!("{offset:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{}\n%%EOF",
            offsets.len(),
            xref_start
        )
        .as_bytes(),
    );
    pdf
}

#[test]
fn test_image_xobject_bbox_handles_rotated_ctm() {
    // 90° rotation CTM: a unit square at the origin maps to a square
    // rotated counter-clockwise about (0,0), then translated to (200, 300).
    // For a 100×100 image, that's CTM = [0, 100, -100, 0, 200, 300]
    // (apply the rotation: (1,0) → (0,100); (0,1) → (-100,0)).
    // The page-space corners are:
    //   (0,0) → (200, 300)
    //   (1,0) → (200, 400)
    //   (1,1) → (100, 400)
    //   (0,1) → (100, 300)
    // → AABB: x=100..200 (w=100), y=300..400 (h=100).
    let pdf = make_pdf_with_image([0.0, 100.0, -100.0, 0.0, 200.0, 300.0]);
    let items = extract_text_with_positions_mem(&pdf).expect("extract");
    let img = items
        .iter()
        .find(|i| matches!(i.item_type, ItemType::Image))
        .expect("image item");
    assert!((img.x - 100.0).abs() < 0.01, "x={}", img.x);
    assert!((img.y - 300.0).abs() < 0.01, "y={}", img.y);
    assert!((img.width - 100.0).abs() < 0.01, "width={}", img.width);
    assert!((img.height - 100.0).abs() < 0.01, "height={}", img.height);
}

// =========================================================================
// Rotated text-run geometry (fixture: rotated_margin_stamp.pdf)
// =========================================================================

/// An upright Letter page with a title, a two-column body, and a 20pt
/// arXiv-style identifier shown with a 90° counter-clockwise text matrix
/// (`0 1 -1 0 32 200 Tm`) along the left margin, reading bottom to top.
const ROTATED_STAMP_FIXTURE: &str = "tests/fixtures/rotated_margin_stamp.pdf";
const ROTATED_STAMP_TEXT: &str = "arXiv:2301.00001v1 [cs.CL] 1 Jan 2023";

#[test]
fn test_rotated_margin_run_has_tall_thin_box_and_rotation() {
    let items = extract_text_with_positions(ROTATED_STAMP_FIXTURE).unwrap();
    let stamp = items
        .iter()
        .find(|i| i.text == ROTATED_STAMP_TEXT)
        .expect("stamp item");
    assert!(
        (stamp.rotation - 90.0).abs() < 1e-3,
        "rotation = {}",
        stamp.rotation
    );
    assert!(!stamp.is_horizontal());
    // The glyphs extend one em to the left of the baseline drawn at x = 32,
    // and the run starts at y = 200 then advances up the page.
    assert!((stamp.x - 12.0).abs() < 0.05, "x = {}", stamp.x);
    assert!((stamp.width - 20.0).abs() < 0.05, "width = {}", stamp.width);
    assert!((stamp.y - 200.0).abs() < 0.05, "y = {}", stamp.y);
    assert!(
        stamp.height > 300.0 && stamp.height < 500.0,
        "height = {}",
        stamp.height
    );
    assert!(
        stamp.height > 10.0 * stamp.width,
        "box must be tall and thin, got {}x{}",
        stamp.width,
        stamp.height
    );
    assert_eq!(stamp.font_size, 20.0);

    // Upright body text keeps the historical box: baseline y, em height,
    // advance width, no rotation.
    let body = items
        .iter()
        .find(|i| i.text.starts_with("The quick brown fox"))
        .expect("body item");
    assert_eq!(body.rotation, 0.0);
    assert!(body.is_horizontal());
    assert_eq!((body.x, body.y, body.height), (72.0, 690.0, 11.0));
    assert!(
        body.width > 150.0 && body.width < 250.0,
        "width = {}",
        body.width
    );

    assert!(
        items
            .iter()
            .filter(|i| !i.text.trim().is_empty())
            .all(|i| i.width > 0.0),
        "no run with glyphs may be zero-width"
    );
}

// =========================================================================
// Coordinate frame: positions and regions share the visible page box
// =========================================================================

fn find_item<'a>(items: &'a [TextItem], text: &str) -> &'a TextItem {
    items
        .iter()
        .find(|item| item.text.trim() == text)
        .unwrap_or_else(|| panic!("no item with text {text:?} in {items:#?}"))
}

#[test]
fn test_positions_unchanged_when_cropbox_matches_mediabox() {
    // Origin MediaBox, no CropBox: raw coordinates pass through untouched.
    let content = "BT /F1 12 Tf 72 700 Td (Anchor) Tj ET";
    let items = extract_text_with_positions_mem(&make_text_pdf(content, "0 0 612 792")).unwrap();
    let anchor = find_item(&items, "Anchor");
    assert_close(anchor.x, 72.0);
    assert_close(anchor.y, 700.0);

    // An explicit CropBox equal to the MediaBox changes nothing either.
    let buf = make_text_pdf_with_boxes(content, "0 0 612 792", Some("0 0 612 792"));
    let items = extract_text_with_positions_mem(&buf).unwrap();
    let anchor = find_item(&items, "Anchor");
    assert_close(anchor.x, 72.0);
    assert_close(anchor.y, 700.0);

    // Real fixture without a CropBox: pinned to the previous output.
    let buf = std::fs::read("tests/fixtures/thermo-freon12.pdf").unwrap();
    let items = extract_text_with_positions_mem(&buf).unwrap();
    let title = items
        .iter()
        .find(|item| item.page == 1 && item.text == "Technical Information")
        .expect("title item");
    assert_close(title.x, 314.25);
    assert_close(title.y, 645.0);
}

fn clipped_run_items(content: &str) -> Vec<TextItem> {
    extract_text_with_positions_mem(&make_text_pdf(content, "0 0 300 300")).unwrap()
}

fn clipped_field(clip: &str, x: f32, text: &str) -> String {
    format!("q {clip} BT /F1 12 Tf 1 0 0 1 {x} 100 Tm ({text}) Tj ET Q\n")
}

#[test]
fn separated_rectangular_clips_preserve_independent_measured_runs() {
    let content = clipped_field("50 98 31 15 re W n", 50.0, "Alpha")
        + &clipped_field("84 98 25 15 re W* n", 84.0, "Beta")
        + &clipped_field("112 98 45 15 re W n", 112.0, "Gamma");
    let items = clipped_run_items(&content);
    assert_eq!(
        items.iter().map(|i| i.text.as_str()).collect::<Vec<_>>(),
        ["Alpha", "Beta", "Gamma"]
    );
    assert!(items.iter().all(|i| i.advance_known));
    assert_eq!(
        items.iter().map(|i| i.x).collect::<Vec<_>>(),
        [50.0, 84.0, 112.0]
    );
}

#[test]
fn same_touching_overlapping_and_unknown_clips_keep_existing_merges() {
    for (left, right) in [
        ("50 98 100 15 re W n", "50 98 100 15 re W n"),
        ("50 98 34 15 re W n", "84 98 25 15 re W n"),
        ("50 98 36 15 re W n", "84 98 25 15 re W n"),
        ("", ""),
        ("50 98 31 15 re W n", ""),
        ("", "84 98 25 15 re W n"),
        ("50 98 31 15 re W n", "84 98 m 109 98 l 109 113 l h W n"),
        ("50 98 31 15 re W n", "84 98 25 15 re 200 0 1 1 re W n"),
    ] {
        let content = clipped_field(left, 50.0, "Alpha") + &clipped_field(right, 84.0, "Beta");
        let items = clipped_run_items(&content);
        assert_eq!(items.len(), 1, "{left} / {right}: {items:?}");
        assert_eq!(items[0].text, "Alpha Beta");
    }
    let currency = clipped_field("50 98 9 15 re W n", 50.0, "$")
        + &clipped_field("59 98 20 15 re W n", 59.0, "60");
    assert_eq!(clipped_run_items(&currency)[0].text, "$ 60");
}

#[test]
fn clipping_preserves_prose_and_text_operator_fragments_within_one_clip() {
    let prose = "q 40 90 150 40 re W n BT /F1 12 Tf 50 100 Td [(Al) (pha)] TJ ET \
        q BT /F1 12 Tf 84 100 Td (Beta) Tj ET Q Q";
    assert_eq!(clipped_run_items(prose)[0].text, "Alpha Beta");
    // Each source word belongs to its own separated clip, regardless of whether
    // downstream layout uses the words as prose or as fields.
    let fields = clipped_field("50 98 31 15 re W n", 50.0, "Alpha")
        + &clipped_field("84 98 31 15 re W n", 84.0, "Alpha");
    assert_eq!(
        clipped_run_items(&fields)
            .iter()
            .map(|i| i.text.as_str())
            .collect::<Vec<_>>(),
        ["Alpha", "Alpha"]
    );
}

#[test]
fn clip_sidecar_stays_aligned_across_skipped_text_and_graphics_restore() {
    let content = clipped_field("50 98 31 15 re W n", 50.0, "Alpha")
        + "BT /F1 12 Tf 3 Tr (Hidden) Tj () TJ ET\n"
        + &clipped_field("84 98 25 15 re W n", 84.0, "Beta");
    let items = clipped_run_items(&content);
    assert_eq!(
        items.iter().map(|i| i.text.as_str()).collect::<Vec<_>>(),
        ["Alpha", "Beta"]
    );
}

#[test]
fn nested_clips_and_transformed_paths_preserve_only_proven_boundaries() {
    let left = "q 0 0 200 200 re W n 50 98 31 15 re W n \
        1 0 0 1 10 0 cm BT /F1 12 Tf 40 100 Td (Alpha) Tj ET Q\n";
    let right = "q 2 0 0 1 0 0 cm 42 98 12.5 15 re W n \
        0.5 0 0 1 0 0 cm BT /F1 12 Tf 84 100 Td (Beta) Tj ET Q";
    let items = clipped_run_items(&(left.to_string() + right));
    assert_eq!(
        items.iter().map(|i| i.text.as_str()).collect::<Vec<_>>(),
        ["Alpha", "Beta"]
    );
}

#[test]
fn partially_clipped_or_unmeasured_advances_do_not_prove_a_boundary() {
    let content = clipped_field("50 98 15 15 re W n", 50.0, "Alpha")
        + &clipped_field("84 98 25 15 re W n", 84.0, "Beta");
    assert_eq!(clipped_run_items(&content)[0].text, "Alpha Beta");
    let content = clipped_field("50 98 31 15 re W n", 50.0, "Alpha")
        + &clipped_field("84 98 25 15 re W n", 84.0, "Beta");
    let bytes = make_text_pdf(&content, "0 0 300 300");
    let unknown_font = String::from_utf8(bytes)
        .unwrap()
        .replace("/Helvetica", "/UnknownXX");
    let items = extract_text_with_positions_mem(unknown_font.as_bytes()).unwrap();
    assert_eq!(items.len(), 1);
    assert!(!items[0].advance_known);
}

#[test]
fn clip_provenance_does_not_guess_form_or_actual_text_boundaries() {
    use lopdf::{dictionary, Object, Stream};
    let content = "q 50 98 31 15 re W n /A Do Q q 84 98 25 15 re W n /B Do Q";
    let mut doc = lopdf::Document::load_mem(&make_text_pdf(content, "0 0 300 300")).unwrap();
    let a = doc.add_object(Stream::new(
        dictionary! {
            "Type" => "XObject", "Subtype" => "Form",
            "BBox" => vec![0.into(),0.into(),300.into(),300.into()],
        },
        b"BT /F1 12 Tf 50 100 Td (Alpha) Tj ET".to_vec(),
    ));
    let b = doc.add_object(Stream::new(
        dictionary! {
            "Type" => "XObject", "Subtype" => "Form",
            "BBox" => vec![0.into(),0.into(),300.into(),300.into()],
        },
        b"BT /F1 12 Tf 84 100 Td (Beta) Tj ET".to_vec(),
    ));
    let page_id = doc.get_pages()[&1];
    doc.get_dictionary_mut(page_id)
        .unwrap()
        .get_mut(b"Resources")
        .unwrap()
        .as_dict_mut()
        .unwrap()
        .set(
            "XObject",
            dictionary! {"A"=>Object::Reference(a),"B"=>Object::Reference(b)},
        );
    let mut bytes = Vec::new();
    doc.save_to(&mut bytes).unwrap();
    let items = extract_text_with_positions_mem(&bytes).unwrap();
    assert_eq!(items.len(), 1);
    assert_eq!(items[0].text, "Alpha Beta");
    let actual = "q 50 98 31 15 re W n BT /F1 12 Tf 50 100 Td \
        /Span << /ActualText (Alpha) >> BDC (Alpha) Tj EMC ET Q \
        q 84 98 25 15 re W n BT /F1 12 Tf 84 100 Td \
        /Span << /ActualText (Beta) >> BDC (Beta) Tj EMC ET Q";
    assert_eq!(clipped_run_items(actual)[0].text, "Alpha Beta");
}

#[test]
fn clipping_provenance_follows_sorted_items_and_supported_show_operators() {
    let content = "q 112 98 45 15 re W n BT /F1 12 Tf 112 100 Td (Gamma) Tj ET Q \
        q 50 98 31 15 re W n BT /F1 12 Tf 50 100 Td [(Al) (pha)] TJ ET Q \
        q 84 98 25 15 re W n BT /F1 12 Tf 84 112 Td 12 TL (Beta) ' ET Q";
    assert_eq!(
        clipped_run_items(content)
            .iter()
            .map(|i| i.text.as_str())
            .collect::<Vec<_>>(),
        ["Alpha", "Beta", "Gamma"]
    );
}

/// Items of a small page whose `F1` maps the codes `A`..`D` to the first
/// four Hebrew letters (500-unit widths), for tests of right-to-left runs
/// built from a content stream.
fn hebrew_items(content: &str) -> Vec<TextItem> {
    use lopdf::{dictionary, Document, Stream};

    let mut doc = Document::load_mem(&make_text_pdf(content, "0 0 300 300")).unwrap();
    let cmap = doc.add_object(Stream::new(
        dictionary! {},
        b"begincmap\n1 begincodespacerange\n<00> <FF>\nendcodespacerange\n\
          4 beginbfchar\n<41> <05D0>\n<42> <05D1>\n<43> <05D2>\n<44> <05D3>\n\
          endbfchar\nendcmap"
            .to_vec(),
    ));
    let font = doc.get_object_mut((5, 0)).unwrap().as_dict_mut().unwrap();
    font.set("ToUnicode", cmap);
    font.set("FirstChar", 65);
    font.set("LastChar", 68);
    font.set("Widths", vec![lopdf::Object::Integer(500); 4]);
    let mut bytes = Vec::new();
    doc.save_to(&mut bytes).unwrap();
    extract_text_with_positions_mem(&bytes).unwrap()
}

fn clipped_rtl_items(left_clip: &str, right_clip: &str) -> Vec<TextItem> {
    let field = |clip: &str, x: u32, text: &str| {
        format!("q {clip} BT /F1 12 Tf 10 Tz 1 0 0 1 {x} 100 Tm ({text}) Tj ET Q\n")
    };
    hebrew_items(&(field(left_clip, 50, "AB") + &field(right_clip, 52, "CD")))
}

/// A visible run stored in reading order is still recognised when its
/// geometry says so: a text matrix mirrored in x paints the glyphs right
/// to left, the run displays correctly as stored, and it is read as stored.
#[test]
fn visible_logical_order_runs_painted_right_to_left_stay_logical() {
    let items = hebrew_items("BT /F1 12 Tf -1 0 0 1 100 100 Tm (ABCD) Tj ET\n");
    assert_eq!(
        items.iter().map(|i| i.text.as_str()).collect::<Vec<_>>(),
        ["\u{05D0}\u{05D1}\u{05D2}\u{05D3}"]
    );
}

/// Visible runs of right-to-left letters painted forwards are visual
/// storage (the logical-order convention belongs to invisible text layers,
/// see `rtl_invisible_logical_word_layer_reads_as_stored`): the two clipped
/// fields read back turned round, each keeping its own clip.
#[test]
fn separated_rtl_clips_keep_runs_in_visual_storage_order() {
    let items = clipped_rtl_items("50 98 1.3 15 re W n", "52 98 1.3 15 re W n");
    assert_eq!(
        items.iter().map(|i| i.text.as_str()).collect::<Vec<_>>(),
        ["\u{05D1}\u{05D0}", "\u{05D3}\u{05D2}"]
    );
    assert_eq!(items.iter().map(|i| i.x).collect::<Vec<_>>(), [50.0, 52.0]);
    assert!(items.iter().all(|i| i.advance_known));
    // These narrow, measured runs would otherwise merge; their clip
    // association must survive visual-order character correction too.
    assert_eq!(clipped_rtl_items("", "").len(), 1);
}

#[test]
fn rtl_clips_still_require_separation_and_contained_advances() {
    for (left, right) in [
        ("50 98 10 15 re W n", "50 98 10 15 re W n"),
        ("50 98 2 15 re W n", "52 98 1.3 15 re W n"),
        ("50 98 2.2 15 re W n", "52 98 1.3 15 re W n"),
        ("50 98 1.995 15 re W n", "52 98 1.3 15 re W n"),
        ("50 98 1.1 15 re W n", "52 98 1.3 15 re W n"),
        ("50 98 1.3 15 re W n", ""),
        ("50 98 1.3 15 re W n", "52 98 m 54 98 l 54 110 l h W n"),
    ] {
        assert_eq!(clipped_rtl_items(left, right).len(), 1, "{left}; {right}");
    }
}

#[test]
fn clip_rounding_gaps_and_rotated_page_frames_keep_existing_output() {
    let touching = clipped_field("50 98 31 15 re W n", 50.0, "Alpha")
        + &clipped_field("81.005 98 28 15 re W n", 84.0, "Beta");
    assert_eq!(clipped_run_items(&touching)[0].text, "Alpha Beta");
    let rotated = "q 98 50 15 31 re W n BT /F1 12 Tf 0 1 -1 0 100 50 Tm (Alpha) Tj ET Q \
        q 98 84 15 25 re W n BT /F1 12 Tf 0 1 -1 0 100 84 Tm (Beta) Tj ET Q";
    let unclipped = rotated
        .replace("98 50 15 31 re W n", "")
        .replace("98 84 15 25 re W n", "");
    let observed = clipped_run_items(rotated);
    let control = clipped_run_items(&unclipped);
    assert_eq!(
        observed
            .iter()
            .map(|i| (&i.text, i.x, i.y, i.width))
            .collect::<Vec<_>>(),
        control
            .iter()
            .map(|i| (&i.text, i.x, i.y, i.width))
            .collect::<Vec<_>>()
    );
}

// =========================================================================
// Display frame: positions and regions on the rendered page
// =========================================================================

/// Both extractions report the same items with the same geometry, exactly.
fn assert_same_geometry(expected: &[TextItem], actual: &[TextItem]) {
    assert_eq!(expected.len(), actual.len(), "{expected:#?}\n{actual:#?}");
    for (e, a) in expected.iter().zip(actual) {
        assert_eq!(e.text, a.text);
        assert_eq!(e.page, a.page);
        assert_eq!(
            (e.x, e.y, e.width, e.height, e.rotation),
            (a.x, a.y, a.width, a.height, a.rotation),
            "{:?}",
            e.text
        );
    }
}

#[test]
fn test_positions_and_rotations_honour_the_page_filter() {
    let buf = std::fs::read("tests/fixtures/thermo-freon12.pdf").unwrap();
    let pages: HashSet<u32> = [2].into_iter().collect();
    let (items, rotations) = extract_text_with_positions_and_rotations_mem_in_frame(
        &buf,
        Some(&pages),
        PositionFrame::Sheet,
    )
    .unwrap();
    assert!(!items.is_empty());
    assert!(items.iter().all(|item| item.page == 2));
    assert!(rotations.is_empty());
    let filtered =
        lite_reader::extractor::extract_text_with_positions_mem_pages(&buf, Some(&pages)).unwrap();
    assert_same_geometry(&filtered, &items);
}

// =========================================================================
// Font weight: the `font_weight` field and the `bold_from_weight` option
// =========================================================================

/// One page whose single line is set in three non-embedded faces that differ
/// only in weight: `Face-Lt` and `Face-Md` name theirs, the third has an
/// opaque name and says `/FontWeight 700` in its descriptor. None of them is
/// bold by the flags or the name words the default extraction reads.
fn synthetic_three_weights_pdf() -> Vec<u8> {
    use lopdf::{dictionary, Document, Object, Stream};

    let mut doc = Document::with_version("1.5");
    let widths: Vec<Object> = (0..=255).map(|_| 600.into()).collect();
    let mut font = |base_font: &str, font_weight: Option<i64>| {
        let mut descriptor = dictionary! {
            "Type" => "FontDescriptor",
            "FontName" => base_font,
            "Flags" => 32,
            "ItalicAngle" => 0,
        };
        if let Some(weight) = font_weight {
            descriptor.set("FontWeight", weight);
        }
        let descriptor_id = doc.add_object(descriptor);
        doc.add_object(dictionary! {
            "Type" => "Font",
            "Subtype" => "TrueType",
            "BaseFont" => base_font,
            "FirstChar" => 0,
            "LastChar" => 255,
            "Widths" => Object::Array(widths.clone()),
            "FontDescriptor" => descriptor_id,
        })
    };
    let light = font("ABCDEF+Face-Lt", None);
    let medium = font("ABCDEF+Face-Md", None);
    let heavy = font("ABCDEF+Opaque", Some(700));

    let content =
        b"BT /F1 12 Tf 72 700 Td (Light ) Tj /F2 12 Tf (Medium ) Tj /F3 12 Tf (Heavy) Tj ET\n\
BT /F1 12 Tf 72 680 Td (Same ) Tj (weight) Tj ET";
    let content_id = doc.add_object(Stream::new(dictionary! {}, content.to_vec()));
    let pages_id = doc.new_object_id();
    let page_id = doc.add_object(dictionary! {
        "Type" => "Page",
        "Parent" => pages_id,
        "MediaBox" => vec![0.into(), 0.into(), 612.into(), 792.into()],
        "Resources" => dictionary! {
            "Font" => dictionary! {
                "F1" => light,
                "F2" => medium,
                "F3" => heavy,
            },
        },
        "Contents" => content_id,
    });
    doc.objects.insert(
        pages_id,
        dictionary! {
            "Type" => "Pages",
            "Kids" => vec![page_id.into()],
            "Count" => 1,
        }
        .into(),
    );
    let catalog_id = doc.add_object(dictionary! {
        "Type" => "Catalog",
        "Pages" => pages_id,
    });
    doc.trailer.set("Root", catalog_id);

    let mut bytes = Vec::new();
    doc.save_to(&mut bytes).unwrap();
    bytes
}

fn text_and_style(items: &[TextItem]) -> Vec<(String, bool, Option<u16>)> {
    items
        .iter()
        .map(|item| (item.text.clone(), item.is_bold, item.font_weight))
        .collect()
}

#[test]
fn test_font_weight_is_reported_and_bold_from_weight_is_off_by_default() {
    let buf = synthetic_three_weights_pdf();

    // Default: the three runs merge into one item as they always did, none
    // is bold, and the item carries its first run's weight class.
    let plain = extract_text_with_positions_mem(&buf).unwrap();
    assert_eq!(
        text_and_style(&plain),
        [
            ("Light Medium Heavy".to_string(), false, Some(300)),
            ("Same weight".to_string(), false, Some(300)),
        ]
    );

    // Default options are the default extraction, item for item.
    let explicit =
        extract_text_with_positions_mem_with_options(&buf, None, PositionOptions::new()).unwrap();
    assert_same_geometry(&plain, &explicit);
    assert_eq!(text_and_style(&plain), text_and_style(&explicit));
    let (rotated, rotations) = extract_text_with_positions_and_rotations_mem_with_options(
        &buf,
        None,
        PositionOptions::default(),
    )
    .unwrap();
    assert_eq!(text_and_style(&plain), text_and_style(&rotated));
    assert!(rotations.is_empty());
}

// =========================================================================
// Font metadata faces: bold provenance, weight class and fixed pitch
// =========================================================================

/// The items of `tests/fixtures/font_metadata_faces.pdf`, two pages of text
/// set in embedded subsets whose names, OS/2 tables, descriptor flags and
/// width tables each make one point; see
/// `scripts/make_font_metadata_fixtures.py` for the faces.
fn font_metadata_items(options: PositionOptions) -> Vec<TextItem> {
    let buf = std::fs::read("tests/fixtures/font_metadata_faces.pdf").unwrap();
    extract_text_with_positions_mem_with_options(&buf, None, options).unwrap()
}

/// `(is_bold, bold_source, font_weight, fixed_pitch)` of the item whose
/// text is exactly `text`.
fn face_style(
    items: &[TextItem],
    text: &str,
) -> (bool, Option<BoldSource>, Option<u16>, Option<bool>) {
    let item = items
        .iter()
        .find(|item| item.text == text)
        .unwrap_or_else(|| panic!("no item reads {text:?}"));
    (
        item.is_bold,
        item.bold_source,
        item.font_weight,
        item.fixed_pitch,
    )
}

/// The first page's line set in several faces, item by item.
fn mixed_line(items: &[TextItem]) -> Vec<(String, bool, Option<BoldSource>, Option<u16>)> {
    items
        .iter()
        .filter(|item| item.page == 1 && (item.y - 580.0).abs() < 0.5)
        .map(|item| {
            (
                item.text.clone(),
                item.is_bold,
                item.bold_source,
                item.font_weight,
            )
        })
        .collect()
}

#[test]
fn test_bold_source_names_where_the_default_verdict_came_from() {
    let items = font_metadata_items(PositionOptions::new());
    // A Demi face is bold by its name, whatever its weight class.
    assert_eq!(
        face_style(&items, "Demi name, weight class 600"),
        (true, Some(BoldSource::FontName), Some(600), Some(false))
    );
    // Bold in the name of a regular program: the name wins, and the weight
    // class shows the conflict.
    assert_eq!(
        face_style(&items, "Bold name, weight class 400"),
        (true, Some(BoldSource::FontName), Some(400), Some(false))
    );
    // A heavy weight class alone is not bold by default.
    assert_eq!(
        face_style(&items, "Plain name, weight class 600"),
        (false, None, Some(600), Some(false))
    );
    // The program's bold selection, behind a name that says nothing.
    assert_eq!(
        face_style(&items, "Opaque name, bold selection, weight class 700"),
        (true, Some(BoldSource::FontFlags), Some(700), Some(false))
    );
    assert_eq!(
        face_style(&items, "Extra light, weight class 200"),
        (false, None, Some(200), Some(false))
    );
    // Filled and stroked text in a regular face.
    assert_eq!(
        face_style(&items, "Painted heavier"),
        (true, Some(BoldSource::Painted), Some(400), Some(false))
    );
    // The runs that are not bold merge whatever their weight classes; the
    // bold-named run is its own item.
    assert_eq!(
        mixed_line(&items),
        [
            ("Light regular heavier ".to_string(), false, None, Some(200)),
            (
                "bold".to_string(),
                true,
                Some(BoldSource::FontName),
                Some(400)
            ),
        ]
    );
}

#[test]
fn test_bold_from_weight_credits_the_weight_class_after_the_name_and_flags() {
    let options = PositionOptions::new().bold_from_weight(true);
    let items = font_metadata_items(options);
    assert_eq!(
        face_style(&items, "Demi name, weight class 600").1,
        Some(BoldSource::FontName)
    );
    assert_eq!(
        face_style(&items, "Bold name, weight class 400"),
        (true, Some(BoldSource::FontName), Some(400), Some(false))
    );
    // The plain-named 600 face is now bold, on the weight class's account.
    assert_eq!(
        face_style(&items, "Plain name, weight class 600"),
        (true, Some(BoldSource::WeightClass), Some(600), Some(false))
    );
    assert_eq!(
        face_style(&items, "Opaque name, bold selection, weight class 700").1,
        Some(BoldSource::FontFlags)
    );
    assert_eq!(
        face_style(&items, "Painted heavier").1,
        Some(BoldSource::Painted)
    );
    // The 600 run is bold like its bold-named neighbour, so the two merge
    // into an item that keeps the first run's weight and source; the two
    // lighter runs stay one item.
    assert_eq!(
        mixed_line(&items),
        [
            ("Light regular ".to_string(), false, None, Some(200)),
            (
                "heavier bold".to_string(),
                true,
                Some(BoldSource::WeightClass),
                Some(600)
            ),
        ]
    );

    // A threshold of 700 puts the 600 faces back with the plain ones,
    // except the one whose name says Demi.
    let items = font_metadata_items(options.bold_weight_threshold(700));
    assert_eq!(
        face_style(&items, "Plain name, weight class 600"),
        (false, None, Some(600), Some(false))
    );
    assert_eq!(
        face_style(&items, "Demi name, weight class 600").1,
        Some(BoldSource::FontName)
    );
    assert_eq!(
        face_style(&items, "Opaque name, bold selection, weight class 700").1,
        Some(BoldSource::FontFlags)
    );
    assert_eq!(
        mixed_line(&items),
        mixed_line(&font_metadata_items(PositionOptions::new()))
    );
}

#[test]
fn test_fixed_pitch_is_declared_or_measured() {
    let items = font_metadata_items(PositionOptions::new());
    // The program's post table says so, whatever the descriptor's Flags 4.
    assert_eq!(
        face_style(&items, "Mono declared by the program").3,
        Some(true)
    );
    // Nothing declares it: the uniform advances of the glyphs in use do.
    assert_eq!(
        face_style(&items, "Mono measured from advances").3,
        Some(true)
    );
    // The descriptor's FixedPitch flag, on a face with too few glyphs to
    // measure.
    assert_eq!(face_style(&items, "Mo").3, Some(true));
    // A proportional face measures as such.
    assert_eq!(
        face_style(&items, "Proportional by advances").3,
        Some(false)
    );
    // Ten tabular digits share an advance and are too few to say.
    assert_eq!(face_style(&items, "0123456789").3, None);
    // The verdict is the font's, not the option's: whatever the option
    // makes of the runs, every face reports the same fixed pitch.
    let weighted = font_metadata_items(PositionOptions::new().bold_from_weight(true));
    let by_font = |items: &[TextItem]| -> std::collections::BTreeSet<(String, Option<bool>)> {
        items
            .iter()
            .map(|item| (item.font.clone(), item.fixed_pitch))
            .collect()
    };
    let faces = by_font(&items);
    assert_eq!(faces.len(), 10, "a face reports two verdicts: {faces:?}");
    assert_eq!(by_font(&weighted), faces);
}

// ---------------------------------------------------------------------------
// Text painted outside its clip
// ---------------------------------------------------------------------------

/// Body text, a rectangular clip around a plot area with a legend inside it,
/// three runs the same clip hides (below and to the right of the plot area,
/// one of them shown with `'`), one run straddling the clip's bottom edge,
/// and body text after the clip is restored.
fn make_clipped_text_pdf() -> Vec<u8> {
    make_text_pdf(
        "BT /F1 12 Tf 72 720 Td (Body text above the plot) Tj ET\n\
         q 72 400 300 200 re W n\n\
         BT /F1 12 Tf 80 500 Td (Legend inside the plot) Tj ET\n\
         BT /F1 12 Tf 80 300 Td (Hidden below the plot) Tj ET\n\
         BT /F1 12 Tf 400 500 Td (Hidden right of the plot) Tj ET\n\
         BT /F1 12 Tf 14 TL 80 300 Td (Hidden below via quote) ' ET\n\
         BT /F1 12 Tf 80 395 Td (Straddles the bottom edge) Tj ET\n\
         Q\n\
         BT /F1 12 Tf 72 200 Td (Body text after the clip ends) Tj ET",
        "0 0 612 792",
    )
}

const CLIPPED_PDF_KEPT: [&str; 4] = [
    "Body text above the plot",
    "Legend inside the plot",
    "Straddles the bottom edge",
    "Body text after the clip ends",
];
const CLIPPED_PDF_HIDDEN: [&str; 3] = [
    "Hidden below the plot",
    "Hidden right of the plot",
    "Hidden below via quote",
];

fn joined_text(items: &[TextItem]) -> String {
    items
        .iter()
        .map(|item| item.text.as_str())
        .collect::<Vec<_>>()
        .join(" | ")
}

/// A run the active rectangular clip hides entirely is invisible on the
/// rendered page and must not be extracted; runs inside the clip, runs
/// straddling its edge and runs shown after the clip is restored stay.
#[test]
fn test_text_painted_outside_its_clip_is_not_extracted() {
    let buf = make_clipped_text_pdf();
    let text = joined_text(&extract_text_with_positions_mem(&buf).unwrap());
    for kept in CLIPPED_PDF_KEPT {
        assert!(text.contains(kept), "{kept:?} missing from {text:?}");
    }
    for hidden in CLIPPED_PDF_HIDDEN {
        assert!(
            !text.contains(hidden),
            "{hidden:?} is clipped away and must not be extracted, got {text:?}"
        );
    }
}

/// Only a single axis-aligned rectangle establishes what a clip hides. A
/// path clip and a rectangle drawn under a turned CTM say nothing about
/// their extent, so text under them is kept even when it lies outside the
/// path's bounds.
#[test]
fn test_text_under_an_unknown_clip_is_kept() {
    let buf = make_text_pdf(
        "q 72 400 m 372 400 l 222 600 l h W n\n\
         BT /F1 12 Tf 80 300 Td (Under a path clip) Tj ET Q\n\
         q 0.7071 0.7071 -0.7071 0.7071 0 0 cm 0 0 100 100 re W n\n\
         0.7071 -0.7071 0.7071 0.7071 0 0 cm\n\
         BT /F1 12 Tf 80 300 Td (Under a turned clip) Tj ET Q",
        "0 0 612 792",
    );
    let text = joined_text(&extract_text_with_positions_mem(&buf).unwrap());
    assert!(text.contains("Under a path clip"), "{text:?}");
    assert!(text.contains("Under a turned clip"), "{text:?}");
}

/// Nested rectangles intersect and `Q` restores the outer clip: the same
/// run is hidden under the inner clip and visible once it is restored.
#[test]
fn test_nested_clips_intersect_and_restore() {
    let buf = make_text_pdf(
        "q 72 400 300 200 re W n\n\
         q 100 450 50 50 re W n\n\
         BT /F1 12 Tf 80 560 Td (Hidden by the inner clip) Tj ET Q\n\
         BT /F1 12 Tf 80 560 Td (Visible under the outer clip) Tj ET Q",
        "0 0 612 792",
    );
    let text = joined_text(&extract_text_with_positions_mem(&buf).unwrap());
    assert!(!text.contains("Hidden by the inner clip"), "{text:?}");
    assert!(text.contains("Visible under the outer clip"), "{text:?}");
}

// ============================================================================
// Positioned boxes of text drawn with a reflected matrix
// ============================================================================

/// One string drawn in every reflected way a producer writes it, each on
/// its own baseline, plus an upright reference line at 12 pt. The first
/// group renders upright and left to right from x = 72 — a negative `Tf`
/// size cancelled by a turned text matrix, by a negative horizontal scale
/// under a y-flipping page matrix, or by the turning `/Matrix` of the form
/// that draws it, a negative scale cancelled by a mirrored matrix, and a
/// `TJ` array under the turned matrix. The second group renders reflected
/// for real: turned around by the size alone or by the matrix alone,
/// mirrored in x only, and flipped in y only.
fn make_reflected_text_pdf() -> Vec<u8> {
    let mut pdf = b"%PDF-1.4\n".to_vec();
    let mut offsets = vec![0usize];

    fn add_object(pdf: &mut Vec<u8>, offsets: &mut Vec<usize>, id: usize, body: &str) {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{id} 0 obj\n").as_bytes());
        pdf.extend_from_slice(body.as_bytes());
        pdf.extend_from_slice(b"\nendobj\n");
    }

    let page_content = "BT /F1 12 Tf 1 0 0 1 72 720 Tm (Reflected run) Tj ET\n\
         BT /F1 -12 Tf -1 0 0 -1 72 690 Tm (Reflected run) Tj ET\n\
         q 1 0 0 -1 0 792 cm BT /F1 -12 Tf -100 Tz 72 132 Td (Reflected run) Tj ET Q\n\
         BT /F1 12 Tf -100 Tz -1 0 0 1 72 630 Tm (Reflected run) Tj 100 Tz ET\n\
         q /Fm1 Do Q\n\
         BT /F1 -12 Tf -1 0 0 -1 72 570 Tm [(Reflected) -278 (run)] TJ ET\n\
         BT /F1 -12 Tf 1 0 0 1 300 540 Tm (Reflected run) Tj ET\n\
         BT /F1 12 Tf -1 0 0 -1 300 510 Tm (Reflected run) Tj ET\n\
         BT /F1 12 Tf -1 0 0 1 300 480 Tm (Mirrored) Tj ET\n\
         BT /F1 12 Tf 1 0 0 -1 72 450 Tm (Flipped) Tj ET";
    // The form's matrix turns the page around: its text is drawn at a
    // negative size from the far corner and comes out upright at (72, 600).
    let form_content = "BT /F1 -12 Tf 540 192 Td (Reflected run) Tj ET";

    add_object(
        &mut pdf,
        &mut offsets,
        1,
        "<< /Type /Catalog /Pages 2 0 R >>",
    );
    add_object(
        &mut pdf,
        &mut offsets,
        2,
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
    );
    add_object(
        &mut pdf,
        &mut offsets,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
         /Resources << /Font << /F1 5 0 R >> /XObject << /Fm1 6 0 R >> >> /Contents 4 0 R >>",
    );
    add_object(
        &mut pdf,
        &mut offsets,
        4,
        &format!(
            "<< /Length {} >>\nstream\n{}\nendstream",
            page_content.len(),
            page_content
        ),
    );
    add_object(
        &mut pdf,
        &mut offsets,
        5,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    );
    add_object(
        &mut pdf,
        &mut offsets,
        6,
        &format!(
            "<< /Type /XObject /Subtype /Form /BBox [0 0 612 792] /Matrix [-1 0 0 -1 612 792] \
             /Resources << /Font << /F1 5 0 R >> >> /Length {} >>\nstream\n{}\nendstream",
            form_content.len(),
            form_content
        ),
    );

    let xref_start = pdf.len();
    pdf.extend_from_slice(format!("xref\n0 {}\n", offsets.len()).as_bytes());
    pdf.extend_from_slice(b"0000000000 65535 f \n");
    for offset in offsets.iter().skip(1) {
        pdf.extend_from_slice(format!("{offset:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{}\n%%EOF",
            offsets.len(),
            xref_start
        )
        .as_bytes(),
    );
    pdf
}

/// The item showing `text` whose box bottom is `y`.
fn item_with_box_bottom<'a>(items: &'a [TextItem], text: &str, y: f32) -> &'a TextItem {
    items
        .iter()
        .find(|item| item.text == text && (item.y - y).abs() < 0.01)
        .unwrap_or_else(|| {
            let found: Vec<(&str, f32, f32)> = items
                .iter()
                .map(|item| (item.text.as_str(), item.x, item.y))
                .collect();
            panic!("no {text:?} with box bottom {y} in {found:?}")
        })
}

/// A run reflected for real reports the box its glyphs occupy: turned
/// around, by the size or by the matrix, it reads towards -x from its
/// origin with its glyphs hanging below the baseline (rotation 180);
/// mirrored in x it stands upright but extends to the left of its origin;
/// flipped in y it hangs below the baseline to the right of it.
#[test]
fn test_real_reflections_report_the_reflected_glyph_box() {
    let buf = make_reflected_text_pdf();
    let items = extract_text_with_positions_mem(&buf).unwrap();
    let reference = item_with_box_bottom(&items, "Reflected run", 720.0);

    for baseline in [540.0, 510.0] {
        let turned = item_with_box_bottom(&items, "Reflected run", baseline - 12.0);
        assert!(
            (turned.x - (300.0 - reference.width)).abs() < 0.01,
            "{turned:?}"
        );
        assert!((turned.width - reference.width).abs() < 0.01, "{turned:?}");
        assert!((turned.height - 12.0).abs() < 0.01, "{turned:?}");
        assert_eq!(turned.rotation, 180.0, "{turned:?}");
        assert!((turned.font_size - 12.0).abs() < 0.01, "{turned:?}");
    }

    let mirrored = item_with_box_bottom(&items, "Mirrored", 480.0);
    assert!(mirrored.x < 300.0 && (mirrored.x + mirrored.width - 300.0).abs() < 0.01);
    assert_eq!(mirrored.rotation, 0.0, "{mirrored:?}");

    let flipped = item_with_box_bottom(&items, "Flipped", 450.0 - 12.0);
    assert!((flipped.x - 72.0).abs() < 0.01, "{flipped:?}");
    assert!((flipped.height - 12.0).abs() < 0.01, "{flipped:?}");
    assert_eq!(flipped.rotation, 180.0, "{flipped:?}");
}

// ============================================================================
// Form XObjects with a zero-area BBox
// ============================================================================

/// A minimal TrueType font program — `head`, `hhea`, `maxp`, `hmtx`, `loca`
/// and `glyf`, no `cmap` — with `glyph_count` glyphs of one square outline
/// after `.notdef`, as a CID-keyed subset embeds it.
fn minimal_truetype_subset(glyph_count: usize) -> Vec<u8> {
    minimal_truetype_subset_with(glyph_count, &[], &[])
}

/// [`minimal_truetype_subset`] with a `post` table naming the glyphs in
/// `names` (`(glyph index, name)`) when there are any, the rest `.notdef`,
/// and the glyphs in `blank` left without an outline (their advance kept).
fn minimal_truetype_subset_with(
    glyph_count: usize,
    names: &[(u16, &str)],
    blank: &[u16],
) -> Vec<u8> {
    let square: Vec<u8> = {
        let mut g = Vec::new();
        g.extend(1i16.to_be_bytes()); // one contour
        for v in [0i16, 0, 500, 700] {
            g.extend(v.to_be_bytes()); // bbox
        }
        g.extend(2u16.to_be_bytes()); // endPtsOfContours
        g.extend(0u16.to_be_bytes()); // no instructions
        g.extend([1u8, 1, 1]); // on-curve, i16 coordinates
        for v in [0i16, 500, 0, 0, 0, 700] {
            g.extend(v.to_be_bytes());
        }
        g
    };
    let num_glyphs = glyph_count as u16 + 1;
    let mut glyf = Vec::new();
    let mut loca = Vec::new();
    for gid in 0..num_glyphs {
        loca.extend((glyf.len() as u32).to_be_bytes());
        if !blank.contains(&gid) {
            glyf.extend(&square);
        }
    }
    loca.extend((glyf.len() as u32).to_be_bytes());
    let mut head = vec![0u8; 54];
    head[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    head[12..16].copy_from_slice(&0x5F0F_3CF5u32.to_be_bytes());
    head[18..20].copy_from_slice(&1000u16.to_be_bytes()); // unitsPerEm
    head[50..52].copy_from_slice(&1i16.to_be_bytes()); // long loca offsets
    let mut hhea = vec![0u8; 36];
    hhea[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    hhea[34..36].copy_from_slice(&num_glyphs.to_be_bytes());
    let mut maxp = vec![0u8; 32];
    maxp[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    maxp[4..6].copy_from_slice(&num_glyphs.to_be_bytes());
    let mut hmtx = Vec::new();
    for _ in 0..num_glyphs {
        hmtx.extend(600u16.to_be_bytes());
        hmtx.extend(0i16.to_be_bytes());
    }
    let mut tables: Vec<(&[u8; 4], Vec<u8>)> = vec![
        (b"glyf", glyf),
        (b"head", head),
        (b"hhea", hhea),
        (b"hmtx", hmtx),
        (b"loca", loca),
        (b"maxp", maxp),
    ];
    if !names.is_empty() {
        // post format 2: an index per glyph, 0 for `.notdef`, 258 onwards
        // for the names that follow as Pascal strings.
        let mut post = Vec::new();
        post.extend(0x0002_0000u32.to_be_bytes());
        post.extend([0u8; 28]);
        post.extend(num_glyphs.to_be_bytes());
        for gid in 0..num_glyphs {
            let index = names
                .iter()
                .position(|&(named, _)| named == gid)
                .map_or(0, |i| 258 + i as u16);
            post.extend(index.to_be_bytes());
        }
        for &(_, name) in names {
            post.push(name.len() as u8);
            post.extend(name.as_bytes());
        }
        tables.push((b"post", post));
    }
    let mut font = Vec::new();
    font.extend(0x0001_0000u32.to_be_bytes());
    font.extend((tables.len() as u16).to_be_bytes());
    font.extend([0u8; 6]); // searchRange, entrySelector, rangeShift
    let mut offset = 12 + 16 * tables.len();
    let mut body = Vec::new();
    for (tag, data) in &tables {
        font.extend(*tag);
        font.extend(0u32.to_be_bytes()); // checksum, unchecked
        font.extend((offset as u32).to_be_bytes());
        font.extend((data.len() as u32).to_be_bytes());
        let padded = data.len().div_ceil(4) * 4;
        body.extend(data);
        body.extend(std::iter::repeat_n(0u8, padded - data.len()));
        offset += padded;
    }
    font.extend(body);
    font
}

const MAC_ROMAN_HELVETICA: &str =
    "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /MacRomanEncoding >>";

/// A spacing accent that stands over no letter is text of its own and stays
/// as shown: a grave (code 0x60 of MacRomanEncoding) whose advance follows
/// an "a" exactly and precedes a "b", and one a word gap away from both.
/// Neither turns its neighbour into "à".
#[test]
fn spacing_accent_beside_letters_stays_as_shown() {
    let content = "BT /F1 10 Tf 1 0 0 1 72 700 Tm (a) Tj ET\n\
                   BT /F1 10 Tf 1 0 0 1 77.56 700 Tm (\\140) Tj ET\n\
                   BT /F1 10 Tf 1 0 0 1 80.89 700 Tm (b) Tj ET\n\
                   BT /F1 10 Tf 1 0 0 1 72 680 Tm (x = a) Tj ET\n\
                   BT /F1 10 Tf 1 0 0 1 96.5 680 Tm (\\140) Tj ET\n\
                   BT /F1 10 Tf 1 0 0 1 102.5 680 Tm (b) Tj ET";
    let pdf = make_text_pdf_with_rotate(
        content,
        "0 0 612 792",
        None,
        None,
        None,
        MAC_ROMAN_HELVETICA,
    );

    let items = extract_text_with_positions_mem(&pdf).expect("extract positioned text");
    let texts: Vec<&str> = items.iter().map(|item| item.text.as_str()).collect();
    assert!(texts.contains(&"a\u{0060}b"), "{texts:?}");
    assert!(texts.contains(&"x = a \u{0060} b"), "{texts:?}");
    assert!(
        !texts.iter().any(|text| text.contains('\u{00E0}')),
        "{texts:?}"
    );
}

/// A run whose text is a producer's ActualText replacement carries no
/// glyph-by-glyph text: an accent over its first painted glyph is left as
/// shown rather than composed with the replacement's first character.
#[test]
fn spacing_accent_over_a_replacement_text_span_stays_as_shown() {
    // `Real` replaces the painted `Fake`; the acute (code 0xAB of
    // MacRomanEncoding) is centred over the painted F.
    let content =
        "BT /F1 10 Tf 1 0 0 1 72 700 Tm /Span << /ActualText (Real) >> BDC (Fake) Tj EMC ET\n\
                   BT /F1 10 Tf 1 0 0 1 73.39 700.14 Tm (\\253) Tj ET";
    let pdf = make_text_pdf_with_rotate(
        content,
        "0 0 612 792",
        None,
        None,
        None,
        MAC_ROMAN_HELVETICA,
    );

    let items = extract_text_with_positions_mem(&pdf).expect("extract positioned text");
    let texts: Vec<&str> = items.iter().map(|item| item.text.as_str()).collect();
    assert!(texts.contains(&"Real"), "{texts:?}");
    assert!(
        texts.iter().any(|text| text.contains('\u{00B4}')),
        "{texts:?}"
    );
    assert!(
        !texts.iter().any(|text| text.contains('\u{0154}')),
        "{texts:?}"
    );
}

// =========================================================================
// Text paint and document information
// =========================================================================

/// One page showing a run in the default black, a red run, a run shown
/// under a `3 Tr` set before its text object, a run hidden by `3 Tr` inside
/// its own text object, a line shown with `"`, a Form XObject's text under
/// the page's blue fill and a run after the form. The information dictionary
/// holds every text entry, in PDFDocEncoding and UTF-16BE.
fn synthetic_paint_and_info_pdf() -> Vec<u8> {
    use lopdf::{dictionary, Document, Object, Stream, StringFormat};

    let utf16 = |text: &str| {
        let mut bytes = vec![0xFE, 0xFF];
        for unit in text.encode_utf16() {
            bytes.extend_from_slice(&unit.to_be_bytes());
        }
        Object::String(bytes, StringFormat::Hexadecimal)
    };
    let mut doc = Document::with_version("1.7");
    let widths: Vec<Object> = (0..=255).map(|_| 600.into()).collect();
    let font = doc.add_object(dictionary! {
        "Type" => "Font",
        "Subtype" => "Type1",
        "BaseFont" => "Helvetica",
        "FirstChar" => 0,
        "LastChar" => 255,
        "Widths" => Object::Array(widths),
    });
    let form = doc.add_object(Stream::new(
        dictionary! {
            "Type" => "XObject",
            "Subtype" => "Form",
            "BBox" => vec![0.into(), 0.into(), 612.into(), 792.into()],
            "Resources" => dictionary! { "Font" => dictionary! { "F1" => font } },
        },
        b"BT /F1 12 Tf 72 580 Td (Form text) Tj ET".to_vec(),
    ));
    let content = b"BT /F1 12 Tf 72 720 Td (Body text) Tj ET
0.8 0.1 0.1 rg BT /F1 12 Tf 72 700 Td (Red text) Tj ET
0 g 3 Tr BT /F1 12 Tf 72 680 Td (Invisible text) Tj ET
0 Tr BT /F1 12 Tf 72 660 Td 3 Tr (Layer text) Tj 0 Tr ET
BT /F1 12 Tf 14 TL 72 654 Td 2 0.5 (Quoted line) \" ET
0 0 1 rg q /X1 Do Q
BT /F1 12 Tf 72 560 Td (After form) Tj ET";
    let content_id = doc.add_object(Stream::new(dictionary! {}, content.to_vec()));
    let pages_id = doc.new_object_id();
    let page_id = doc.add_object(dictionary! {
        "Type" => "Page",
        "Parent" => pages_id,
        "MediaBox" => vec![0.into(), 0.into(), 612.into(), 792.into()],
        "Resources" => dictionary! {
            "Font" => dictionary! { "F1" => font },
            "XObject" => dictionary! { "X1" => form },
        },
        "Contents" => content_id,
    });
    doc.objects.insert(
        pages_id,
        dictionary! {
            "Type" => "Pages",
            "Kids" => vec![page_id.into()],
            "Count" => 1,
        }
        .into(),
    );
    let catalog_id = doc.add_object(dictionary! {
        "Type" => "Catalog",
        "Pages" => pages_id,
    });
    doc.trailer.set("Root", catalog_id);
    let info = doc.add_object(dictionary! {
        "Title" => utf16("Quarterly Report – Q3"),
        "Author" => Object::String(b"Jos\xE9 Mart\xEDnez".to_vec(), StringFormat::Literal),
        "Subject" => Object::string_literal("Paint and render modes"),
        "Keywords" => Object::string_literal("colour, visibility"),
        "Creator" => Object::string_literal("Test Writer"),
        "Producer" => utf16("Test Library 1.0"),
        "CreationDate" => Object::string_literal("D:20240115103000+01'00'"),
        "ModDate" => Object::string_literal("D:20240116090000Z"),
    });
    doc.trailer.set("Info", info);

    let mut bytes = Vec::new();
    doc.save_to(&mut bytes).unwrap();
    bytes
}

#[test]
fn text_items_report_their_fill_colour_and_render_mode() {
    let pdf = synthetic_paint_and_info_pdf();
    let items = extract_text_with_positions_mem(&pdf).unwrap();
    let paint = |text: &str| {
        let item = items
            .iter()
            .find(|item| item.text == text)
            .unwrap_or_else(|| panic!("no item {text:?} in {items:?}"));
        (item.fill_color, item.stroke_color, item.render_mode)
    };
    let black = Some([0, 0, 0]);
    // The default paint, and a fill colour set before the text object.
    assert_eq!(paint("Body text"), (black, black, Some(0)));
    assert_eq!(paint("Red text"), (Some([204, 26, 26]), black, Some(0)));
    // A run shown under a `3 Tr` set before its text object is extracted as
    // it always was, and says it paints nothing; a run hidden inside its own
    // text object is still left out of the positioned text.
    assert_eq!(paint("Invisible text"), (black, black, Some(3)));
    assert!(!items.iter().any(|item| item.text.contains("Layer text")));
    // `"` moves to the next line (the leading below the `Td`) and shows its
    // string, painted like any other run.
    let quoted = items
        .iter()
        .find(|item| item.text == "Quoted line")
        .unwrap();
    assert!((quoted.y - 640.0).abs() < 0.1, "{quoted:?}");
    assert_eq!(paint("Quoted line"), (black, black, Some(0)));
    // The form's text is painted with the fill in force where the page
    // invoked it, and the page keeps that fill after the form.
    let blue = Some([0, 0, 255]);
    assert_eq!(paint("Form text"), (blue, black, Some(0)));
    assert_eq!(paint("After form"), (blue, black, Some(0)));
}

/// A ToUnicode CMap declaring the two-byte codespace `<0000> <FFFF>` over
/// one-byte `bfchar` entries, plus `wide` entries written with four hex
/// digits — the shape some producers give a simple font's CMap.
fn wide_codespace_cmap(entries: &[(u16, char)], wide: &[(u16, char)]) -> String {
    let mut cmap = String::from(
        "/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n\
         /CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n\
         /CMapName /Adobe-Identity-UCS def\n/CMapType 2 def\n\
         1 begincodespacerange\n<0000> <FFFF>\nendcodespacerange\n",
    );
    cmap.push_str(&format!("{} beginbfchar\n", entries.len() + wide.len()));
    for &(code, ch) in entries {
        cmap.push_str(&format!("<{code:02X}> <{:04X}>\n", ch as u32));
    }
    for &(code, ch) in wide {
        cmap.push_str(&format!("<{code:04X}> <{:04X}>\n", ch as u32));
    }
    cmap.push_str("endbfchar\nendcmap\n");
    cmap.push_str("CMapName currentdict /CMap defineresource pop\nend\nend\n");
    cmap
}

/// The codes of "Income Statement" under `wide_codespace_cmap`.
const WIDE_CODESPACE_ENTRIES: [(u16, char); 10] = [
    (0x01, 'I'),
    (0x04, ' '),
    (0x08, 'o'),
    (0x0A, 'n'),
    (0x0F, 't'),
    (0x12, 'e'),
    (0x13, 'm'),
    (0x14, 'a'),
    (0x82, 'c'),
    (0x8E, 'S'),
];

#[test]
fn test_simple_font_reads_one_byte_per_code_under_a_two_byte_codespace_cmap() {
    use lopdf::{dictionary, Stream};

    // A base-14 face (widths from its metrics), and a subset face with no
    // width table at all: both are simple fonts, whatever their widths.
    for base_font in ["Helvetica", "ABCDEF+SubsetFace"] {
        let mut doc = lopdf::Document::with_version("1.5");
        let cmap_id = doc.add_object(Stream::new(
            dictionary! {},
            wide_codespace_cmap(&WIDE_CODESPACE_ENTRIES, &[(0x0020, ' ')]).into_bytes(),
        ));
        // The Differences name the codes by glyph index, which says nothing
        // without the program: the CMap is the only reading of these codes.
        let mut differences: Vec<lopdf::Object> = Vec::new();
        for (index, &(code, _)) in WIDE_CODESPACE_ENTRIES.iter().enumerate() {
            differences.push(i64::from(code).into());
            differences.push(lopdf::Object::Name(
                format!("gid{:05}", index + 1).into_bytes(),
            ));
        }
        let font_id = doc.add_object(dictionary! {
            "Type" => "Font",
            "Subtype" => "Type1",
            "BaseFont" => base_font,
            "Encoding" => dictionary! {
                "Type" => "Encoding",
                "BaseEncoding" => "WinAnsiEncoding",
                "Differences" => differences,
            },
            "ToUnicode" => cmap_id,
        });
        // One TJ of one-, two- and three-byte strings, as kerned text is shown.
        let content =
            "BT /F1 12 Tf 72 700 Td [(\\001) (\\012\\202) (\\010\\023\\022) (\\004\\216) \
                       (\\017) (\\024) (\\017) (\\022) (\\023\\022) (\\012) (\\017)] TJ ET\n";
        let pages_id = doc.new_object_id();
        let page_id = add_page(
            &mut doc,
            pages_id,
            content,
            LETTER_BOX,
            None,
            &[("F1", font_id)],
        );
        let pdf = finish_document(doc, pages_id, vec![page_id]);

        let text: String = lite_reader::extractor::extract_text_with_positions_mem(&pdf)
            .unwrap()
            .into_iter()
            .map(|item| item.text)
            .collect();
        assert_eq!(
            text, "Income Statement",
            "{base_font}: every string of the simple font is read one byte per code"
        );
    }
}

#[test]
fn test_type0_font_keeps_reading_two_byte_codes_under_the_same_cmap_shape() {
    // The same CMap shape on a Type0 font, with a two-byte entry `<0A82>`
    // whose bytes read as `n` and `c` one by one: the font's codes stay two
    // bytes wide, so the code reads as its own entry.
    let mut doc = lopdf::Document::with_version("1.5");
    let cmap = wide_codespace_cmap(&WIDE_CODESPACE_ENTRIES, &[(0x0020, ' '), (0x0A82, 'X')]);
    let font_id = add_type0_font_with_tounicode_cmap(&mut doc, cmap, 0x0A82);
    let pages_id = doc.new_object_id();
    let page_id = add_page(
        &mut doc,
        pages_id,
        "BT /F1 12 Tf 72 700 Td <0A820008> Tj ET\n",
        LETTER_BOX,
        None,
        &[("F1", font_id)],
    );
    let pdf = finish_document(doc, pages_id, vec![page_id]);
    let text: String = lite_reader::extractor::extract_text_with_positions_mem(&pdf)
        .unwrap()
        .into_iter()
        .map(|item| item.text)
        .collect();
    assert_eq!(text, "Xo");
}

/// A Type 1 font program whose cleartext part declares `encoding`, with
/// bytes standing in for its encrypted part.
fn type1_program(encoding: &str) -> Vec<u8> {
    let mut program = format!(
        "%!PS-AdobeFont-1.0: TeXFace 1.0\n11 dict begin\n/FontName /TeXFace def\n\
         /PaintType 0 def\n/FontType 1 def\n/FontMatrix [0.001 0 0 0.001 0 0] readonly def\n\
         {encoding}\n/FontBBox {{-40 -250 1009 750}} readonly def\ncurrentdict end\n\
         currentfile eexec\n"
    )
    .into_bytes();
    program.extend_from_slice(&[0xd9, 0xd6, 0x6f, 0x63, 0x3b, 0x84, 0x6a, 0x98]);
    program
}

/// The encoding array of a text face laid out the way TeX's are: letters
/// and digits where ASCII has them, the ligatures below the space, curly
/// quotes and dashes where ASCII has straight quotes, a backslash and
/// braces, a glyph whose name no glyph list reads, an old-style zero,
/// which the glyph list reads as a private code point, and a wide accent
/// and an arrow accent, which read as combining marks.
fn tex_text_encoding() -> String {
    let mut entry = String::from("/Encoding 256 array\n0 1 255 {1 index exch /.notdef put} for\n");
    for (code, name) in [
        (11, "ff"),
        (12, "fi"),
        (13, "fl"),
        (14, "ffi"),
        (15, "ffl"),
        (34, "quotedblright"),
        (48, "zerooldstyle"),
        (49, "one"),
        (50, "two"),
        (88, "negationslash"),
        (92, "quotedblleft"),
        (94, "hatwide"),
        (123, "endash"),
        (124, "emdash"),
        (126, "uni20D7"),
    ] {
        entry.push_str(&format!("dup {code} /{name} put\n"));
    }
    for letter in b'a'..=b'z' {
        entry.push_str(&format!("dup {letter} /{} put\n", letter as char));
    }
    entry.push_str("readonly def");
    entry
}

/// A subset Type 1 font embedding `program`, with the `/Encoding` and
/// `/ToUnicode` entries given.
fn add_embedded_type1_font(
    doc: &mut lopdf::Document,
    program: Vec<u8>,
    encoding: Option<lopdf::Object>,
    to_unicode: Option<lopdf::ObjectId>,
) -> lopdf::ObjectId {
    use lopdf::{dictionary, Stream};

    let length1 = program.windows(5).position(|w| w == b"eexec").unwrap() + 6;
    let length2 = program.len() - length1;
    let font_file = doc.add_object(Stream::new(
        dictionary! {
            "Length1" => length1 as i64,
            "Length2" => length2 as i64,
            "Length3" => 0,
        },
        program,
    ));
    let descriptor = doc.add_object(dictionary! {
        "Type" => "FontDescriptor",
        "FontName" => "ABCDEF+TeXFace",
        "Flags" => 4,
        "FontBBox" => vec![(-40).into(), (-250).into(), 1009.into(), 750.into()],
        "ItalicAngle" => 0,
        "Ascent" => 694,
        "Descent" => -194,
        "CapHeight" => 683,
        "StemV" => 65,
        "FontFile" => font_file,
    });
    let mut font = dictionary! {
        "Type" => "Font",
        "Subtype" => "Type1",
        "BaseFont" => "ABCDEF+TeXFace",
        "FontDescriptor" => descriptor,
    };
    if let Some(encoding) = encoding {
        font.set("Encoding", encoding);
    }
    if let Some(cmap) = to_unicode {
        font.set("ToUnicode", cmap);
    }
    doc.add_object(font)
}

/// The text of each line of `strings`, each shown on a line of its own in
/// the font `add_font` adds.
fn embedded_type1_lines(
    add_font: impl FnOnce(&mut lopdf::Document) -> lopdf::ObjectId,
    strings: &[&str],
) -> Vec<String> {
    let mut doc = lopdf::Document::with_version("1.5");
    let font_id = add_font(&mut doc);
    let content: String = strings
        .iter()
        .enumerate()
        .map(|(line, string)| {
            format!(
                "BT /F1 12 Tf 72 {} Td ({string}) Tj ET\n",
                700 - 40 * line as i64
            )
        })
        .collect();
    let pages_id = doc.new_object_id();
    let page_id = add_page(
        &mut doc,
        pages_id,
        &content,
        LETTER_BOX,
        None,
        &[("F1", font_id)],
    );
    let pdf = finish_document(doc, pages_id, vec![page_id]);
    let result = lite_reader::extractor::extract_text_with_positions_mem(&pdf).unwrap();
    let mut lines: Vec<(i64, String)> = Vec::new();
    for item in result {
        let y = item.y.round() as i64;
        match lines.iter_mut().find(|(line_y, _)| *line_y == y) {
            Some((_, text)) => text.push_str(&item.text),
            None => lines.push((y, item.text)),
        }
    }
    lines.sort_by_key(|(y, _)| -y);
    lines.into_iter().map(|(_, text)| text).collect()
}

/// Ligatures, curly quotes and a dash, as TeX's text faces show them, and
/// the glyph whose name does not read, the old-style zero, the accents, a
/// code the program leaves at `.notdef` between two letters, and the word
/// space, which the program leaves at `.notdef` too.
const TEX_STRINGS: [&str; 10] = [
    "\\014nd",
    "e\\013ect",
    "\\134quoted\\042",
    "1\\1732",
    "\\130",
    "\\0601",
    "\\136",
    "\\176",
    "x\\041y",
    "x y",
];

#[test]
fn test_type1_font_without_an_encoding_reads_through_its_programs_encoding() {
    // No /Encoding and no ToUnicode: the embedded program's encoding is the
    // font's, so the codes below the space and the ones where TeX's layout
    // parts from ASCII read as the glyphs it names. A name no glyph list
    // reads, one it reads as a private code point and one it reads as a
    // lone combining mark leave their codes as they were read before; a
    // code the program leaves at `.notdef` has no glyph and reads as
    // nothing, but the word space, which PDF spaces words by, still reads
    // as a space.
    let lines = embedded_type1_lines(
        |doc| add_embedded_type1_font(doc, type1_program(&tex_text_encoding()), None, None),
        &TEX_STRINGS,
    );
    assert_eq!(
        lines,
        [
            "find",
            "effect",
            "\u{201C}quoted\u{201D}",
            "1\u{2013}2",
            "X",
            "01",
            "^",
            "~",
            "xy",
            "x y"
        ]
    );
}

#[test]
fn test_type1_programs_encoding_yields_to_the_fonts_own_readings() {
    use lopdf::{dictionary, Object, Stream};

    // A ToUnicode CMap reads the codes it maps; the program reads the rest.
    let lines = embedded_type1_lines(
        |doc| {
            let cmap = "/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n\
                        /CMapName /Adobe-Identity-UCS def\n/CMapType 2 def\n\
                        1 begincodespacerange\n<00> <FF>\nendcodespacerange\n\
                        1 beginbfchar\n<0C> <0046>\nendbfchar\nendcmap\n\
                        CMapName currentdict /CMap defineresource pop\nend\nend\n";
            let cmap_id = doc.add_object(Stream::new(dictionary! {}, cmap.as_bytes().to_vec()));
            add_embedded_type1_font(
                doc,
                type1_program(&tex_text_encoding()),
                None,
                Some(cmap_id),
            )
        },
        &TEX_STRINGS[..2],
    );
    assert_eq!(lines, ["Fnd", "effect"], "ToUnicode");

    // The Differences name their codes; the program is their base.
    let lines = embedded_type1_lines(
        |doc| {
            let encoding = dictionary! {
                "Type" => "Encoding",
                "Differences" => vec![12.into(), Object::Name(b"A".to_vec())],
            };
            add_embedded_type1_font(
                doc,
                type1_program(&tex_text_encoding()),
                Some(encoding.into()),
                None,
            )
        },
        &TEX_STRINGS[..2],
    );
    assert_eq!(lines, ["And", "effect"], "Differences");

    // A base the font names, in its encoding dictionary or outright, is the
    // font's base: the program is not read, and the codes read as before.
    for encoding in [
        Object::from(dictionary! {
            "Type" => "Encoding",
            "BaseEncoding" => "WinAnsiEncoding",
        }),
        Object::Name(b"WinAnsiEncoding".to_vec()),
    ] {
        let lines = embedded_type1_lines(
            |doc| {
                add_embedded_type1_font(
                    doc,
                    type1_program(&tex_text_encoding()),
                    Some(encoding.clone()),
                    None,
                )
            },
            &[TEX_STRINGS[0], TEX_STRINGS[3]],
        );
        assert_eq!(lines, ["nd", "1{2"], "{encoding:?}");
    }

    // Differences whose names none reads (glyphs named by the character
    // itself) keep the font without an encoding, whatever its program says:
    // the codes read as the single-byte characters they are.
    for program in [
        type1_program(&tex_text_encoding()),
        type1_program("/Encoding StandardEncoding def"),
    ] {
        let lines = embedded_type1_lines(
            |doc| {
                let encoding = dictionary! {
                    "Type" => "Encoding",
                    "Differences" => vec![
                        0x3D.into(),
                        Object::Name(b"=".to_vec()),
                        0x3B.into(),
                        Object::Name(b";".to_vec()),
                    ],
                };
                add_embedded_type1_font(doc, program.clone(), Some(encoding.into()), None)
            },
            &["a=b;"],
        );
        assert_eq!(lines, ["a=b;"], "names that do not read");
    }

    // A program whose encoding cannot be read leaves the font as it was.
    let lines = embedded_type1_lines(
        |doc| {
            add_embedded_type1_font(
                doc,
                type1_program("/Encoding ISOLatin1Encoding def"),
                None,
                None,
            )
        },
        &[TEX_STRINGS[0], TEX_STRINGS[3]],
    );
    assert_eq!(lines, ["nd", "1{2"], "unreadable program");
}

#[test]
fn test_type1_program_declaring_standard_encoding_is_the_base_under_differences() {
    use lopdf::{dictionary, Object};

    // An encoding dictionary with Differences only: the codes it leaves
    // read through StandardEncoding, the program's, where they read through
    // the single-byte fallback before (`fi` at 0xAE, not `®`; a curly
    // apostrophe at 0x27).
    let lines = embedded_type1_lines(
        |doc| {
            let encoding = dictionary! {
                "Type" => "Encoding",
                "Differences" => vec![65.into(), Object::Name(b"B".to_vec())],
            };
            add_embedded_type1_font(
                doc,
                type1_program("/Encoding StandardEncoding def"),
                Some(encoding.into()),
                None,
            )
        },
        &["A\\256", "it\\047s"],
    );
    assert_eq!(lines, ["Bfi", "it\u{2019}s"]);
}

/// A subset Type0 font (Identity-H over a TrueType CID font, no program
/// embedded) whose ToUnicode CMap maps `entries`, code to character, with
/// the CID font's `/CIDToGIDMap` (the name `Identity` when `cid_to_gid` is
/// `None`, else a stream of each CID's glyph index) and `/W` array.
fn add_identity_h_subset_font(
    doc: &mut lopdf::Document,
    entries: &[(u16, char)],
    cid_to_gid: Option<&[u16]>,
    widths: Vec<lopdf::Object>,
) -> lopdf::ObjectId {
    use lopdf::{dictionary, Object, Stream};

    let mut cmap = String::from(
        "/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n\
         /CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n\
         /CMapName /Adobe-Identity-UCS def\n/CMapType 2 def\n\
         1 begincodespacerange\n<0000> <FFFF>\nendcodespacerange\n",
    );
    cmap.push_str(&format!("{} beginbfchar\n", entries.len()));
    for &(code, ch) in entries {
        cmap.push_str(&format!("<{code:04X}> <{:04X}>\n", ch as u32));
    }
    cmap.push_str("endbfchar\nendcmap\nCMapName currentdict /CMap defineresource pop\nend\nend\n");
    let cmap_id = doc.add_object(Stream::new(dictionary! {}, cmap.into_bytes()));
    let cid_to_gid: Object = match cid_to_gid {
        None => "Identity".into(),
        Some(gids) => doc
            .add_object(Stream::new(
                dictionary! {},
                gids.iter().flat_map(|gid| gid.to_be_bytes()).collect(),
            ))
            .into(),
    };
    let descriptor_id = doc.add_object(dictionary! {
        "Type" => "FontDescriptor",
        "FontName" => "AAAAAA+Subset",
        "Flags" => 32,
        "FontBBox" => vec![0.into(), (-200).into(), 1000.into(), 800.into()],
        "ItalicAngle" => 0,
        "Ascent" => 800,
        "Descent" => -200,
        "CapHeight" => 700,
        "StemV" => 80,
    });
    let cid_font_id = doc.add_object(dictionary! {
        "Type" => "Font",
        "Subtype" => "CIDFontType2",
        "BaseFont" => "AAAAAA+Subset",
        "CIDSystemInfo" => dictionary! {
            "Registry" => Object::string_literal("Adobe"),
            "Ordering" => Object::string_literal("Identity"),
            "Supplement" => 0,
        },
        "FontDescriptor" => descriptor_id,
        "DW" => 500,
        "W" => widths,
        "CIDToGIDMap" => cid_to_gid,
    });
    doc.add_object(dictionary! {
        "Type" => "Font",
        "Subtype" => "Type0",
        "BaseFont" => "AAAAAA+Subset",
        "Encoding" => "Identity-H",
        "DescendantFonts" => vec![cid_font_id.into()],
        "ToUnicode" => cmap_id,
    })
}

/// The text of each line of a one-page document showing `lines` in the
/// font `add_font` adds: each line a TJ of strings, each string its
/// two-byte codes (one code per string, as some producers write every
/// glyph, or pieces of words, as kerning splits them).
fn identity_h_lines(
    add_font: impl FnOnce(&mut lopdf::Document) -> lopdf::ObjectId,
    lines: &[Vec<Vec<u16>>],
) -> Vec<String> {
    let mut doc = lopdf::Document::with_version("1.5");
    let font_id = add_font(&mut doc);
    let content: String = lines
        .iter()
        .enumerate()
        .map(|(line, strings)| {
            let strings: Vec<String> = strings
                .iter()
                .map(|codes| {
                    let hex: String = codes.iter().map(|code| format!("{code:04X}")).collect();
                    format!("<{hex}>")
                })
                .collect();
            format!(
                "BT /F1 12 Tf 72 {} Td [{}] TJ ET\n",
                700 - 30 * line as i64,
                strings.join(" ")
            )
        })
        .collect();
    let pages_id = doc.new_object_id();
    let page_id = add_page(
        &mut doc,
        pages_id,
        &content,
        LETTER_BOX,
        None,
        &[("F1", font_id)],
    );
    let pdf = finish_document(doc, pages_id, vec![page_id]);
    let items = lite_reader::extractor::extract_text_with_positions_mem(&pdf).unwrap();
    let mut rows: Vec<(i64, String)> = Vec::new();
    for item in items {
        let y = item.y.round() as i64;
        match rows.iter_mut().find(|(row_y, _)| *row_y == y) {
            Some((_, text)) => text.push_str(&item.text),
            None => rows.push((y, item.text)),
        }
    }
    rows.sort_by_key(|(y, _)| -y);
    rows.into_iter().map(|(_, text)| text).collect()
}

/// A `/W` array covering the CIDs the `/CIDToGIDMap` fixtures show
/// (0x0100 onwards), so none of them looks like a renumbered subset.
fn cid_widths() -> Vec<lopdf::Object> {
    vec![
        0x0100.into(),
        vec![lopdf::Object::Integer(500); 0x80].into(),
    ]
}

/// Each glyph of `text` as a string of its own, through `code`.
fn glyph_strings(text: &str, code: impl Fn(char) -> u16) -> Vec<Vec<u16>> {
    text.chars().map(|ch| vec![code(ch)]).collect()
}

#[test]
fn test_cid_keyed_cmap_keeps_its_reading_where_a_repair_reads_a_lone_common_word() {
    // A ToUnicode CMap keyed by CID, right as it is, beside a CIDToGIDMap
    // stream that sends the CID of `m` to the glyph index that is the CID of
    // `a`. Read through the map, the repaired CMap agrees with the CMap
    // everywhere but there. Each glyph is a string of its own, so each is
    // read before the font's decision: the `m` stays an `m`, though the
    // repair's `a` is a common word.
    let text = "Stakeholder engagement";
    let cid = |ch: char| 0x0100 + ch as u16;
    let mut entries: Vec<(u16, char)> = text.chars().map(|ch| (cid(ch), ch)).collect();
    entries.sort();
    entries.dedup();
    let mut gids: Vec<u16> = (0..=cid('z')).collect();
    gids[usize::from(cid('m'))] = cid('a');
    let lines = identity_h_lines(
        |doc| add_identity_h_subset_font(doc, &entries, Some(&gids), cid_widths()),
        &[glyph_strings(text, cid)],
    );
    assert_eq!(lines, [text]);
}

#[test]
fn test_cid_keyed_cmap_keeps_its_reading_where_a_repair_reads_a_short_common_word() {
    // The same shape, with a map that sends the CIDs of `r` and `e` to
    // those of `a` and `T`, and words shown in pieces, as kerning splits
    // them: the piece `re` reads through the repair as `aT`, a common word
    // lowercased, and stays `re`.
    let cid = |ch: char| 0x0100 + ch as u16;
    let pieces: [&[&str]; 3] = [&["Th", "re", "e"], &["Inte", "re", "st"], &["a", "re"]];
    let text: String = pieces.iter().flat_map(|p| p.iter().copied()).collect();
    let mut entries: Vec<(u16, char)> = text.chars().map(|ch| (cid(ch), ch)).collect();
    entries.sort();
    entries.dedup();
    let mut gids: Vec<u16> = (0..=cid('z')).collect();
    gids[usize::from(cid('r'))] = cid('a');
    gids[usize::from(cid('e'))] = cid('T');
    let lines: Vec<Vec<Vec<u16>>> = pieces
        .iter()
        .map(|pieces| {
            pieces
                .iter()
                .map(|piece| piece.chars().map(cid).collect())
                .collect()
        })
        .collect();
    let lines = identity_h_lines(
        |doc| add_identity_h_subset_font(doc, &entries, Some(&gids), cid_widths()),
        &lines,
    );
    assert_eq!(lines, ["Three", "Interest", "are"]);
}

#[test]
fn test_a_repair_reads_a_lone_glyph_the_cmap_reads_as_a_control() {
    // A CMap that maps the CID of `m` to a control character, which reads as
    // a replacement character, and a CIDToGIDMap that sends that CID to a
    // glyph index the CMap maps to `m`: the lone glyph's letter over the
    // CMap's replacement character is evidence, and the repair reads it.
    let text = "Stakeholder engagement";
    let cid = |ch: char| 0x0100 + ch as u16;
    let mut entries: Vec<(u16, char)> = text
        .chars()
        .map(|ch| (cid(ch), if ch == 'm' { '\u{0001}' } else { ch }))
        .collect();
    entries.push((0x0300, 'm'));
    entries.sort();
    entries.dedup();
    let mut gids: Vec<u16> = (0..=0x0300).collect();
    gids[usize::from(cid('m'))] = 0x0300;
    let lines = identity_h_lines(
        |doc| add_identity_h_subset_font(doc, &entries, Some(&gids), cid_widths()),
        &[glyph_strings(text, cid)],
    );
    assert_eq!(lines, [text]);
}

#[test]
fn test_subset_fonts_whose_cmap_misses_their_codes_still_read_through_the_repair() {
    let text = [
        "The quick brown fox jumps over the lazy dog.",
        "Pack my box with five dozen liquor jugs.",
        "How vexingly quick daft zebras jump.",
    ];
    let mut chars: Vec<char> = text.concat().chars().collect();
    chars.sort();
    chars.dedup();
    let index = |ch: char| chars.iter().position(|&c| c == ch).unwrap() as u16;

    // A ToUnicode CMap keyed by glyph index, shown by CIDs the font's
    // CIDToGIDMap sends to those glyphs: the CMap has no entry at any CID,
    // and the repair reads every one.
    let cid = |ch: char| 0x0100 + ch as u16;
    let entries: Vec<(u16, char)> = chars.iter().map(|&ch| (3 + index(ch), ch)).collect();
    let mut gids = vec![0u16; usize::from(cid('z')) + 1];
    for &ch in &chars {
        gids[usize::from(cid(ch))] = 3 + index(ch);
    }
    let lines: Vec<Vec<Vec<u16>>> = text.iter().map(|line| glyph_strings(line, cid)).collect();
    let read = identity_h_lines(
        |doc| add_identity_h_subset_font(doc, &entries, Some(&gids), cid_widths()),
        &lines,
    );
    assert_eq!(read, text, "CIDToGIDMap repair");

    // A subset renumbered its glyphs 1, 2, 3, … and kept the ToUnicode
    // CMap of the whole font, keyed by the glyphs' old indexes: the width
    // array covers the new glyphs only, and the codes read through the CMap
    // renumbered in order.
    let entries: Vec<(u16, char)> = chars.iter().map(|&ch| (0x0200 + index(ch), ch)).collect();
    let sequential = |ch: char| 1 + index(ch);
    let lines: Vec<Vec<Vec<u16>>> = text
        .iter()
        .map(|line| glyph_strings(line, sequential))
        .collect();
    let widths = vec![
        0.into(),
        vec![lopdf::Object::Integer(500); chars.len() + 1].into(),
    ];
    let read = identity_h_lines(
        |doc| add_identity_h_subset_font(doc, &entries, None, widths),
        &lines,
    );
    assert_eq!(read, text, "sequential remap");
}

#[test]
fn test_renumbered_subset_whose_stale_cmap_collides_reads_common_words_through_the_repair() {
    // A subset renumbered its glyphs and kept the whole font's ToUnicode
    // CMap, whose old glyph indexes (3 onwards) overlap the new codes (1
    // onwards): the stale CMap reads each new code as a letter two places
    // back, as many letters as the repair reads, and the codes of `a` and
    // `b` not at all. Each word is a string of its own, too few bytes for
    // the font's decision, so each is read on its own: the repair's common
    // words of three letters or more are evidence, and every word reads
    // through the repair.
    let words = [
        "the", "and", "that", "for", "with", "from", "this", "are", "not", "our",
    ];
    let entries: Vec<(u16, char)> = ('a'..='z')
        .map(|ch| (3 + (ch as u16 - 'a' as u16), ch))
        .collect();
    let code = |ch: char| 1 + (ch as u16 - 'a' as u16);
    let lines: Vec<Vec<Vec<u16>>> = words
        .iter()
        .map(|word| vec![word.chars().map(code).collect()])
        .collect();
    let read = identity_h_lines(
        |doc| {
            add_identity_h_subset_font(
                doc,
                &entries,
                None,
                vec![0.into(), vec![lopdf::Object::Integer(500); 27].into()],
            )
        },
        &lines,
    );
    assert_eq!(read, words);
}

#[test]
fn test_renumbered_subset_collision_reads_short_common_words_of_longer_strings_through_the_repair()
{
    // The same renumbered subset, its stale CMap reading the space as `y`,
    // over three lines of Italian, each a string of its own and too few
    // bytes for the font's choice: a line is long enough for its short
    // common words to count, and every line reads through the repair.
    let line = "in un giorno di sole";
    let mut entries: Vec<(u16, char)> = ('a'..='z')
        .map(|ch| (3 + (ch as u16 - 'a' as u16), ch))
        .collect();
    entries.push((29, ' '));
    let code = |ch: char| match ch {
        ' ' => 27,
        ch => 1 + (ch as u16 - 'a' as u16),
    };
    let lines: Vec<Vec<Vec<u16>>> = (0..3)
        .map(|_| vec![line.chars().map(code).collect()])
        .collect();
    let read = identity_h_lines(
        |doc| {
            add_identity_h_subset_font(
                doc,
                &entries,
                None,
                vec![0.into(), vec![lopdf::Object::Integer(500); 28].into()],
            )
        },
        &lines,
    );
    assert_eq!(read, [line; 3]);
}

#[test]
fn test_renumbered_subset_collision_keeps_the_stale_reading_of_short_words_before_the_font_choice()
{
    // The price of not trusting short words: in the colliding renumbered
    // subset, a word of one or two letters shown as a string of its own is
    // no evidence for the repair, so `of`, `to`, `in` and `is` keep the
    // stale CMap's letters until the font's choice (never made here, on so
    // few bytes).
    let words = ["of", "to", "in", "is"];
    let entries: Vec<(u16, char)> = ('a'..='z')
        .map(|ch| (3 + (ch as u16 - 'a' as u16), ch))
        .collect();
    let code = |ch: char| 1 + (ch as u16 - 'a' as u16);
    let lines: Vec<Vec<Vec<u16>>> = words
        .iter()
        .map(|word| vec![word.chars().map(code).collect()])
        .collect();
    let read = identity_h_lines(
        |doc| {
            add_identity_h_subset_font(
                doc,
                &entries,
                None,
                vec![0.into(), vec![lopdf::Object::Integer(500); 27].into()],
            )
        },
        &lines,
    );
    assert_eq!(read, ["md", "rm", "gl", "gq"]);
}

/// [`add_identity_h_subset_font`] with `program` embedded as the CID
/// font's TrueType program (`/FontFile2`).
fn add_identity_h_subset_font_with_program(
    doc: &mut lopdf::Document,
    entries: &[(u16, char)],
    cid_to_gid: Option<&[u16]>,
    widths: Vec<lopdf::Object>,
    program: Vec<u8>,
) -> lopdf::ObjectId {
    use lopdf::{dictionary, Stream};

    let font_id = add_identity_h_subset_font(doc, entries, cid_to_gid, widths);
    let program_id = doc.add_object(Stream::new(
        dictionary! { "Length1" => program.len() as i64 },
        program,
    ));
    let cid_font_id = doc
        .get_dictionary(font_id)
        .unwrap()
        .get(b"DescendantFonts")
        .unwrap()
        .as_array()
        .unwrap()[0]
        .as_reference()
        .unwrap();
    let descriptor_id = doc
        .get_dictionary(cid_font_id)
        .unwrap()
        .get(b"FontDescriptor")
        .unwrap()
        .as_reference()
        .unwrap();
    doc.get_dictionary_mut(descriptor_id)
        .unwrap()
        .set("FontFile2", program_id);
    font_id
}

#[test]
fn test_cid_keyed_cmap_under_a_renumbering_cid_to_gid_map_is_not_repaired() {
    // A Latin subset as some producers write it: CIDs are the characters
    // less 28 (the space at 4, `a` at 0x45), typographic punctuation sits
    // at high CIDs, the ToUnicode CMap is keyed by CID, right as it is, and
    // the CIDToGIDMap numbers the glyphs 1, 2, 3, … in CID order. The glyph
    // indexes fall among the CMap's CIDs, so the CMap read through the map
    // reads each code as another character. No program is embedded. Each
    // quoted word is a string of its own, read before the font's choice,
    // and read through the map it spells letters that outscore the
    // quotation marks (`“me”` as `yaYz`).
    let mut entries: Vec<(u16, char)> = Vec::new();
    for (first, last, ch) in [
        (0x04, 0x04, ' '),
        (0x08, 0x1F, '$'),
        (0x22, 0x22, '>'),
        (0x24, 0x3F, '@'),
        (0x41, 0x41, ']'),
        (0x43, 0x43, '_'),
        (0x45, 0x5E, 'a'),
        (0x60, 0x60, '|'),
        (0x62, 0x62, '~'),
        (0x63, 0x63, '\u{00A0}'),
        (0x6C, 0x6C, '©'),
        (0x71, 0x71, '®'),
        (0x73, 0x73, '°'),
        (0x164, 0x165, '–'),
        (0x166, 0x167, '‘'),
        (0x169, 0x16A, '“'),
        (0x16E, 0x16E, '•'),
        (0x177, 0x177, '™'),
    ] {
        for (cid, ch) in (first..=last).zip(ch as u32..) {
            entries.push((cid, char::from_u32(ch).unwrap()));
        }
    }
    let mut gids = vec![0u16; 0x178];
    for (glyph, &(cid, _)) in (1..).zip(&entries) {
        gids[usize::from(cid)] = glyph;
    }
    let cid = |ch: char| entries.iter().find(|&&(_, c)| c == ch).unwrap().0;
    let words = ["“me”", "“so”.", "“up”."];
    let lines: Vec<Vec<Vec<u16>>> = words
        .iter()
        .map(|word| vec![word.chars().map(cid).collect()])
        .collect();
    let read = identity_h_lines(
        |doc| {
            add_identity_h_subset_font(
                doc,
                &entries,
                Some(&gids),
                vec![0.into(), vec![lopdf::Object::Integer(500); 0x178].into()],
            )
        },
        &lines,
    );
    assert_eq!(read, words);
}

/// The ToUnicode entries of [`test_renumbering_look_alike_whose_program_reads_the_cmap_as_written_keeps_it`]
/// and [`test_renumbered_subset_whose_program_reads_the_renumbered_codes_is_remapped`]:
/// parentheses and digits from code 3, as a subset that kept its glyph
/// indexes has them.
const PARENTHESES_AND_DIGITS: [(u16, char, &str); 12] = [
    (3, '(', "parenleft"),
    (4, ')', "parenright"),
    (5, '0', "zero"),
    (6, '1', "one"),
    (7, '2', "two"),
    (8, '3', "three"),
    (9, '4', "four"),
    (10, '5', "five"),
    (11, '6', "six"),
    (12, '7', "seven"),
    (13, '8', "eight"),
    (14, '9', "nine"),
];

#[test]
fn test_renumbering_look_alike_whose_program_reads_the_cmap_as_written_keeps_it() {
    // A subset that kept its glyph indexes, under an Identity CIDToGIDMap,
    // with a ToUnicode CMap from code 3 and a W array that gives glyphs 0
    // to 2 their widths and leaves the rest to the default: the shape a
    // subset that renumbered its glyphs and kept a stale CMap leaves. Its
    // program names each glyph as the CMap reads its code, so the CMap is
    // right and is not renumbered. Renumbered, `(2)(4)` would read as the
    // digits `041061` and outscore the parentheses.
    let entries: Vec<(u16, char)> = PARENTHESES_AND_DIGITS
        .iter()
        .map(|&(code, ch, _)| (code, ch))
        .collect();
    let names: Vec<(u16, &str)> = PARENTHESES_AND_DIGITS
        .iter()
        .map(|&(code, _, name)| (code, name))
        .collect();
    let code = |ch: char| entries.iter().find(|&&(_, c)| c == ch).unwrap().0;
    let lines = vec![vec!["(2)(4)".chars().map(code).collect::<Vec<u16>>()]];
    let read = identity_h_lines(
        |doc| {
            add_identity_h_subset_font_with_program(
                doc,
                &entries,
                None,
                vec![0.into(), vec![lopdf::Object::Integer(500); 3].into()],
                minimal_truetype_subset_with(14, &names, &[]),
            )
        },
        &lines,
    );
    assert_eq!(read, ["(2)(4)"]);
}

#[test]
fn test_renumbered_subset_whose_program_reads_the_renumbered_codes_is_remapped() {
    // The same stale CMap in a subset that did renumber its glyphs 1, 2,
    // 3, … in the order of their old indexes: its program names glyph 1
    // `(`, glyph 3 `0`, and the codes read through the renumbered CMap.
    let entries: Vec<(u16, char)> = PARENTHESES_AND_DIGITS
        .iter()
        .map(|&(code, ch, _)| (code, ch))
        .collect();
    let names: Vec<(u16, &str)> = (1..)
        .zip(&PARENTHESES_AND_DIGITS)
        .map(|(glyph, &(_, _, name))| (glyph, name))
        .collect();
    let code = |ch: char| {
        1 + PARENTHESES_AND_DIGITS
            .iter()
            .position(|&(_, c, _)| c == ch)
            .unwrap() as u16
    };
    let lines = vec![vec!["(2)(4)".chars().map(code).collect::<Vec<u16>>()]];
    let read = identity_h_lines(
        |doc| {
            add_identity_h_subset_font_with_program(
                doc,
                &entries,
                None,
                vec![0.into(), vec![lopdf::Object::Integer(500); 3].into()],
                minimal_truetype_subset_with(12, &names, &[]),
            )
        },
        &lines,
    );
    assert_eq!(read, ["(2)(4)"]);
}
