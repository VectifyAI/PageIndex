//! `read_pages`: per-page runs in paint order, the page frame, style.

use lite_reader::{read_pages, read_pages_from_path, read_pages_with, ItemType, ReadOptions};
use lopdf::{dictionary, Document, Object, Stream};

/// One page per content stream, Helvetica as /F1 with known widths, an
/// optional /Rotate and a MediaBox with a non-zero origin.
fn pdf(pages: &[(&str, i64)]) -> Vec<u8> {
    let mut doc = Document::with_version("1.5");
    let pages_id = doc.new_object_id();
    let font_id = doc.add_object(dictionary! {
        "Type" => "Font", "Subtype" => "Type1", "BaseFont" => "Helvetica-Bold",
        "FirstChar" => 32, "LastChar" => 126,
        "Widths" => Object::Array((32..=126).map(|_| 500.into()).collect()),
    });
    let mut kids = Vec::new();
    for (content, rotate) in pages {
        let content_id = doc.add_object(Stream::new(dictionary! {}, content.as_bytes().to_vec()));
        let page_id = doc.add_object(dictionary! {
            "Type" => "Page", "Parent" => pages_id,
            "MediaBox" => vec![10.into(), 20.into(), 622.into(), 812.into()],
            "Rotate" => *rotate,
            "Contents" => content_id,
            "Resources" => dictionary! { "Font" => dictionary! { "F1" => font_id } },
        });
        kids.push(page_id.into());
    }
    let count = kids.len() as i64;
    doc.objects.insert(
        pages_id,
        Object::Dictionary(dictionary! { "Type" => "Pages", "Kids" => kids, "Count" => count }),
    );
    let catalog_id = doc.add_object(dictionary! { "Type" => "Catalog", "Pages" => pages_id });
    doc.trailer.set("Root", catalog_id);
    let mut out = Vec::new();
    doc.save_to(&mut out).unwrap();
    out
}

#[test]
fn runs_come_in_paint_order_in_user_space_unmerged() {
    // The lower line is painted first; a second run continues it.
    let bytes = pdf(&[(
        "BT /F1 10 Tf 100 100 Td (low) Tj ET \
         BT /F1 10 Tf 115 100 Td ( line) Tj ET \
         BT /F1 10 Tf 100 700 Td (high) Tj ET",
        90,
    )]);
    let pages = read_pages(&bytes).unwrap();
    assert_eq!(pages.len(), 1);
    let page = &pages[0];
    assert_eq!(page.page, 1);
    assert_eq!(page.rotate, 90);
    assert_eq!((page.page_box.x0, page.page_box.y0), (10.0, 20.0));
    let texts: Vec<&str> = page.items.iter().map(|it| it.text.as_str()).collect();
    assert_eq!(texts, ["low", " line", "high"]);
    let low = &page.items[0];
    // Raw user space: not shifted by the MediaBox origin, not turned by /Rotate.
    assert_eq!((low.x, low.y), (100.0, 100.0));
    assert_eq!(low.width, 15.0);
    assert_eq!(low.font, "Helvetica-Bold");
    assert!(low.is_bold);
    assert!(page
        .items
        .iter()
        .all(|it| matches!(it.item_type, ItemType::Text)));

    let merged = read_pages_with(
        &bytes,
        ReadOptions {
            merge_lines: true,
            ..Default::default()
        },
    )
    .unwrap();
    let texts: Vec<&str> = merged[0].items.iter().map(|it| it.text.as_str()).collect();
    assert_eq!(texts, ["high", "low line"]);
}

#[test]
fn lean_reads_the_same_text() {
    let path = "tests/fixtures/font_metadata_faces.pdf";
    let full = read_pages_from_path(path).unwrap();
    let bytes = std::fs::read(path).unwrap();
    let lean = read_pages_with(
        &bytes,
        ReadOptions {
            lean: true,
            ..Default::default()
        },
    )
    .unwrap();
    let text = |pages: &[lite_reader::PageItems]| -> Vec<String> {
        pages
            .iter()
            .flat_map(|p| p.items.iter().map(|it| it.text.clone()))
            .collect()
    };
    assert_eq!(text(&full), text(&lean));
    // The embedded programs say more about weight than the descriptors do.
    let weights = |pages: &[lite_reader::PageItems]| {
        pages
            .iter()
            .flat_map(|p| &p.items)
            .filter(|it| it.font_weight.is_some())
            .count()
    };
    assert!(weights(&full) >= weights(&lean));
}

#[test]
fn a_rotated_page_unturns_back_to_user_space() {
    // Two runs reading bottom-to-top (90°): the extractor turns the frame.
    let bytes = pdf(&[(
        "BT /F1 10 Tf 0 1 -1 0 200 100 Tm (up one) Tj ET \
         BT /F1 10 Tf 0 1 -1 0 220 100 Tm (up two) Tj ET",
        0,
    )]);
    let mut page = read_pages(&bytes).unwrap().remove(0);
    assert_eq!(page.frame_rotation, lite_reader::PageRotation::Ccw);
    assert!(page.items.iter().all(|it| it.rotation == 0.0));
    page.unturn();
    let first = &page.items[0];
    assert_eq!(first.rotation, 90.0);
    // Baseline at x = 200, the glyphs extending left of it, from y = 100 up.
    assert!((first.x + first.width - 200.0).abs() < 0.01, "{first:?}");
    assert!((first.y - 100.0).abs() < 0.01, "{first:?}");
    assert!((first.height - 30.0).abs() < 0.01, "{first:?}");
}
