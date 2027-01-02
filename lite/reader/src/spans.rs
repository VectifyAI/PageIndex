//! The reader's text items as the span input of PageIndex Lite's outline
//! algorithm (`lite/src/input.rs`, the `input.json` the Python reader writes).
//!
//! This is a port of what the Python coarse read does to PDFium's text
//! objects (`pageindex/flash/coarse_read.py`: `_join`, and the emission in
//! `parser_pdfium_charlevel/pipeline.py`: `_page_spans`), applied to the
//! reader's items instead: one item stands where the coarse read has one
//! text object, or one piece of one cut at a wide gap.
//!
//! - Text is trimmed of whitespace at both ends. An item left empty only
//!   says that whitespace stood there.
//! - An upright item is joined onto the span before it when both have the
//!   same font and size and it stands close enough on the same line: within
//!   0.6 em when whitespace came between them (a space is put in when the
//!   gap is wider than 0.03 em), within 0.1 em and a tenth of an em of rise
//!   when nothing did (kerned pieces of one word). Where an item on the line
//!   is not joined and stands more than 0.1 em off, a span of one space and
//!   no height fills the gap.
//! - A span's box runs from the first glyph's origin to the end of the last
//!   glyph's advance, and from the baseline up one em.
//! - A rotated item (any baseline but 0°) is a span of its own, boxed by its
//!   rectangle.
//! - Font names lose the subset prefix and take the Times aliases; bold is
//!   the font name's bold pattern (`bold|timesb`), as the Python reader has
//!   it, or with [`SpanOptions::reader_bold`] that OR the reader's own flag;
//!   italic is the name's italic pattern.

use farser::lopdf;
use farser::{PageItems, TextItem};
use once_cell::sync::Lazy;
use regex::Regex;
use serde::Serialize;
use std::collections::HashMap;
use std::sync::Arc;

// span merger thresholds (`text_normalize.py`)
const TRACKING_SPACE_FACTOR: f64 = 0.1;
const NON_SPACE_GAP_FACTOR: f64 = 0.03;
const NEGATIVE_SPACE_FACTOR: f64 = -0.2;
const SPACE_IN_FLOW_MAX_FACTOR: f64 = 0.6;

/// Switches of [`to_doc_input_with`].
#[derive(Debug, Clone, Copy)]
pub struct SpanOptions {
    /// OR the reader's bold flag (name, descriptor flags, weight and the
    /// embedded program) into `bold`. Off by default: the Python reader's
    /// bold is the font name's pattern only.
    pub reader_bold: bool,
    /// The gap, in em, past which two items with no whitespace between them
    /// count as spaced, as PDFium's generated space would have them.
    pub implied_space_em: f64,
}

impl Default for SpanOptions {
    fn default() -> Self {
        SpanOptions {
            reader_bold: false,
            implied_space_em: 0.15,
        }
    }
}

/// A float as `input.json` writes it: NaN and infinities as strings.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Num(pub f64);

impl Serialize for Num {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        let x = self.0;
        if x.is_nan() {
            s.serialize_str("NaN")
        } else if x.is_infinite() {
            s.serialize_str(if x > 0.0 { "inf" } else { "-inf" })
        } else {
            s.serialize_f64(x)
        }
    }
}

/// One span, as `lite/src/input.rs` `SpanInput` reads it.
#[derive(Debug, Clone, Serialize)]
pub struct SpanInput {
    /// `[left, right, top, bottom]`, y up.
    pub bbox: [Num; 4],
    pub text: String,
    pub font_name: String,
    pub font_size: Num,
    pub bold: bool,
    pub italic: bool,
    pub skew: Num,
    pub font_family: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct PageInput {
    pub viewport: Option<[Num; 4]>,
    pub rot: i64,
    pub spans: Vec<SpanInput>,
}

#[derive(Debug, Clone, Serialize)]
pub struct DocInput {
    pub doc_name: String,
    pub pages: Vec<PageInput>,
}

/// Every page's spans, as `input.json` has them.
///
/// Without the document, identity-matrix Type 3 text (a dvips font drawn at
/// `0.12 Tf`) keeps the reader's size; [`read_doc_input`] sizes it.
pub fn to_doc_input(name: &str, pages: &[PageItems]) -> serde_json::Value {
    serde_json::to_value(doc_input(
        name,
        pages,
        &DocFonts::default(),
        SpanOptions::default(),
    ))
    .expect("spans serialize")
}

/// Load, read and adapt a PDF in one go: the reader's items with the
/// document's Type 3 fonts sized.
pub fn read_doc_input(
    pdf: &[u8],
    name: &str,
    read: farser::ReadOptions,
    options: SpanOptions,
) -> Result<DocInput, crate::Error> {
    let doc = load_document(pdf)?;
    let mut pages = farser::read_loaded_pages(&doc, read)?;
    let fonts = DocFonts::from_doc(&doc);
    // Only a painted box leaves out the spaces at its ends: any other is
    // marked as an estimate, and `visible_extent` takes them off.
    if !read.painted_width {
        for item in pages.iter_mut().flat_map(|page| &mut page.items) {
            item.advance_known = false;
        }
    }
    // Runs as painted have right-to-left text from its last letter; the
    // reader's merged lines have it in reading order. It joins runs by
    // their advances: painted boxes would open a gap at every space.
    if !read.merge_lines && pages.iter().any(has_rtl) {
        let merged = farser::ReadOptions {
            merge_lines: true,
            painted_width: false,
            ..read
        };
        for (page, lines) in pages
            .iter_mut()
            .zip(farser::read_loaded_pages(&doc, merged)?)
        {
            if has_rtl(page) {
                *page = as_painted(lines, page, fonts.base.get(&page.page));
            }
        }
    }
    Ok(doc_input(name, &pages, &fonts, options))
}

/// A merged line is measured by the pen and carries the font of its first
/// run. Give each upright one of `lines` the edges of the page's `runs` on
/// it, and the font most of its characters are painted in.
fn as_painted(
    mut lines: PageItems,
    runs: &PageItems,
    base: Option<&HashMap<String, Vec<String>>>,
) -> PageItems {
    let upright = |item: &TextItem| rotation_class(item.rotation) == 0 && !is_vertical_run(item);
    let mut on_line: Vec<Vec<&TextItem>> = vec![Vec::new(); lines.items.len()];
    for run in runs.items.iter().filter(|run| upright(run)) {
        // A run is on one line: the nearest one it starts in, and of two on
        // one baseline the one that starts last.
        let rise = |line: &TextItem| (run.y - line.y).abs();
        let nearest = lines
            .items
            .iter()
            .enumerate()
            .filter(|(_, line)| {
                rise(line) < 0.5 * line.height.abs()
                    && (line.x - 0.01..=line.x + line.width + 0.01).contains(&run.x)
                    && upright(line)
            })
            .min_by(|(_, a), (_, b)| rise(a).total_cmp(&rise(b)).then(b.x.total_cmp(&a.x)));
        if let Some((index, _)) = nearest {
            on_line[index].push(run);
        }
    }
    for (line, runs) in lines.items.iter_mut().zip(on_line) {
        line.advance_known = !runs.is_empty() && runs.iter().all(|run| run.advance_known);
        if line.advance_known {
            let left = runs.iter().map(|run| run.x).fold(f32::INFINITY, f32::min);
            let right = runs.iter().map(|run| run.x + run.width).fold(left, f32::max);
            (line.x, line.width) = (left, right - left);
        }
        // One face can have several tags and subsets on a page, and a form
        // can give the page's tag to another face: count by the face's name.
        let mut faces: Vec<(String, &TextItem, usize)> = Vec::new();
        for run in runs {
            let name = normalize_font_name(base_name(run, base));
            let chars = run.text.chars().filter(|c| !c.is_whitespace()).count();
            match faces.iter_mut().find(|(face, ..)| *face == name) {
                Some(face) => face.2 += chars,
                None => faces.push((name, run, chars)),
            }
        }
        // on a tie the face seen first: max_by_key keeps the last
        if let Some((_, run, _)) = faces.into_iter().rev().max_by_key(|face| face.2) {
            line.font.clone_from(&run.font);
            line.font_tag.clone_from(&run.font_tag);
            line.is_bold = run.is_bold;
        }
    }
    lines
}

/// Whether the page has Hebrew or Arabic script, their presentation forms
/// included.
fn has_rtl(page: &PageItems) -> bool {
    page.items.iter().any(|item| {
        item.text
            .chars()
            .any(|c| matches!(c as u32, 0x590..=0x8FF | 0xFB1D..=0xFDFF | 0xFE70..=0xFEFC))
    })
}

/// Load a PDF as the reader does.
pub fn load_document(pdf: &[u8]) -> Result<lopdf::Document, crate::Error> {
    Ok(farser::load_pdf_mem(pdf)?.0)
}

/// The input as a struct, to serialize as the caller likes.
pub fn doc_input(
    name: &str,
    pages: &[PageItems],
    fonts: &DocFonts,
    options: SpanOptions,
) -> DocInput {
    use rayon::prelude::*;
    // Pages are adapted independently, in parallel; collect keeps page order.
    DocInput {
        doc_name: name.to_string(),
        pages: pages
            .par_iter()
            .map(|page| {
                page_input(
                    page,
                    fonts.type3.get(&page.page),
                    fonts.base.get(&page.page),
                    fonts.space.get(&page.page),
                    fonts.overhang.get(&page.page),
                    options,
                )
            })
            .collect(),
    }
}

/// What the items do not say about a document's fonts: for each page, its
/// Type 3 fonts by resource tag, with the height of the union of their
/// glyph boxes (`d1`) in text space per unit of font size. PDFium reports an
/// identity-matrix Type 3 font at its tiny `Tf` size; the Python reader
/// sizes it by that union instead (`_type3_size_by_font`).
///
/// Also each page's `/BaseFont` by tag: the reader names a font by its tag
/// when the tag follows Distiller's CID convention (`C2_0`), PDFium by its
/// base font.
#[derive(Debug, Clone, Default)]
pub struct DocFonts {
    pub type3: HashMap<u32, HashMap<String, f64>>,
    pub base: HashMap<u32, HashMap<String, Vec<String>>>,
    /// Each page's simple fonts' space advance in em, by `/BaseFont`.
    pub space: HashMap<u32, HashMap<String, f64>>,
    /// Each page's embedded fonts' glyph overhangs, by `/BaseFont`: how far
    /// in em a glyph's ink runs past its advance. PDFium's loose char box,
    /// which ends a coarse span, reaches to the ink (an italic `f`, `K`).
    pub overhang: HashMap<u32, HashMap<String, Arc<HashMap<char, f64>>>>,
}

/// Memo of a per-font result by object id, shared by the pages read in
/// parallel. The results are pure functions of the font, so a value two
/// pages race to compute is the same either way.
struct Memo<T>(std::sync::Mutex<HashMap<lopdf::ObjectId, T>>);

impl<T: Clone> Memo<T> {
    fn new() -> Self {
        Memo(std::sync::Mutex::new(HashMap::new()))
    }
    fn get_or(&self, id: lopdf::ObjectId, make: impl FnOnce() -> T) -> T {
        if let Some(v) = self.0.lock().unwrap().get(&id) {
            return v.clone();
        }
        let v = make();
        self.0.lock().unwrap().entry(id).or_insert(v).clone()
    }
}

/// One page's font facts, as [`DocFonts`] keeps them.
#[derive(Default)]
struct PageFonts {
    tags: HashMap<String, f64>,
    names: HashMap<String, Vec<String>>,
    spaces: HashMap<String, f64>,
    inks: HashMap<String, Arc<HashMap<char, f64>>>,
}

impl DocFonts {
    pub fn from_doc(doc: &lopdf::Document) -> DocFonts {
        use rayon::prelude::*;
        let heights: Memo<Option<f64>> = Memo::new();
        let inks: Memo<Option<Arc<HashMap<char, f64>>>> = Memo::new();
        // Pages in parallel, each into its own maps; fonts shared between
        // pages are read once through the memos.
        let pages: Vec<(u32, PageFonts)> = doc
            .get_pages()
            .into_iter()
            .collect::<Vec<_>>()
            .into_par_iter()
            .map(|(num, page_id)| {
                let mut page = PageFonts::default();
                if let Ok((own, inherited)) = doc.get_page_resources(page_id) {
                    let mut dicts: Vec<&lopdf::Dictionary> = own.into_iter().collect();
                    dicts.extend(
                        inherited
                            .iter()
                            .filter_map(|id| doc.get_dictionary(*id).ok()),
                    );
                    for res in dicts {
                        collect_type3(doc, res, &mut page, &inks, &heights, 0);
                    }
                }
                (num, page)
            })
            .collect();
        let mut fonts = DocFonts::default();
        for (num, page) in pages {
            if !page.tags.is_empty() {
                fonts.type3.insert(num, page.tags);
            }
            if !page.names.is_empty() {
                fonts.base.insert(num, page.names);
            }
            if !page.spaces.is_empty() {
                fonts.space.insert(num, page.spaces);
            }
            if !page.inks.is_empty() {
                fonts.overhang.insert(num, page.inks);
            }
        }
        fonts
    }
}

fn collect_type3(
    doc: &lopdf::Document,
    res: &lopdf::Dictionary,
    page: &mut PageFonts,
    inks: &Memo<Option<Arc<HashMap<char, f64>>>>,
    by_font: &Memo<Option<f64>>,
    depth: u32,
) {
    use lopdf::Object;
    let deref = |o: &'_ Object| -> Option<(Option<lopdf::ObjectId>, Object)> {
        doc.dereference(o).ok().map(|(id, o)| (id, o.clone()))
    };
    if let Some((_, Object::Dictionary(fonts))) = res.get(b"Font").ok().and_then(deref) {
        for (tag, font) in fonts.iter() {
            let Some((id, Object::Dictionary(font))) = deref(font) else {
                continue;
            };
            if let Some(name) = font.get(b"BaseFont").ok().and_then(|o| o.as_name().ok()) {
                let name = String::from_utf8_lossy(name).into_owned();
                if let Some(w) = space_width(doc, &font) {
                    page.spaces.entry(name.clone()).or_insert(w);
                }
                if !page.inks.contains_key(&name) {
                    let ink = match id {
                        Some(id) => inks.get_or(id, || glyph_overhangs(doc, &font)),
                        None => glyph_overhangs(doc, &font),
                    };
                    if let Some(ink) = ink {
                        page.inks.insert(name.clone(), ink);
                    }
                }
                let all = page
                    .names
                    .entry(String::from_utf8_lossy(tag).into_owned())
                    .or_default();
                if !all.contains(&name) {
                    all.push(name);
                }
            }
            if font.get(b"Subtype").ok().and_then(|o| o.as_name().ok()) != Some(b"Type3") {
                continue;
            }
            let height = match id {
                Some(id) => by_font.get_or(id, || type3_height(doc, &font)),
                None => type3_height(doc, &font),
            };
            if let Some(h) = height {
                page.tags.entry(String::from_utf8_lossy(tag).into_owned())
                    .or_insert(h);
            }
        }
    }
    if depth >= 3 {
        return;
    }
    // Form XObjects' own fonts: the items name them by the form's tags
    if let Some((_, Object::Dictionary(xobjects))) = res.get(b"XObject").ok().and_then(deref) {
        for (_, x) in xobjects.iter() {
            let Some((_, Object::Stream(x))) = deref(x) else {
                continue;
            };
            if x.dict.get(b"Subtype").ok().and_then(|o| o.as_name().ok()) != Some(b"Form") {
                continue;
            }
            if let Some((_, Object::Dictionary(r))) = x.dict.get(b"Resources").ok().and_then(deref)
            {
                collect_type3(doc, &r, page, inks, by_font, depth + 1);
            }
        }
    }
}

/// A simple font's space advance in em, from its `/Widths`: the code its
/// encoding's `Differences` name `space`, or else 32 unless they rename 32.
fn space_width(doc: &lopdf::Document, font: &lopdf::Dictionary) -> Option<f64> {
    use lopdf::Object;
    let num = |o: &Object| {
        o.as_float()
            .map(|f| f as f64)
            .or_else(|_| o.as_i64().map(|i| i as f64))
            .ok()
    };
    let sub = font.get(b"Subtype").ok()?.as_name().ok()?;
    if !matches!(sub, b"Type1" | b"TrueType" | b"MMType1") {
        return None;
    }
    let mut code: Option<i64> = Some(32);
    if let Some((_, Object::Dictionary(enc))) = font
        .get(b"Encoding")
        .ok()
        .and_then(|o| doc.dereference(o).ok())
    {
        if let Some((_, Object::Array(diff))) = enc
            .get(b"Differences")
            .ok()
            .and_then(|o| doc.dereference(o).ok())
        {
            let mut at = 0i64;
            let mut named: Option<i64> = None;
            for el in diff {
                match el {
                    Object::Integer(i) => at = *i,
                    Object::Name(n) => {
                        if n.as_slice() == b"space" && named.is_none() {
                            named = Some(at);
                        } else if at == 32 && named != Some(32) {
                            code = None;
                        }
                        at += 1;
                    }
                    _ => {}
                }
            }
            if named.is_some() {
                code = named;
            }
        }
    }
    let code = code? as f64;
    let first = num(doc.dereference(font.get(b"FirstChar").ok()?).ok()?.1)?;
    let widths = match doc.dereference(font.get(b"Widths").ok()?).ok()?.1 {
        Object::Array(a) => a,
        _ => return None,
    };
    let i = code - first;
    if i < 0.0 || i as usize >= widths.len() {
        return None;
    }
    let w = num(doc.dereference(&widths[i as usize]).ok()?.1)?;
    (w > 0.0).then_some(w / 1000.0)
}

/// How far each glyph's ink runs past its advance, in em, for an embedded
/// CFF (`FontFile3`) or TrueType (`FontFile2`) program; glyphs keyed by the
/// char their name (CFF) or the Unicode cmap (TrueType) gives them. Only
/// glyphs that do overhang are kept.
fn glyph_overhangs(
    doc: &lopdf::Document,
    font: &lopdf::Dictionary,
) -> Option<Arc<HashMap<char, f64>>> {
    use lopdf::Object;
    let get = |d: &lopdf::Dictionary, k: &[u8]| -> Option<Object> {
        d.get(k)
            .ok()
            .and_then(|o| doc.dereference(o).ok())
            .map(|(_, o)| o.clone())
    };
    let sub = font.get(b"Subtype").ok()?.as_name().ok()?;
    if !matches!(sub, b"Type1" | b"TrueType" | b"MMType1") {
        return None;
    }
    let Some(Object::Dictionary(fd)) = get(font, b"FontDescriptor") else {
        return None;
    };
    let mut out = HashMap::new();
    if let Some(Object::Stream(ff)) = get(&fd, b"FontFile3") {
        let data = ff.decompressed_content().ok()?;
        if let Some(cff) = ttf_parser::cff::Table::parse(&data) {
            struct Nop;
            impl ttf_parser::OutlineBuilder for Nop {
                fn move_to(&mut self, _: f32, _: f32) {}
                fn line_to(&mut self, _: f32, _: f32) {}
                fn quad_to(&mut self, _: f32, _: f32, _: f32, _: f32) {}
                fn curve_to(&mut self, _: f32, _: f32, _: f32, _: f32, _: f32, _: f32) {}
                fn close(&mut self) {}
            }
            for g in 0..cff.number_of_glyphs() {
                let gid = ttf_parser::GlyphId(g);
                let Some(name) = cff.glyph_name(gid) else {
                    continue;
                };
                let Some(ch) = farser::glyph_to_char(name) else {
                    continue;
                };
                let (Some(adv), Ok(rect)) = (cff.glyph_width(gid), cff.outline(gid, &mut Nop))
                else {
                    continue;
                };
                let over = (rect.x_max as f64 - adv as f64) / 1000.0;
                if over > 0.0 {
                    out.insert(ch, over);
                }
            }
        } else if let Ok(face) = ttf_parser::Face::parse(&data, 0) {
            truetype_overhangs(&face, &mut out);
        }
    } else if let Some(Object::Stream(ff)) = get(&fd, b"FontFile2") {
        let data = ff.decompressed_content().ok()?;
        let face = ttf_parser::Face::parse(&data, 0).ok()?;
        truetype_overhangs(&face, &mut out);
    } else {
        return None;
    }
    (!out.is_empty()).then(|| Arc::new(out))
}

fn truetype_overhangs(face: &ttf_parser::Face<'_>, out: &mut HashMap<char, f64>) {
    let upem = face.units_per_em() as f64;
    let Some(cmap) = face.tables().cmap else {
        return;
    };
    for sub in cmap.subtables {
        if !sub.is_unicode() {
            continue;
        }
        sub.codepoints(|cp| {
            let Some(ch) = char::from_u32(cp) else { return };
            let Some(gid) = sub.glyph_index(cp) else {
                return;
            };
            let (Some(adv), Some(b)) = (face.glyph_hor_advance(gid), face.glyph_bounding_box(gid))
            else {
                return;
            };
            let over = (b.x_max as f64 - adv as f64) / upem;
            if over > 0.0 {
                out.entry(ch).or_insert(over);
            }
        });
    }
}

/// The union of a Type 3 font's `d1` glyph boxes, its height in text space.
fn type3_height(doc: &lopdf::Document, font: &lopdf::Dictionary) -> Option<f64> {
    use lopdf::Object;
    let num = |o: &Object| {
        o.as_float()
            .map(|f| f as f64)
            .or_else(|_| o.as_i64().map(|i| i as f64))
            .ok()
    };
    let fm_d = match font
        .get(b"FontMatrix")
        .ok()
        .and_then(|o| doc.dereference(o).ok())
    {
        Some((_, Object::Array(a))) if a.len() == 6 => num(&a[3])?.abs(),
        _ => 0.001,
    };
    let procs = match font
        .get(b"CharProcs")
        .ok()
        .and_then(|o| doc.dereference(o).ok())
    {
        Some((_, Object::Dictionary(d))) => d.clone(),
        _ => return None,
    };
    let (mut top, mut bottom) = (f64::NEG_INFINITY, f64::INFINITY);
    for (_, p) in procs.iter() {
        let Ok((_, Object::Stream(s))) = doc.dereference(p) else {
            continue;
        };
        let data = s
            .decompressed_content()
            .unwrap_or_else(|_| s.content.clone());
        let head = &data[..data.len().min(200)];
        let text = String::from_utf8_lossy(head);
        let tokens: Vec<&str> = text.split_ascii_whitespace().take(7).collect();
        if tokens.len() == 7 && tokens[6] == "d1" {
            let v: Vec<f64> = tokens[2..6].iter().filter_map(|t| t.parse().ok()).collect();
            if v.len() == 4 {
                let (lo, hi) = (v[1].min(v[3]), v[1].max(v[3]));
                if hi > lo {
                    top = top.max(hi);
                    bottom = bottom.min(lo);
                }
            }
        }
    }
    (top > bottom).then(|| (top - bottom) * fm_d)
}

/// The base font a tag names. A tag the page and its forms use for
/// different fonts is told apart by the item's style.
fn pick_base_name<'a>(names: &'a [String], item: &TextItem) -> Option<&'a str> {
    let score = |n: &String| {
        let n = normalize_font_name(n);
        (BOLD_RE.is_match(&n) == item.is_bold) as u8
            + (ITALIC_RE.is_match(&n) == item.is_italic) as u8
    };
    let mut best: Option<&'a String> = None;
    for n in names {
        if best.is_none_or(|b| score(n) > score(b)) {
            best = Some(n);
        }
    }
    best.map(|s| s.as_str())
}

/// The item's font by its base name, where the reader names it by its tag.
fn base_name<'a>(item: &'a TextItem, base: Option<&'a HashMap<String, Vec<String>>>) -> &'a str {
    base.filter(|_| item.font == item.font_tag)
        .and_then(|b| b.get(&item.font_tag))
        .and_then(|names| pick_base_name(names, item))
        .unwrap_or(&item.font)
}

/// `float(f"{x:.6g}")`
fn six_digits(x: f64) -> f64 {
    format!("{x:.5e}").parse().unwrap_or(x)
}

/// One page's spans; `type3` its Type 3 fonts' heights by tag.
pub fn page_input(
    page: &PageItems,
    type3: Option<&HashMap<String, f64>>,
    base: Option<&HashMap<String, Vec<String>>>,
    spaces: Option<&HashMap<String, f64>>,
    inks: Option<&HashMap<String, Arc<HashMap<char, f64>>>>,
    options: SpanOptions,
) -> PageInput {
    let b = page.page_box;
    let view = [b.x0 as f64, b.y0 as f64, b.x1 as f64, b.y1 as f64];
    let turned;
    let page = if page.frame_rotation != farser::PageRotation::Upright {
        let mut copy = page.clone();
        copy.unturn();
        turned = copy;
        &turned
    } else {
        page
    };
    let joined = join(&page.items, view, type3, base, spaces, inks, options);
    let spans = joined
        .into_iter()
        .filter_map(|j| emit(j, options))
        .collect();
    PageInput {
        viewport: Some(view.map(Num)),
        rot: page.rotate as i64,
        spans,
    }
}

// -------------------------------------------------------------------------
// Joining (`coarse_read._join`)
// -------------------------------------------------------------------------

struct Joined<'a> {
    text: String,
    item: &'a TextItem,
    /// The font name as PDFium has it (Type 3 fonts have none).
    font: &'a str,
    fs: f64,
    left: f64,
    right: f64,
    top: f64,
    bottom: f64,
    /// A no-height filler space, or a rotated span (which carries its skew).
    skew: f64,
}

/// Unicode WhiteSpace + LineTerminator, as `_is_whitespace` has it.
fn is_ws(c: char) -> bool {
    matches!(
        c as u32,
        0x9 | 0xA | 0xB | 0xC | 0xD | 0x20 | 0xA0 | 0x1680 | 0x2000
            ..=0x200A | 0x2028 | 0x2029 | 0x202F | 0x205F | 0x3000 | 0xFEFF
    )
}

/// The coarse read's em: the rendered size, in 1/4096 pt.
fn em_of(item: &TextItem) -> f64 {
    let size = match rotation_class(item.rotation) {
        _ if is_vertical_run(item) => item.width,
        0 | 180 => item.height,
        90 | 270 => item.width,
        _ => item.font_size.abs(),
    };
    let size = if size > 0.0 {
        size
    } else {
        item.font_size.abs()
    };
    (size as f64 * 4096.0).round() / 4096.0
}

/// A vertical-writing run (WMode 1): upright glyphs stacked down a column.
fn is_vertical_run(item: &TextItem) -> bool {
    // The reader gives a vertical run the em as its width and the advance
    // as its height; a horizontal one the other way round. Without a flag,
    // a column of more than one glyph that is taller than it is wide and no
    // wider than an em says so.
    item.rotation == 0.0
        && item.text.chars().filter(|c| !is_ws(*c)).count() > 1
        && item.height > item.width * 1.5
        && (item.width - item.font_size.abs()).abs() <= 0.05 * item.font_size.abs().max(1.0)
}

/// `_off_page`, as the coarse read has it: the origin against the view's
/// raw x1/y1 as width and height.
fn off_page(x: f64, y: f64, view: [f64; 4]) -> bool {
    let ox = x - view[0];
    let oy = y - view[1];
    ox < 0.0 || ox > view[2] || oy < 0.0 || oy > view[3]
}

/// The cardinal class of a baseline angle: 0, 90, 180, 270, or -1 oblique.
fn rotation_class(degrees: f32) -> i32 {
    let d = (degrees as f64).rem_euclid(360.0);
    let near = |t: f64| (d - t).abs() < 0.06 || (d - t - 360.0).abs() < 0.06;
    if near(0.0) {
        0
    } else if near(90.0) {
        90
    } else if near(180.0) {
        180
    } else if near(270.0) {
        270
    } else {
        -1
    }
}

/// `_compute_skew` from the baseline angle: `(b/a)² + (c/d)²` of a pure
/// rotation, infinite at a cardinal quarter turn.
fn skew_of(degrees: f32) -> f64 {
    match rotation_class(degrees) {
        0 | 180 => 0.0,
        90 | 270 => f64::INFINITY,
        _ => {
            let t = (degrees as f64).to_radians();
            let (s, c) = t.sin_cos();
            let q = s / c;
            2.0 * q * q
        }
    }
}

fn join<'a>(
    items: &'a [TextItem],
    view: [f64; 4],
    type3: Option<&HashMap<String, f64>>,
    base: Option<&'a HashMap<String, Vec<String>>>,
    spaces: Option<&HashMap<String, f64>>,
    inks: Option<&HashMap<String, Arc<HashMap<char, f64>>>>,
    options: SpanOptions,
) -> Vec<Joined<'a>> {
    let mut out: Vec<Joined<'a>> = Vec::new();
    // index into `out` of the span items may still join
    let mut current: Option<usize> = None;
    let mut spaced = false;
    for item in items {
        let text = item.text.as_str();
        let trimmed_start = text.trim_start_matches(is_ws);
        let body = trimmed_start.trim_end_matches(is_ws);
        if body.is_empty() {
            spaced = spaced || !text.is_empty();
            continue;
        }
        let lead = text.len() - trimmed_start.len();
        let trail = trimmed_start.len() - body.len();
        // An identity-matrix Type 3 run (PDFium's size under 1.5): its
        // size is its font's glyph-box union, its name empty
        let t3 = type3
            .filter(|_| item.font == item.font_tag && item.height.abs() < 1.5)
            .and_then(|t| t.get(&item.font_tag));
        let font: &str = if t3.is_some() {
            ""
        } else {
            base_name(item, base)
        };
        let em = match t3 {
            Some(h) => six_digits(h * item.height.abs() as f64),
            None => em_of(item),
        };
        let (x, y) = (item.x as f64, item.y as f64);
        let rot = rotation_class(item.rotation);
        let vertical = is_vertical_run(item);
        if rot == 0 && !vertical {
            if off_page(x, y, view) {
                continue;
            }
        } else if off_page_box(item, view) {
            continue;
        }
        if rot != 0 || vertical {
            let (left, right, top, bottom) = if vertical {
                (x, x + em, y + item.height as f64, y)
            } else {
                rotated_box(item)
            };
            out.push(Joined {
                text: body.to_string(),
                item,
                font,
                fs: em,
                left,
                right,
                top,
                bottom,
                skew: skew_of(item.rotation),
            });
            current = None;
            spaced = false;
            continue;
        }
        // The glyphs' advance cells, the whitespace at either end left out
        let (left, right) = visible_extent(
            item,
            text,
            lead,
            trail,
            em,
            spaces
                .and_then(|m| m.get(&item.font))
                .copied()
                .unwrap_or(SPACE_EM),
        );
        // the last glyph's loose box reaches to its ink
        let right = right
            + body
                .chars()
                .next_back()
                .and_then(|c| inks.and_then(|m| m.get(&item.font)).and_then(|m| m.get(&c)))
                .map_or(0.0, |over| over * em);
        spaced = spaced || lead > 0;
        if let Some(ci) = current {
            let cur = &out[ci];
            let height = cur.fs;
            let gap = left - cur.right;
            let rise = (y - cur.bottom).abs();
            // PDFium makes a space of a word gap between two objects, and
            // the coarse read takes it as whitespace between them.
            let spaced_here = spaced || (gap > options.implied_space_em * height && rise <= height);
            let same_font = cur.item.font == item.font && cur.font == font;
            if same_font
                && (em - height).abs() <= 1e-6
                && gap >= NEGATIVE_SPACE_FACTOR * height
                && if spaced_here {
                    rise <= height && gap <= SPACE_IN_FLOW_MAX_FACTOR * height
                } else {
                    rise <= 0.1 * height && gap <= TRACKING_SPACE_FACTOR * height
                }
            {
                let cur = &mut out[ci];
                if spaced_here && gap > NON_SPACE_GAP_FACTOR * height {
                    cur.text.push(' ');
                }
                cur.text.push_str(body);
                cur.right = cur.right.max(right);
                spaced = trail > 0;
                continue;
            }
            if rise <= height && gap > TRACKING_SPACE_FACTOR * height {
                let (fs, cright, cbottom) = (cur.fs, cur.right, cur.bottom);
                let (citem, cfont) = (cur.item, cur.font);
                out.push(Joined {
                    text: " ".to_string(),
                    item: citem,
                    font: cfont,
                    fs,
                    left: cright,
                    right: left,
                    top: cbottom,
                    bottom: cbottom,
                    skew: 0.0,
                });
            }
        }
        out.push(Joined {
            text: body.to_string(),
            item,
            font,
            fs: em,
            left,
            right: right.max(left),
            top: y + em,
            bottom: y,
            skew: 0.0,
        });
        current = Some(out.len() - 1);
        spaced = trail > 0;
    }
    out
}

/// An upright item's extent along the baseline without the whitespace it
/// starts and ends with. The reader's painted width leaves it out of a run
/// it measured; of an estimated one, and of one [`read_doc_input`] marks as
/// such, it is taken off here, each whitespace char at the font's space
/// advance (`space_em`, a quarter em when the font does not say). (Tabs
/// count too: some producers' ToUnicode maps the space glyph to U+0009.)
fn visible_extent(item: &TextItem, text: &str, lead: usize, trail: usize, em: f64, space_em: f64) -> (f64, f64) {
    let x = item.x as f64;
    let w = item.width as f64;
    if item.advance_known || (lead == 0 && trail == 0) {
        return (x, x + w);
    }
    let spaces = |s: &str| s.chars().count() as f64;
    let lead_n = spaces(&text[..lead]);
    let trail_n = spaces(&text[text.len() - trail..]);
    if lead_n + trail_n == 0.0 {
        return (x, x + w);
    }
    let visible_n = text.chars().count() as f64 - (text[..lead].chars().count() + text[text.len() - trail..].chars().count()) as f64;
    // never leave the visible glyphs less than a fifth of an em each
    let space = (space_em * em).min((w - 0.2 * em * visible_n).max(0.0) / (lead_n + trail_n));
    let left = x + lead_n * space;
    let right = (x + w - trail_n * space).max(left);
    (left, right)
}

const SPACE_EM: f64 = 0.25;

/// A rotated item's axis-aligned box, as PDFium bounds its object: by the
/// glyphs' ink across the baseline, not the em. The reader's box for a
/// quarter turn spans the em from the baseline up; PDFium's runs from the
/// lowest descender to the tallest glyph, estimated here from the text (cap
/// or ascender 0.7 em, x-height 0.5; descender 0.2 em).
fn rotated_box(item: &TextItem) -> (f64, f64, f64, f64) {
    let (x, y, w, h) = (item.x as f64, item.y as f64, item.width as f64, item.height as f64);
    let rot = rotation_class(item.rotation);
    if rot != 90 && rot != 270 {
        return (x, x + w, y + h, y);
    }
    let em = w;
    let tall = item.text.chars().any(|c| {
        c.is_uppercase() || c.is_ascii_digit() || "bdfhiklt()[]{}|/!?'\"&%#@$".contains(c) || !c.is_ascii()
    });
    let deep = item.text.chars().any(|c| "gjpqy()[]{}|,;@$Q".contains(c));
    let up = if tall { 0.7 } else { 0.5 } * em;
    let down = if deep { 0.2 } else { 0.0 } * em;
    if rot == 90 {
        // baseline at the box's right edge, glyphs up toward -x
        let base = x + w;
        (base - up, base + down, y + h, y)
    } else {
        // baseline at the left edge, glyphs up toward +x
        (x - down, x + up, y + h, y)
    }
}

fn off_page_box(item: &TextItem, view: [f64; 4]) -> bool {
    // The origin of a rotated run: test the box's own corner nearest it.
    let (x, y, w, h) = (item.x as f64, item.y as f64, item.width as f64, item.height as f64);
    let (l, r, t, b) = (x, x + w, y + h, y);
    let (ox, oy) = match rotation_class(item.rotation) {
        90 => (r, b),
        180 => (r, t),
        270 => (l, t),
        _ => (l, b),
    };
    off_page(ox, oy, view)
}

// -------------------------------------------------------------------------
// Emission (`pipeline._page_spans`, `Span.__init__`)
// -------------------------------------------------------------------------

static NORMALIZED_UNICODES: Lazy<HashMap<char, String>> = Lazy::new(|| {
    let table: HashMap<String, String> =
        serde_json::from_str(include_str!("../data/normalized_unicodes.json")).expect("table");
    table
        .into_iter()
        .filter_map(|(k, v)| {
            let mut cs = k.chars();
            let c = cs.next()?;
            cs.next().is_none().then_some((c, v))
        })
        .collect()
});

static BOLD_RE: Lazy<Regex> = Lazy::new(|| Regex::new(r"(?i-u)(bold|timesb)").unwrap());
static ITALIC_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"(?i-u)(ital|it\z|i[1-9][0-9]*\z|obliq)").unwrap());
static SUBSET_RE: Lazy<Regex> = Lazy::new(|| Regex::new(r"^[A-Z]{6}\+").unwrap());

/// `Span.__init__`'s font name: the subset prefix off, the Times aliases on.
pub fn normalize_font_name(raw: &str) -> String {
    let name = if SUBSET_RE.is_match(raw) {
        &raw[7..]
    } else {
        raw
    };
    match name.to_ascii_lowercase().as_str() {
        "timesnewroman" | "times-new-roman" | "timesroman" | "times-roman" | "timesnew"
        | "times-new" => "Times".to_string(),
        _ => name.to_string(),
    }
}

/// The per-glyph table, then `_DROP_CHARS`.
fn normalize_text(text: &str) -> String {
    let table = &*NORMALIZED_UNICODES;
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        let mapped: &str;
        let buf;
        if let Some(v) = table.get(&c) {
            mapped = v.as_str();
        } else {
            buf = c.to_string();
            mapped = buf.as_str();
        }
        for m in mapped.chars() {
            match m {
                '\u{FFFE}' => {}
                '\t' | '\n' | '\r' => out.push(' '),
                '\u{00AD}' => out.push('-'),
                _ => out.push(m),
            }
        }
    }
    out
}

fn emit(j: Joined<'_>, options: SpanOptions) -> Option<SpanInput> {
    let text = normalize_text(&j.text);
    if text.is_empty() {
        return None;
    }
    let font_name = normalize_font_name(j.font);
    let bold = (options.reader_bold && j.item.is_bold) || BOLD_RE.is_match(&font_name);
    let italic = ITALIC_RE.is_match(&font_name);
    Some(SpanInput {
        bbox: [Num(j.left), Num(j.right), Num(j.top), Num(j.bottom)],
        text,
        font_name,
        font_size: Num(j.fs),
        bold,
        italic,
        skew: Num(j.skew),
        font_family: String::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use farser::lopdf::{dictionary, Document, Object, Stream};

    /// One page showing `codes` of a font whose code n is `letters[n - 1]`.
    fn pdf(letters: &str, codes: &[u8]) -> Vec<u8> {
        let shown: String = codes.iter().map(|c| format!("{c:02X}")).collect();
        page(letters, &format!("BT /F1 20 Tf 50 100 Td <{shown}> Tj ET"))
    }

    /// One page with `content`. Its fonts F1 (Arial), F2 (Times-Roman) and
    /// F3 (a subset of Arial) have code n as `letters[n - 1]`, every glyph
    /// 0.6 em wide. Its form Fm1 shows code 6 after five glyphs of the page's
    /// line, in a font the form calls F1 too: Times-Roman.
    fn page(letters: &str, content: &str) -> Vec<u8> {
        let mut doc = Document::with_version("1.5");
        let map: String = letters
            .chars()
            .enumerate()
            .map(|(i, c)| format!("<{:02X}> <{:04X}>\n", i + 1, c as u32))
            .collect();
        let cmap = format!(
            "/CIDInit /ProcSet findresource begin 12 dict begin begincmap\n\
             1 begincodespacerange <00> <FF> endcodespacerange\n\
             {} beginbfchar\n{map}endbfchar\nendcmap end end",
            letters.chars().count()
        );
        let to_unicode = doc.add_object(Stream::new(dictionary! {}, cmap.into_bytes()));
        let [arial, times, subset] = ["Arial", "Times-Roman", "ABCDEF+Arial"].map(|name| {
            doc.add_object(dictionary! {
                "Type" => "Font", "Subtype" => "TrueType", "BaseFont" => name,
                "FirstChar" => 1, "LastChar" => letters.chars().count() as i64,
                "Widths" => vec![Object::Integer(600); letters.chars().count()],
                "ToUnicode" => to_unicode,
            })
        });
        let contents = doc.add_object(Stream::new(dictionary! {}, content.as_bytes().to_vec()));
        let form = doc.add_object(Stream::new(
            dictionary! {
                "Type" => "XObject", "Subtype" => "Form",
                "BBox" => vec![0.into(), 0.into(), 300.into(), 200.into()],
                "Resources" => dictionary! { "Font" => dictionary! { "F1" => times } },
            },
            b"BT /F1 20 Tf 110 100 Td <06> Tj ET".to_vec(),
        ));
        let pages = doc.new_object_id();
        let page = doc.add_object(dictionary! {
            "Type" => "Page", "Parent" => pages, "Contents" => contents,
            "MediaBox" => vec![0.into(), 0.into(), 300.into(), 200.into()],
            "Resources" => dictionary! {
                "Font" => dictionary! { "F1" => arial, "F2" => times, "F3" => subset },
                "XObject" => dictionary! { "Fm1" => form },
            },
        });
        doc.objects.insert(
            pages,
            dictionary! { "Type" => "Pages", "Kids" => vec![page.into()], "Count" => 1 }.into(),
        );
        let catalog = doc.add_object(dictionary! { "Type" => "Catalog", "Pages" => pages });
        doc.trailer.set("Root", catalog);
        let mut bytes = Vec::new();
        doc.save_to(&mut bytes).unwrap();
        bytes
    }

    fn texts(pdf: &[u8]) -> Vec<String> {
        let input = read_doc_input(pdf, "a.pdf", crate::READ, SpanOptions::default()).unwrap();
        input.pages[0]
            .spans
            .iter()
            .map(|span| span.text.clone())
            .collect()
    }

    #[test]
    fn right_to_left_text_is_in_reading_order() {
        // Painted from the left, as a PDF has it: the word's last letter first.
        assert_eq!(texts(&pdf("مرحبا", &[5, 4, 3, 2, 1])), ["مرحبا"]);
        assert_eq!(texts(&pdf("olleh", &[1, 2, 3, 4, 5])), ["olleh"]);
    }

    fn spans(pdf: &[u8]) -> Vec<SpanInput> {
        let input = read_doc_input(pdf, "a.pdf", crate::READ, SpanOptions::default()).unwrap();
        input.pages.into_iter().next().unwrap().spans
    }

    #[test]
    fn a_right_to_left_line_has_the_font_of_most_of_its_letters() {
        // A digit in another font at either end of the line, painted first or
        // last, or in a form that calls its own font by the page font's tag.
        for content in [
            "BT /F2 20 Tf 50 100 Td <06> Tj /F1 20 Tf <0504030201> Tj ET",
            "BT /F1 20 Tf 50 100 Td <0504030201> Tj /F2 20 Tf <06> Tj ET",
            "/Fm1 Do BT /F1 20 Tf 50 100 Td <0504030201> Tj ET",
        ] {
            let spans = spans(&page("مرحبا1", content));
            assert_eq!(spans.len(), 1, "{content}");
            assert_eq!(spans[0].font_name, "Arial", "{content}");
        }
        // Three digits in Times, four letters in two subsets of one face.
        let subsets = "BT /F2 20 Tf 50 100 Td <060606> Tj /F1 20 Tf <0403> Tj /F3 20 Tf <0201> Tj ET";
        let spans = spans(&page("مرحبا1", subsets));
        assert_eq!(spans.len(), 1);
        assert_eq!(spans[0].font_name, "Arial");
    }

    #[test]
    fn a_right_to_left_pages_line_has_the_font_of_its_own_letters() {
        // Beside an Arabic word: a big number over a small caption, text
        // over other text half a point lower, and a turned label crossed by
        // a number.
        for (content, fonts) in [
            (
                "BT /F2 40 Tf 50 100 Td <0606> Tj ET BT /F1 8 Tf 50 86 Td <0102030405> Tj ET",
                [("11", "Times"), ("مرحبا", "Arial")],
            ),
            (
                "BT /F2 20 Tf 3 Tr 50 100.5 Td <060606> Tj ET BT /F1 20 Tf 0 Tr 50 100 Td <0505> Tj ET",
                [("111", "Times"), ("اا", "Arial")],
            ),
            (
                "BT /F1 10 Tf 0 1 -1 0 75 100 Tm <050505> Tj ET BT /F2 10 Tf 50 95 Td <060606060606> Tj ET",
                [("ااا", "Arial"), ("111111", "Times")],
            ),
        ] {
            let word = "BT /F1 20 Tf 200 150 Td <0504030201> Tj ET ";
            let spans = spans(&page("مرحبا1", &format!("{word}{content}")));
            for (text, font) in fonts {
                assert!(
                    spans.iter().any(|s| s.text == text && s.font_name == font),
                    "{text} in {font}: {content}"
                );
            }
        }
    }

    #[test]
    fn a_run_has_no_room_for_the_spaces_at_its_ends() {
        // Two letters of 12 pt between two of code 32: a space of 12 pt with
        // 30 pt of word spacing.
        let letters = "abcdefghijklmnopqrstuvwxyz01234 ";
        let spans = spans(&page(letters, "BT /F1 20 Tf 30 Tw 50 100 Td <20010220> Tj ET"));
        assert_eq!(spans[0].text, "ab");
        let [left, right] = [spans[0].bbox[0].0, spans[0].bbox[1].0];
        assert!((left - 92.0).abs() < 0.01 && (right - 116.0).abs() < 0.01, "{left} {right}");

        // A right-to-left page's lines are merged by their advances, and end
        // at their painted glyphs all the same: the spaces stay out, and the
        // offset after the last string moves nothing.
        let letters = "مرحباabcdefghijklmnopqrstuvwxyz ";
        for shown in ["<20050403020120> Tj", "[<200504030201> 1500] TJ", "[<200504030201> -400] TJ"] {
            let line = self::spans(&page(letters, &format!("BT /F1 20 Tf 50 100 Td {shown} ET")));
            assert_eq!(line[0].text, "مرحبا");
            let [left, right] = [line[0].bbox[0].0, line[0].bbox[1].0];
            assert!((left - 62.0).abs() < 0.01 && (right - 122.0).abs() < 0.01, "{shown}: {left} {right}");
        }
    }

    #[test]
    fn a_word_after_an_actual_text_that_ends_in_a_space_stands_apart() {
        let letters = "abcdefghijklmnopqrstuvwxyz01234 ";
        let content = "BT /F1 20 Tf 50 100 Td /Span <</ActualText (ab )>> BDC <010220> Tj EMC <0304> Tj ET";
        assert_eq!(texts(&page(letters, content)), ["ab cd"]);
    }
}
