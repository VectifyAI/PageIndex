# Vendored code

`lite/reader` is a trimmed copy of the text extractor of **pdf-inspector**,
MIT-licensed, by Firecrawl (`LICENSE`, kept verbatim). The copy comes from
VectifyAI's fork:

- repository: https://github.com/VectifyAI/pdf-inspector-pageindex
- branch `main`, commit `0863835` ("Merge pull request #1 from
  VectifyAI/fix/glyphs-named-by-their-own-character"), crate version 1.27.2

Two small pieces come from **Farser** (the same engine, later), commit
`2b4f0f5`: the `lean` switch, described below.

## What was kept

Everything the positioned-text path needs, unchanged except where noted
below:

- `src/extractor/`: `content_stream`, `content_decode`, `fonts`, `type1`,
  `base14`, `geometry`, `page_box`, `display_frame`, `scripts`, `word_gaps`,
  `xobjects`, `clip_boundaries`, `text_paint`, `underline`, `links`, and
  `mod.rs` with the public `extract_text_with_positions*` functions.
- `tounicode.rs`, `glyph_names.rs`, `adobe_korea1.rs`, `mac_glyph_order.rs`,
  `bidi.rs`, `bidi_mirroring.rs`, `text_utils.rs`, `types.rs`.
- Document loading from upstream `lib.rs`: header search, `%PDF` validation,
  lopdf with its bounded decompression, decryption with the empty password,
  container repair (`xref_repair.rs`, missing `%%EOF`, a wrong `startxref`),
  `overlong_numerals.rs`, `form_bbox_repair.rs`, and `PdfError`.
- `external/bcmaps/`, embedded by `tounicode.rs`.
- Tests that cover kept code: the inline unit tests, and the position-API
  subset of `tests/integration_tests.rs`, `tests/horizontal_scale.rs` and
  `tests/symbol_rewrite_evidence.rs`. Only the fixtures they read are in
  `tests/fixtures/`.

## What was dropped

- The scan/type detector (`detector*`), markdown (`markdown/`), tables
  (`tables/`), math/LaTeX (`math/`, `extractor/math_glyphs.rs`), OCR and
  vision (`vision/`), `text_quality.rs`, `process_mode.rs`, the structure
  tree (`structure_tree.rs`), Python bindings (`python.rs`, `napi/`, `wasm/`,
  `pdf_inspector.pyi`), the binaries (`src/bin/`), the region and table APIs
  of `lib.rs`, the whole `process_pdf*` pipeline.
- From the extractor: `layout.rs` (line grouping, columns, folio filtering),
  `reading_order.rs`, `page_parts.rs` (page-item serialization),
  the folio-context and document-analysis extraction entry points, the
  page-box region helpers (`extract_page_text_items_in_page_box*`), and
  `suppress_table_underlines`.
- Small helpers only dropped code called (`text_utils::sort_line_items` and
  friends, `serialize_for_rendering`, `font_file_follows_mac_order`,
  `DisplayPage`).
- Features `python`, `vision`, `model-cache`, `model-download`, `ocr-oar`,
  `render-pdfium`, `ocr`, their dependencies (pyo3, pdfium, ort, oar-ocr,
  image, ureq, dirs, fs2, sha2, windows-sys) and the wasm32 target section.
  `env_logger` (binaries only) and `tempfile` (dropped tests only).
- Every test, in `src/` or `tests/`, that exercised dropped code, and the
  test helpers only those used.

## What was changed

- `src/struct_names.rs`: `fix_bare_struct_names` and its byte helpers and
  test, moved out of `structure_tree.rs` (the loader calls it).
- `TextExtractionOptions` (content_stream.rs) gains two switches:
  - `lean` (from Farser): `FontStyleCache::lean` skips the embedded font
    programs when reading style, so style comes from the descriptor and
    the name only; and link annotations are not read. Off by default.
  - `paint_order` (new): return the page's runs before the closing
    `merge_text_items_with_clips` / `merge_subscript_items`, i.e. as
    painted, not grouped into lines. Off by default.
- `extractor/mod.rs`: the per-page half of
  `extract_positioned_text_impl_keeping_skipped` (parallel interpretation,
  clip to the visible page box, `fix_letterspaced_items`) is split out as
  `extract_pages` / `finish_page`, which `read_pages` calls; the document
  function now loops over its results. Behaviour is the same, except that
  `suppress_table_underlines` is gone, so `is_underline` is no longer
  cleared on ruled table cells.
- `lib.rs` is new: the module list, the vendored loader, and the
  `read_pages` API (`PageItems`, `ReadOptions`, `read_pages`,
  `read_pages_from_path`, `read_pages_with`, `read_loaded_pages`).
- A few `#[allow(dead_code)]` / `#[cfg(test)]` on kept items only tests or
  dropped code use; the doc example renamed to `lite_reader`.
- `extractor/content_stream.rs` and `extractor/xobjects.rs`: a TJ item's box
  ends at its last painted glyph, not after the kerning that follows it
  (`[(IN)562]TJ` was 1.8 pt wide, now 6.3 pt as PDFium has it), so the
  outline's spans end where PDFium's do.
- New: `src/spans.rs`, the adapter from items to the outline algorithm's
  span input (`read_doc_input`, `doc_input`, `DocFonts`); pages and their
  font facts are adapted in parallel, with identical output.
- New: `examples/dump_items.rs`, `examples/to_input.rs`, `tests/read_pages.rs`,
  `data/normalized_unicodes.json` (copied from the Python reader), this file.

## Resyncing with upstream

1. Clone upstream at the new commit and diff it against `0863835` for the
   kept paths only:
   `git diff 0863835 NEW -- src/extractor src/tounicode.rs src/glyph_names.rs
   src/adobe_korea1.rs src/mac_glyph_order.rs src/bidi.rs src/bidi_mirroring.rs
   src/text_utils.rs src/types.rs src/xref_repair.rs src/form_bbox_repair.rs
   src/overlong_numerals.rs external/bcmaps`, plus the loader section of
   `src/lib.rs` (`load_document_from_path` through `contains_recent_eof_marker`,
   and `PdfError` through `validate_pdf_file`) and `fix_bare_struct_names` in
   `src/structure_tree.rs`.
2. Apply that diff here (`git apply --3way` or by hand). Hunks in dropped
   files or dropped functions are skipped; the local changes listed above
   are the expected conflicts (`TextExtractionOptions`, `FontStyleCache`,
   `extract_positioned_text_impl_keeping_skipped`).
3. If the extractor starts to call a module that was dropped, bring that
   module over too and note it here.
4. `cargo test --release --manifest-path lite/reader/Cargo.toml`, then
   update the commit at the top of this file.
