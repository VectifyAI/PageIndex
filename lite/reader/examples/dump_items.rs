//! Read a PDF with `lite_reader::read_pages` and report per-page item counts
//! and timing; with `--json OUT`, write every page's items as JSON.
//!
//!     cargo run --release --example dump_items -- [--lean] [--merge] [--repeat N] \
//!         [--json OUT] FILE.pdf
//!
//! Set `RAYON_NUM_THREADS=1` to read the pages on one thread.

use lite_reader::{read_pages_with, PageItems, ReadOptions};
use serde_json::{json, Value};
use std::time::Instant;

fn page_json(page: &PageItems) -> Value {
    let b = page.page_box;
    json!({
        "page": page.page,
        "page_box": [b.x0, b.y0, b.x1, b.y1],
        "page_box_declared": page.page_box_declared,
        "rotate": page.rotate,
        "frame_rotation": format!("{:?}", page.frame_rotation),
        "items": page.items.iter().map(|it| json!({
            "text": it.text,
            "x": it.x,
            "y": it.y,
            "width": it.width,
            "height": it.height,
            "rotation": it.rotation,
            "font": it.font,
            "font_tag": it.font_tag,
            "font_size": it.font_size,
            "is_bold": it.is_bold,
            "is_italic": it.is_italic,
            "font_weight": it.font_weight,
            "bold_source": it.bold_source.map(|s| format!("{s:?}")),
            "fixed_pitch": it.fixed_pitch,
            "fill_color": it.fill_color,
            "stroke_color": it.stroke_color,
            "render_mode": it.render_mode,
            "is_underline": it.is_underline,
            "is_strikeout": it.is_strikeout,
            "advance_known": it.advance_known,
            "baseline_shift": it.baseline_shift,
            "mcid": it.mcid,
            "legacy_symbol_rewrite": it.legacy_symbol_rewrite,
        })).collect::<Vec<_>>(),
    })
}

fn main() {
    let mut args = std::env::args().skip(1);
    let mut options = ReadOptions::default();
    let mut json_out: Option<String> = None;
    let mut repeat = 1usize;
    let mut quiet = false;
    let mut file: Option<String> = None;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--lean" => options.lean = true,
            "--merge" => options.merge_lines = true,
            "--quiet" => quiet = true,
            "--json" => json_out = Some(args.next().expect("--json needs a path")),
            "--repeat" => {
                repeat = args
                    .next()
                    .and_then(|n| n.parse().ok())
                    .expect("--repeat N")
            }
            _ => file = Some(arg),
        }
    }
    let file = file.expect(
        "usage: dump_items [--lean] [--merge] [--repeat N] [--quiet] [--json OUT] FILE.pdf",
    );
    let started = Instant::now();
    let bytes = std::fs::read(&file).expect("read the PDF");
    let read_ms = started.elapsed().as_secs_f64() * 1e3;

    let mut best = f64::INFINITY;
    let mut pages = Vec::new();
    for _ in 0..repeat {
        let t = Instant::now();
        pages = match read_pages_with(&bytes, options) {
            Ok(pages) => pages,
            Err(error) => {
                eprintln!("{file}: {error}");
                std::process::exit(1);
            }
        };
        best = best.min(t.elapsed().as_secs_f64() * 1e3);
    }
    let items: usize = pages.iter().map(|p| p.items.len()).sum();
    if !quiet {
        for page in &pages {
            println!("page {:4}: {:6} items", page.page, page.items.len());
        }
    }
    println!(
        "{file}: {} pages, {items} items, file read {read_ms:.1} ms, read_pages best of {repeat} \
         {best:.1} ms ({} threads, lean={}, merge={})",
        pages.len(),
        rayon::current_num_threads(),
        options.lean,
        options.merge_lines,
    );
    if let Some(out) = json_out {
        let doc = json!({
            "doc_name": std::path::Path::new(&file).file_name().map(|n| n.to_string_lossy()),
            "pages": pages.iter().map(page_json).collect::<Vec<_>>(),
        });
        std::fs::write(&out, serde_json::to_string(&doc).unwrap()).expect("write the JSON");
        println!("wrote {out}");
    }
}
