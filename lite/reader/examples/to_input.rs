//! Read a PDF and write the outline algorithm's input: `OUT_DIR/input.json`.
//!
//!     cargo run --release --example to_input -- [--reader-bold] [--lean] FILE.pdf OUT_DIR
//!
//! Prints one timing line: read, adapt, write. `RAYON_NUM_THREADS` sets the
//! reader's thread count.

use lite_reader::spans::{doc_input, load_document, DocFonts, SpanOptions};
use lite_reader::{read_loaded_pages, ReadOptions};
use std::time::Instant;

fn main() {
    let mut options = SpanOptions::default();
    let mut read = ReadOptions {
        include_invisible: true,
        ..ReadOptions::default()
    };
    let mut rest = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--reader-bold" => options.reader_bold = true,
            "--lean" => read.lean = true,
            "--visible-only" => read.include_invisible = false,
            "--space-em" => {
                options.implied_space_em = args
                    .next()
                    .and_then(|v| v.parse().ok())
                    .expect("--space-em X")
            }
            _ => rest.push(arg),
        }
    }
    let [file, out_dir] = <[String; 2]>::try_from(rest)
        .expect("usage: to_input [--reader-bold] [--lean] [--space-em X] FILE.pdf OUT_DIR");
    let bytes = std::fs::read(&file).expect("read the PDF");
    let t0 = Instant::now();
    let fail = |e: lite_reader::Error| -> ! {
        eprintln!("{file}: {e}");
        std::process::exit(1)
    };
    let loaded = load_document(&bytes).unwrap_or_else(|e| fail(e));
    let pages = read_loaded_pages(&loaded, read).unwrap_or_else(|e| fail(e));
    let t1 = Instant::now();
    let name = std::path::Path::new(&file)
        .file_name()
        .unwrap()
        .to_string_lossy()
        .into_owned();
    let fonts = DocFonts::from_doc(&loaded);
    let t_fonts = Instant::now();
    let doc = doc_input(&name, &pages, &fonts, options);
    let t2 = Instant::now();
    let json = serde_json::to_string(&doc).unwrap();
    std::fs::create_dir_all(&out_dir).expect("make OUT_DIR");
    std::fs::write(format!("{out_dir}/input.json"), json).expect("write input.json");
    let t3 = Instant::now();
    let spans: usize = doc.pages.iter().map(|p| p.spans.len()).sum();
    let ms = |a: Instant, b: Instant| (b - a).as_secs_f64() * 1e3;
    println!(
        "{name}: {} pages, {spans} spans, read {:.1} ms ({} threads), adapt {:.1} ms (fonts {:.1}, pages {:.1}), json {:.1} ms",
        doc.pages.len(),
        ms(t0, t1),
        rayon::current_num_threads(),
        ms(t1, t2),
        ms(t1, t_fonts),
        ms(t_fonts, t2),
        ms(t2, t3)
    );
}
