//! Writes this crate's checkpoints for one dumped document, to compare with
//! the Python ones: `lite-parity DIR` reads DIR/input.json and writes
//! DIR/rust/<checkpoint>.json for every checkpoint the port has reached.

use std::{env, fs, io::BufWriter, path::Path, time::Instant};

use pageindex_lite::{driver, input::DocInput, snapshot};

/// Writes `rust/NAME` only where Python wrote NAME (a `--light` dump has
/// input and outline only).
fn write(dir: &Path, name: &str, v: &serde_json::Value) {
    if !dir.join(name).exists() {
        return;
    }
    let path = dir.join("rust").join(name);
    let f = fs::File::create(&path).expect("create checkpoint");
    serde_json::to_writer(BufWriter::new(f), v).expect("write checkpoint");
}

fn main() {
    let dir = env::args().nth(1).expect("usage: lite-parity DIR");
    let dir = Path::new(&dir);
    let text = fs::read_to_string(dir.join("input.json")).expect("read input.json");
    let doc = DocInput::from_json(&text).expect("parse input.json");
    let out = dir.join("rust");
    fs::create_dir_all(&out).expect("create rust/");
    // `LITE_THREADS`: thread count for the per-page steps (1 sequential).
    let threads = driver::Threads::from_env();
    let t0 = Instant::now();
    let (mut pages, ds) = driver::layout_with(&doc, threads);
    let t1 = Instant::now();
    write(dir, "layout.json", &snapshot::snapshot_pages(&pages, Some(&ds), false));
    let t2 = Instant::now();
    driver::cluster_all(&mut pages, &ds, threads);
    let t3 = Instant::now();
    write(dir, "blocks.json", &snapshot::snapshot_pages(&pages, None, true));
    let tw = Instant::now();
    pageindex_lite::driver::warm_tables();
    let t4 = Instant::now();
    let mut state = driver::classify_with(pages, ds, threads);
    let t5 = Instant::now();
    write(dir, "classified.json", &snapshot::snapshot_pages(&state.primary_slot, None, false));
    let t6 = Instant::now();
    let mut arena = Vec::new();
    let (title, openers) = driver::pre_assembly(&mut state, &mut arena);
    let t7 = Instant::now();
    write(dir, "pre_assembly.json", &snapshot::snapshot_pages(&state.primary_slot, None, false));
    let t8 = Instant::now();
    let result = driver::assemble(&mut state, &mut arena, openers, &doc.doc_name, title);
    let t9 = Instant::now();
    write(dir, "final.json", &snapshot::snapshot_pages(&state.primary_slot, None, false));
    write(dir, "outline.json", &result.to_json());
    eprintln!(
        "{}: {} pages, layout {:.1} ms, blocks+tokens {:.1} ms, tables {:.1} ms, classify {:.1} ms, pre-assembly {:.1} ms, assembly {:.1} ms",
        doc.doc_name,
        doc.pages.len(),
        (t1 - t0).as_secs_f64() * 1e3,
        (t3 - t2).as_secs_f64() * 1e3,
        (t4 - tw).as_secs_f64() * 1e3,
        (t5 - t4).as_secs_f64() * 1e3,
        (t7 - t6).as_secs_f64() * 1e3,
        (t9 - t8).as_secs_f64() * 1e3
    );
}
