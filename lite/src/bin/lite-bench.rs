//! Times the pipeline on dumped inputs: `lite-bench N DIR...` reads each
//! DIR/input.json, then runs spans in to outline out N times and prints the
//! JSON parse time and the best run. `LITE_THREADS` sets the thread count
//! for the per-page steps (1 sequential, 0 or unset every core).

use std::{env, fs, time::Instant};

use pageindex_lite::{driver, input::DocInput};

fn main() {
    let mut args = env::args().skip(1);
    let n: usize = args.next().and_then(|s| s.parse().ok()).expect("usage: lite-bench N DIR...");
    pageindex_lite::driver::warm_tables();
    let threads = driver::Threads::from_env();
    for dir in args {
        let text = fs::read_to_string(format!("{dir}/input.json")).expect("read input.json");
        let t0 = Instant::now();
        let doc = DocInput::from_json(&text).expect("parse input.json");
        let parse = t0.elapsed().as_secs_f64();
        let mut best = f64::INFINITY;
        let mut sections = 0;
        for _ in 0..n {
            let t = Instant::now();
            let r = driver::extract_toc_with(&doc, threads);
            best = best.min(t.elapsed().as_secs_f64());
            sections = r.structure.len();
        }
        println!("{}: {} pages, {} sections, parse {:.1} ms, best of {} {:.1} ms", doc.doc_name, doc.pages.len(), sections, parse * 1e3, n, best * 1e3);
    }
}
