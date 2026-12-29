//! `pageindex_lite._native`: read a PDF with Farser, adapt its items to
//! spans, and run the outline algorithm, without the GIL.

use pageindex_lite::driver::{self, Threads};
use pageindex_lite::input as lite;
use lite_reader::spans as reader;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

/// The reader's span input as the algorithm's, field for field.
fn convert(doc: reader::DocInput) -> lite::DocInput {
    let n4 = |a: [reader::Num; 4]| a.map(|x| x.0);
    lite::DocInput {
        doc_name: doc.doc_name,
        pages: doc
            .pages
            .into_iter()
            .map(|page| lite::PageInput {
                viewport: page.viewport.map(n4),
                rot: page.rot,
                spans: page
                    .spans
                    .into_iter()
                    .map(|s| lite::SpanInput {
                        bbox: n4(s.bbox),
                        text: s.text,
                        font_name: s.font_name,
                        font_size: s.font_size.0,
                        bold: s.bold,
                        italic: s.italic,
                        skew: s.skew.0,
                        font_family: s.font_family,
                    })
                    .collect(),
            })
            .collect(),
    }
}

fn to_py<'py>(py: Python<'py>, value: &serde_json::Value) -> PyResult<Bound<'py, PyAny>> {
    use serde_json::Value;
    Ok(match value {
        Value::Null => py.None().into_bound(py),
        Value::Bool(b) => b.into_pyobject(py)?.to_owned().into_any(),
        Value::Number(n) => match n.as_i64() {
            Some(i) => i.into_pyobject(py)?.into_any(),
            None => n.as_f64().unwrap_or(f64::NAN).into_pyobject(py)?.into_any(),
        },
        Value::String(s) => s.into_pyobject(py)?.into_any(),
        Value::Array(items) => {
            let list = PyList::empty(py);
            for item in items {
                list.append(to_py(py, item)?)?;
            }
            list.into_any()
        }
        Value::Object(map) => {
            let dict = PyDict::new(py);
            for (k, v) in map {
                dict.set_item(k, to_py(py, v)?)?;
            }
            dict.into_any()
        }
    })
}

/// This process's thread pool for ``threads`` threads (0: one per core).
///
/// Built per process, not rayon's global pool: a child forked from a process
/// that has read a PDF inherits the pool's state but none of its threads, and
/// would wait for them forever.
fn pool(threads: usize) -> Result<std::sync::Arc<rayon::ThreadPool>, String> {
    use std::sync::{Arc, Mutex};
    static POOL: Mutex<Option<(u32, usize, Arc<rayon::ThreadPool>)>> = Mutex::new(None);
    let pid = std::process::id();
    let mut slot = POOL.lock().unwrap_or_else(|p| p.into_inner());
    if let Some((p, n, pool)) = slot.as_ref() {
        if *p == pid && *n == threads {
            return Ok(pool.clone());
        }
    }
    let pool = Arc::new(
        rayon::ThreadPoolBuilder::new().num_threads(threads).build().map_err(|e| e.to_string())?,
    );
    *slot = Some((pid, threads, pool.clone()));
    Ok(pool)
}

/// extract_toc(pdf: bytes, name: str = "document.pdf", threads: int = 0) -> dict
///
/// The flat outline of the PDF in ``pdf``, as ``pageindex.flash`` gives it.
#[pyfunction]
#[pyo3(signature = (pdf, name = "document.pdf", threads = 0))]
fn extract_toc<'py>(py: Python<'py>, pdf: &[u8], name: &str, threads: usize) -> PyResult<Bound<'py, PyDict>> {
    let result = py.detach(|| {
        // A panic left alone reaches Python as pyo3's PanicException, which
        // `except Exception` does not catch.
        std::panic::catch_unwind(|| {
            pool(threads).map_err(PyValueError::new_err)?.install(|| {
                driver::warm_tables();
                let input = reader::read_doc_input(pdf, name, lite_reader::READ, reader::SpanOptions::default())
                    .map_err(|e| PyValueError::new_err(e.to_string()))?;
                Ok::<_, PyErr>(driver::extract_toc_with(&convert(input), Threads(0)))
            })
        })
        .unwrap_or_else(|panic| {
            let message = panic
                .downcast_ref::<&str>()
                .map(|s| s.to_string())
                .or_else(|| panic.downcast_ref::<String>().cloned())
                .unwrap_or_default();
            Err(PyRuntimeError::new_err(format!("pageindex_lite panicked: {message}")))
        })
    })?;
    let out = PyDict::new(py);
    out.set_item("doc_name", &result.doc_name)?;
    out.set_item("doc_title", &result.doc_title)?;
    let structure = PyList::empty(py);
    for entry in &result.structure {
        structure.append(to_py(py, entry)?)?;
    }
    out.set_item("structure", structure)?;
    out.set_item("has_abstract_or_references_section", result.has_abstract_or_references_section)?;
    out.set_item("page_texts", PyList::new(py, &result.page_texts)?)?;
    out.set_item("toc_source", "detected")?;
    Ok(out)
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(extract_toc, m)?)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
