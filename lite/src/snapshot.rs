//! Checkpoints in the format of `parity/snapshot.py`: every object field by
//! field under its Python slot name, blocks/lines/spans written once where
//! they live and as `$block`/`$line`/`$span`/`$index` references elsewhere.

use serde_json::{json, Map, Value};

use crate::model::{Block, CharStats, Line, Rect, Span};
use crate::phases::{PageLine, PageView};
use crate::stats::{DocStats, PageStats};
use crate::tokens::{Token, TokenAnchor, TokenView};

/// A float as `snapshot.num` writes it.
pub fn f(x: f64) -> Value {
    if x.is_nan() {
        Value::String("NaN".into())
    } else if x.is_infinite() {
        Value::String(if x > 0.0 { "inf" } else { "-inf" }.into())
    } else {
        serde_json::Number::from_f64(x).map(Value::Number).unwrap()
    }
}

fn obj(ty: &str, fields: Vec<(&str, Value)>) -> Value {
    let mut m = Map::with_capacity(fields.len() + 1);
    m.insert("$type".into(), Value::String(ty.into()));
    for (k, v) in fields {
        m.insert(k.into(), v);
    }
    Value::Object(m)
}

pub fn rect(r: &Rect) -> Value {
    obj("Rect", vec![("left", f(r.left)), ("right", f(r.right)), ("top", f(r.top)), ("primary_slot", f(r.primary_slot))])
}

pub fn char_stats(c: &CharStats) -> Value {
    obj(
        "CharStats",
        vec![
            ("secondary_slot", json!(c.secondary_slot)),
            ("tertiary_slot", json!(c.tertiary_slot)),
            ("primary_slot", json!(c.primary_slot.to_vec())),
            ("auxiliary_slot", json!(c.auxiliary_slot)),
        ],
    )
}

pub fn span(s: &Span) -> Value {
    obj(
        "Span",
        vec![
            ("secondary_slot", rect(&s.secondary_slot)),
            ("text", json!(s.text)),
            ("state_slot", json!(s.state_slot)),
            ("char_stats", char_stats(&s.char_stats)),
            ("previous_slot", f(s.previous_slot)),
            ("font_family", json!(&*s.font_family)),
            ("font_name", json!(&*s.font_name)),
            ("font_size", f(s.font_size)),
            ("primary_slot", json!(s.primary_slot)),
            ("measure_slot", json!(s.measure_slot)),
        ],
    )
}

pub fn line(l: &Line) -> Value {
    obj(
        "Line",
        vec![
            ("secondary_slot", rect(&l.secondary_slot)),
            ("primary_slot", Value::Array(l.primary_slot.iter().map(span).collect())),
            ("char_stats", char_stats(&l.char_stats)),
            ("alignment_slot", l.alignment_slot.map(|i| json!({ "$index": i })).unwrap_or(Value::Null)),
            ("weighted_ratio_primary", f(l.weighted_ratio_primary)),
            ("weighted_ratio_secondary", f(l.weighted_ratio_secondary)),
            ("weighted_ratio_tertiary", f(l.weighted_ratio_tertiary)),
            ("metric_slot", f(l.metric_slot)),
            ("previous_slot", f(l.previous_slot)),
            ("measure_slot", json!(l.measure_slot)),
            ("marker_slot", l.marker_slot.get().map(|s| json!(s)).unwrap_or(Value::Null)),
            ("state_slot", json!(l.state_slot.get())),
            ("style_slot", json!(l.style_slot.get().map(|s| s.as_str()).unwrap_or(""))),
            ("cache_slot", f(l.cache_slot)),
        ],
    )
}

pub fn block(b: &Block) -> Value {
    obj(
        "Block",
        vec![
            ("secondary_slot", rect(&b.secondary_slot)),
            ("primary_slot", Value::Array(b.primary_slot.iter().map(line).collect())),
            ("char_stats", char_stats(&b.char_stats)),
            ("alignment_slot", json!(b.alignment_slot)),
            ("weighted_ratio_tertiary", f(b.weighted_ratio_tertiary)),
            ("previous_slot", f(b.previous_slot)),
            ("weighted_skew", f(b.weighted_skew)),
            ("weighted_font_size", f(b.weighted_font_size)),
            ("weighted_ratio_primary", f(b.weighted_ratio_primary)),
            ("weighted_ratio_secondary", f(b.weighted_ratio_secondary)),
            ("style_slot", f(b.style_slot)),
            ("style_char_counts", Value::Array(b.style_char_counts.iter().map(|(k, v)| json!([k, v])).collect())),
            ("size_char_counts", Value::Array(b.size_char_counts.iter().map(|(k, v)| json!([f(k.0), v])).collect())),
            ("reading_order_index", json!(b.reading_order_index)),
            ("orig_index", json!(b.orig_index)),
            ("type", json!(b.r#type)),
            ("isolated_centered", json!(b.isolated_centered)),
            ("is_body_paragraph", json!(b.is_body_paragraph)),
            ("measure_slot", json!(b.measure_slot)),
            ("used_as_heading", json!(b.used_as_heading)),
            ("repeat_of", b.repeat_of.map(|(p, o)| json!({ "$block": [p, o] })).unwrap_or(Value::Null)),
            ("state_slot", json!(b.state_slot)),
            ("marker_slot", json!(b.marker_slot)),
            ("metric_slot", f(b.metric_slot.get())),
        ],
    )
}

pub fn page_stats(s: &PageStats) -> Value {
    obj(
        "PageStats",
        vec![
            ("line_count", json!(s.line_count)),
            ("secondary_slot", f(s.secondary_slot)),
            ("tertiary_slot", f(s.tertiary_slot)),
            ("previous_slot", f(s.previous_slot)),
            ("style_slot", f(s.style_slot)),
            ("cache_slot", f(s.cache_slot)),
            ("option_slot", f(s.option_slot)),
            ("primary_slot", f(s.primary_slot)),
            ("measure_slot", f(s.measure_slot)),
            ("state_slot", json!(s.state_slot)),
            ("auxiliary_slot", json!(s.auxiliary_slot)),
        ],
    )
}

pub fn doc_stats(d: &DocStats) -> Value {
    obj(
        "DocStats",
        vec![
            ("tertiary_slot", json!(d.tertiary_slot)),
            ("style_slot", json!(d.style_slot)),
            ("cache_slot", json!(d.cache_slot)),
            ("state_slot", f(d.state_slot)),
            ("previous_slot", f(d.previous_slot)),
            ("secondary_slot", f(d.secondary_slot)),
            ("option_slot", f(d.option_slot)),
            ("auxiliary_slot", f(d.auxiliary_slot)),
            ("measure_slot", f(d.measure_slot)),
            ("primary_slot", f(d.primary_slot)),
        ],
    )
}

fn line_ref(p: &PageView, block: usize, li: usize) -> Value {
    json!({ "$line": [p.page_index, p.output_slot[block].orig_index, li] })
}

pub fn page(p: &PageView) -> Value {
    let lines: Vec<Value> = p
        .lines
        .iter()
        .map(|l| match l {
            PageLine::Owned(l) => line(l),
            PageLine::InBlock(b, li) => line_ref(p, *b, *li),
        })
        .collect();
    let mut styles: Vec<&String> = p.style_slot.iter().collect();
    // Sorted by repr: for plain strings that is the string order.
    styles.sort();
    obj(
        "PageView",
        vec![
            ("bounds", rect(&p.bounds)),
            ("output_slot", Value::Array(p.output_slot.iter().map(block).collect())),
            ("secondary_slot", Value::Array(p.secondary_slot.iter().map(|&i| json!(p.output_slot[i].orig_index)).collect())),
            ("measure_slot", json!(p.measure_slot)),
            ("page_index", json!(p.page_index)),
            ("primary_slot", p.primary_slot.as_ref().map(page_stats).unwrap_or(Value::Null)),
            ("tertiary_slot", Value::Array(p.tertiary_slot.iter().map(rect).collect())),
            ("lines", Value::Array(lines)),
            ("previous_slot", f(p.previous_slot)),
            ("auxiliary_slot", json!(p.auxiliary_slot)),
            ("state_slot", json!(p.state_slot)),
            ("style_slot", json!(styles)),
            ("viewport_box", p.viewport_box.map(|v| Value::Array(v.iter().map(|&x| f(x)).collect())).unwrap_or(Value::Null)),
            ("rot", json!(p.rot)),
        ],
    )
}

fn anchor(p: &PageView, b: &Block, a: &TokenAnchor) -> Value {
    let o = b.orig_index;
    obj(
        "TokenAnchor",
        vec![
            ("line", a.line.map(|li| json!({ "$line": [p.page_index, o, li] })).unwrap_or(Value::Null)),
            ("anchor_span", a.anchor_span.map(|(li, si)| json!({ "$span": [p.page_index, o, li, si] })).unwrap_or(Value::Null)),
            ("start_offset", json!(a.start_offset)),
            ("primary_slot", json!(a.primary_slot)),
        ],
    )
}

fn token(p: &PageView, b: &Block, t: &Token) -> Value {
    obj(
        "Token",
        vec![
            ("type", json!(t.r#type)),
            ("str", json!(t.str)),
            ("anchor_ranges", Value::Array(t.anchor_ranges.iter().map(|a| anchor(p, b, a)).collect())),
            ("boundary_slot", json!(t.boundary_slot)),
            ("primary_slot", json!(t.primary_slot)),
            ("secondary_slot", json!(t.secondary_slot)),
        ],
    )
}

pub fn token_view(p: &PageView, b: &Block, v: &TokenView) -> Value {
    obj(
        "TokenView",
        vec![
            ("primary_slot", Value::Array(v.primary_slot.iter().map(|t| token(p, b, t)).collect())),
            ("start", json!(v.start)),
            ("end", json!(v.end)),
            ("dir", json!(v.dir)),
            ("length", json!(v.length)),
        ],
    )
}

/// `snapshot_pages(pages, doc_stats, with_tokens)`.
pub fn snapshot_pages(pages: &[PageView], ds: Option<&DocStats>, with_tokens: bool) -> Value {
    let mut m = Map::new();
    m.insert("pages".into(), Value::Array(pages.iter().map(page).collect()));
    if let Some(d) = ds {
        m.insert("doc_stats".into(), doc_stats(d));
    }
    if with_tokens {
        let toks = pages
            .iter()
            .map(|p| {
                Value::Array(
                    p.output_slot
                        .iter()
                        .map(|b| {
                            let t = b.tokens_cache.as_ref().expect("tokenized");
                            token_view(p, b, &TokenView::wrap(t))
                        })
                        .collect(),
                )
            })
            .collect();
        m.insert("tokens".into(), Value::Array(toks));
    }
    Value::Object(m)
}
