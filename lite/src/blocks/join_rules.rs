//! Whether a line joins a block, and the section-heading trie (`blocks/join_rules.py`).

use std::sync::OnceLock;

use crate::model::*;
use crate::py;
use crate::stats::{DocStats, PageStats};
use crate::tokens::{build_trie, BuiltTrie, TrieConfig};

static SECTION_HEADING_KEYWORDS: &str = include_str!("../../data/section_heading_keywords.json");

/// Section, abstract and reference keywords, case folded.
pub fn section_heading_trie() -> &'static BuiltTrie {
    static TRIE: OnceLock<BuiltTrie> = OnceLock::new();
    TRIE.get_or_init(|| {
        let phrases: Vec<String> = serde_json::from_str(SECTION_HEADING_KEYWORDS).expect("keywords");
        build_trie(phrases.iter().map(|s| s.as_str()), TrieConfig { primary_slot: false, secondary_slot: true })
    })
}

/// What block clustering reads of the page and document.
pub struct BlockClusterContext<'a> {
    /// Document statistics.
    pub tertiary_slot: &'a DocStats,
    /// The page box.
    pub auxiliary_slot: &'a Rect,
    /// Page statistics.
    pub primary_slot: &'a PageStats,
    /// Column rectangles.
    pub state_slot: &'a [Rect],
}

/// `should_join_line_to_block`. `first_bottom` is the closest candidate's
/// bottom edge; `is_first` says whether `block` is that candidate.
pub fn should_join_line_to_block(
    ctx: &BlockClusterContext,
    block: &mut Block,
    line: &mut Line,
    next_line: Option<&Line>,
    is_first: bool,
    first_bottom: f64,
) -> bool {
    if (block.skew_frac() - line.skew_frac()).abs() > 1.0 {
        return false;
    }
    let fsd = line.avg_font_size() - block.avg_font_size();
    let left_edges_aligned = left_aligned(&*block, &*line, 1.0);
    let mut both = left_edges_aligned
        || (block.line_count() == 1 && left_aligned(&*block, &*line, 8.0 * avg_char_width_line(block.line())));
    let right_edges_aligned = right_aligned(&*block, &*line, 2.0);
    both = both && right_edges_aligned;
    let ps = ctx.primary_slot.primary_slot;
    let ds = ctx.tertiary_slot.primary_slot;
    let page_delta = py::min(line.avg_font_size() - ps, block.avg_font_size() - ps);
    let doc_delta = py::min(line.avg_font_size() - ds, block.avg_font_size() - ds);

    let bls = last_span(last_line_of(block));
    let lfs = &line.primary_slot[0];
    if fsd.abs() > page_delta
        && fsd.abs() > doc_delta - 2.0
        && !(style_key_eq(bls, lfs) && bls.char_count() > 1 && lfs.char_count() > 1)
        && (fsd > 2.0
            || (fsd > 1.0 && !both)
            || fsd < -5.0
            || (fsd < -2.0 && line.char_count() >= 5)
            || (fsd < -1.0 && line.char_count() >= 20 && !both))
    {
        return false;
    }

    let bll = last_line_of(block);
    let width_ratio = magnitude_ratio(block.bbox_width(), line.bbox_width());
    let bold_mismatch = bls.primary_slot != lfs.primary_slot;
    let font_mismatch = bls.font_name != lfs.font_name && !style_key_is(dominant_style_of(block), lfs);
    if font_mismatch || bold_mismatch {
        if bold_mismatch && width_ratio > 2.0 {
            return false;
        }
        if (bll.char_stats.secondary_slot == 1 || bll.char_stats.secondary_slot == 2)
            && (line.char_stats.secondary_slot == 2 || width_ratio > 4.0)
        {
            return false;
        }
        if bll.char_stats.tertiary_slot == 6 || block.bbox_width() > 1.5 * bll.bbox_width() {
            return false;
        }
    }
    if block.bold_frac() > 0.9 && line.bold_frac() < 0.8 && width_ratio > 2.0 {
        return false;
    }

    let centers_aligned = center_aligned(&*block, &*line, 1.0);
    if !centers_aligned {
        let vgap = block.bottom_edge() - line.top_edge();
        let hoff = line.left_edge() - block.left_edge();
        if (vgap > -1.0 && hoff > 0.33 * block.bbox_width()) || hoff > 0.98 * block.bbox_width() {
            return false;
        }
        if line.center_x() < block.left_edge() {
            return false;
        }
    }

    let bottom_gap = block.bottom_edge() - line.bottom_edge();
    let mut tol = (py::max_nan(
        1.3 * (block.top_edge() - block.bottom_edge()) / block.line_count() as f64,
        ctx.primary_slot.tertiary_slot,
    ) + 1.3 * block.avg_font_size())
        / 2.0;

    let bcs = case_signal(&block.char_stats);
    let lcs = case_signal(&line.char_stats);
    let flip = ((bcs == 1 && lcs == -1) || (lcs == 1 && bcs == -1))
        && letter_count(&line.char_stats) >= 3
        && (is_upper_dominant(&block.char_stats) != is_upper_dominant(&lfs.char_stats) || letter_count(&lfs.char_stats) < 3)
        && (is_upper_dominant(&bls.char_stats) != is_upper_dominant(&line.char_stats) || letter_count(&bls.char_stats) < 3);

    if !font_mismatch
        && !bold_mismatch
        && !flip
        && (width_ratio <= 1.2 || left_aligned(bll, &*line, 0.1))
        && (if block.bbox_width() != 0.0 { bll.bbox_width() / block.bbox_width() > 0.9 } else { bll.bbox_width() > 0.0 })
    {
        tol *= 1.3;
    }
    if page_delta > 0.5 * ps && !flip {
        tol *= 2.0;
    }

    let cols = ctx.state_slot;
    let col = if 0 <= line.measure_slot && (line.measure_slot as usize) < cols.len() { cols[line.measure_slot as usize] } else { EMPTY_RECT };
    let lla = left_aligned(&*line, &col, 4.5);
    let lra = right_aligned(&*line, &col, 4.5);
    let bla = left_aligned(&*block, &col, 4.5);
    let bra = right_aligned(&*block, &col, 4.5);
    let block_justified = bla == bra && block.alignment_slot && x_centers_close(ctx.auxiliary_slot, &*block);
    let line_centered = lla == lra && (x_centers_close(ctx.auxiliary_slot, &*line) || (block_justified && centers_aligned));

    if block_justified
        && line_centered
        && block.bbox_width() > 0.5 * line.bbox_width()
        && (next_line.is_none() || line.bottom_edge() - next_line.unwrap().bottom_edge() >= bottom_gap)
        && !font_mismatch
    {
        tol *= 1.3;
        if let Some(p) = next_line {
            if (block.bold_frac() > p.bold_frac() && line.bold_frac() > p.bold_frac())
                || (block.avg_font_size() > p.bbox_height() + 1.0 && line.bbox_height() > p.bbox_height() + 1.0)
            {
                tol = py::max(tol, line.bottom_edge() - p.top_edge());
            }
        }
    } else if bra && lla {
        tol *= if block.line_count() <= 1 { 1.3 } else { 1.2 };
    } else if bla && lla {
        tol *= 1.1;
    } else if bra {
        if block.line_count() <= 1 {
            tol *= 1.1;
        }
        if line.char_stats.secondary_slot == 3 {
            tol *= 1.1;
        }
        if block.line_count() <= 1 && line.char_stats.secondary_slot == 3 {
            tol *= 1.1;
        }
        if line.left_edge() > block.left_edge()
            && line.left_edge() <= block.left_edge() + 0.1 * block.bbox_width()
            && (block.line_count() <= 1 || left_aligned(&*line, bll, 1.0))
        {
            tol *= 1.2;
        }
    } else if line.bbox_width() < 0.9 * bll.bbox_width() && center_aligned(&*block, &*line, 1.0) {
        tol *= 1.1;
    }

    if left_edges_aligned
        && line.bbox_width() < 0.5 * block.bbox_width()
        && block.char_stats.tertiary_slot != 6
        && line.char_stats.tertiary_slot == 6
    {
        tol *= 1.3;
    }

    // Step 9: numbering (fills both lines' caches).
    let bfs_h = first_span_of(block).bbox_height();
    let bnk = numbering_kind(&mut block.primary_slot[0]);
    let block_has_numbering = bnk != 0 && bfs_h >= 0.8 * block.avg_font_size();
    let block_digit = block_has_numbering && bnk == 1;
    let lnk = numbering_kind(line);
    let line_has_numbering = lnk != 0 && line.primary_slot[0].bbox_height() >= 0.8 * line.avg_font_size();
    let line_digit = line_has_numbering && lnk == 1;

    if block_digit && !line_digit && fsd <= -0.5 {
        tol /= 2.0;
    } else if (block_digit && (bold_mismatch || fsd <= -0.5)) || (line_digit && (bold_mismatch || fsd >= 0.5)) {
        tol /= 1.5;
    } else if block_digit && line.left_edge() >= block.left_edge() && 0.9 * line.bbox_width() > block.bbox_width() {
        tol /= 1.5;
    } else if block_has_numbering && line.left_edge() >= block.left_edge() && 0.9 * line.bbox_width() > block.bbox_width() {
        tol /= 1.3;
    } else if ((block_digit && line.char_stats.secondary_slot != 3) || line_digit) && font_mismatch {
        tol /= 1.3;
    } else if block_digit && left_edges_aligned && line.char_stats.secondary_slot == 2 {
        tol /= 1.3;
    } else if (block_has_numbering
        && (font_mismatch || bold_mismatch || fsd <= -0.5 || (left_edges_aligned && line.char_stats.secondary_slot == 2)))
        || (line_has_numbering && (font_mismatch || bold_mismatch || fsd >= 0.5))
    {
        tol /= 1.1;
    }
    if block_has_numbering && line_has_numbering {
        tol /= 1.3;
    }

    // Step 10.
    if bnk == 1 && lnk != 1 && !left_edges_aligned {
        if let Some(fl) = block.line().first_letter_span() {
            if left_aligned(fl, &*line, 1.0) {
                tol *= 2.0;
            }
        }
    }
    if flip {
        tol /= 1.1;
        if block.line_count() == 1 || !left_edges_aligned {
            let d = if width_ratio > 3.0 {
                3.0
            } else if width_ratio > 1.5 {
                1.5
            } else {
                1.0
            };
            tol /= d;
        }
        if (is_upper_dominant(&block.char_stats) && block_has_numbering) || (is_upper_dominant(&line.char_stats) && line_has_numbering) {
            tol /= 2.0;
        }
        if font_mismatch || bold_mismatch {
            tol /= 1.5;
        }
    }
    if !is_first && bottom_gap > 1.1 * (first_bottom - line.bottom_edge()) {
        tol /= 2.0;
    }
    bottom_gap <= tol
}
