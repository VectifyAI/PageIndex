"""Keyword cliques, clique trees, body-heading detection, and candidate partitioning."""

from __future__ import annotations

from typing import Any, Callable, Optional
from ..model import (
    style_key, left_aligned, right_aligned, center_aligned, x_aligned, rect_union,
    Rect, last_span, avg_char_width, raw_text_of_line, heading_score, numbering_text, numbering_value, numbering_kind,
    reading_order_key, left_edge_key, _trim_unicode_ws, _round_half_up_to_int, Line, last_line_of, first_span_of, block_text, deaccented_text, letter_count, dominant_style_of, info_weight, dominant_font_size, is_upper_dominant, is_caps_heavy, alignment_code, Block,
)
from ..stats import style_key as style_key_fn, column_index_of, tally_scripts, dominant_script_family, ScriptHistogram
from ..tokens import (
    Token, TokenView, wrap_tokens, enumerate_tokens, last_token, trie_prefix_match, first_token, set_case_fold, TrieConfig, build_trie, tokenize_block, avg_char_width as avg_char_width_fn, trie_full_match, first_anchor_span, is_char_token, is_word_token,
)


# --------------------------------------------------------------------------- #
# Numbering-pattern clique selection.
# --------------------------------------------------------------------------- #


# Section-keyword trie shared with outline filtering.
from ..outline import SECTION_KEYWORD_TRIE

from .candidates import (
    HeadingCandidate,
    OutlineNode,
    compare_heading_order,
    heading_order_key,
    has_style_neighbor,
)
from .style_context import (
    StyleCluster,
    is_compatible_with_context,
    OutlineContext,
)


# --------------------------------------------------------------------------- #
# Clique-based clusters #
# --------------------------------------------------------------------------- #


def block_style_signature(block) -> str:
    """Return a block-style signature combining dominant style and caps-heavy state."""
    from ..model import dominant_style_of, is_caps_heavy
    # The boolean portion is lower-case because the signature is used as an
    # opaque stable key.
    return f"{dominant_style_of(block)} {'true' if is_caps_heavy(block) else 'false'}"


def matches_nearby_heading(block, target_sig: str, sentence_like: bool, candidates) -> bool:
    """Whether a candidate met walking away from the block, in reading order, has
    the block's style signature: the walk stops at a labeled or prominent one,
    and passes numbered ones, those of another style, and those far lighter than
    the block."""
    from ..model import is_sentence_like
    from ..stats import info_weight
    for candidate in candidates:
        if candidate.type == 5 or candidate.is_prominent:
            return False
        if len(candidate.numbering) > 0:
            continue
        other = candidate.group_slot
        if target_sig != block_style_signature(other) or (sentence_like and is_sentence_like(other)):
            continue
        if info_weight(block.char_stats) >= max(100, 4 * info_weight(other.char_stats)):
            continue
        return True
    return False


def can_share_heading_style(heading, other_heading, neighbor_map) -> bool:
    """Return whether two blocks can share a heading-style assignment after checking overlap, style signature, neighboring ambiguity, and predecessor consistency."""
    from ..model import y_overlaps, dominant_style_of
    from ..heading_detection import neighbor_right, neighbor_above
    if other_heading is None or not y_overlaps(heading, other_heading) or dominant_style_of(heading) != dominant_style_of(other_heading):
        return False
    heading_above = neighbor_above(neighbor_map, heading)
    other_above = neighbor_above(neighbor_map, other_heading)
    heading_right = neighbor_right(neighbor_map, heading)
    other_right = neighbor_right(neighbor_map, other_heading)
    if (heading_above is not None and heading_above.marker_slot != 0
            or other_above is not None and other_above.marker_slot != 0
            or heading_right is not None and heading_right.marker_slot != 0
            or other_right is not None and other_right.marker_slot != 0):
        return True
    if (heading_right is not other_right
            and (heading_right is not None and heading_right.is_body_paragraph)
            and (other_right is not None and other_right.is_body_paragraph)):
        return False
    return True


def compare_block_order(left_value, right_value) -> float:
    """Compare blocks or lines by column index first, then reading position."""
    from ..model import cmp_reading_order
    from ..stats import column_index_of
    left_column_index = column_index_of(left_value)
    right_column_index = column_index_of(right_value)
    if left_column_index != right_column_index:
        return left_column_index - right_column_index
    return cmp_reading_order(left_value, right_value)


def heading_precedes_line(line_heading_candidate: HeadingCandidate, page, line) -> bool:
    """Return whether the heading candidate sorts before the given page/line position."""
    if line_heading_candidate.page.page_index < page.page_index:
        return True
    if line_heading_candidate.page.page_index != page.page_index:
        return False
    return compare_block_order(line_heading_candidate.group_slot, line) < 0


class CliqueFilterContext:
    """State for clique-based body-heading discovery."""

    __slots__ = ("auxiliary_slot", "state_slot", "tertiary_slot", "candidates")

    def __init__(self, doc, candidates: list[HeadingCandidate]):
        self.auxiliary_slot = doc
        self.state_slot: set = set()
        self.tertiary_slot: dict = {}
        for reference_item in candidates:
            self.state_slot.add(reference_item.group_slot)
            if reference_item.has_numbering:
                continue
            if len(reference_item.numbering) > 0:
                continue
            sig = block_style_signature(reference_item.group_slot)
            self.tertiary_slot[sig] = self.tertiary_slot.get(sig, 0) + 1
        self.candidates = candidates  # in reading order


def detect_body_headings(filter_context: CliqueFilterContext) -> list[HeadingCandidate]:
    """Discover body headings by comparing unvisited blocks against clique trees."""
    from ..model import style_key, dominant_style_of, last_span, last_line_of, first_span_of
    from ..heading_detection import neighbor_right, neighbor_above, closest_body_neighbor_above, PageNeighborMap as _bo_class, is_cover_page
    from ..tokens import first_token, tokenize_block

    out: list[HeadingCandidate] = []
    if not filter_context.candidates:
        return out

    candidates = filter_context.candidates
    before = 0  # how many candidates precede the current block

    for page in filter_context.auxiliary_slot.primary_slot:
        if is_cover_page(filter_context.auxiliary_slot, page):
            continue
        all_blocks = page.output_slot
        if len(all_blocks) <= 0:
            continue
        neighbor_cache = _bo_class(page)
        for block in page.secondary_slot:
            while before < len(candidates) and heading_precedes_line(candidates[before], page, block):
                before += 1

            if block in filter_context.state_slot:
                continue
            if before == 0:
                continue
            # Body-heading filters.
            if (block.char_count() <= 0 or block.skew_frac() > 1
                    or (block.char_count() <= 1 and block.char_stats.secondary_slot != 4)
                    or block.line_count() >= 5
                    or block.type != 0
                    or block.marker_slot != 0
                    or (block.char_stats.primary_slot[2] <= 0 and block.char_stats.primary_slot[4] <= 0)):
                continue
            if block.measure_slot:
                continue
            value = block.bold_frac()
            if 0.1 < value < 0.9:
                continue
            block_style = dominant_style_of(block)
            first_tok = first_token(tokenize_block(block))
            # Compare against the dominant style, first span, last token
            # anchor, and last span. The last anchor matters for wrapped tokens.
            anchor = first_tok.anchor_ranges[-1].anchor_span if (first_tok is not None and first_tok.anchor_ranges) else None
            if (block_style != style_key(first_span_of(block))
                    and (anchor is None or block_style != style_key(anchor))
                    and block_style != style_key(last_span(last_line_of(block)))):
                continue
            if block_style == page.primary_slot.auxiliary_slot:
                continue
            above = neighbor_above(neighbor_cache, block)
            if (above is not None
                    and above.bottom_edge() - block.top_edge() < 0.3 * block.avg_font_size()
                    and block.line_count() > 1):
                continue
            if above is not None and above.type == 3:
                continue
            sig = block_style_signature(block)
            pred_neigh = neighbor_right(neighbor_cache, block)
            # Reject when the block repeats the style signature of a close
            # vertical or right-side neighbor.
            if above is not None and sig == block_style_signature(above):
                continue
            if pred_neigh is not None and sig == block_style_signature(pred_neigh):
                continue
            previous_block = all_blocks[block.orig_index - 1] if 0 <= block.orig_index - 1 < len(all_blocks) else None
            next_block = all_blocks[block.orig_index + 1] if 0 <= block.orig_index + 1 < len(all_blocks) else None
            if can_share_heading_style(block, previous_block, neighbor_cache):
                continue
            if can_share_heading_style(block, next_block, neighbor_cache):
                continue
            if filter_context.tertiary_slot.get(sig, 0) < 3:
                continue
            # Sentence-like flag: enough long lowercase-leading word tokens make
            # a block look like body text rather than a heading.
            tok_total = 0
            tok_g3 = 0
            for token in tokenize_block(block):
                if token.type != 2 or len(token.str) < 5:
                    continue
                tok_total += 1
                if token.primary_slot == 3:
                    tok_g3 += 1
            sentence_like = tok_g3 >= max(2, tok_total / 2)
            # A block must share its style with a candidate before it or after it.
            if not (matches_nearby_heading(block, sig, sentence_like, reversed(candidates[:before]))
                    or matches_nearby_heading(block, sig, sentence_like, candidates[before:])):
                continue
            body_heading_candidate = HeadingCandidate(
                0, page, block,
                closest_body_neighbor_above(neighbor_cache, block),
                [], None, tokenize_block(block),
                False, False,
            )
            out.append(body_heading_candidate)
    return out


# --------------------------------------------------------------------------- #
# Partition candidates and interleave clusters #
# --------------------------------------------------------------------------- #


def partition_candidates(heading_candidates: list[HeadingCandidate], other_outline_nodes: list[OutlineNode]) -> dict:
    """Partition candidates into labeled-compatible and remaining groups."""
    labeled_headings = [entry_item.heading for entry_item in other_outline_nodes]
    accepted_context = OutlineContext(labeled_headings)
    remaining: list[HeadingCandidate] = []
    for entry_item in heading_candidates:
        if is_compatible_with_context(accepted_context, entry_item):
            other_outline_nodes.append(OutlineNode(entry_item))
            accepted_context.add(entry_item)
        else:
            remaining.append(entry_item)
    other_outline_nodes.sort(key=lambda sort_node: heading_order_key(sort_node.heading))
    return {"remaining": remaining, "labeled": other_outline_nodes}


def interleave_clusters(heading_candidates: list[HeadingCandidate], other_outline_nodes: list[OutlineNode]) -> list[dict]:
    """Interleave general candidates between successive labeled headings. Returns clusters with the labeled heading and intervening candidates. """
    out: list[dict] = []
    index = 0
    previous: Optional[OutlineNode] = None
    acc: list[HeadingCandidate] = []
    for labeled_outline_node in other_outline_nodes:
        boundary_candidate = labeled_outline_node.heading
        while index < len(heading_candidates) and compare_heading_order(heading_candidates[index], boundary_candidate) < 0:
            acc.append(heading_candidates[index])
            index += 1
        if acc or previous is not None:
            out.append({"labeled_anchor": previous, "cluster_candidates": acc})
        acc = []
        previous = labeled_outline_node
    while index < len(heading_candidates):
        acc.append(heading_candidates[index])
        index += 1
    out.append({"labeled_anchor": previous, "cluster_candidates": acc})
    return out
