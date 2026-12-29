"""Final outline assembly and conversion to the output dict tree."""

from __future__ import annotations

import bisect
from typing import Any, Callable, Optional
from ..model import (
    style_key, left_aligned, right_aligned, center_aligned, x_aligned, rect_union,
    Rect, last_span, avg_char_width, raw_text_of_line, heading_score, numbering_text, numbering_value, numbering_kind,
    reading_order_key, left_edge_key, _trim_unicode_ws, _round_half_up_to_int, Line, last_line_of, first_span_of, block_text, deaccented_text, letter_count, dominant_style_of, info_weight, dominant_font_size, is_upper_dominant, is_caps_heavy, alignment_code, Block,
)
from ..tokens import (
    Token, TokenView, wrap_tokens, enumerate_tokens, last_token, trie_prefix_match, first_token, set_case_fold, TrieConfig, build_trie, tokenize_block, avg_char_width as avg_char_width_fn, trie_full_match, first_anchor_span, is_char_token, is_word_token, token_numeric_value,
)

from .candidates import (
    HeadingCandidate,
    OutlineNode,
    heading_order_key,
    compare_heading_order,
)
from .style_context import (
    OutlineState,
)
from .cliques import (
    CliqueFilterContext,
    detect_body_headings,
    partition_candidates,
    interleave_clusters,
)
from .selection import (
    should_reject_heading,
    push_heading_to_state,
    extract_sub_headings,
)


def mark_outline_block_types(item_list: list[OutlineNode]) -> None:
    """Mark outline blocks as numbered or unnumbered headings."""
    for block in item_list:
        block.heading.group_slot.type = 8 if block.heading.has_numbering else 7


def compute_max_heading_gap(outline_nodes: list[OutlineNode], other_number: int) -> dict:
    """Compute the maximum page-position gap between outline nodes."""
    if not outline_nodes:
        return {"max_gap": 0, "last_page_position": other_number}
    heading = 0
    for stack_outline_node in outline_nodes:
        page_pos = stack_outline_node.heading.page.page_index + stack_outline_node.heading.auxiliary_slot
        heading = max(heading, page_pos - other_number)
        other_number = page_pos
    return {"max_gap": heading, "last_page_position": other_number}


def has_table_or_prominent(outline_nodes: list[OutlineNode]) -> bool:
    """Return True if any heading is a table-like or prominent entry."""
    return any(secondary_item.heading.type == 5 or secondary_item.heading.is_prominent for secondary_item in outline_nodes)


# --------------------------------------------------------------------------- #
# Build a heading candidate from a block #
# --------------------------------------------------------------------------- #


def build_heading_from_block(block: Block, page, anchor: Optional[Block] = None) -> HeadingCandidate:
    """Build a heading candidate wrapper for a heading block."""
    tokens = tokenize_block(block)
    # Extract structural numbering from the leading line.
    item_list: list[int] = []
    has_numbering = False
    prefix: Optional[TokenView] = None
    title: TokenView = tokens
    if numbering_kind(block.line()) == 1:
        num_str = numbering_text(block.line())
        if num_str:
            try:
                parts = [int(number_part) for number_part in num_str.replace("．", ".").split(".") if number_part.strip()]
                if all(0 <= number_part < 1000 for number_part in parts):
                    item_list = parts
                    has_numbering = True
                    # Strip the leading number tokens from g
                    skip = 0
                    while skip < tokens.length:
                        tok = tokens.token_at(skip)
                        if tok is None:
                            break
                        if tok.type == 1 or tok.str in ".．":
                            skip += 1
                        else:
                            break
                    title = tokens.slice(skip)
            except (ValueError, AttributeError):
                pass

    # Type from labeled-section classification or from numbering.
    marker_type = getattr(block, "marker_slot", 0) or 0
    if marker_type == 4:
        type_ = 4
    elif marker_type == 5:
        type_ = 5
    elif marker_type == 11:
        type_ = 11
    elif item_list:
        type_ = 1
    elif is_caps_heavy(block) and block.line_count() == 1:
        type_ = 2                  # uppercase short heading
    else:
        type_ = 0

    # Prominence flag: big font / bold-and-prominent.
    body_size_threshold = page.primary_slot.primary_slot + 0.5 if page.primary_slot else 0
    ja_flag = (
        block.avg_font_size() > body_size_threshold + 1.5
        or (block.bold_frac() > 0.5 and block.avg_font_size() >= body_size_threshold)
    )

    return HeadingCandidate(
        type_=type_,
        page=page,
        group_value=block,
        anchor=anchor,
        numbering_value=item_list,
        tokens=prefix,
        title_tokens=title,
        has_numbering_flag=has_numbering,
        prominent_flag=ja_flag,
    )


# --------------------------------------------------------------------------- #
# Main outline assembler #
# --------------------------------------------------------------------------- #


def continues_heading(block: Block) -> bool:
    """Whether a copy of ``block`` on the pages before, which it repeats page after page, is a heading."""
    copy = block.repeat_of
    while copy is not None and not copy.used_as_heading:
        copy = copy.repeat_of
    return copy is not None


def next_numbered_heading(doc, heading: HeadingCandidate) -> Optional[HeadingCandidate]:
    """The heading after single-level numbered heading ``heading``: the first later text block in its style, or
    opening a page, that the heading detectors read as the next number with the same separator, as a run-in
    heading or else whole."""
    from ..heading_detection import PageScanState, detect_heading_with_body, detect_numbered_heading, similar_style
    number = heading.numbering[0] + 1
    separator = [token.str for token in list(heading.secondary_slot)[1:]]
    for page in doc.primary_slot[heading.page.page_index - 1:]:
        for block in page.secondary_slot:
            if block.type not in (0, 7) or (page is heading.page and block.reading_order_index <= heading.group_slot.reading_order_index):
                continue
            tokens = tokenize_block(block)
            first = first_token(tokens)
            if first is None or token_numeric_value(first) != number or not similar_style(block, heading.group_slot):
                continue
            page_scan = PageScanState(doc, page)
            for follower in (detect_heading_with_body(page_scan, block, number + 1),
                             detect_numbered_heading(page_scan, block, tokens, number + 1)):
                if follower is not None and follower.numbering == [number] and [token.str for token in list(follower.secondary_slot)[1:]] == separator:
                    return follower
    return None


def continue_numbering(doc, clusters: list[dict], start: int, heading: HeadingCandidate,
                       previous: Optional[HeadingCandidate], as_anchor: bool) -> None:
    """The numbered-heading detector reads no number from 20 on, so an accepted single-level heading from 19 on whose
    ``previous`` single-level heading is numbered one less brings in the heading after it, in the same role: a cluster
    anchor, or a candidate of the cluster that covers it. A cluster anchor with a new title in between ends the
    sequence (past a new section, a same-style "20." belongs to something else); one that repeats an earlier anchor's
    title, a running title printed on the pages of the sequence, does not."""
    if heading.type != 1 or len(heading.numbering) != 1 or heading.numbering[0] < 19:
        return
    if previous is None or previous.numbering != [heading.numbering[0] - 1]:
        return
    follower = next_numbered_heading(doc, heading)
    if follower is None:
        return
    seen = {deaccented_text(cluster["labeled_anchor"].heading.group_slot)
            for cluster in clusters[:start + 1] if cluster["labeled_anchor"] is not None}
    index = start
    while index + 1 < len(clusters) and compare_heading_order(clusters[index + 1]["labeled_anchor"].heading, follower) <= 0:
        index += 1
        block = clusters[index]["labeled_anchor"].heading.group_slot
        if block is not follower.group_slot and deaccented_text(block) not in seen:
            return
    anchor, candidates = clusters[index]["labeled_anchor"], clusters[index]["cluster_candidates"]
    if anchor is not None and anchor.heading.group_slot is follower.group_slot:
        anchor.heading = follower
        return
    position = bisect.bisect_left(candidates, heading_order_key(follower), key=heading_order_key)
    same_block = position < len(candidates) and candidates[position].group_slot is follower.group_slot
    if as_anchor:
        clusters.insert(index + 1, {"labeled_anchor": OutlineNode(follower), "cluster_candidates": candidates[position + same_block:]})
        del candidates[position:]
    elif same_block:
        candidates[position] = follower
    else:
        candidates.insert(position, follower)


def assemble_outline(doc, labeled: list[OutlineNode]) -> list[OutlineNode]:
    """Produce the outline tree as a list of outline nodes. Arguments: ``doc`` is the document state; ``labeled`` is the list of outline nodes wrapping labeled headings. Output is a list of root outline nodes. Each node contains child nodes recursively. """
    # ----- Stage 1: collect general headings.
    from ..heading_detection import build_doc_heading_candidates
    # Labeled headings prime the type gates used by general heading filtering.
    general: list[HeadingCandidate] = build_doc_heading_candidates(doc, labeled)

    # ----- Stage 2: merge with labeled
    if len(labeled) + len(general) > 0:
        combined = list(general)
        for labeled_region_node in labeled:
            combined.append(labeled_region_node.heading)
        combined.sort(key=heading_order_key)
        filtered = detect_body_headings(CliqueFilterContext(doc, combined))
        general.extend(filtered)
        # No dedup here: duplicate candidates that wrap the same block are
        # collapsed downstream by partitioning and already-placed-block checks.
        general = sorted(general, key=heading_order_key)

    # ----- Stage 3: partition + cluster
    if labeled:
        # No pre-filter: partitioning re-separates labeled vs general, so any
        # labeled block backfilled into the general list is handled there.
        result = partition_candidates(general, labeled)
        general = result["remaining"]
        labeled = result["labeled"]
        clusters = interleave_clusters(general, labeled)
    else:
        clusters = [{"labeled_anchor": None, "cluster_candidates": general}]

    # ----- Stage 4: assemble tree
    state = OutlineState(clusters)
    if not state.measure_slot and state.option_slot <= state.previous_slot:
        return []

    out: list[OutlineNode] = []
    for cluster_index, cluster in enumerate(clusters):
        cluster_anchor = cluster.get("labeled_anchor")
        cluster_candidates = cluster.get("cluster_candidates", [])
        if cluster_anchor is not None:
            previous = state.auxiliary_slot
            push_heading_to_state(state, cluster_anchor.heading)
            cluster_anchor.heading.group_slot.used_as_heading = True
            out.append(cluster_anchor)
            continue_numbering(doc, clusters, cluster_index, cluster_anchor.heading, previous, True)
        out.extend(extract_sub_headings(doc, state, cluster_anchor, cluster_candidates))
        for insertion_candidate in cluster_candidates:
            if continues_heading(insertion_candidate.group_slot) or should_reject_heading(state, insertion_candidate):
                continue
            previous = state.auxiliary_slot
            push_heading_to_state(state, insertion_candidate)
            insertion_candidate.group_slot.used_as_heading = True
            out.append(OutlineNode(insertion_candidate))
            continue_numbering(doc, clusters, cluster_index, insertion_candidate, previous, False)
    return out


# --------------------------------------------------------------------------- #
# Outline tree -> PageIndex dict tree #
# --------------------------------------------------------------------------- #


def _heading_appears_at_page_top(heading: HeadingCandidate) -> bool:
    """Return whether a heading begins its page with no flowing content above it."""
    top_heading = heading.group_slot
    page = heading.page
    if top_heading is None or page is None:
        return True
    group_index = getattr(top_heading, "reading_order_index", 0)
    for block in (page.secondary_slot or []):
        if block is top_heading or getattr(block, "reading_order_index", 0) >= group_index:
            continue                     # only blocks before the heading
        if block.char_count() <= 0:
            continue                     # no text
        if block.type in (1, 2, 12):       # header / footer / watermark
            continue
        return False                     # real content precedes the heading
    return True


def outline_to_dict_tree(outline_node_list: list[OutlineNode], total_pages: int) -> list[dict]:
    """The outline in PageIndex JSON shape: its headings at one level, in order,
    each running to the page the next one starts on, or the page before when the
    next one opens its page; the last runs to the document's end."""
    nodes: list[dict] = []
    for item in outline_node_list:
        # Title text is the numbering prefix plus the heading tokens, but
        # the two are carried as separate fields and trimmed one by one,
        # then rejoined with a single space and only for a non-empty
        # prefix. A prefix's string form ends in a space after every
        # space-flagged token, so trimming the parts separately is what
        # keeps that space out of the join.
        # Trim with the Unicode WhiteSpace+LineTerminator set, not Python's
        # str.strip set: they differ on U+FEFF, U+0085, and U+001C-1F.
        prefix_tokens = item.heading.secondary_slot
        token = item.heading.primary_slot
        prefix = _trim_unicode_ws(str(prefix_tokens)) if prefix_tokens is not None else ""
        text = _trim_unicode_ws(str(token)) if token is not None else ""
        title = (prefix + " " if prefix else "") + text
        if title:
            nodes.append({"title": title, "node_id": "",
                          "start_index": item.heading.page.page_index,
                          "end_index": item.heading.page.page_index,
                          "_appear_start": _heading_appears_at_page_top(item.heading)})
    for index, node in enumerate(nodes):
        if index + 1 < len(nodes):
            nxt = nodes[index + 1]
            # As utils.post_processing: a next heading at the top of its page
            # ends this section on the page before; one below this section's
            # tail shares that page with it.
            boundary = nxt["start_index"] - 1 if nxt["_appear_start"] else nxt["start_index"]
        else:
            boundary = total_pages
        node["end_index"] = max(node["start_index"], boundary)
    for index, node in enumerate(nodes):
        node["node_id"] = str(index).zfill(4)
        del node["_appear_start"]
    return nodes
