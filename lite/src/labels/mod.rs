//! Caption and label detection (`pageindex/flash/labels`): figure, table and
//! chart captions, and the regions they label.

pub mod caption_regions;
pub mod caption_text;

pub use caption_regions::*;
pub use caption_text::*;

use crate::tokens::{is_word_token, trie_prefix_match, BuiltTrie, TokenView};

/// `trie_matches_all`: the tokens match the trie fully, or all but a final word-y token.
pub fn trie_matches_all(trie: &BuiltTrie, tokens: TokenView) -> bool {
    let Some(m) = trie_prefix_match(trie, tokens) else { return false };
    if m.length == tokens.length {
        return true;
    }
    if m.length == tokens.length - 1 {
        return tokens.last().map(is_word_token).unwrap_or(false);
    }
    false
}

/// `advance_past_line`: advance while the token at `index` is on line `line`.
pub fn advance_past_line(tokens: TokenView, line: usize, mut index: i64) -> i64 {
    while index < tokens.length {
        let Some(t) = tokens.token_at(index) else { break };
        if t.line() != Some(line) {
            break;
        }
        index += 1;
    }
    index
}
