//! Token tries (`tokens/tries.py`): phrases split into tokens the way the
//! tokenizer splits text, matched token by token on normalized text: by
//! prefix, or anywhere with the Aho-Corasick links (`aho_corasick_tokens`).

use crate::hash::IndexMap;

use super::token_types::{can_extend_token, TokenView};
use crate::model::char_category;
use crate::unicode::{lower, strip_diacritics};

#[derive(Debug, Clone, Copy, Default)]
pub struct TrieConfig {
    /// Reverse-match mode.
    pub primary_slot: bool,
    /// Case fold.
    pub secondary_slot: bool,
}

#[derive(Debug, Clone)]
pub struct TrieNode {
    pub str: String,
    pub depth: i64,
    pub children: IndexMap<String, usize>,
    pub is_terminal: bool,
    /// Longest proper suffix that is a prefix in the trie (None at the root).
    pub failure_link: Option<usize>,
    /// Nearest terminal node along the failure links.
    pub dict_suffix_link: Option<usize>,
}

impl TrieNode {
    fn new(str: String, depth: i64) -> TrieNode {
        TrieNode { str, depth, children: IndexMap::default(), is_terminal: false, failure_link: None, dict_suffix_link: None }
    }
}

/// A built trie: nodes in an arena, root at 0.
#[derive(Debug, Clone)]
pub struct BuiltTrie {
    pub nodes: Vec<TrieNode>,
    /// Reverse-match flag.
    pub primary_slot: bool,
    /// Case fold.
    pub case_fold: bool,
}

/// `_de_norm`.
pub fn de_norm(text: &str, case_fold: bool) -> String {
    if case_fold {
        strip_diacritics(&lower(text))
    } else {
        strip_diacritics(text)
    }
}

/// [`de_norm`], borrowing the text when it is already its own key (ASCII,
/// and without capitals when folding case).
pub fn de_norm_cow(text: &str, case_fold: bool) -> std::borrow::Cow<'_, str> {
    use std::borrow::Cow;
    if text.is_ascii() {
        if case_fold && text.bytes().any(|b| b.is_ascii_uppercase()) {
            Cow::Owned(text.to_ascii_lowercase())
        } else {
            Cow::Borrowed(text)
        }
    } else {
        Cow::Owned(de_norm(text, case_fold))
    }
}

/// Split a phrase into tokens as `_trie_insert_entry` does.
pub fn phrase_tokens(entry: &str) -> Vec<String> {
    let mut toks = Vec::new();
    let mut cur = String::new();
    let mut prev = 0u8;
    for ch in entry.chars() {
        let cat = char_category(ch);
        if cat == 10 || (!cur.is_empty() && !can_extend_token(prev, cat, ch)) {
            if !cur.is_empty() {
                toks.push(std::mem::take(&mut cur));
            }
        }
        if cat != 10 {
            cur.push(ch);
        }
        prev = cat;
    }
    if !cur.is_empty() {
        toks.push(cur);
    }
    toks
}

pub fn build_trie<'a, I: IntoIterator<Item = &'a str>>(strings: I, cfg: TrieConfig) -> BuiltTrie {
    let mut t = BuiltTrie {
        nodes: vec![TrieNode::new(String::new(), 0)],
        primary_slot: cfg.primary_slot,
        case_fold: cfg.secondary_slot,
    };
    // No rayon in here: tries are built inside `OnceLock` initializers, and
    // a pool thread waiting on a nested join can steal a task that asks for
    // the same lock, which deadlocks.
    for s in strings {
        let mut toks = phrase_tokens(s);
        if cfg.primary_slot {
            toks.reverse();
        }
        let mut node = 0usize;
        for tok in toks {
            let key = de_norm_cow(&tok, t.case_fold);
            node = match t.nodes[node].children.get(key.as_ref()) {
                Some(&c) => c,
                None => {
                    let key = key.into_owned();
                    let depth = t.nodes[node].depth + 1;
                    t.nodes.push(TrieNode::new(key.clone(), depth));
                    let c = t.nodes.len() - 1;
                    t.nodes[node].children.insert(key, c);
                    c
                }
            };
        }
        t.nodes[node].is_terminal = true;
    }
    finalize(&mut t);
    t
}

/// `_trie_finalize`: failure and dictionary-suffix links, breadth first.
fn finalize(t: &mut BuiltTrie) {
    // Every node's lookup key, `_de_norm(child.str)`, made up front.
    let keys: Vec<String> = t.nodes.iter().map(|n| de_norm_cow(&n.str, t.case_fold).into_owned()).collect();
    let mut queue = std::collections::VecDeque::from([0usize]);
    while let Some(node) = queue.pop_front() {
        let children: Vec<usize> = t.nodes[node].children.values().copied().collect();
        for child in children {
            queue.push_back(child);
            // The walk only reads nodes above `child`, so the link is set
            // once at the end (the last value the reference assigns).
            let found = {
                let key = &keys[child];
                let mut found = None;
                let mut trie = node;
                while let Some(f) = t.nodes[trie].failure_link {
                    found = t.nodes[f].children.get(key.as_str()).copied();
                    if found.is_some() {
                        break;
                    }
                    trie = f;
                }
                found
            };
            t.nodes[child].failure_link = found;
            if t.nodes[child].failure_link.is_none() {
                t.nodes[child].failure_link = Some(0);
            }
            let mut trie = t.nodes[child].failure_link;
            while let Some(n) = trie {
                if t.nodes[n].is_terminal {
                    t.nodes[child].dict_suffix_link = Some(n);
                    break;
                }
                trie = t.nodes[n].failure_link;
            }
        }
    }
}

/// A token's trie key: `_de_norm(token.str, case_fold)`.
#[inline]
fn token_key<'t>(tok: &'t super::Token, case_fold: bool) -> std::borrow::Cow<'t, str> {
    if case_fold {
        std::borrow::Cow::Borrowed(tok.folded())
    } else {
        de_norm_cow(&tok.str, false)
    }
}

/// `trie_walk_step` on an already normalized key.
fn walk_step(trie: &BuiltTrie, mut node: usize, key: &str) -> usize {
    loop {
        if let Some(&c) = trie.nodes[node].children.get(key) {
            return c;
        }
        match trie.nodes[node].failure_link {
            Some(f) => node = f,
            None => return node,
        }
    }
}

/// `aho_corasick_tokens`: the shortest earliest match anywhere in the tokens.
pub fn aho_corasick_tokens<'a>(trie: &BuiltTrie, tokens: TokenView<'a>) -> Option<TokenView<'a>> {
    let tokens = if trie.primary_slot { tokens.reverse() } else { tokens };
    let mut matched: Option<TokenView<'a>> = None;
    let mut earliest: i64 = -1;
    let mut node = 0usize;
    for (index, tok) in tokens.iter().enumerate() {
        let index = index as i64;
        node = walk_step(trie, node, &token_key(tok, trie.case_fold));
        let n = &trie.nodes[node];
        let depth = if n.is_terminal { n.depth } else { 0 };
        if depth > 0 && (earliest < 0 || index - depth + 1 <= earliest) {
            earliest = index - depth + 1;
            let v = tokens.slice(earliest, index + 1);
            matched = Some(if trie.primary_slot { v.reverse() } else { v });
        }
        let kb_depth = n.dict_suffix_link.map(|k| trie.nodes[k].depth).unwrap_or(0);
        if kb_depth > 0 && (earliest < 0 || index - kb_depth + 1 <= earliest) {
            earliest = index - kb_depth + 1;
            let v = tokens.slice(earliest, index + 1);
            matched = Some(if trie.primary_slot { v.reverse() } else { v });
        }
        if earliest >= 0 && index - n.depth + 1 > earliest {
            break;
        }
    }
    matched
}

/// `trie_prefix_match`: the longest terminal prefix, as a view.
pub fn trie_prefix_match<'a>(trie: &BuiltTrie, tokens: TokenView<'a>) -> Option<TokenView<'a>> {
    let tokens = if trie.primary_slot { tokens.reverse() } else { tokens };
    let mut matched = None;
    let mut node = 0usize;
    for (index, tok) in tokens.iter().enumerate() {
        if trie.nodes[node].children.is_empty() {
            break;
        }
        let Some(&next) = trie.nodes[node].children.get(token_key(tok, trie.case_fold).as_ref()) else { break };
        node = next;
        if trie.nodes[node].is_terminal {
            let v = tokens.slice(0, index as i64 + 1);
            matched = Some(if trie.primary_slot { v.reverse() } else { v });
        }
    }
    matched
}

pub fn trie_full_match(trie: &BuiltTrie, tokens: TokenView) -> bool {
    trie_prefix_match(trie, tokens).map(|m| m.length == tokens.length).unwrap_or(false)
}
