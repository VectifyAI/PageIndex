//! Dictionary-backed keyword tries and the two regexes (`keyword_tables.py`).

use std::sync::OnceLock;

use serde_json::Value;

use crate::tokens::{aho_corasick_tokens, build_trie, BuiltTrie, TokenView, TrieConfig};
use crate::unicode::{is_number, is_ws, strip_diacritics};

static DICTIONARIES: &str = include_str!("../../data/dictionaries.json");
static BOILERPLATE_PHRASES: &str = include_str!("../../data/boilerplate_phrases.json");

const FOLD: TrieConfig = TrieConfig { primary_slot: false, secondary_slot: true };

fn dicts() -> &'static serde_json::Map<String, Value> {
    static D: OnceLock<serde_json::Map<String, Value>> = OnceLock::new();
    D.get_or_init(|| serde_json::from_str(DICTIONARIES).expect("dictionaries.json"))
}

/// `_DICTS.get(key, [])`.
pub fn dict_words(key: &str) -> Vec<&'static str> {
    match dicts().get(key) {
        Some(Value::Array(a)) => a.iter().map(|v| v.as_str().expect("dictionary string")).collect(),
        _ => Vec::new(),
    }
}

/// `_dict_trie`.
pub fn dict_trie(key: &str) -> BuiltTrie {
    build_trie(dict_words(key), FOLD)
}

macro_rules! trie {
    ($name:ident, $doc:literal, $init:expr) => {
        #[doc = $doc]
        pub fn $name() -> &'static BuiltTrie {
            static T: OnceLock<BuiltTrie> = OnceLock::new();
            T.get_or_init(|| $init)
        }
    };
}

trie!(copyright_trie, "`COPYRIGHT_TRIE`", build_trie(["Copyright", "©"], FOLD));
trie!(volume_words_trie, "`VOLUME_WORDS_TRIE`", dict_trie("volume_words"));
trie!(toc_titles_trie, "`TOC_TITLES_TRIE`", dict_trie("toc_titles"));
trie!(figure_keywords_trie, "`FIGURE_KEYWORDS_TRIE`", dict_trie("ai_section_keywords"));
trie!(table_keywords_trie, "`TABLE_KEYWORDS_TRIE`", dict_trie("table_keywords"));
trie!(chart_keywords_trie, "`CHART_KEYWORDS_TRIE`", dict_trie("chart_keywords"));
trie!(appendix_section_trie, "`APPENDIX_SECTION_TRIE`", dict_trie("appendices_dict"));
trie!(introduction_section_trie, "`INTRODUCTION_SECTION_TRIE`", dict_trie("introduction_dict"));
trie!(box_keyword_trie, "`BOX_KEYWORD_TRIE`", build_trie(["box"], FOLD));
trie!(keywords_section_trie, "`KEYWORDS_SECTION_TRIE`", dict_trie("keywords_dict"));
trie!(boilerplate_trie, "`BOILERPLATE_TRIE`: publisher headers and stock acknowledgement openers", {
    let phrases: Vec<String> = serde_json::from_str(BOILERPLATE_PHRASES).expect("boilerplate_phrases.json");
    build_trie(phrases.iter().map(|s| s.as_str()), FOLD)
});

/// `[1-9１-９]`.
#[inline]
fn is_lead_digit(c: char) -> bool {
    ('1'..='9').contains(&c) || ('\u{ff11}'..='\u{ff19}').contains(&c)
}

/// `DOT_LEADER_ROW_RE.search(text)`:
/// `([.][WS]*){5,}[WS]*[1-9１-９]\p{Number}*\Z`. The trailing run of numbers
/// must start with a lead digit (a number before it would not be a dot or
/// space), and the dots-and-spaces run before it must hold five dots.
pub fn dot_leader_row(text: &str) -> bool {
    let mut it = text.chars().rev().peekable();
    let mut first = None;
    while let Some(&c) = it.peek() {
        if !is_number(c) {
            break;
        }
        first = Some(c);
        it.next();
    }
    if !first.is_some_and(is_lead_digit) {
        return false;
    }
    let mut dots = 0;
    for c in it {
        if c == '.' {
            dots += 1;
            if dots >= 5 {
                return true;
            }
        } else if !is_ws(c) {
            break;
        }
    }
    false
}

/// `PAGE_NUMBER_ONLY_RE.match(text)`: `^[ |]*([1-9１-９]\p{Number}*)[ |]*\Z`, group 1.
pub fn page_number_only(text: &str) -> Option<&str> {
    let t = text.trim_start_matches([' ', '|']);
    let mut it = t.char_indices();
    let (_, c) = it.next()?;
    if !is_lead_digit(c) {
        return None;
    }
    let end = t.char_indices().find(|&(i, c)| i > 0 && !is_number(c)).map(|(i, _)| i).unwrap_or(t.len());
    if t[end..].chars().all(|c| c == ' ' || c == '|') {
        Some(&t[..end])
    } else {
        None
    }
}

/// `_search_trie`: the shortest earliest Aho-Corasick match.
#[inline]
pub fn search_trie<'a>(trie: &BuiltTrie, tokens: TokenView<'a>) -> Option<TokenView<'a>> {
    aho_corasick_tokens(trie, tokens).filter(|v| v.length > 0)
}

/// `_normalize_text_key`: diacritics stripped only.
#[inline]
pub fn normalize_text_key(text: &str) -> String {
    strip_diacritics(text)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn regexes() {
        assert!(dot_leader_row("Intro . . . . . 12"));
        assert!(dot_leader_row("Intro.....12"));
        assert!(!dot_leader_row("Intro....12"));
        assert!(!dot_leader_row("Intro.....012"));
        assert!(!dot_leader_row("Intro..... 12a"));
        assert!(dot_leader_row("......\u{ff11}2"));
        assert_eq!(page_number_only(" | 12 |"), Some("12"));
        assert_eq!(page_number_only("012"), None);
        assert_eq!(page_number_only("12a"), None);
        assert_eq!(page_number_only("1²"), Some("1²"));
    }
}
