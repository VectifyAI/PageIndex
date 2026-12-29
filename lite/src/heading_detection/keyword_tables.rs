//! Dictionary-backed keyword tries, keyword sets and numbering tables
//! (`heading_detection/keyword_tables.py`).

use crate::hash::HashSet;
use std::sync::OnceLock;

use crate::classification::{dict_trie, dict_words};
use crate::tokens::{build_trie, BuiltTrie, TrieConfig};
use crate::unicode::{is_number, is_ws, lower, strip_diacritics};

pub const FOLD: TrieConfig = TrieConfig { primary_slot: false, secondary_slot: true };

macro_rules! trie {
    ($name:ident, $doc:literal, $init:expr) => {
        #[doc = $doc]
        pub fn $name() -> &'static BuiltTrie {
            static T: OnceLock<BuiltTrie> = OnceLock::new();
            T.get_or_init(|| $init)
        }
    };
}

trie!(section_keywords_trie, "`SECTION_KEYWORDS_TRIE`", dict_trie("section_keywords"));
trie!(abstract_keywords_trie, "`ABSTRACT_KEYWORDS_TRIE`", dict_trie("abstract_keywords"));
trie!(references_trie, "`REFERENCES_TRIE`", dict_trie("references"));
trie!(chapter_words_trie, "`CHAPTER_WORDS_TRIE`", dict_trie("chapter_words"));
trie!(appendix_keywords_trie, "`APPENDIX_KEYWORDS_TRIE`", dict_trie("appendix_keywords"));
trie!(
    equation_keywords_trie,
    "`EQUATION_KEYWORDS_TRIE`",
    build_trie(
        [
            "equation", "equation.", "eqn", "eqn.", "eq", "eq.", "ecuación", "equação", "gleichung", "equazione", "ekvation", "yhtälö",
            "ligning", "persamaan", "denklem", "ecuația", "equació", "rovnica", "rovnice", "równanie", "vergelijking", "jednadžba", "jöfnu",
            "võrrand", "vienādojums", "lygtis", "enačba", "egyenlet", "phương trình", "εξίσωση", "方程", "방정식", "уравнение", "рівняння",
            "раўнанне", "једначина",
        ],
        FOLD
    )
);

pub use crate::classification::{appendix_section_trie, box_keyword_trie, introduction_section_trie, keywords_section_trie};

/// `ABSTRACT_KEYWORDS_SET`: lowercased, diacritics stripped.
pub fn abstract_keywords_set() -> &'static HashSet<String> {
    static S: OnceLock<HashSet<String>> = OnceLock::new();
    S.get_or_init(|| dict_words("abstract_keywords").into_iter().map(|t| strip_diacritics(&lower(t))).collect())
}

/// `REFERENCES_SET`: lowercased.
pub fn references_set() -> &'static HashSet<String> {
    static S: OnceLock<HashSet<String>> = OnceLock::new();
    S.get_or_init(|| dict_words("references").into_iter().map(lower).collect())
}

/// `NUMBERED_PREFIX_RE.match(text)`: group 1, a leading `[1-9１-９]` and the
/// numeric code points after it, then one of ` .-`, then whitespace or `\p{Lu}`.
pub fn numbered_prefix(text: &str) -> Option<&str> {
    let mut it = text.char_indices();
    let (_, c0) = it.next()?;
    if !(('1'..='9').contains(&c0) || ('１'..='９').contains(&c0)) {
        return None;
    }
    let mut end = c0.len_utf8();
    let mut sep = None;
    for (i, c) in it.by_ref() {
        if is_number(c) {
            end = i + c.len_utf8();
            continue;
        }
        sep = Some(c);
        break;
    }
    if !matches!(sep, Some(' ' | '.' | '-')) {
        return None;
    }
    let (_, next) = it.next()?;
    if is_ws(next) || crate::unicode::category(next) == crate::unicode::Gc::Lu {
        Some(&text[..end])
    } else {
        None
    }
}

/// `DEAD_DIGIT_RE.match(text)` (`re`): `^.p\{Number\}+.$`, a literal pattern.
pub fn dead_digit(text: &str) -> bool {
    let chars: Vec<char> = text.chars().collect();
    if chars.is_empty() || chars[0] == '\n' {
        return false;
    }
    let lit: Vec<char> = "p{Number".chars().collect();
    if chars.len() < 1 + lit.len() || chars[1..1 + lit.len()] != lit[..] {
        return false;
    }
    let rest = &chars[1 + lit.len()..];
    let ok = |r: &[char]| r.len() >= 2 && r[..r.len() - 1].iter().all(|&c| c == '}') && r[r.len() - 1] != '\n';
    ok(rest) || (rest.last() == Some(&'\n') && ok(&rest[..rest.len() - 1]))
}

/// `ENGLISH_WORD_TO_NUMBER`.
pub fn english_word_to_number(s: &str) -> Option<f64> {
    const W: [&str; 20] = [
        "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen",
        "sixteen", "seventeen", "eighteen", "nineteen", "twenty",
    ];
    W.iter().position(|&w| w == s).map(|i| (i + 1) as f64)
}

/// `ROMAN_NUMERAL_MAP`.
pub fn roman_numeral(s: &str) -> Option<f64> {
    const R: [&str; 20] = [
        "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII", "XIII", "XIV", "XV", "XVI", "XVII", "XVIII", "XIX", "XX",
    ];
    R.iter().position(|&w| w == s).map(|i| (i + 1) as f64)
}

/// `FORMULA_CHAR_WEIGHTS`.
pub fn formula_char_weight(s: &str) -> Option<f64> {
    Some(match s {
        "=" => 10.0,
        "{" | "}" | "+" => 5.0,
        "/" | "*" => 3.0,
        "-" | "~" | "[" | "]" | "(" | ")" => 1.0,
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn regexes() {
        assert_eq!(numbered_prefix("12. Foo"), Some("12"));
        assert_eq!(numbered_prefix("1 Intro"), Some("1"));
        assert_eq!(numbered_prefix("1 intro"), None);
        assert_eq!(numbered_prefix("0 Intro"), None);
        assert_eq!(numbered_prefix("1-  x"), Some("1"));
        assert!(dead_digit("(p{Number})"));
        assert!(dead_digit("(p{Number}}}x\n"));
        assert!(!dead_digit("(p{Number}"));
    }
}
