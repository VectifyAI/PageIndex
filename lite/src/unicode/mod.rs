//! Unicode the way flash's Python sees it: `unicodedata.category` from a table
//! generated from the reference Python (see `tables.rs`), normalization from
//! `unicode-normalization` pinned to the same Unicode version, and flash's own
//! whitespace set.

mod tables;

use unicode_normalization::UnicodeNormalization;

pub use tables::{SCRIPT_BUCKET_TABLE, UNIDATA_VERSION};

/// `unicodedata.category` values, in the order of the generated table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Gc {
    Cn, Lu, Ll, Lt, Lm, Lo, Mn, Mc, Me, Nd, Nl, No, Pc, Pd, Ps, Pe,
    Pi, Pf, Po, Sm, Sc, Sk, So, Zs, Zl, Zp, Cc, Cf, Cs, Co,
}

const GCS: [Gc; 30] = [
    Gc::Cn, Gc::Lu, Gc::Ll, Gc::Lt, Gc::Lm, Gc::Lo, Gc::Mn, Gc::Mc, Gc::Me, Gc::Nd, Gc::Nl, Gc::No,
    Gc::Pc, Gc::Pd, Gc::Ps, Gc::Pe, Gc::Pi, Gc::Pf, Gc::Po, Gc::Sm, Gc::Sc, Gc::Sk, Gc::So, Gc::Zs,
    Gc::Zl, Gc::Zp, Gc::Cc, Gc::Cf, Gc::Cs, Gc::Co,
];

/// `unicodedata.category(c)`.
#[inline]
pub fn category(c: char) -> Gc {
    let cp = c as u32;
    if cp < 0x80 {
        return ascii_category(cp as u8);
    }
    if cp < 0x10000 {
        return GCS[GC_BMP[cp as usize] as usize];
    }
    let runs = &tables::GC_RUNS;
    // Last run starting at or before cp.
    let i = runs.partition_point(|&(start, _)| start <= cp) - 1;
    GCS[runs[i].1 as usize]
}

/// The categories of the Basic Multilingual Plane, expanded from the runs at
/// compile time (64 KiB), so the common case is one load, not a binary search.
static GC_BMP: [u8; 0x10000] = {
    let runs = &tables::GC_RUNS;
    let mut t = [0u8; 0x10000];
    let mut r = 0;
    let mut cp = 0usize;
    while cp < 0x10000 {
        while r + 1 < runs.len() && runs[r + 1].0 as usize <= cp {
            r += 1;
        }
        t[cp] = runs[r].1;
        cp += 1;
    }
    t
};

#[inline]
fn ascii_category(b: u8) -> Gc {
    match b {
        b'a'..=b'z' => Gc::Ll,
        b'A'..=b'Z' => Gc::Lu,
        b'0'..=b'9' => Gc::Nd,
        b' ' => Gc::Zs,
        0..=0x1f | 0x7f => Gc::Cc,
        b'_' => Gc::Pc,
        b'-' => Gc::Pd,
        b'(' | b'[' | b'{' => Gc::Ps,
        b')' | b']' | b'}' => Gc::Pe,
        b'+' | b'<' | b'=' | b'>' | b'|' | b'~' => Gc::Sm,
        b'$' => Gc::Sc,
        b'^' | b'`' => Gc::Sk,
        _ => Gc::Po, // ! " # % & ' * , . / : ; ? @ \
    }
}

/// `\p{Number}`: Nd, Nl or No.
#[inline]
pub fn is_number(c: char) -> bool {
    matches!(category(c), Gc::Nd | Gc::Nl | Gc::No)
}

/// flash's whitespace set (`_UNICODE_WHITESPACE_CHARS`): WhiteSpace plus BOM,
/// without U+001C..U+001F and U+0085 that Python's `str.strip` also strips.
#[inline]
pub fn is_ws(c: char) -> bool {
    matches!(
        c,
        '\t' | '\n' | '\x0b' | '\x0c' | '\r' | ' ' | '\u{a0}' | '\u{1680}' | '\u{2000}'..='\u{200a}'
            | '\u{2028}' | '\u{2029}' | '\u{202f}' | '\u{205f}' | '\u{3000}' | '\u{feff}'
    )
}

/// `_trim_unicode_ws`.
#[inline]
pub fn trim_ws(s: &str) -> &str {
    s.trim_matches(is_ws)
}

pub fn nfc(s: &str) -> String {
    // A quick-check "yes" is definitive: the string is its own NFC.
    if unicode_normalization::is_nfc_quick(s.chars()) == unicode_normalization::IsNormalized::Yes {
        return s.to_string();
    }
    s.nfc().collect()
}

pub fn nfd(s: &str) -> String {
    s.nfd().collect()
}

pub fn nfkc(s: &str) -> String {
    s.nfkc().collect()
}

/// Python `str.lower()` (Rust's full lowercase mapping, final sigma included).
pub fn lower(s: &str) -> String {
    if s.is_ascii() {
        return s.to_ascii_lowercase();
    }
    s.to_lowercase()
}

/// `_strip_diacritics`: NFC of NFD with U+0300..U+036F removed.
pub fn strip_diacritics(s: &str) -> String {
    use unicode_normalization::{is_nfd_quick, IsNormalized};
    if s.is_ascii() {
        return s.to_string();
    }
    // Already NFD (quick check "yes" is definitive) and no mark to strip:
    // the result is NFC of the string itself, which `nfc` short-cuts too.
    if is_nfd_quick(s.chars()) == IsNormalized::Yes && !s.chars().any(|c| ('\u{300}'..='\u{36f}').contains(&c)) {
        return nfc(s);
    }
    let stripped: String = s.nfd().filter(|c| !('\u{300}'..='\u{36f}').contains(c)).collect();
    nfc(&stripped)
}

/// Code-point length, Python `len(str)`.
#[inline]
pub fn py_len(s: &str) -> usize {
    s.chars().count()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn categories() {
        assert_eq!(UNIDATA_VERSION, "16.0.0");
        assert_eq!(category('a'), Gc::Ll);
        assert_eq!(category('\u{4e00}'), Gc::Lo);
        assert_eq!(category('\u{300}'), Gc::Mn);
        assert_eq!(category('\u{10ffff}'), Gc::Cn);
        assert_eq!(category('\u{3000}'), Gc::Zs);
        // The BMP table agrees with the runs everywhere.
        for cp in 0x80u32..0x10000 {
            if let Some(c) = char::from_u32(cp) {
                let runs = &tables::GC_RUNS;
                let i = runs.partition_point(|&(start, _)| start <= cp) - 1;
                assert_eq!(category(c), GCS[runs[i].1 as usize], "{cp:#x}");
            }
        }
        for b in 0u8..0x80 {
            let cp = b as u32;
            let runs = &tables::GC_RUNS;
            let i = runs.partition_point(|&(start, _)| start <= cp) - 1;
            assert_eq!(ascii_category(b), GCS[runs[i].1 as usize], "{b:#x}");
        }
    }
}
