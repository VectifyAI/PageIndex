//! The Jenkins lookup2 string hash (`tokens/hashing.py`), on Python's
//! unbounded ints: sums stay wide until a xor or shift folds them to 32 bits.

#[inline]
fn to_u32(n: i64) -> i64 {
    n & 0xFFFF_FFFF
}

#[inline]
fn to_i32(n: i64) -> i64 {
    let n = n & 0xFFFF_FFFF;
    if n >= 0x8000_0000 {
        n - 0x1_0000_0000
    } else {
        n
    }
}

#[inline]
fn xor(a: i64, b: i64) -> i64 {
    to_i32(to_u32(a) ^ to_u32(b))
}

#[inline]
fn shl(a: i64, s: i64) -> i64 {
    to_i32((to_u32(a) << (s & 31)) & 0xFFFF_FFFF)
}

#[inline]
fn shr(a: i64, s: i64) -> i64 {
    to_u32(a) >> (s & 31)
}

#[inline]
fn signed_word(b: &[u8], off: usize) -> i64 {
    let s = |x: u8| x as i8 as i64;
    s(b[off]) + (s(b[off + 1]) << 8) + (s(b[off + 2]) << 16) + (s(b[off + 3]) << 24)
}

fn mix(m: &mut [i64; 3]) -> i64 {
    let (mut a, mut b, mut c) = (m[0], m[1], m[2]);
    a = xor(a - b - c, shr(c, 13));
    b = xor(b - c - a, shl(a, 8));
    c -= a;
    c = xor(c - b, shr(b, 13));
    a -= b;
    a -= c;
    a = xor(a, shr(c, 12));
    b = xor(b - c - a, shl(a, 16));
    c -= a;
    c = xor(c - b, shr(b, 5));
    a -= b;
    a -= c;
    a = xor(a, shr(c, 3));
    b = xor(b - c - a, shl(a, 10));
    c -= a;
    c = xor(c - b, shr(b, 15));
    *m = [a, b, c];
    c
}

/// `jenkins_hash`: lookup2 over the text's UTF-8 bytes (what the UTF-16 walk
/// gives for any text without lone surrogates), a signed 32-bit value.
pub fn jenkins_hash(text: &str) -> i64 {
    let b = text.as_bytes();
    let n = b.len();
    let mut m: [i64; 3] = [-1640531527, -1640531527, 314159265];
    let mut off = 0usize;
    let mut k = n;
    while k >= 12 {
        m[0] += signed_word(b, off);
        m[1] += signed_word(b, off + 4);
        m[2] += signed_word(b, off + 8);
        mix(&mut m);
        k -= 12;
        off += 12;
    }
    m[2] += n as i64;
    let byte = |i: usize| b[off + i] as i64;
    if k >= 11 {
        m[2] += shl(byte(10), 24);
    }
    if k >= 10 {
        m[2] += byte(9) << 16;
    }
    if k >= 9 {
        m[2] += byte(8) << 8;
    }
    if k >= 8 {
        m[1] += signed_word(b, off + 4);
        m[0] += signed_word(b, off);
    } else if k >= 4 {
        if k >= 7 {
            m[1] += byte(6) << 16;
        }
        if k >= 6 {
            m[1] += byte(5) << 8;
        }
        if k >= 5 {
            m[1] += byte(4);
        }
        m[0] += signed_word(b, off);
    } else {
        if k >= 3 {
            m[0] += byte(2) << 16;
        }
        if k >= 2 {
            m[0] += byte(1) << 8;
        }
        if k >= 1 {
            m[0] += byte(0);
        }
    }
    mix(&mut m)
}

#[cfg(test)]
mod tests {
    use super::jenkins_hash;

    #[test]
    fn known_values() {
        // From pageindex.flash.tokens.jenkins_hash.
        for (s, h) in super::tests_data::CASES {
            assert_eq!(jenkins_hash(s), *h, "{s:?}");
        }
    }
}

#[cfg(test)]
mod tests_data {
    pub const CASES: &[(&str, i64)] = &[
        ("", 1539411136),
        ("a", 1008794254),
        ("abc", -617246688),
        ("Hello world", -372221232),
        ("exactly12chr", 1049562731),
        ("thirteen chars", 1080624066),
        ("Ünïcödé 文字 😀 test string that is long", -1562214224),
        ("xxxxxxxxxxxxxxxxxxxxxxx", 1750944398),
        ("ÿÿÿÿÿÿÿÿÿÿÿ", -1470724465),
    ];
}
