//! Python semantics the port has to keep: builtin `max`/`min` (which keep
//! the first argument unless the next one compares strictly greater/less, so
//! NaN handling depends on argument order), `sum` over floats (Neumaier
//! compensated since Python 3.12), tuple ordering, and stable sorting by a
//! `<` predicate.

/// Python `max(a, b)`: `b` only if `b > a`.
#[inline]
pub fn max(a: f64, b: f64) -> f64 {
    if b > a {
        b
    } else {
        a
    }
}

/// Python `min(a, b)`: `b` only if `b < a`.
#[inline]
pub fn min(a: f64, b: f64) -> f64 {
    if b < a {
        b
    } else {
        a
    }
}

/// Python `max(a, b, c)`.
#[inline]
pub fn max3(a: f64, b: f64, c: f64) -> f64 {
    max(max(a, b), c)
}

/// `_max_nan_propagating`: NaN if either is NaN, else the larger (`a` on ties).
#[inline]
pub fn max_nan(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a >= b {
        a
    } else {
        b
    }
}

/// `_min_nan_propagating`: NaN if either is NaN, else the smaller (`a` on ties).
#[inline]
pub fn min_nan(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a <= b {
        a
    } else {
        b
    }
}

/// Python `sum()` of floats from the int start 0: CPython's Neumaier
/// compensated summation, the compensation added at the end only when it is
/// nonzero and finite.
pub fn sum<I: IntoIterator<Item = f64>>(items: I) -> f64 {
    let mut hi = 0.0f64;
    let mut lo = 0.0f64;
    for x in items {
        let t = hi + x;
        if hi.abs() >= x.abs() {
            lo += (hi - t) + x;
        } else {
            lo += (x - t) + hi;
        }
        hi = t;
    }
    if lo != 0.0 && lo.is_finite() {
        hi + lo
    } else {
        hi
    }
}

/// Python tuple `<` over floats: the first pair that is not `==` decides by `<`.
#[inline]
pub fn tuple_lt(a: &[f64], b: &[f64]) -> bool {
    for (x, y) in a.iter().zip(b) {
        if x == y {
            continue;
        }
        return x < y;
    }
    a.len() < b.len()
}

/// Python tuple `==` over floats (NaN never equal: keys are fresh objects).
#[inline]
pub fn tuple_eq(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x == y)
}

/// Stable sort by a strict `<` predicate, as Python's `list.sort` uses it.
/// A merge sort that never panics on an inconsistent order (NaN keys); for a
/// consistent order the result is the unique stable order, as in CPython.
pub fn sort_by_lt<T, F: FnMut(&T, &T) -> bool>(v: &mut Vec<T>, mut lt: F) {
    let n = v.len();
    if n < 2 {
        return;
    }
    // Insertion sort for small inputs; merge sort above.
    if n <= 20 {
        for i in 1..n {
            let mut j = i;
            while j > 0 && lt(&v[j], &v[j - 1]) {
                v.swap(j, j - 1);
                j -= 1;
            }
        }
        return;
    }
    let mut idx: Vec<usize> = (0..n).collect();
    let mut buf: Vec<usize> = vec![0; n];
    let mut width = 1;
    // Bottom-up merge over indices, then permute.
    while width < n {
        let mut start = 0;
        while start < n {
            let mid = (start + width).min(n);
            let end = (start + 2 * width).min(n);
            let (mut i, mut j, mut k) = (start, mid, start);
            while i < mid && j < end {
                if lt(&v[idx[j]], &v[idx[i]]) {
                    buf[k] = idx[j];
                    j += 1;
                } else {
                    buf[k] = idx[i];
                    i += 1;
                }
                k += 1;
            }
            while i < mid {
                buf[k] = idx[i];
                i += 1;
                k += 1;
            }
            while j < end {
                buf[k] = idx[j];
                j += 1;
                k += 1;
            }
            start = end;
        }
        std::mem::swap(&mut idx, &mut buf);
        width *= 2;
    }
    let mut taken: Vec<Option<T>> = v.drain(..).map(Some).collect();
    for i in idx {
        v.push(taken[i].take().unwrap());
    }
}

/// Lexicographic float-tuple comparison; `Equal` for `==` pairs (and NaN,
/// which callers rule out first).
#[inline]
pub fn tuple_cmp(a: &[f64], b: &[f64]) -> std::cmp::Ordering {
    use std::cmp::Ordering::*;
    for (x, y) in a.iter().zip(b) {
        if x < y {
            return Less;
        }
        if x > y {
            return Greater;
        }
    }
    a.len().cmp(&b.len())
}

/// Stable sort by a float-tuple key, with Python tuple ordering.
///
/// Without NaN, tuple `<` is a strict weak order, and a stable sort by a
/// strict weak order has one result: CPython's. So the keys are sorted with
/// std's stable sort over indices (the elements, often whole lines, move once,
/// and not at all when already in order). With NaN the order is inconsistent
/// and only [`sort_by_lt`]'s merge sort reproduces the reference.
pub fn sort_by_key_tuple<T, const N: usize, F: Fn(&T) -> [f64; N]>(v: &mut Vec<T>, key: F) {
    let n = v.len();
    if n < 2 {
        return;
    }
    let keys: Vec<[f64; N]> = v.iter().map(&key).collect();
    if keys.iter().any(|k| k.iter().any(|x| x.is_nan())) {
        let mut keyed: Vec<([f64; N], T)> = keys.into_iter().zip(v.drain(..)).collect();
        sort_by_lt(&mut keyed, |a, b| tuple_lt(&a.0, &b.0));
        v.extend(keyed.into_iter().map(|(_, x)| x));
        return;
    }
    if keys.windows(2).all(|w| !tuple_lt(&w[1], &w[0])) {
        return;
    }
    let mut keyed: Vec<([f64; N], u32)> = keys.into_iter().zip(0..n as u32).collect();
    keyed.sort_by(|a, b| tuple_cmp(&a.0, &b.0));
    permute(v, keyed.iter().map(|k| k.1 as usize));
}

/// Reorder `v` so that position `j` holds the element at `order[j]`, moving
/// each element once. `order` must be a permutation of `0..v.len()`.
fn permute<T>(v: &mut Vec<T>, order: impl ExactSizeIterator<Item = usize>) {
    let n = v.len();
    assert_eq!(order.len(), n);
    let mut out: Vec<T> = Vec::with_capacity(n);
    let mut seen = vec![false; n];
    // SAFETY: `v`'s length is set to 0 first, so its elements are owned only
    // by the reads below; each index is read once (checked by `seen`, before
    // the read, so a bad permutation panics with nothing read twice), and
    // `out` has room for all `n`, so `push` cannot reallocate or panic.
    // On a panic mid-way the unread elements leak, which is safe.
    unsafe {
        v.set_len(0);
        let src = v.as_ptr();
        for i in order {
            assert!(i < n && !seen[i], "not a permutation");
            seen[i] = true;
            out.push(std::ptr::read(src.add(i)));
        }
    }
    *v = out;
}

/// `sorted()` of floats ascending: see [`sort_by_key_tuple`] for why std's
/// stable sort is exact when there is no NaN.
pub fn sort_floats(v: &mut Vec<f64>) {
    if v.iter().any(|x| x.is_nan()) {
        sort_by_lt(v, |a, b| a < b);
    } else {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    }
}

/// `bisect_left` over a sorted key list: the first index whose key is not `< x`.
pub fn bisect_left<K, F: Fn(&K) -> bool>(len: usize, at: impl Fn(usize) -> K, lt_x: F) -> usize {
    let (mut lo, mut hi) = (0, len);
    while lo < hi {
        let mid = (lo + hi) / 2;
        if lt_x(&at(mid)) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

/// `bisect_right`: the first index whose key `x` is `<`.
pub fn bisect_right<K, F: Fn(&K) -> bool>(len: usize, at: impl Fn(usize) -> K, x_lt: F) -> usize {
    let (mut lo, mut hi) = (0, len);
    while lo < hi {
        let mid = (lo + hi) / 2;
        if x_lt(&at(mid)) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    lo
}

/// Python `a // b` on ints (floors).
#[inline]
pub fn floor_div(a: i64, b: i64) -> i64 {
    let q = a / b;
    if (a % b != 0) && ((a < 0) != (b < 0)) {
        q - 1
    } else {
        q
    }
}

/// `math.floor(x)` as a float (Python returns an int; callers only use its value).
#[inline]
pub fn floor(x: f64) -> f64 {
    x.floor()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn max_min_order() {
        assert!(max(f64::NAN, 1.0).is_nan());
        assert_eq!(max(1.0, f64::NAN), 1.0);
        assert_eq!(min(1.0, f64::NAN), 1.0);
        assert!(max_nan(1.0, f64::NAN).is_nan());
    }

    #[test]
    fn neumaier() {
        assert_eq!(sum([0.1; 10]), 1.0);
        assert_eq!(sum([1e100, 1.0, -1e100]), 1.0);
    }

    #[test]
    fn stable_sort() {
        let mut v: Vec<(i32, i32)> = (0..100).map(|i| (i % 7, i)).collect();
        sort_by_lt(&mut v, |a, b| a.0 < b.0);
        for w in v.windows(2) {
            assert!(w[0].0 < w[1].0 || (w[0].0 == w[1].0 && w[0].1 < w[1].1));
        }
    }
}
