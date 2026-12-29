//! Rectangles, geometry predicates and ordering keys (`model/rects.py`).
//! PDF coordinates: y grows upward, so `top > bottom`.

use crate::py::{self, max_nan, min_nan};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rect {
    pub left: f64,
    pub right: f64,
    pub top: f64,
    /// The bottom edge.
    pub primary_slot: f64,
}

impl Rect {
    pub const fn new(left: f64, right: f64, top: f64, bottom: f64) -> Rect {
        Rect { left, right, top, primary_slot: bottom }
    }

    pub fn contains(&self, o: &Rect) -> bool {
        self.left <= o.left && self.right >= o.right && self.top >= o.top && self.primary_slot <= o.primary_slot
    }
}

/// The inverted rectangle accumulators start from.
pub const EMPTY_RECT: Rect = Rect::new(f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY, f64::INFINITY);

/// Anything with a bounding box: `Rect` itself, or an owner of one (`Bounded`).
pub trait Bounded {
    fn rect(&self) -> &Rect;

    #[inline]
    fn left_edge(&self) -> f64 {
        self.rect().left
    }
    #[inline]
    fn right_edge(&self) -> f64 {
        self.rect().right
    }
    #[inline]
    fn top_edge(&self) -> f64 {
        self.rect().top
    }
    #[inline]
    fn bottom_edge(&self) -> f64 {
        self.rect().primary_slot
    }
    #[inline]
    fn bbox_width(&self) -> f64 {
        max_nan(0.0, self.rect().right - self.rect().left)
    }
    #[inline]
    fn bbox_height(&self) -> f64 {
        max_nan(0.0, self.rect().top - self.rect().primary_slot)
    }
    #[inline]
    fn area(&self) -> f64 {
        self.bbox_width() * self.bbox_height()
    }
    #[inline]
    fn center_x(&self) -> f64 {
        (self.rect().left + self.rect().right) / 2.0
    }
    #[inline]
    fn center_y(&self) -> f64 {
        (self.rect().top + self.rect().primary_slot) / 2.0
    }
}

impl Bounded for Rect {
    #[inline]
    fn rect(&self) -> &Rect {
        self
    }
}

pub fn rect_union(a: &Rect, b: &Rect) -> Rect {
    Rect::new(
        min_nan(a.left, b.left),
        max_nan(a.right, b.right),
        max_nan(a.top, b.top),
        min_nan(a.primary_slot, b.primary_slot),
    )
}

pub fn rect_intersection(a: &Rect, b: &Rect) -> Rect {
    Rect::new(
        max_nan(a.left, b.left),
        min_nan(a.right, b.right),
        min_nan(a.top, b.top),
        max_nan(a.primary_slot, b.primary_slot),
    )
}

/// `(left, right, -top, -bottom)`.
#[inline]
pub fn left_edge_key<B: Bounded + ?Sized>(b: &B) -> [f64; 4] {
    [b.left_edge(), b.right_edge(), -b.top_edge(), -b.bottom_edge()]
}

/// `(-top, -bottom, left, right)`.
#[inline]
pub fn reading_order_key<B: Bounded + ?Sized>(b: &B) -> [f64; 4] {
    [-b.top_edge(), -b.bottom_edge(), b.left_edge(), b.right_edge()]
}

/// Larger magnitude over smaller, with IEEE division by zero.
pub fn magnitude_ratio(value: f64, other: f64) -> f64 {
    let (num, den) = if value.abs() > other.abs() { (value, other) } else { (other, value) };
    if den != 0.0 {
        return num / den;
    }
    if num == 0.0 || num.is_nan() {
        return f64::NAN;
    }
    f64::INFINITY.copysign(num) * 1.0f64.copysign(den)
}

pub fn same_x_extent<A: Bounded + ?Sized, B: Bounded + ?Sized>(a: &A, b: &B, tol: f64) -> bool {
    (a.left_edge() - b.left_edge()).abs() <= tol && (a.right_edge() - b.right_edge()).abs() <= tol
}

pub fn same_y_extent<A: Bounded + ?Sized, B: Bounded + ?Sized>(a: &A, b: &B, tol: f64) -> bool {
    (a.top_edge() - b.top_edge()).abs() <= tol && (a.bottom_edge() - b.bottom_edge()).abs() <= tol
}

pub fn intervals_overlap(a0: f64, a1: f64, b0: f64, b1: f64) -> bool {
    (a0 <= b0 && b0 <= a1) || (b0 <= a0 && a0 <= b1)
}

pub fn y_overlaps<A: Bounded + ?Sized, B: Bounded + ?Sized>(a: &A, b: &B) -> bool {
    intervals_overlap(a.bottom_edge(), a.top_edge(), b.bottom_edge(), b.top_edge())
}

pub fn left_aligned<A: Bounded + ?Sized, B: Bounded + ?Sized>(a: &A, b: &B, tol: f64) -> bool {
    (a.left_edge() - b.left_edge()).abs() <= tol
}

pub fn right_aligned<A: Bounded + ?Sized, B: Bounded + ?Sized>(a: &A, b: &B, tol: f64) -> bool {
    (a.right_edge() - b.right_edge()).abs() <= tol
}

#[inline]
fn sign(x: f64) -> i32 {
    if x > 0.0 {
        1
    } else if x < 0.0 {
        -1
    } else {
        0
    }
}

pub fn center_aligned<A: Bounded + ?Sized, B: Bounded + ?Sized>(a: &A, b: &B, tol: f64) -> bool {
    let dl = a.left_edge() - b.left_edge();
    let dr = a.right_edge() - b.right_edge();
    if sign(dl) != -sign(dr) {
        return false;
    }
    (a.center_x() - b.center_x()).abs() <= py::max(tol, py::min(dl.abs(), dr.abs()) / 2.0)
}

pub fn x_aligned<A: Bounded + ?Sized, B: Bounded + ?Sized>(a: &A, b: &B, tol: f64) -> bool {
    left_aligned(a, b, tol) || right_aligned(a, b, tol) || center_aligned(a, b, tol)
}

pub fn x_centers_close<A: Bounded + ?Sized, B: Bounded + ?Sized>(a: &A, b: &B) -> bool {
    (b.center_x() - a.center_x()).abs() <= py::max(1.0, b.bbox_width() / 10.0)
}
