//! The largest and smallest elements (`max`, `min`, `nanmax`, `argmax`, ...) of contiguous data,
//! folded in lanes that the compiler vectorizes, and on threads for long arrays.
//!
//! Every fold keeps the first of equal elements (`Element::maximum` and its kin do): lane `j`
//! keeps the first extreme of the elements at positions `j`, `j + LANES`, ..., and the lanes are
//! then combined pairwise in a fixed order. Threads take whole runs of lanes, which are combined
//! lane by lane in order, so the result does not depend on the number of threads; it can differ
//! from a plain loop only in which of `0.0` and `-0.0`, or of several NaNs, comes out. The
//! positions (`argmax`, ...) are exact: the extreme of a block is folded first and then looked
//! for.

use crate::kernels::element::Reduce;
use crate::kernels::{par, walk};

/// Lanes of a fold: a few vectors of the widest elements.
const LANES: usize = 16;

/// Elements from which a fold over the whole array is shared among threads.
const GRAIN: usize = 1 << 17;

/// The lanes of `v`, at least `LANES` long, each folded with `op`.
#[inline(always)]
fn lanes<T: Copy>(v: &[T], op: impl Fn(T, T) -> T) -> [T; LANES] {
    let mut acc: [T; LANES] = std::array::from_fn(|j| v[j]);
    let (chunks, rest) = v[LANES..].as_chunks::<LANES>();
    for c in chunks {
        for j in 0..LANES {
            acc[j] = op(acc[j], c[j]);
        }
    }
    for (a, &x) in acc.iter_mut().zip(rest) {
        *a = op(*a, x);
    }
    acc
}

/// `v` (not empty) folded with `op`, which keeps the first of equal elements.
pub(crate) fn fold<T: Reduce>(v: &[T], op: impl Fn(T, T) -> T + Copy + Sync) -> T {
    if v.len() < 2 * LANES {
        return v[1..].iter().fold(v[0], |a, &x| op(a, x));
    }
    let blocks = v.len() / LANES;
    let parts = par::map_pieces(blocks, GRAIN / LANES, |from, to| {
        let end = if to == blocks { v.len() } else { to * LANES };
        let part = &v[from * LANES..end];
        walk::simd(
            #[inline(always)]
            || lanes(part, op),
        )
    });
    let mut acc = parts[0];
    for p in &parts[1..] {
        for j in 0..LANES {
            acc[j] = op(acc[j], p[j]);
        }
    }
    combine(acc, op)
}

/// `row` (not empty) folded with `op` on this thread, in lanes as [`fold`] does.
#[inline(always)]
fn fold_one<T: Copy>(row: &[T], op: impl Fn(T, T) -> T + Copy) -> T {
    if row.len() < 2 * LANES {
        return row[1..].iter().fold(row[0], |a, &x| op(a, x));
    }
    combine(lanes(row, op), op)
}

/// The lanes folded into one, pairwise: lane `j` with lane `j + w` for halving `w`.
#[inline(always)]
fn combine<T: Copy>(mut acc: [T; LANES], op: impl Fn(T, T) -> T) -> T {
    let mut w = LANES / 2;
    while w > 0 {
        for j in 0..w {
            acc[j] = op(acc[j], acc[j + w]);
        }
        w /= 2;
    }
    acc[0]
}

/// Each of the `out.len()` rows of `v`, in C order and not empty, folded with `op`: a reduction
/// over the last axis. Threads take whole rows, so each row comes out as one [`fold`] on one
/// thread would give it.
pub(crate) fn fold_each<T: Reduce>(v: &[T], out: &mut [T], op: impl Fn(T, T) -> T + Copy + Sync) {
    let len = v.len() / out.len();
    let parts = par::map_pieces(out.len(), (GRAIN / len).max(1), |from, to| {
        walk::simd(
            #[inline(always)]
            || {
                // A plain loop: iterator adapters would be compiled apart, without the features.
                let mut part = Vec::with_capacity(to - from);
                for row in v[from * len..to * len].chunks_exact(len) {
                    part.push(fold_one(row, op));
                }
                part
            },
        )
    });
    for (o, x) in out.iter_mut().zip(parts.into_iter().flatten()) {
        *o = x;
    }
}

/// `out[j] = op(out[j], row[j])` for each row of the `rows x out.len()` matrix `m` in C order:
/// a reduction over the first axis.
pub(crate) fn fold_rows<T: Reduce>(m: &[T], out: &mut [T], op: impl Fn(T, T) -> T + Copy) {
    let cols = out.len();
    walk::simd(
        #[inline(always)]
        || {
            for row in m.chunks_exact(cols) {
                for (o, &x) in out.iter_mut().zip(row) {
                    *o = op(*o, x);
                }
            }
        },
    )
}

/// Whether `x` comes before `best` in an `argmax` (`largest`) or `argmin`: NaN is the most
/// extreme, and the first of equals stays.
#[inline(always)]
fn beats<T: Reduce>(x: T, best: T, largest: bool) -> bool {
    if T::FLOAT && best.is_nan() {
        return false;
    }
    (T::FLOAT && x.is_nan()) || if largest { x > best } else { x < best }
}

/// The position of the first element of `v` that equals `m`, or is NaN when `m` is.
#[inline(always)]
fn find<T: Reduce>(v: &[T], m: T) -> Option<usize> {
    #[inline(always)]
    fn first_hit<T: Copy>(v: &[T], hit: impl Fn(T) -> bool) -> Option<usize> {
        // Whole chunks are tested without branches, which vectorizes; the hit is then found
        // in its chunk.
        for (k, c) in v.chunks(256).enumerate() {
            if c.iter().fold(false, |h, &x| h | hit(x)) {
                for (q, d) in c.chunks(16).enumerate() {
                    if d.iter().fold(false, |h, &x| h | hit(x)) {
                        return d.iter().position(|&x| hit(x)).map(|i| k * 256 + q * 16 + i);
                    }
                }
            }
        }
        None
    }
    if T::FLOAT && m.is_nan() {
        first_hit(v, |x: T| x.is_nan())
    } else {
        first_hit(v, |x: T| x == m)
    }
}

/// Elements whose extreme is folded before it is compared with the best one so far.
const BLOCK: usize = 512;

/// The extreme element of `v` (not empty) and its first position. Only the extremes of whole
/// blocks are compared for their place, and only the block that wins is searched: one pass that
/// vectorizes, where one that keeps the position of every element does not.
#[inline(always)]
fn arg_one<T: Reduce>(v: &[T], largest: bool) -> (T, usize) {
    /// Enough registers of the widest vectors to have a result ready in each cycle.
    const WIDE: usize = 64;
    #[inline(always)]
    fn block<T: Copy>(b: &[T; BLOCK], op: impl Fn(T, T) -> T + Copy) -> T {
        let (rows, _) = b.as_chunks::<WIDE>();
        let mut acc = rows[0];
        for row in &rows[1..] {
            for j in 0..WIDE {
                acc[j] = op(acc[j], row[j]);
            }
        }
        let mut few = [acc[0]; LANES];
        for (j, x) in few.iter_mut().enumerate() {
            *x = op(op(acc[j], acc[j + 16]), op(acc[j + 32], acc[j + 48]));
        }
        combine(few, op)
    }
    let (blocks, rest) = v.as_chunks::<BLOCK>();
    let (mut best, mut at) = (v[0], 0);
    for (i, b) in blocks.iter().enumerate() {
        let m = if largest {
            block(b, T::maximum)
        } else {
            block(b, T::minimum)
        };
        if beats(m, best, largest) {
            (best, at) = (m, i * BLOCK);
        }
    }
    if !rest.is_empty() {
        let m = if largest {
            fold_one(rest, T::maximum)
        } else {
            fold_one(rest, T::minimum)
        };
        if beats(m, best, largest) {
            (best, at) = (m, v.len() - rest.len());
        }
    }
    let place = find(&v[at..], best).expect("the extreme is an element");
    (best, at + place)
}

/// The position of the first largest (`largest`) or smallest element of `v` (not empty), NaN
/// counting as the most extreme: `numpy.argmax` and `numpy.argmin`.
pub(crate) fn arg<T: Reduce>(v: &[T], largest: bool) -> usize {
    let one = |from: usize, to: usize| {
        let (x, at) = walk::simd(
            #[inline(always)]
            || arg_one(&v[from..to], largest),
        );
        (x, from + at)
    };
    if v.len() < 2 * GRAIN {
        return one(0, v.len()).1;
    }
    let parts = par::map_pieces(v.len(), GRAIN, one);
    let first = parts[0];
    let better = |a: (T, usize), b: (T, usize)| if beats(b.0, a.0, largest) { b } else { a };
    parts.into_iter().fold(first, better).1
}

/// [`arg`] of each of the `at.len()` rows of `v`, in C order and not empty: an `argmax` or
/// `argmin` over the last axis, with threads taking whole rows.
pub(crate) fn arg_each<T: Reduce>(v: &[T], at: &mut [usize], largest: bool) {
    let len = v.len() / at.len();
    let parts = par::map_pieces(at.len(), (GRAIN / len).max(1), |from, to| {
        walk::simd(
            #[inline(always)]
            || {
                let mut part = Vec::with_capacity(to - from);
                for row in v[from * len..to * len].chunks_exact(len) {
                    part.push(arg_one(row, largest).1);
                }
                part
            },
        )
    });
    for (o, x) in at.iter_mut().zip(parts.into_iter().flatten()) {
        *o = x;
    }
}

/// For each column of the `rows x best.len()` matrix `m` in C order, the row of its first
/// largest (`largest`) or smallest element: an `argmax` or `argmin` over the first axis.
pub(crate) fn arg_rows<T: Reduce>(m: &[T], best: &mut [T], at: &mut [usize], largest: bool) {
    let cols = best.len();
    best.copy_from_slice(&m[..cols]);
    at.fill(0);
    walk::simd(
        #[inline(always)]
        || {
            for (i, row) in m.chunks_exact(cols).enumerate().skip(1) {
                for ((b, a), &x) in best.iter_mut().zip(at.iter_mut()).zip(row) {
                    if beats(x, *b, largest) {
                        *b = x;
                        *a = i;
                    }
                }
            }
        },
    )
}

#[inline(always)]
fn clip_part<T: crate::kernels::element::Element>(src: &[T], dst: &mut [T], low: T, high: T) {
    for (d, &s) in dst.iter_mut().zip(src) {
        *d = s.clip(low, high);
    }
}

/// `dst[i] = src[i].clip(low, high)` (`numpy.clip` with scalar limits), on threads for long
/// arrays. Each element is computed alone, so threads change nothing in the result.
pub(crate) fn clip<T: crate::kernels::element::Element>(src: &[T], dst: &mut [T], low: T, high: T) {
    par::chunks(dst, 1, 1 << 16, true, |first, part| {
        let src = &src[first..first + part.len()];
        walk::simd(
            #[inline(always)]
            || clip_part(src, part, low, high),
        );
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::element::Element;

    #[test]
    fn folds_and_finds_the_first_extreme() {
        let mut v: Vec<f64> = (0..1000).map(|i| ((i * 37) % 101) as f64).collect();
        assert_eq!(fold(&v, <f64 as Element>::maximum), 100.0);
        assert_eq!(fold(&v, <f64 as Element>::minimum), 0.0);
        assert_eq!(arg(&v, true), v.iter().position(|&x| x == 100.0).unwrap());
        assert_eq!(arg(&v, false), 0);
        v[500] = f64::NAN;
        v[700] = f64::NAN;
        assert!(fold(&v, <f64 as Element>::maximum).is_nan());
        assert_eq!(fold(&v, <f64 as Element>::fmax), 100.0);
        assert_eq!(arg(&v, true), 500);
        assert_eq!(arg(&v, false), 500);
        let ints: Vec<i32> = (0..100).map(|i| (i * 7) % 13).collect();
        assert_eq!(fold(&ints, i32::maximum), 12);
        assert_eq!(arg(&ints, true), 11);
        // The first of equals wins, whichever block, piece or rest it is in.
        for n in [1, 40, 511, 512, 513, 5000, 300_000] {
            for first in [0, n / 3, n - 1] {
                let mut v = vec![1.0; n];
                for i in (first..n).step_by(97) {
                    v[i] = 7.0;
                }
                assert_eq!(arg(&v, true), first);
                v.iter_mut().for_each(|x| *x = -*x);
                assert_eq!(arg(&v, false), first);
                v[first] = f64::NAN;
                assert_eq!(arg(&v, true), first);
                assert_eq!(arg(&v, false), first);
            }
        }
        let rows: Vec<f64> = (0..300).map(|i| ((i * 37) % 101) as f64).collect();
        let (mut each, mut at) = ([0.0; 3], [0usize; 3]);
        fold_each(&rows, &mut each, <f64 as Element>::maximum);
        arg_each(&rows, &mut at, false);
        for (r, row) in rows.chunks(100).enumerate() {
            assert_eq!(each[r], fold(row, <f64 as Element>::maximum));
            assert_eq!(at[r], arg(row, false));
        }
        let mut out = [0.0, 5.0];
        fold_rows(
            &[1.0, 2.0, 3.0, 1.0, -1.0, 9.0],
            &mut out,
            <f64 as Element>::maximum,
        );
        assert_eq!(out, [3.0, 9.0]);
        let (mut best, mut at) = ([0.0; 2], [0usize; 2]);
        arg_rows(&[1.0, 2.0, 3.0, 1.0, 3.0, 9.0], &mut best, &mut at, true);
        assert_eq!(at, [1, 2]);
    }
}
