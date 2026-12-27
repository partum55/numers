//! Reduction constants.

use super::complex::{Complex, ComplexFloat};

/// The size of NumPy's buffer, in elements: `np.getbufsize()`.
pub const NUMPY_BUFFER: usize = 8192;

/// Elements in a piece of [`dot`]. Threads take whole pieces and the sums of the pieces are added
/// in order, so the result does not depend on the number of threads.
const DOT_PIECE: usize = 1 << 14;

/// `sum(a[i] * b[i])` over the shorter of the two, in 32 lanes of partial sums per piece, as BLAS
/// does it: faster and more accurate than one running sum (NumPy's order comes from its BLAS, so
/// float results can differ from it in the last bits, as they do between BLAS libraries).
pub(crate) fn dot<T: super::element::Element>(a: &[T], b: &[T]) -> T {
    let n = a.len().min(b.len());
    let pieces = n.div_ceil(DOT_PIECE);
    let sums = super::par::map_pieces(pieces, 1, |from, to| {
        (from..to)
            .map(|p| {
                let (lo, hi) = (p * DOT_PIECE, ((p + 1) * DOT_PIECE).min(n));
                let (a, b) = (&a[lo..hi], &b[lo..hi]);
                super::walk::simd(
                    #[inline(always)]
                    || dot_piece(a, b),
                )
            })
            .collect::<Vec<T>>()
    });
    sums.into_iter()
        .flatten()
        .fold(T::default(), |acc, s| acc.add(s))
}

/// [`dot`] of complex numbers, of the conjugates of `a` if `conj`.
pub(crate) fn dot_complex<T: ComplexFloat>(
    a: &[Complex<T>],
    b: &[Complex<T>],
    conj: bool,
) -> Complex<T> {
    // The sign is outside the products, so that no conjugate has to be made.
    let sign = if conj { -T::ONE } else { T::ONE };
    a.chunks(DOT_PIECE)
        .zip(b.chunks(DOT_PIECE))
        .fold(Complex::zero(), |s, (a, b)| {
            s + super::walk::simd(
                #[inline(always)]
                || dot_complex_piece(a, b, sign),
            )
        })
}

/// 32 lanes of sums as in [`dot_piece`], with the parts in arrays of their own, for vectors.
#[inline(always)]
fn dot_complex_piece<T: ComplexFloat>(a: &[Complex<T>], b: &[Complex<T>], sign: T) -> Complex<T> {
    let mut acc = [[T::ZERO; 32]; 2];
    let (ca, ra) = a.as_chunks::<32>();
    let (cb, rb) = b.as_chunks::<32>();
    for (x, y) in ca.iter().zip(cb) {
        let [mut xr, mut xi, mut yr, mut yi] = [[T::ZERO; 32]; 4];
        for j in 0..32 {
            (xr[j], xi[j], yr[j], yi[j]) = (x[j].re, sign * x[j].im, y[j].re, y[j].im);
        }
        for j in 0..32 {
            acc[0][j] = acc[0][j] + (xr[j] * yr[j] - xi[j] * yi[j]);
            acc[1][j] = acc[1][j] + (xr[j] * yi[j] + xi[j] * yr[j]);
        }
    }
    let mut width = 32;
    while width > 1 {
        width /= 2;
        for acc in &mut acc {
            for j in 0..width {
                acc[j] = acc[j] + acc[j + width];
            }
        }
    }
    let start = Complex::new(acc[0][0], acc[1][0]);
    ra.iter()
        .zip(rb)
        .fold(start, |s, (x, &y)| s + Complex::new(x.re, sign * x.im) * y)
}

/// [`dot`] of many pairs of `k`-element vectors: `x[i..i + k]` with `y[j..j + k]` for each
/// `(i, j)` of `starts`. Short vectors are taken in one vector loop per thread, instead of one
/// call of [`dot`] each.
pub(crate) fn dots<T: super::element::Element + Send>(
    x: &[T],
    y: &[T],
    starts: &[(usize, usize)],
    k: usize,
) -> Vec<T> {
    if k >= DOT_PIECE {
        return starts
            .iter()
            .map(|&(i, j)| dot(&x[i..i + k], &y[j..j + k]))
            .collect();
    }
    let per = (DOT_PIECE / k.max(1)).max(1);
    let pieces = starts.len().div_ceil(per);
    super::par::map_pieces(pieces, 2, |from, to| {
        let part = &starts[from * per..(to * per).min(starts.len())];
        super::walk::simd(
            #[inline(always)]
            || {
                part.iter()
                    .map(|&(i, j)| dot_piece(&x[i..i + k], &y[j..j + k]))
                    .collect::<Vec<T>>()
            },
        )
    })
    .into_iter()
    .flatten()
    .collect()
}

#[inline(always)]
fn dot_piece<T: super::element::Element>(a: &[T], b: &[T]) -> T {
    // The same sums in whole AVX-512 vectors, which the compiler does not use here by itself.
    #[cfg(target_arch = "x86_64")]
    {
        use std::any::TypeId;
        let n = a.len().min(b.len());
        if TypeId::of::<T>() == TypeId::of::<f64>() {
            // `T` is `f64`.
            let (x, y) = (a.as_ptr().cast::<f64>(), b.as_ptr().cast::<f64>());
            // SAFETY: `n` elements are valid in both.
            if let Some(s) = unsafe { super::avx512::dot_f64(x, y, n) } {
                // SAFETY: as above.
                return unsafe { std::mem::transmute_copy::<f64, T>(&s) };
            }
        }
        if TypeId::of::<T>() == TypeId::of::<f32>() {
            // `T` is `f32`.
            let (x, y) = (a.as_ptr().cast::<f32>(), b.as_ptr().cast::<f32>());
            // SAFETY: `n` elements are valid in both.
            if let Some(s) = unsafe { super::avx512::dot_f32(x, y, n) } {
                // SAFETY: as above.
                return unsafe { std::mem::transmute_copy::<f32, T>(&s) };
            }
        }
    }
    let mut acc = [T::default(); 32];
    let (ca, ra) = a.as_chunks::<32>();
    let (cb, rb) = b.as_chunks::<32>();
    for (x, y) in ca.iter().zip(cb) {
        for j in 0..32 {
            acc[j] = acc[j].add(x[j].multiply(y[j]));
        }
    }
    let mut width = 32;
    while width > 1 {
        width /= 2;
        for j in 0..width {
            acc[j] = acc[j].add(acc[j + width]);
        }
    }
    ra.iter()
        .zip(rb)
        .fold(acc[0], |acc, (&x, &y)| acc.add(x.multiply(y)))
}

/// Rows of `k` elements in a piece of [`rows_dot`] and [`weighted_rows`]: about [`DOT_PIECE`]
/// elements, so that threads pay off as they do for [`dot`].
fn rows_per_piece(k: usize) -> usize {
    (DOT_PIECE / k.max(1)).max(1)
}

/// `s @ v` for `s` the `m` rows of `k` elements of a C-ordered matrix: the [`dot`] of each row with
/// `v`, rows shared among threads. Each result is that of its row alone, whatever the threads.
pub(crate) fn rows_dot<T: super::element::Element + Send + Sync>(
    s: &[T],
    v: &[T],
    m: usize,
    k: usize,
) -> Vec<T> {
    let mut out = vec![T::default(); m];
    super::par::chunks(&mut out, 1, rows_per_piece(k), true, |first, part| {
        super::walk::simd(
            #[inline(always)]
            || {
                let rows = &s[first * k..(first + part.len()) * k];
                if k >= 64 {
                    for (o, row) in part.iter_mut().zip(rows.chunks_exact(k)) {
                        *o = dot_piece(row, v);
                    }
                } else {
                    short_rows_dot(rows, v, k, part);
                }
            },
        )
    });
    out
}

/// [`rows_dot`] for rows of fewer than 64 elements, too short for the 32 lanes of [`dot_piece`]:
/// 8 lanes, four rows at a time so that their sums run side by side.
#[inline(always)]
fn short_rows_dot<T: super::element::Element>(rows: &[T], v: &[T], k: usize, out: &mut [T]) {
    let (vc, vr) = v.as_chunks::<8>();
    let one = |row: &[T]| -> T {
        let mut acc = [T::default(); 8];
        let (rc, rr) = row.as_chunks::<8>();
        for (x, y) in rc.iter().zip(vc) {
            for j in 0..8 {
                acc[j] = acc[j].add(x[j].multiply(y[j]));
            }
        }
        let mut sum = acc[0];
        for &a in &acc[1..] {
            sum = sum.add(a);
        }
        rr.iter()
            .zip(vr)
            .fold(sum, |s, (&x, &y)| s.add(x.multiply(y)))
    };
    let (quads, rest_out) = out.as_chunks_mut::<4>();
    let mut groups = rows.chunks_exact(4 * k);
    for (o, g) in quads.iter_mut().zip(&mut groups) {
        let (r0, rest) = g.split_at(k);
        let (r1, rest) = rest.split_at(k);
        let (r2, r3) = rest.split_at(k);
        o[0] = one(r0);
        o[1] = one(r1);
        o[2] = one(r2);
        o[3] = one(r3);
    }
    for (o, row) in rest_out.iter_mut().zip(groups.remainder().chunks_exact(k)) {
        *o = one(row);
    }
}

/// Adds the elements from `from` on of the rows of `k` in `s`, weighted by `w`, to `acc`: four
/// rows at a time, which reads and writes `acc` a quarter as often and adds in the same order.
#[inline(always)]
fn add_rows<T: super::element::Element>(acc: &mut [T], s: &[T], w: &[T], k: usize, from: usize) {
    let n = acc.len();
    let row = |i: usize| &s[i * k + from..][..n];
    let whole = w.len() / 4 * 4;
    for i in (0..whole).step_by(4) {
        let (r0, r1, r2, r3) = (row(i), row(i + 1), row(i + 2), row(i + 3));
        for (j, a) in acc.iter_mut().enumerate() {
            *a = a
                .add(w[i].multiply(r0[j]))
                .add(w[i + 1].multiply(r1[j]))
                .add(w[i + 2].multiply(r2[j]))
                .add(w[i + 3].multiply(r3[j]));
        }
    }
    for (i, &w) in w.iter().enumerate().skip(whole) {
        for (a, &x) in acc.iter_mut().zip(row(i)) {
            *a = a.add(w.multiply(x));
        }
    }
}

/// `v @ s` for `s` the `m` rows of `k` elements of a C-ordered matrix: the rows weighted by `v`
/// and added up. Each piece of rows is added up on its own and the pieces in order, so the
/// result does not depend on the number of threads.
pub(crate) fn weighted_rows<T: super::element::Element + Send + Sync>(
    s: &[T],
    v: &[T],
    m: usize,
    k: usize,
) -> Vec<T> {
    // Wide rows: threads take blocks of columns, each adding up every row of its block in order.
    const BLOCK: usize = 2048;
    if k >= 2 * BLOCK {
        let mut out = vec![T::default(); k];
        super::par::chunks(&mut out, 1, BLOCK, true, |first, part| {
            let from = first;
            super::walk::simd(
                #[inline(always)]
                || {
                    add_rows(part, s, v, k, from);
                },
            )
        });
        return out;
    }
    let per = rows_per_piece(k);
    let pieces = m.div_ceil(per);
    let sums = super::par::map_pieces(pieces, 2, |from, to| {
        (from..to)
            .map(|p| {
                let rows = p * per..((p + 1) * per).min(m);
                super::walk::simd(
                    #[inline(always)]
                    || {
                        let mut acc = vec![T::default(); k];
                        add_rows(&mut acc, &s[rows.start * k..rows.end * k], &v[rows], k, 0);
                        acc
                    },
                )
            })
            .collect::<Vec<_>>()
    });
    let mut pieces = sums.into_iter().flatten();
    let first = pieces.next().unwrap_or_else(|| vec![T::default(); k]);
    pieces.fold(first, |mut total, piece| {
        for (t, p) in total.iter_mut().zip(piece) {
            *t = t.add(p);
        }
        total
    })
}
