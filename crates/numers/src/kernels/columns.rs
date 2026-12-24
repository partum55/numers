//! Loops over four columns of a matrix at once, for the parts of [`super::blocked`] that are not
//! matrix products: whole AVX-512 vectors where the processor has them (the compiler takes half
//! ones by itself), and loops that vectorize elsewhere.
//!
//! The vectors begin where `y` (or `v`) is aligned: columns that start at one row of matrices
//! whose columns are aligned have all their loads within cache lines.

use super::walk;

/// Four columns, each by the address of its first element.
pub(crate) type Four = [*const f64; 4];

macro_rules! dispatch {
    ($name:ident($($arg:expr),*)) => {{
        #[cfg(target_arch = "x86_64")]
        if walk::level() == walk::Level::Avx512 {
            // SAFETY: the processor has AVX-512; the caller's promises.
            return unsafe { x86::$name($($arg),*) };
        }
        // SAFETY: the caller's promises.
        walk::simd(#[inline(always)] || unsafe { portable::$name($($arg),*) })
    }};
}

/// `y += c @ w`, and returns `c.T @ v`. The columns that come next lie `ahead` elements further:
/// they are fetched meanwhile.
///
/// # Safety
/// `n` elements are valid at each address, and `y` overlaps none of the others.
pub(crate) unsafe fn both(
    c: Four,
    ahead: usize,
    w: [f64; 4],
    v: *const f64,
    y: *mut f64,
    n: usize,
) -> [f64; 4] {
    dispatch!(both(c, ahead, w, v, y, n))
}

/// `y += c @ w`.
///
/// # Safety
/// As for [`both`].
pub(crate) unsafe fn add(c: Four, w: [f64; 4], y: *mut f64, n: usize) {
    dispatch!(add(c, w, y, n))
}

/// `c.T @ v`.
///
/// # Safety
/// As for [`both`].
pub(crate) unsafe fn dots(c: Four, v: *const f64, n: usize) -> [f64; 4] {
    dispatch!(dots(c, v, n))
}

mod portable {
    use super::Four;

    const LANES: usize = 8;

    // SAFETY: the promises of the function above of this name, here and below.
    #[inline(always)]
    #[allow(clippy::needless_range_loop)] // the loop over the lanes is the one to vectorize
    pub(super) unsafe fn both(
        c: Four,
        ahead: usize,
        w: [f64; 4],
        v: *const f64,
        y: *mut f64,
        n: usize,
    ) -> [f64; 4] {
        let _ = ahead;
        let mut acc = [[0.0f64; LANES]; 4];
        let whole = n / LANES * LANES;
        // SAFETY: the caller's promises: every index is below `n`.
        unsafe {
            for i in (0..whole).step_by(LANES) {
                for l in 0..LANES {
                    let x = *v.add(i + l);
                    let mut sum = *y.add(i + l);
                    for k in 0..4 {
                        let a = *c[k].add(i + l);
                        sum += a * w[k];
                        acc[k][l] += a * x;
                    }
                    *y.add(i + l) = sum;
                }
            }
            let mut out = acc.map(|a| a.iter().sum::<f64>());
            for i in whole..n {
                for k in 0..4 {
                    let a = *c[k].add(i);
                    *y.add(i) += a * w[k];
                    out[k] += a * *v.add(i);
                }
            }
            out
        }
    }

    #[inline(always)]
    pub(super) unsafe fn add(c: Four, w: [f64; 4], y: *mut f64, n: usize) {
        for i in 0..n {
            // SAFETY: the caller's promises: every index is below `n`.
            unsafe {
                let mut sum = *y.add(i);
                for k in 0..4 {
                    sum += *c[k].add(i) * w[k];
                }
                *y.add(i) = sum;
            }
        }
    }

    #[inline(always)]
    pub(super) unsafe fn dots(c: Four, v: *const f64, n: usize) -> [f64; 4] {
        let mut acc = [[0.0f64; LANES]; 4];
        let whole = n / LANES * LANES;
        // SAFETY: the caller's promises: every index is below `n`.
        unsafe {
            for i in (0..whole).step_by(LANES) {
                for k in 0..4 {
                    for (l, sum) in acc[k].iter_mut().enumerate() {
                        *sum += *c[k].add(i + l) * *v.add(i + l);
                    }
                }
            }
            let mut out = acc.map(|a| a.iter().sum::<f64>());
            for i in whole..n {
                for k in 0..4 {
                    out[k] += *c[k].add(i) * *v.add(i);
                }
            }
            out
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    use super::Four;

    /// Calls `step(i, mask)` for vectors that cover `0..n`: a part of one up to where `at` is
    /// aligned, whole ones (mask of all lanes), and a part for the rest.
    #[inline(always)]
    fn vectors(at: *const f64, n: usize, mut step: impl FnMut(usize, Option<__mmask8>)) {
        let head = (at.addr().wrapping_neg() / 8 % 8).min(n);
        if head > 0 {
            step(0, Some((1u8 << head) - 1));
        }
        let mut i = head;
        while i + 8 <= n {
            step(i, None);
            i += 8;
        }
        if i < n {
            step(i, Some((1u8 << (n - i)) - 1));
        }
    }

    /// # Safety
    /// The lanes of `mask` (all without one) are valid at `p`.
    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn load(p: *const f64, mask: Option<__mmask8>) -> __m512d {
        // SAFETY: the caller's promise; masked lanes are not read.
        unsafe {
            match mask {
                None => _mm512_loadu_pd(p),
                Some(m) => _mm512_maskz_loadu_pd(m, p),
            }
        }
    }

    /// # Safety
    /// As for [`load`], for writes.
    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn store(p: *mut f64, mask: Option<__mmask8>, x: __m512d) {
        // SAFETY: the caller's promise; masked lanes are not written.
        unsafe {
            match mask {
                None => _mm512_storeu_pd(p, x),
                Some(m) => _mm512_mask_storeu_pd(p, m, x),
            }
        }
    }

    /// See [`super::both`].
    ///
    /// # Safety
    /// As there, and the processor has AVX-512 F.
    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn both(
        c: Four,
        ahead: usize,
        w: [f64; 4],
        v: *const f64,
        y: *mut f64,
        n: usize,
    ) -> [f64; 4] {
        let w = w.map(|w| _mm512_set1_pd(w));
        let mut acc = [_mm512_setzero_pd(); 4];
        vectors(y, n, |i, m| {
            // SAFETY: the lanes from `i` on that `m` leaves are below `n`.
            unsafe {
                let x = load(v.add(i), m);
                let mut sum = load(y.add(i), m);
                for k in 0..4 {
                    let a = load(c[k].add(i), m);
                    // A hint, for which any address will do.
                    _mm_prefetch::<_MM_HINT_T0>(c[k].wrapping_add(i + ahead).cast());
                    sum = _mm512_fmadd_pd(a, w[k], sum);
                    acc[k] = _mm512_fmadd_pd(a, x, acc[k]);
                }
                store(y.add(i), m, sum);
            }
        });
        acc.map(|a| _mm512_reduce_add_pd(a))
    }

    /// See [`super::add`].
    ///
    /// # Safety
    /// As for [`both`].
    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn add(c: Four, w: [f64; 4], y: *mut f64, n: usize) {
        let w = w.map(|w| _mm512_set1_pd(w));
        vectors(y, n, |i, m| {
            // SAFETY: as in `both`.
            unsafe {
                let mut sum = load(y.add(i), m);
                for k in 0..4 {
                    sum = _mm512_fmadd_pd(load(c[k].add(i), m), w[k], sum);
                }
                store(y.add(i), m, sum);
            }
        });
    }

    /// See [`super::dots`].
    ///
    /// # Safety
    /// As for [`both`].
    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn dots(c: Four, v: *const f64, n: usize) -> [f64; 4] {
        let mut acc = [_mm512_setzero_pd(); 4];
        vectors(v, n, |i, m| {
            // SAFETY: as in `both`.
            unsafe {
                let x = load(v.add(i), m);
                for k in 0..4 {
                    acc[k] = _mm512_fmadd_pd(load(c[k].add(i), m), x, acc[k]);
                }
            }
        });
        acc.map(|a| _mm512_reduce_add_pd(a))
    }
}
