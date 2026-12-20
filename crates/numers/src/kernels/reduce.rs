//! Reduction constants.

/// The size of NumPy's buffer, in elements: `np.getbufsize()`.
pub const NUMPY_BUFFER: usize = 8192;

/// Elements in a piece of [`dot`]. Threads take whole pieces and the sums of the pieces are added
/// in order, so the result does not depend on the number of threads.
const DOT_PIECE: usize = 1 << 16;

/// `sum(a[i] * b[i])` over the shorter of the two, in 32 lanes of partial sums per piece, as BLAS
/// does it: faster and more accurate than one running sum (NumPy's order comes from its BLAS, so
/// float results can differ from it in the last bits, as they do between BLAS libraries).
pub(crate) fn dot<T: super::element::Element>(a: &[T], b: &[T]) -> T {
    let n = a.len().min(b.len());
    let pieces = n.div_ceil(DOT_PIECE);
    let sums = super::par::map_pieces(pieces, 2, |from, to| {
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
