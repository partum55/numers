//! Helpers for convolution, interpolation and histogram bins.

use crate::{Error, Result};

/// Mode for `convolve` and `correlate`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConvolveMode {
    /// Output of length `n + m - 1` (every point of overlap).
    Full,
    /// Output of length `max(n, m)` (centered).
    Same,
    /// Output of length `max(n, m) - min(n, m) + 1` (full overlap only).
    Valid,
}

/// Output length for `correlate` / `convolve` of arrays of lengths `n` and `m`.
pub fn correlate_len(n: usize, m: usize, mode: ConvolveMode) -> usize {
    match mode {
        ConvolveMode::Full => n + m - 1,
        ConvolveMode::Same => n.max(m),
        ConvolveMode::Valid => n.max(m) - n.min(m) + 1,
    }
}

/// Prepares periodic `(xp, fp)` by normalizing mod `period`, sorting, and wrapping endpoints.
pub fn prepare_periodic_interp(
    xp: &[f64],
    fp: &[f64],
    period: f64,
) -> Result<(Vec<f64>, Vec<f64>)> {
    if period == 0.0 || !period.is_finite() {
        return Err(Error::ZeroStep);
    }
    if xp.is_empty() || xp.len() != fp.len() {
        return Err(Error::ShapeMismatch);
    }
    let p = period.abs();
    let mut idx: Vec<usize> = (0..xp.len()).collect();
    let xp_mod: Vec<f64> = xp.iter().map(|&v| v.rem_euclid(p)).collect();
    idx.sort_by(|&a, &b| xp_mod[a].total_cmp(&xp_mod[b]));
    let mut x_out = Vec::with_capacity(xp.len() + 2);
    let mut f_out = Vec::with_capacity(fp.len() + 2);
    let last = *idx.last().unwrap();
    let first = idx[0];
    x_out.push(xp_mod[last] - p);
    f_out.push(fp[last]);
    for &i in &idx {
        x_out.push(xp_mod[i]);
        f_out.push(fp[i]);
    }
    x_out.push(xp_mod[first] + p);
    f_out.push(fp[first]);
    Ok((x_out, f_out))
}

/// Checks bin monotonicity: `1` for non-decreasing, `-1` for non-increasing, `0` otherwise.
pub fn bins_monotonicity<T: PartialOrd>(bins: &[T]) -> i8 {
    if bins.is_empty() {
        return 0;
    }
    if bins.len() == 1 {
        return 1;
    }
    let mut inc = true;
    let mut dec = true;
    for w in bins.windows(2) {
        if w[0].partial_cmp(&w[1]).is_none_or(|o| o.is_gt()) {
            inc = false;
        }
        if w[0].partial_cmp(&w[1]).is_none_or(|o| o.is_lt()) {
            dec = false;
        }
    }
    if inc {
        1
    } else if dec {
        -1
    } else {
        0
    }
}

/// The smallest and the largest of `v`, which is not empty.
pub(crate) fn extent(v: &[i64]) -> (i64, i64) {
    super::walk::simd(
        #[inline(always)]
        || {
            v.iter()
                .fold((v[0], v[0]), |(low, high), &x| (low.min(x), high.max(x)))
        },
    )
}

/// How often each of `0..length` occurs in `v`, whose elements lie in that range.
pub(crate) fn counts(v: &[i64], length: usize) -> Vec<usize> {
    // Equal numbers in a row would each wait for the count the one before has just written, so
    // that the numbers take turns between tables, which are added up at the end. Not worth it
    // where the tables are not much smaller than the data.
    const TABLES: usize = 4;
    let count = |v: &[i64]| {
        let mut out = vec![0usize; length];
        if v.len() / 8 < length {
            for &x in v {
                out[x as usize] += 1;
            }
            return out;
        }
        let mut tables = vec![0usize; (TABLES - 1) * length];
        let (second, rest) = tables.split_at_mut(length);
        let (third, fourth) = rest.split_at_mut(length);
        let (chunks, tail) = v.as_chunks::<TABLES>();
        for &[a, b, c, d] in chunks {
            out[a as usize] += 1;
            second[b as usize] += 1;
            third[c as usize] += 1;
            fourth[d as usize] += 1;
        }
        for &x in tail {
            out[x as usize] += 1;
        }
        for table in [second, third, fourth] {
            for (o, x) in out.iter_mut().zip(table) {
                *o += *x;
            }
        }
        out
    };
    let grain = (1usize << 15).max(length.saturating_mul(16));
    let mut parts = super::par::map_pieces(v.len(), grain, |from, to| count(&v[from..to]));
    let mut out = parts.swap_remove(0);
    for part in parts {
        for (o, x) in out.iter_mut().zip(part) {
            *o += x;
        }
    }
    out
}
