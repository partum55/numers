//! Boolean masks: `a[m]`, `a[m] = v`, `putmask`, `place`, `compress`, `nonzero`. A random mask
//! is true about half the time, so a branch on it per element is mispredicted about half the
//! time. These loops choose without a branch, or take the true elements of 64 at a time as the
//! set bits of a word.

use crate::kernels::element::RawBool;
use crate::kernels::{par, walk};

/// Mask elements from which threads pay off.
const GRAIN: usize = 1 << 16;

#[inline(always)]
fn hit(b: RawBool) -> usize {
    usize::from(b.0 != 0)
}

#[inline(always)]
fn count_run(m: &[RawBool]) -> usize {
    let mut s = 0u32;
    for &b in m {
        s += u32::from(b.0 != 0);
    }
    s as usize
}

#[inline(always)]
fn count_all(m: &[RawBool]) -> usize {
    let mut total = 0usize;
    for c in m.chunks(1 << 12) {
        total += count_run(c);
    }
    total
}

fn count_part(m: &[RawBool]) -> usize {
    walk::simd(
        #[inline(always)]
        || count_all(m),
    )
}

/// How many elements of `m` are true.
pub(crate) fn count(m: &[RawBool]) -> usize {
    // Counting runs at memory speed: threads pay off only on long masks.
    par::map_pieces(m.len(), 1 << 19, |from, to| count_part(&m[from..to]))
        .into_iter()
        .sum()
}

/// Pieces of `m` for threads, each with how many of its elements are true.
fn pieces(m: &[RawBool], grain: usize) -> Vec<(usize, usize, usize)> {
    par::map_pieces(m.len(), grain, |from, to| {
        (from, to, count_part(&m[from..to]))
    })
}

/// The truth values of up to 64 mask elements as bits, the first in the lowest bit.
#[inline(always)]
fn bits(run: &[RawBool]) -> u64 {
    let mut b = 0u64;
    for (j, &x) in run.iter().enumerate() {
        b |= u64::from(x.0 != 0) << j;
    }
    b
}

/// For the positions `i` in `0..m.len()` where `m` is true, in order, `one(i)` (when `block` is
/// 1) or `many(i, ..)` writes the next `block` values of `out`, which holds exactly that many.
/// Another thread may write `m` after it was counted: what no longer fits is dropped.
#[inline(always)]
fn compact<T: Copy>(
    m: &[RawBool],
    block: usize,
    out: &mut [T],
    one: impl Fn(usize) -> T,
    many: impl Fn(usize, &mut [T]),
) {
    let mut k = 0usize;
    if block == 1 {
        for (c, run) in m.chunks(64).enumerate() {
            let base = c * 64;
            let mut b = bits(run);
            // The set bits one by one: the loop ends where the run's true elements do, which
            // the processor predicts far better than a branch per element.
            while b != 0 {
                let Some(slot) = out.get_mut(k) else { return };
                *slot = one(base + b.trailing_zeros() as usize);
                k += 1;
                b &= b - 1;
            }
        }
        return;
    }
    for (i, &b) in m.iter().enumerate() {
        if b.0 != 0 {
            let Some(part) = out.get_mut(k..k + block) else {
                return;
            };
            many(i, part);
            k += block;
        }
    }
}

/// The positions where `m` is true, in order.
pub(crate) fn positions(m: &[RawBool]) -> Vec<usize> {
    let pieces = pieces(m, GRAIN);
    let sizes: Vec<usize> = pieces.iter().map(|p| p.2).collect();
    let mut out = vec![0usize; sizes.iter().sum()];
    par::parts(&mut out, &sizes, |p, part| {
        let (from, to, _) = pieces[p];
        walk::simd(
            #[inline(always)]
            || {
                compact(&m[from..to], 1, part, |i| from + i, |i, o| o[0] = from + i);
            },
        );
    });
    out
}

/// `out` = the blocks `src[i * block..(i + 1) * block]` where `m[i]` is true, in order. `src`
/// holds `m.len()` blocks and `out` as many as `m` has true elements.
pub(crate) fn select<T: Copy + Send + Sync>(src: &[T], m: &[RawBool], block: usize, out: &mut [T]) {
    let pieces = pieces(m, (GRAIN / block.max(1)).max(1));
    let sizes: Vec<usize> = pieces.iter().map(|p| p.2 * block).collect();
    par::parts(out, &sizes, |p, part| {
        let (from, to, _) = pieces[p];
        let src = &src[from * block..to * block];
        let m = &m[from..to];
        if block != 1 {
            walk::simd(
                #[inline(always)]
                || {
                    compact(
                        m,
                        block,
                        part,
                        |i| src[i],
                        |i, o| o.copy_from_slice(&src[i * block..(i + 1) * block]),
                    );
                },
            );
            return;
        }
        walk::simd(
            #[inline(always)]
            || select_stretches(src, m, part),
        );
    });
}

/// [`compact`] for blocks of one: stretches that are all false or all true (a sorted mask, a
/// mask of a range) skip or copy at once; the others take the true elements one by one.
#[inline(always)]
fn select_stretches<T: Copy>(src: &[T], m: &[RawBool], out: &mut [T]) {
    let mut k = 0usize;
    for (s, run) in m.chunks(STRETCH).enumerate() {
        let c = count_all(run);
        let at = s * STRETCH;
        if c == run.len() {
            out[k..k + c].copy_from_slice(&src[at..at + c]);
        } else if c > 0 {
            let src = &src[at..at + run.len()];
            compact(run, 1, &mut out[k..k + c], |i| src[i], |i, o| o[0] = src[i]);
        }
        k += c;
    }
}

/// Mask elements counted at a time to find stretches that are all false or all true.
const STRETCH: usize = 1 << 14;

// The loops below are functions of their own, called from the closures that `walk::simd`
// compiles for the processor: written in the closures themselves, they are not vectorized.

#[inline(always)]
fn fill_part<T: Copy>(part: &mut [T], m: &[RawBool], block: usize, v: T) {
    if block == 1 {
        for (d, &b) in part.iter_mut().zip(m) {
            *d = if b.0 != 0 { v } else { *d };
        }
    } else {
        for (row, &b) in part.chunks_exact_mut(block).zip(m) {
            if b.0 != 0 {
                row.fill(v);
            }
        }
    }
}

/// `dst[i * block..(i + 1) * block] = v` where `m[i]` is true; `dst` holds `m.len()` blocks.
pub(crate) fn fill<T: Copy + Send + Sync>(dst: &mut [T], m: &[RawBool], block: usize, v: T) {
    let grain = (GRAIN / block.max(1)).max(1);
    par::chunks(dst, block, grain, true, |first, part| {
        let m = &m[first..first + part.len() / block];
        walk::simd(
            #[inline(always)]
            || fill_part(part, m, block, v),
        );
    });
}

// Where both values are loaded, an explicit choice without a branch vectorizes; a plain `if`
// there turns into a branch per element.
#[inline(always)]
fn blend_part<T: Copy>(part: &mut [T], m: &[RawBool], vals: &[T]) {
    let n = part.len().min(m.len()).min(vals.len());
    let (part, m, vals) = (&mut part[..n], &m[..n], &vals[..n]);
    for i in 0..n {
        part[i] = std::hint::select_unpredictable(m[i].0 != 0, vals[i], part[i]);
    }
}

#[inline(always)]
fn blend_cycle<T: Copy>(part: &mut [T], m: &[RawBool], vals: &[T], mut j: usize) {
    let n = part.len().min(m.len());
    let (part, m) = (&mut part[..n], &m[..n]);
    for i in 0..n {
        part[i] = std::hint::select_unpredictable(m[i].0 != 0, vals[j], part[i]);
        j += 1;
        if j == vals.len() {
            j = 0;
        }
    }
}

/// `dst[i] = vals[i % vals.len()]` where `m[i]` is true; `dst` and `m` have the same length and
/// `vals` is not empty.
pub(crate) fn blend<T: Copy + Send + Sync>(dst: &mut [T], m: &[RawBool], vals: &[T]) {
    let len = vals.len();
    if len == 1 {
        return fill(dst, m, 1, vals[0]);
    }
    par::chunks(dst, 1, GRAIN, true, |first, part| {
        let m = &m[first..first + part.len()];
        walk::simd(
            #[inline(always)]
            || {
                if len >= first + part.len() {
                    blend_part(part, m, &vals[first..first + part.len()]);
                } else {
                    blend_cycle(part, m, vals, first % len);
                }
            },
        );
    });
}

#[inline(always)]
fn place_part<T: Copy>(part: &mut [T], m: &[RawBool], block: usize, src: &[T]) {
    let mut k = 0usize;
    if block != 1 {
        for (row, &b) in part.chunks_exact_mut(block).zip(m) {
            if b.0 != 0 {
                row.copy_from_slice(&src[k..k + block]);
                k += block;
            }
        }
        return;
    }
    let last = src.len() - 1;
    let n = part.len().min(m.len());
    let (part, m) = (&mut part[..n], &m[..n]);
    for i in 0..n {
        // Past the last true element `k` would leave `src`, where nothing is written.
        let v = src[k.min(last)];
        part[i] = std::hint::select_unpredictable(m[i].0 != 0, v, part[i]);
        k += hit(m[i]);
    }
}

/// The reverse of [`select`]: the blocks of `dst` where `m` is true take the blocks of `src`
/// in order. `dst` holds `m.len()` blocks and `src` as many as `m` has true elements.
pub(crate) fn place<T: Copy + Send + Sync>(dst: &mut [T], m: &[RawBool], block: usize, src: &[T]) {
    let pieces = pieces(m, (GRAIN / block.max(1)).max(1));
    let sizes: Vec<usize> = pieces.iter().map(|p| (p.1 - p.0) * block).collect();
    let mut starts = Vec::with_capacity(pieces.len());
    let mut k = 0usize;
    for p in &pieces {
        starts.push(k);
        k += p.2 * block;
    }
    par::parts(dst, &sizes, |p, part| {
        let (from, to, c) = pieces[p];
        if c == 0 {
            return;
        }
        let src = &src[starts[p]..starts[p] + c * block];
        let m = &m[from..to];
        if block != 1 {
            walk::simd(
                #[inline(always)]
                || place_part(part, m, block, src),
            );
            return;
        }
        walk::simd(
            #[inline(always)]
            || place_stretches(part, m, src),
        );
    });
}

/// [`place_part`] for blocks of one, as `select` takes them: stretches all false or all true at
/// once, few true elements one by one, the others without a branch.
#[inline(always)]
fn place_stretches<T: Copy>(part: &mut [T], m: &[RawBool], src: &[T]) {
    let mut k = 0usize;
    for (run, d) in m.chunks(STRETCH).zip(part.chunks_mut(STRETCH)) {
        let c = count_all(run);
        let src = &src[k..k + c];
        if c == run.len() {
            d.copy_from_slice(src);
        } else if c * 16 < run.len() {
            place_few(d, run, src);
        } else if c > 0 {
            place_part(d, run, 1, src);
        }
        k += c;
    }
}

/// [`place_part`] for blocks of one where few elements of `m` are true: their positions as the
/// set bits of words.
#[inline(always)]
fn place_few<T: Copy>(dst: &mut [T], m: &[RawBool], src: &[T]) {
    let mut k = 0usize;
    for (c, run) in m.chunks(64).enumerate() {
        let mut b = bits(run);
        while b != 0 {
            dst[c * 64 + b.trailing_zeros() as usize] = src[k];
            k += 1;
            b &= b - 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mask(n: usize, seed: u64) -> Vec<RawBool> {
        let mut x = seed;
        let kind = seed % 4;
        (0..n)
            .map(|i| {
                x = x
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let r = (x >> 33) % 100;
                // Runs of all false and all true too, and a byte other than 1 for true; masks
                // with true elements scattered half the time, rarely, nearly always, and one
                // sorted mask, so that words of every kind come up.
                let b = match (kind, (i / 40) % 4) {
                    (3, _) => u8::from(i * 3 > n),
                    (_, 0) => 0,
                    (_, 1) => 2,
                    (0, _) => u8::from(r < 50),
                    (1, _) => u8::from(r < 3),
                    _ => u8::from(r < 97),
                };
                RawBool(b)
            })
            .collect()
    }

    #[test]
    fn selects_fills_and_places_like_a_plain_loop() {
        let sizes = [0, 1, 15, 16, 17, 63, 64, 65, 100, 1000, 3 * GRAIN + 5];
        for (n, seed) in sizes.into_iter().flat_map(|n| (0..4).map(move |s| (n, s))) {
            let m = mask(n, n as u64 * 4 + seed);
            let on: Vec<usize> = (0..n).filter(|&i| m[i].0 != 0).collect();
            assert_eq!(count(&m), on.len());
            assert_eq!(positions(&m), on);
            for block in [1, 3] {
                let src: Vec<f64> = (0..n * block).map(|i| i as f64).collect();
                let mut out = vec![0.0; on.len() * block];
                select(&src, &m, block, &mut out);
                let want: Vec<f64> = on
                    .iter()
                    .flat_map(|&i| src[i * block..(i + 1) * block].to_vec())
                    .collect();
                assert_eq!(out, want);

                let mut dst = src.clone();
                fill(&mut dst, &m, block, -1.0);
                let mut want = src.clone();
                for &i in &on {
                    want[i * block..(i + 1) * block].fill(-1.0);
                }
                assert_eq!(dst, want);

                let vals: Vec<f64> = (0..on.len() * block).map(|i| -(i as f64) - 1.0).collect();
                let mut dst = src.clone();
                place(&mut dst, &m, block, &vals);
                let mut want = src.clone();
                for (j, &i) in on.iter().enumerate() {
                    want[i * block..(i + 1) * block]
                        .copy_from_slice(&vals[j * block..(j + 1) * block]);
                }
                assert_eq!(dst, want);
            }
            for len in [1, 7, n.max(1)] {
                let vals: Vec<f64> = (0..len).map(|i| -(i as f64) - 1.0).collect();
                let mut dst: Vec<f64> = (0..n).map(|i| i as f64).collect();
                blend(&mut dst, &m, &vals);
                let want: Vec<f64> = (0..n)
                    .map(|i| if m[i].0 != 0 { vals[i % len] } else { i as f64 })
                    .collect();
                assert_eq!(dst, want);
            }
        }
    }
}
