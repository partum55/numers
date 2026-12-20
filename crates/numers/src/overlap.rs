//! Whether two strided arrays have a byte in common, solved from their strides as NumPy's
//! `solve_may_share_memory` does, rather than by listing their elements.

/// One array as its lowest address, its element size and each axis as (stride in bytes, highest
/// index), every stride positive.
pub(crate) struct Terms {
    pub base: i128,
    pub size: i128,
    pub axes: Vec<(i128, i128)>,
}

/// Whether an element of `a` overlaps one of `b`, or `None` when that takes more than `budget`
/// steps.
///
/// Element `x` of `a` starts at `pa + Σ sa·x` and element `y` of `b` at `pb + Σ sb·y`; they overlap
/// when `pb - pa - la < Σ sa·x - Σ sb·y < pb - pa + lb`. Counting each `y` from the other end makes
/// every weight positive, which leaves a bounded knapsack: does `Σ w·z` reach `[lo, hi]` with each
/// `z` in `0..=u`?
pub(crate) fn solve(a: &Terms, b: &Terms, budget: usize) -> Option<bool> {
    let shift: i128 = b.axes.iter().map(|&(s, u)| s * u).sum();
    let lo = b.base - a.base - a.size + 1 + shift;
    let hi = b.base - a.base + b.size - 1 + shift;
    let mut terms: Vec<(i128, i128)> = a.axes.iter().chain(&b.axes).copied().collect();
    terms.sort_unstable_by_key(|t| std::cmp::Reverse(t.0));
    let n = terms.len();
    let (mut reach, mut gcds) = (vec![0; n + 1], vec![0; n + 1]);
    for k in (0..n).rev() {
        reach[k] = reach[k + 1] + terms[k].0 * terms[k].1;
        gcds[k] = gcd(gcds[k + 1], terms[k].0);
    }
    let mut work = budget;
    search(&Knapsack { terms, reach, gcds }, 0, lo, hi, &mut work)
}

struct Knapsack {
    /// (weight, highest count), heaviest first.
    terms: Vec<(i128, i128)>,
    /// The largest sum the terms from each one on reach.
    reach: Vec<i128>,
    /// The greatest common divisor of the weights from each one on.
    gcds: Vec<i128>,
}

fn search(p: &Knapsack, k: usize, lo: i128, hi: i128, work: &mut usize) -> Option<bool> {
    let (lo, hi) = (lo.max(0), hi.min(p.reach[k]));
    if lo > hi {
        return Some(false);
    }
    if k == p.terms.len() {
        return Some(true);
    }
    // Every sum from here on is a multiple of the gcd; with one term left that is the whole answer.
    let g = p.gcds[k];
    if div_ceil(lo, g) * g > hi {
        return Some(false);
    }
    if k + 1 == p.terms.len() {
        return Some(true);
    }
    let (w, u) = p.terms[k];
    let first = div_ceil(lo - p.reach[k + 1], w).max(0);
    let last = (hi / w).min(u);
    for z in first..=last {
        *work = work.checked_sub(1)?;
        if search(p, k + 1, lo - w * z, hi - w * z, work)? {
            return Some(true);
        }
    }
    Some(false)
}

fn gcd(mut a: i128, mut b: i128) -> i128 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

fn div_ceil(a: i128, b: i128) -> i128 {
    a.div_euclid(b) + i128::from(a.rem_euclid(b) != 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every element of both arrays, compared pairwise.
    fn brute(a: &Terms, b: &Terms) -> bool {
        fn starts(t: &Terms) -> Vec<i128> {
            let mut out = vec![t.base];
            for &(s, u) in &t.axes {
                out = out
                    .iter()
                    .flat_map(|&x| (0..=u).map(move |i| x + i * s))
                    .collect();
            }
            out
        }
        let (sa, sb) = (starts(a), starts(b));
        sa.iter()
            .any(|&x| sb.iter().any(|&y| x < y + b.size && y < x + a.size))
    }

    #[test]
    fn matches_brute_force() {
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = |m: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % m) as i128
        };
        for _ in 0..20_000 {
            let mut make = || Terms {
                base: next(64),
                size: 1 + next(8),
                axes: (0..next(4)).map(|_| (1 + next(24), 1 + next(5))).collect(),
            };
            let (a, b) = (make(), make());
            for budget in [0, 3, usize::MAX] {
                if let Some(found) = solve(&a, &b, budget) {
                    assert_eq!(
                        found,
                        brute(&a, &b),
                        "{:?} {:?}",
                        (a.base, a.size, &a.axes),
                        (b.base, b.size, &b.axes)
                    );
                }
            }
            assert!(solve(&a, &b, usize::MAX).is_some());
        }
    }
}
