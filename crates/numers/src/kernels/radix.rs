//! Stable radix sorts by unsigned keys that order as the values do. Equal keys keep their order,
//! so each sort has one result, whatever the threads. The work grows with the length, not with
//! its logarithm as in a comparison sort.

#![forbid(unsafe_code)]

use super::par;

/// Up to this length a comparison sort of the keys is faster.
const SMALL: usize = 1500;
/// Fewer elements than this, with keys that take [`COMPARE_PASSES`] passes or more (the bits of
/// float64 and of wide 64-bit integers), sort by comparison. Keys of 32 bits take fewer passes,
/// which are faster than comparisons.
const COMPARE_BELOW: usize = 1 << 15;
const COMPARE_PASSES: u32 = 5;
/// The same for a bucket of the first pass, whose keys have fewer bits left to sort by.
const SMALL_BUCKET: usize = 256;
/// From this length the first pass goes by the top 8 bits that vary, and the buckets it makes,
/// which fit in the cache, are sorted on their own.
const SPLIT: usize = 1 << 16;
/// From this length the passes run on threads, when there are: below, waking them can cost
/// more than they save.
const PAR: usize = 1 << 16;
/// Elements a thread looks through at least, to find the bits that vary.
const GRAIN: usize = 1 << 18;
/// Elements of a piece of the first pass.
const PIECE: usize = 1 << 15;
/// The widest digit of a pass: the counts of all passes stay in the first-level cache.
const WIDE: u32 = 10;

/// An unsigned key, sorted a digit at a time from the least significant.
pub(crate) trait Key:
    Copy
    + Default
    + Ord
    + Send
    + Sync
    + std::ops::BitOr<Output = Self>
    + std::ops::BitXor<Output = Self>
{
    /// The bits `shift..` of the key, as many as `mask` keeps.
    fn digit(self, shift: u32, mask: usize) -> usize;
    /// The highest bit set, plus one, and the lowest; `(0, 0)` for none.
    fn span(self) -> (u32, u32);
}

macro_rules! impl_key {
    ($($t:ty),*) => {$(
        impl Key for $t {
            #[inline(always)]
            fn digit(self, shift: u32, mask: usize) -> usize {
                (self >> shift) as usize & mask
            }
            fn span(self) -> (u32, u32) {
                if self == 0 { (0, 0) } else { (<$t>::BITS - self.leading_zeros(), self.trailing_zeros()) }
            }
        }
    )*};
}
impl_key!(u8, u16, u32, u64);

/// A position in the array being sorted.
pub(crate) trait Index: Copy + Default + Ord + Send + Sync {
    fn at(i: usize) -> Self;
    fn get(self) -> usize;
}

macro_rules! impl_index {
    ($($t:ty),*) => {$(
        impl Index for $t {
            #[inline(always)]
            fn at(i: usize) -> Self {
                i as $t
            }
            #[inline(always)]
            fn get(self) -> usize {
                self as usize
            }
        }
    )*};
}
impl_index!(u32, u64, usize, i32, i64);

/// The digits of the passes over a range of bits, the least significant first.
#[derive(Clone, Copy)]
struct Plan {
    from: u32,
    width: u32,
    passes: u32,
}

impl Plan {
    /// Passes over the bits `from..to` of keys of `n` elements: digits of up to 8 bits for few
    /// elements, whose counts would cost more than the passes they save, else of up to [`WIDE`].
    fn new(from: u32, to: u32, n: usize) -> Plan {
        let bits = to.saturating_sub(from);
        let most = if n < 4096 { 8 } else { WIDE };
        let passes = bits.div_ceil(most);
        let width = if passes == 0 {
            0
        } else {
            bits.div_ceil(passes)
        };
        Plan {
            from,
            width,
            passes,
        }
    }
    fn mask(self) -> usize {
        (1usize << self.width) - 1
    }
    fn shift(self, pass: u32) -> u32 {
        self.from + pass * self.width
    }
}

/// The counts of the digits of every pass of `plan` over the keys of `data`, one run of
/// `mask + 1` counts after another.
fn count<T: Copy, K: Key>(data: &[T], key: &impl Fn(T) -> K, plan: Plan) -> Vec<u32> {
    let size = plan.mask() + 1;
    let mut h = vec![0u32; size * plan.passes as usize];
    let rows: Vec<(u32, usize)> = (0..plan.passes)
        .map(|p| (plan.shift(p), p as usize * size))
        .collect();
    for &v in data {
        let k = key(v);
        for &(shift, at) in &rows {
            h[at + k.digit(shift, plan.mask())] += 1;
        }
    }
    h
}

/// The range of bits in which the keys of `data` differ, from the least significant.
fn varying<T: Copy + Sync, K: Key>(data: &[T], key: &(impl Fn(T) -> K + Sync)) -> (u32, u32) {
    let first = key(data[0]);
    let parts = par::map_pieces(data.len(), GRAIN, |from, to| {
        data[from..to]
            .iter()
            .fold(K::default(), |d, &v| d | (key(v) ^ first))
    });
    let (to, from) = parts.into_iter().fold(K::default(), |a, b| a | b).span();
    (from, to)
}

/// Copies `src` into `dst` ordered by the digit at `shift` of the keys, which `counts` counts.
fn scatter<T: Copy, K: Key>(
    src: &[T],
    dst: &mut [T],
    counts: &[u32],
    shift: u32,
    key: &impl Fn(T) -> K,
) {
    // Offsets fit in `u32`: longer slices are sorted otherwise.
    let mask = counts.len() - 1;
    let mut at = [0u32; 1 << WIDE];
    let mut sum = 0;
    for (a, &c) in at.iter_mut().zip(counts) {
        *a = sum;
        sum += c;
    }
    for &v in src {
        let d = key(v).digit(shift, mask);
        let o = at[d];
        dst[o as usize] = v;
        at[d] = o + 1;
    }
}

/// Sorts `a` by the digits of `plan`, with `b` as room. True when the result is in `b`.
fn lsd<T: Copy, K: Key>(a: &mut [T], b: &mut [T], plan: Plan, key: &impl Fn(T) -> K) -> bool {
    let h = count(a, key, plan);
    let size = plan.mask() + 1;
    let mut in_b = false;
    for p in 0..plan.passes {
        let counts = &h[p as usize * size..][..size];
        if in_b {
            scatter(b, a, counts, plan.shift(p), key);
        } else {
            scatter(a, b, counts, plan.shift(p), key);
        }
        in_b = !in_b;
    }
    in_b
}

/// Sorts the bucket `from` by the bits `lo..hi`, the result into `to`.
fn bucket<T: Copy, K: Key>(
    from: &mut [T],
    to: &mut [T],
    (lo, hi): (u32, u32),
    key: &impl Fn(T) -> K,
) {
    if from.len() <= SMALL_BUCKET || u32::try_from(from.len()).is_err() {
        from.sort_by_key(|&v| key(v));
        to.copy_from_slice(from);
    } else if !lsd(from, to, Plan::new(lo, hi, from.len()), key) {
        to.copy_from_slice(from);
    }
}

/// `f(i, item)` for every item, on threads when `threads`.
fn each<T: Send, R: Send>(
    threads: bool,
    items: Vec<T>,
    f: impl Fn(usize, T) -> R + Sync,
) -> Vec<R> {
    if threads {
        par::each(items, f)
    } else {
        items
            .into_iter()
            .enumerate()
            .map(|(i, x)| f(i, x))
            .collect()
    }
}

/// Splits `data` into consecutive parts of the given lengths.
fn split<T>(mut data: &mut [T], lens: impl IntoIterator<Item = usize>) -> Vec<&mut [T]> {
    lens.into_iter()
        .map(|len| {
            let (part, rest) = std::mem::take(&mut data).split_at_mut(len);
            data = rest;
            part
        })
        .collect()
}

/// Sorts `data` by `key`: stably, or when not `stable`, in an order of equal keys that may
/// differ for short slices.
pub(crate) fn sort<T: Copy + Default + Send + Sync, K: Key>(
    data: &mut [T],
    key: impl Fn(T) -> K + Sync,
    stable: bool,
) {
    sort_by(data, key, stable, true);
}

/// [`sort`], by comparison for few elements with wide keys only if `compare`.
fn sort_by<T: Copy + Default + Send + Sync, K: Key>(
    data: &mut [T],
    key: impl Fn(T) -> K + Sync,
    stable: bool,
    compare: bool,
) {
    let n = data.len();
    if n <= SMALL {
        if stable {
            data.sort_by_key(|&v| key(v));
        } else {
            data.sort_unstable_by_key(|&v| key(v));
        }
        return;
    }
    let (lo, hi) = varying(data, &key);
    if hi == 0 {
        return;
    }
    // Keys whose varying bits take many passes (the bits of floats, wide integers) sort faster
    // by comparison while the elements are few.
    if compare && n < COMPARE_BELOW && Plan::new(lo, hi, n).passes >= COMPARE_PASSES {
        if stable {
            data.sort_by_key(|&v| key(v));
        } else {
            data.sort_unstable_by_key(|&v| key(v));
        }
        return;
    }
    // Zeroed memory costs nothing until it is written.
    let mut buf = vec![T::default(); n];
    let threads = n >= PAR;
    if n < SPLIT {
        if lsd(data, &mut buf, Plan::new(lo, hi, n), &key) {
            data.copy_from_slice(&buf);
        }
        return;
    }
    // The first pass, by the top 8 bits that vary, in pieces on threads: each piece writes its
    // share of every bucket after the shares of the pieces before it.
    let top = Plan {
        from: hi.saturating_sub(8),
        width: 8,
        passes: 1,
    };
    let pieces = if threads { n.div_ceil(PIECE) } else { 1 };
    let lens = || (0..pieces).map(|i| n * (i + 1) / pieces - n * i / pieces);
    let counts: Vec<Vec<u32>> = each(threads, split(&mut data[..], lens()), |_, src| {
        count(src, &key, top)
    });
    let mut shares = split(
        &mut buf[..],
        (0..256).flat_map(|d| counts.iter().map(move |c| c[d] as usize)),
    )
    .into_iter();
    let mut dsts: Vec<Vec<&mut [T]>> = (0..pieces).map(|_| Vec::with_capacity(256)).collect();
    for _ in 0..256 {
        for dst in &mut dsts {
            dst.push(
                shares
                    .next()
                    .expect("a share of each bucket for each piece"),
            );
        }
    }
    let items = split(&mut data[..], lens()).into_iter().zip(dsts).collect();
    each(threads, items, |_, (src, mut dst)| {
        let dst: &mut [&mut [T]; 256] = (&mut dst[..]).try_into().expect("256 buckets");
        let mut at = [0usize; 256];
        for &v in src.iter() {
            let d = key(v).digit(top.from, 0xff);
            dst[d][at[d]] = v;
            at[d] += 1;
        }
    });
    // Runs of whole buckets of about a 64th of the data each, sorted from `buf` back into `data`.
    let sizes = (0..256).map(|d| counts.iter().map(|c| c[d] as usize).sum::<usize>());
    let target = (n / 64).max(SMALL);
    let mut groups: Vec<Vec<usize>> = vec![Vec::new()];
    let mut len = 0;
    for c in sizes.filter(|&c| c > 0) {
        if len >= target {
            groups.push(Vec::new());
            len = 0;
        }
        groups.last_mut().expect("a group").push(c);
        len += c;
    }
    let lens = groups.iter().map(|g| g.iter().sum::<usize>());
    let froms = split(&mut buf[..], lens.clone());
    let tos = split(&mut data[..], lens);
    let items = groups.into_iter().zip(froms).zip(tos).collect();
    each(threads, items, |_, ((sizes, from), to)| {
        for (f, t) in split(from, sizes.iter().copied())
            .into_iter()
            .zip(split(to, sizes))
        {
            bucket(f, t, (lo, top.from), &key);
        }
    });
}

/// Writes to `out` the positions that sort `data` by `key`, stably: equal keys in the order of
/// their positions.
pub(crate) fn argsort<T: Copy + Sync, K: Key, O: Index>(
    data: &[T],
    key: impl Fn(T) -> K + Sync,
    out: &mut [O],
) {
    if u32::try_from(data.len()).is_ok() {
        argsort_as::<T, K, u32, O>(data, key, out);
    } else {
        argsort_as::<T, K, u64, O>(data, key, out);
    }
}

fn argsort_as<T: Copy + Sync, K: Key, P: Index, O: Index>(
    data: &[T],
    key: impl Fn(T) -> K + Sync,
    out: &mut [O],
) {
    let mut pairs: Vec<(K, P)> = data
        .iter()
        .enumerate()
        .map(|(i, &v)| (key(v), P::at(i)))
        .collect();
    sort_pairs(&mut pairs);
    for (o, (_, p)) in out.iter_mut().zip(pairs) {
        *o = O::at(p.get());
    }
}

/// Sorts pairs of a key and a position by the key, stably. A function of its own, compiled once
/// for each type of key and position, not once for each element type and order.
fn sort_pairs<K: Key, P: Index>(pairs: &mut [(K, P)]) {
    if pairs.len() <= SMALL {
        pairs.sort_unstable();
    } else {
        // Pairs of a key and a position sort no faster by comparison: the positions are
        // compared too, and a stable comparison sort moves them more.
        sort_by(pairs, |(k, _)| k, true, false);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(n: usize, seed: u64) -> Vec<u64> {
        let mut x = seed;
        (0..n)
            .map(|_| {
                x = x
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                x
            })
            .collect()
    }

    #[test]
    fn sorts_as_a_stable_comparison_sort_does() {
        for n in [0, 1, 7, 256, 257, 1000, 70_000, 300_000] {
            for shift in [0, 20, 56, 60] {
                let v: Vec<(u64, usize)> = lcg(n, n as u64 + shift)
                    .into_iter()
                    .map(|x| x >> shift)
                    .enumerate()
                    .map(|(i, x)| (x, i))
                    .collect();
                let mut want = v.clone();
                want.sort_by_key(|&(k, _)| k);
                let mut got = v.clone();
                sort(&mut got, |(k, _)| k, true);
                assert_eq!(got, want, "n={n} shift={shift}");
                let keys: Vec<u64> = v.iter().map(|&(k, _)| k).collect();
                let mut idx = vec![0i64; n];
                argsort(&keys, |k| k, &mut idx);
                let want: Vec<i64> = want.iter().map(|&(_, i)| i as i64).collect();
                assert_eq!(idx, want, "argsort n={n} shift={shift}");
            }
        }
    }
}
