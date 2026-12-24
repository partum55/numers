//! Quicksort and quickselect of 64-bit keys with AVX-512: whole registers are split around the
//! pivot at a time, and what is left of 128 keys or fewer goes through a sorting network. Equal
//! keys are equal bits, so the result does not depend on how the sort gets there: keys are signed
//! integers, or floats without NaNs and `-0.0`. Those others map to integers and back.
//!
//! Without AVX-512 nothing here runs and [`available`] says so: the callers have other sorts.

/// Keys that the kernels sort.
pub(crate) trait Key: Copy {
    /// As the bits of signed integers or of floats.
    const FLOAT: bool;
}
impl Key for i64 {
    const FLOAT: bool = false;
}
impl Key for f64 {
    const FLOAT: bool = true;
}

/// The bits of `v`, which the loops move about as integers.
#[cfg(target_arch = "x86_64")]
fn bits<K: Key>(v: &mut [K]) -> &mut [i64] {
    const { assert!(size_of::<K>() == 8 && align_of::<K>() == 8) };
    // SAFETY: only `i64` and `f64` are keys, of the same size and alignment, and all bits are
    // values of both.
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr().cast(), v.len()) }
}

/// Whether [`sort`] and [`select`] can run on this processor.
#[inline]
pub(crate) fn available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::is_x86_feature_detected as has;
        super::walk::level() == super::walk::Level::Avx512 && has!("popcnt") && has!("bmi2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    false
}

/// Keys for each thread, at least.
const GRAIN: usize = 1 << 15;

/// Sorts `v`: integers, or floats without NaNs and `-0.0`. Only where [`available`].
pub(crate) fn sort<K: Key>(v: &mut [K]) {
    assert!(available());
    #[cfg(target_arch = "x86_64")]
    {
        let v = bits(v);
        let sort = |v: &mut [i64]| {
            let deepest = depth(v.len());
            // SAFETY: the processor has AVX-512, checked above.
            unsafe { x86::sort::<K>(v, deepest) }
        };
        let threads = super::par::count_for(v.len(), GRAIN);
        if threads < 2 {
            return sort(v);
        }
        // Split here into parts small enough that they fill the threads evenly. Those that hold
        // one key only have no more to do.
        let most = v.len() / (2 * threads);
        let mut parts = vec![(v.len(), false)];
        for _ in 0..threads.ilog2() + 2 {
            let mut from = 0;
            let mut next = Vec::with_capacity(2 * parts.len());
            for &(len, done) in &parts {
                let part = &mut v[from..from + len];
                from += len;
                if done || len <= most {
                    next.push((len, done));
                    continue;
                }
                // SAFETY: as above; the part is longer than what one network sorts, as `GRAIN` is.
                let (at, done) = unsafe { x86::halves::<K>(part) };
                next.extend([(at, done), (len - at, false)]);
            }
            parts = next;
        }
        parts.retain(|p| p.0 > 0);
        let sizes: Vec<usize> = parts.iter().map(|p| p.0).collect();
        super::par::parts(v, &sizes, |i, part| {
            if !parts[i].1 {
                sort(part);
            }
        });
    }
}

/// Reorders `v` so that the element at each of the ascending `positions` is where a sort puts
/// it, with none greater before it and none less after. For keys as [`sort`] takes them.
pub(crate) fn select<K: Key>(v: &mut [K], positions: &[usize]) {
    assert!(available() && positions.iter().all(|&p| p < v.len()));
    #[cfg(target_arch = "x86_64")]
    {
        let v = bits(v);
        let mut from = 0;
        for &p in positions {
            if p >= from {
                let rest = &mut v[from..];
                let deepest = depth(rest.len());
                // SAFETY: as in `sort`; `p` is a position in `v`, checked above.
                unsafe { x86::select::<K>(rest, p - from, deepest) };
                from = p + 1;
            }
        }
    }
}

/// Splits after which the pivots are taken to be bad on purpose, and the rest sorted otherwise.
#[cfg(target_arch = "x86_64")]
fn depth(n: usize) -> u32 {
    2 * (usize::BITS - n.leading_zeros())
}

/// Whether `v` has only keys that [`sort`] takes: no NaN, and no `-0.0`, which equals another key.
fn plain(v: &[f64]) -> bool {
    super::walk::simd(
        #[inline(always)]
        || {
            v.iter().fold(true, |ok, x| {
                ok & (x.to_bits() << 1 != 0 || x.to_bits() == 0) & !x.is_nan()
            })
        },
    )
}

/// Sorts `v` by the order of its numbers, `-0.0` before `0.0` and NaNs last: those with the sign
/// bit, which are less than all numbers in their bits, after the others. False, with `v` as it
/// was, for a `stable` sort of keys that are equal and not the same. Only where [`available`].
pub(crate) fn sort_floats(v: &mut [f64], stable: bool) -> bool {
    if plain(v) {
        sort(v);
        return true;
    }
    if stable {
        return false;
    }
    // As integers, which order as the numbers do: those below zero with their other bits flipped.
    let flip = |x: &mut f64| {
        let bits = x.to_bits() as i64;
        *x = f64::from_bits((bits ^ ((bits >> 63) as u64 >> 1) as i64) as u64);
    };
    v.iter_mut().for_each(flip);
    #[cfg(target_arch = "x86_64")]
    sort(bits(v));
    v.iter_mut().for_each(flip);
    let nans = v.iter().take_while(|x| x.is_nan()).count();
    v.rotate_left(nans);
    true
}

/// [`select`] for floats; false, with `v` as it was, where it has other keys than [`sort`] takes.
pub(crate) fn select_floats(v: &mut [f64], positions: &[usize]) -> bool {
    let plain = plain(v);
    if plain {
        select(v, positions);
    }
    plain
}

/// The positions of the keys of `row` that are less than `middle`, then of those equal to it, then
/// of the others, each in order. NaNs are among the others.
pub(crate) fn sides<K: Key + PartialOrd>(row: &[K], middle: K) -> Vec<usize> {
    let (less, equal) = super::walk::simd(
        #[inline(always)]
        || {
            row.iter().fold((0, 0), |(less, equal), &x| {
                (
                    less + usize::from(x < middle),
                    equal + usize::from(x == middle),
                )
            })
        },
    );
    let mut out: Vec<usize> = Vec::with_capacity(row.len());
    let mut at = [0, less, less + equal];
    let mut from = 0;
    #[cfg(target_arch = "x86_64")]
    if available() {
        let to = out.as_mut_ptr().cast::<i64>();
        from = row.len() & !(x86::LANES - 1);
        // SAFETY: the processor has AVX-512; the keys are 64 bits wide, and there are as many of
        // each kind as `at` leaves room for in `out`.
        unsafe {
            x86::sides::<K>(
                row.as_ptr().cast(),
                from,
                bits(&mut [middle])[0],
                to,
                &mut at,
            )
        };
    }
    let room = out.spare_capacity_mut();
    for (i, &x) in row.iter().enumerate().skip(from) {
        // NaN, for which both are false, is of the last kind.
        let (less, at_most) = (x < middle, x <= middle);
        let next = &mut at[2 - usize::from(less) - usize::from(at_most)];
        room[*next].write(i);
        *next += 1;
    }
    assert!(at == [less, less + equal, row.len()]);
    // SAFETY: each cursor went from where one kind starts to where it ends, so all are written.
    unsafe { out.set_len(row.len()) };
    out
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    use super::Key;

    fn compare<K: Key>(a: &i64, b: &i64) -> std::cmp::Ordering {
        match K::FLOAT {
            true => f64::from_bits(*a as u64).total_cmp(&f64::from_bits(*b as u64)),
            false => a.cmp(b),
        }
    }

    pub(super) const LANES: usize = 8;

    /// Writes the positions of the first `n` keys at `row` to `out`, each at the cursor in `at` of
    /// its kind: less than `middle`, equal to it, or neither.
    ///
    /// # Safety
    /// The processor must have AVX-512 (F, DQ) and `popcnt`. `row` must be valid for `n` keys, a
    /// multiple of `LANES`, and `out` for as many positions from each cursor on as there are keys
    /// of its kind.
    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512bw,popcnt")]
    pub(super) unsafe fn sides<K: Key>(
        row: *const i64,
        n: usize,
        middle: i64,
        out: *mut i64,
        at: &mut [usize; 3],
    ) {
        let pivot = _mm512_set1_epi64(middle);
        let mut here = _mm512_setr_epi64(0, 1, 2, 3, 4, 5, 6, 7);
        let step = _mm512_set1_epi64(LANES as i64);
        let mut i = 0;
        while i < n {
            // SAFETY: `i` is less than `n`, and both are multiples of `LANES`.
            let x = unsafe { _mm512_loadu_epi64(row.add(i)) };
            let (less, equal) = if K::FLOAT {
                let (x, p) = (_mm512_castsi512_pd(x), _mm512_castsi512_pd(pivot));
                (
                    _mm512_cmp_pd_mask::<_CMP_LT_OQ>(x, p),
                    _mm512_cmp_pd_mask::<_CMP_EQ_OQ>(x, p),
                )
            } else {
                (
                    _mm512_cmplt_epi64_mask(x, pivot),
                    _mm512_cmpeq_epi64_mask(x, pivot),
                )
            };
            for (next, kind) in at.iter_mut().zip([less, equal, !(less | equal)]) {
                let count = kind.count_ones();
                let some = _mm512_maskz_compress_epi64(kind, here);
                // SAFETY: only `count` positions are written, for which there is room.
                unsafe {
                    let first = ((1u32 << count) - 1) as __mmask8;
                    _mm512_mask_storeu_epi64(out.add(*next), first, some);
                }
                *next += count as usize;
            }
            here = _mm512_add_epi64(here, step);
            i += LANES;
        }
    }
    /// Registers that the network sorts at once.
    const REGISTERS: usize = 16;
    const FEW: usize = REGISTERS * LANES;

    #[target_feature(enable = "avx512f,popcnt,bmi2")]
    #[inline]
    fn min<K: Key>(a: __m512i, b: __m512i) -> __m512i {
        match K::FLOAT {
            true => _mm512_castpd_si512(_mm512_min_pd(floats(a), floats(b))),
            false => _mm512_min_epi64(a, b),
        }
    }

    #[target_feature(enable = "avx512f,popcnt,bmi2")]
    #[inline]
    fn max<K: Key>(a: __m512i, b: __m512i) -> __m512i {
        match K::FLOAT {
            true => _mm512_castpd_si512(_mm512_max_pd(floats(a), floats(b))),
            false => _mm512_max_epi64(a, b),
        }
    }

    #[target_feature(enable = "avx512f,popcnt,bmi2")]
    #[inline]
    fn floats(a: __m512i) -> __m512d {
        _mm512_castsi512_pd(a)
    }

    /// The lesser of `a` and `b` where `mask` is 0, the greater where it is 1.
    #[target_feature(enable = "avx512f,popcnt,bmi2")]
    #[inline]
    fn exchange<K: Key>(a: __m512i, b: __m512i, mask: __mmask8) -> __m512i {
        _mm512_mask_mov_epi64(min::<K>(a, b), mask, max::<K>(a, b))
    }

    #[target_feature(enable = "avx512f,popcnt,bmi2")]
    #[inline]
    fn reversed(a: __m512i) -> __m512i {
        _mm512_permutexvar_epi64(_mm512_set_epi64(0, 1, 2, 3, 4, 5, 6, 7), a)
    }

    /// Neighbours in order.
    #[target_feature(enable = "avx512f,popcnt,bmi2")]
    #[inline]
    fn pairs<K: Key>(a: __m512i) -> __m512i {
        exchange::<K>(a, _mm512_shuffle_epi32::<0b01_00_11_10>(a), 0b1010_1010)
    }

    /// Elements two apart in order.
    #[target_feature(enable = "avx512f,popcnt,bmi2")]
    #[inline]
    fn twos<K: Key>(a: __m512i) -> __m512i {
        exchange::<K>(a, _mm512_permutex_epi64::<0b01_00_11_10>(a), 0b1100_1100)
    }

    /// Sorts a register.
    #[target_feature(enable = "avx512f,popcnt,bmi2")]
    #[inline]
    fn sort_register<K: Key>(a: __m512i) -> __m512i {
        let a = pairs::<K>(a);
        let a = exchange::<K>(a, _mm512_permutex_epi64::<0b00_01_10_11>(a), 0b1100_1100);
        let a = pairs::<K>(a);
        let a = exchange::<K>(a, reversed(a), 0b1111_0000);
        pairs::<K>(twos::<K>(a))
    }

    /// Sorts up to [`FEW`] keys.
    #[target_feature(enable = "avx512f,popcnt,bmi2")]
    unsafe fn few<K: Key>(v: &mut [i64]) {
        // SAFETY: the register count is what the keys need.
        unsafe {
            match v.len().div_ceil(LANES) {
                0 => {}
                1 => registers::<K, 1>(v, sort_1::<K>),
                2 => registers::<K, 2>(v, sort_2::<K>),
                3..=4 => registers::<K, 4>(v, sort_4::<K>),
                5..=8 => registers::<K, 8>(v, sort_8::<K>),
                _ => registers::<K, REGISTERS>(v, sort_16::<K>),
            }
        }
    }

    /// Sorts keys that fill up to `N` registers with `sort`.
    ///
    /// # Safety
    /// The CPU has the features below, which `sort` needs too.
    #[target_feature(enable = "avx512f,popcnt,bmi2")]
    #[inline]
    unsafe fn registers<K: Key, const N: usize>(v: &mut [i64], sort: unsafe fn(&mut [__m512i; N])) {
        assert!(!v.is_empty() && v.len() <= N * LANES);
        let last = match K::FLOAT {
            true => _mm512_castpd_si512(_mm512_set1_pd(f64::INFINITY)),
            false => _mm512_set1_epi64(i64::MAX),
        };
        let mut r = [last; N];
        let used = v.len().div_ceil(LANES);
        let tail = 0xffu8 >> (used * LANES - v.len());
        let p = v.as_mut_ptr();
        // SAFETY: whole registers of `v`, and of the last one the elements that `tail` keeps; the
        // processor has what `sort` needs, as this function does.
        unsafe {
            for (i, r) in r[..used - 1].iter_mut().enumerate() {
                *r = _mm512_loadu_si512(p.add(i * LANES).cast());
            }
            r[used - 1] = _mm512_mask_loadu_epi64(last, tail, p.add((used - 1) * LANES));
            sort(&mut r);
            for (i, r) in r[..used - 1].iter().enumerate() {
                _mm512_storeu_si512(p.add(i * LANES).cast(), *r);
            }
            _mm512_mask_storeu_epi64(p.add((used - 1) * LANES), tail, r[used - 1]);
        }
    }

    #[target_feature(enable = "avx512f,popcnt,bmi2")]
    fn sort_1<K: Key>(r: &mut [__m512i; 1]) {
        r[0] = sort_register::<K>(r[0]);
    }

    /// `$name` sorts `$n` registers of keys: each lane through all the registers, by the exchanges
    /// `$network`, then the lanes merged two by two, four by four and eight by eight.
    ///
    /// The sorted halves of each `WIDTH` lanes, which go through all registers, become one
    /// sequence that goes along the `WIDTH` lanes of each register before the next one. The two
    /// halves are a sequence that rises, in the first lanes, and falls, in the others from the
    /// last register back. So exchanges of a register with the one as far from the other end,
    /// backwards, sort it: among all, then among half of them, and at last within each register.
    /// `$merge` lists these exchanges. The registers are named by constants: that way the compiler
    /// keeps them in registers.
    macro_rules! sorts {
        ($($name:ident $n:literal [$($i:literal $j:literal),*] [$($a:literal $b:literal),*])*) => {
            $(
                #[target_feature(enable = "avx512f,popcnt,bmi2")]
                fn $name<K: Key>(out: &mut [__m512i; $n]) {
                    let mut r = *out;
                    $(
                        let (x, y) = (r[$i], r[$j]);
                        r[$i] = min::<K>(x, y);
                        r[$j] = max::<K>(x, y);
                    )*
                    $(
                        let (x, y) = (r[$a], backwards::<2>(r[$b]));
                        r[$a] = min::<K>(x, y);
                        r[$b] = backwards::<2>(max::<K>(x, y));
                    )*
                    for x in &mut r {
                        *x = pairs::<K>(*x);
                    }
                    $(
                        let (x, y) = (r[$a], backwards::<4>(r[$b]));
                        r[$a] = min::<K>(x, y);
                        r[$b] = backwards::<4>(max::<K>(x, y));
                    )*
                    for x in &mut r {
                        *x = pairs::<K>(exchange::<K>(*x, backwards::<4>(*x), 0b1100_1100));
                    }
                    $(
                        let (x, y) = (r[$a], backwards::<8>(r[$b]));
                        r[$a] = min::<K>(x, y);
                        r[$b] = backwards::<8>(max::<K>(x, y));
                    )*
                    for (out, x) in out.iter_mut().zip(r) {
                        let x = exchange::<K>(x, reversed(x), 0b1111_0000);
                        *out = pairs::<K>(twos::<K>(x));
                    }
                }
            )*
            /// The exchanges that sort each lane, for the tests.
            #[cfg(test)]
            pub(super) const NETWORKS: &[(usize, &[(usize, usize)])] = &[$(($n, &[$(($i, $j)),*])),*];
        };
    }
    #[rustfmt::skip]
    sorts! {
        sort_2 2 [0 1] [0 1]
        sort_4 4 [0 2, 1 3, 0 1, 2 3, 1 2] [0 3, 1 2, 0 1, 2 3]
        sort_8 8 [
            0 2, 1 3, 4 6, 5 7,
            0 4, 1 5, 2 6, 3 7,
            0 1, 2 3, 4 5, 6 7,
            2 4, 3 5,
            1 4, 3 6,
            1 2, 3 4, 5 6
        ] [
            0 7, 1 6, 2 5, 3 4,
            0 3, 1 2, 4 7, 5 6,
            0 1, 2 3, 4 5, 6 7
        ]
        sort_16 16 [
            0 13, 1 12, 2 15, 3 14, 4 8, 5 6, 7 11, 9 10,
            0 5, 1 7, 2 9, 3 4, 6 13, 8 14, 10 15, 11 12,
            0 1, 2 3, 4 5, 6 8, 7 9, 10 11, 12 13, 14 15,
            0 2, 1 3, 4 10, 5 11, 6 7, 8 9, 12 14, 13 15,
            1 2, 3 12, 4 6, 5 7, 8 10, 9 11, 13 14,
            1 4, 2 6, 5 8, 7 10, 9 13, 11 14,
            2 4, 3 6, 9 12, 11 13,
            3 5, 6 8, 7 9, 10 12,
            3 4, 5 6, 7 8, 9 10, 11 12,
            6 7, 8 9
        ] [
            0 15, 1 14, 2 13, 3 12, 4 11, 5 10, 6 9, 7 8,
            0 7, 1 6, 2 5, 3 4, 8 15, 9 14, 10 13, 11 12,
            0 3, 1 2, 4 7, 5 6, 8 11, 9 10, 12 15, 13 14,
            0 1, 2 3, 4 5, 6 7, 8 9, 10 11, 12 13, 14 15
        ]
    }

    /// Each `WIDTH` lanes in the reverse order.
    #[target_feature(enable = "avx512f,popcnt,bmi2")]
    #[inline]
    fn backwards<const WIDTH: usize>(a: __m512i) -> __m512i {
        match WIDTH {
            2 => _mm512_shuffle_epi32::<0b01_00_11_10>(a),
            4 => _mm512_permutex_epi64::<0b00_01_10_11>(a),
            _ => reversed(a),
        }
    }

    /// A key near the middle of `v`, of 64 taken evenly from it.
    ///
    /// # Safety
    /// The CPU has the features below.
    #[target_feature(enable = "avx512f,popcnt,bmi2")]
    unsafe fn pivot<K: Key>(v: &[i64]) -> i64 {
        let step = v.len() / 64;
        let mut some: [i64; 64] = std::array::from_fn(|i| v[i * step + step / 2]);
        // SAFETY: the processor has AVX-512, as for this function.
        unsafe { few::<K>(&mut some) };
        some[32]
    }

    /// For each set of lanes, as bits, the lanes in it and then the others.
    static ORDERS: [[u8; LANES]; 256] = {
        let mut orders = [[0; LANES]; 256];
        let mut set = 0;
        while set < 256 {
            let (mut lane, mut to) = (0, 0);
            while lane < 2 * LANES {
                // All lanes twice: for those in the set, then for the others.
                let wanted = lane < LANES;
                if (set >> (lane % LANES) & 1 == 1) == wanted {
                    orders[set][to] = (lane % LANES) as u8;
                    to += 1;
                }
                lane += 1;
            }
            set += 1;
        }
        orders
    };

    /// Registers that [`split`] loads at a time.
    const BLOCK: usize = 4;

    /// Moves the keys below `pivot` (or not above it, when `equal`) to the front of `v`, and counts
    /// them. `v` has more than [`FEW`] keys.
    ///
    /// # Safety
    /// The CPU has the features below.
    #[target_feature(enable = "avx512f,popcnt,bmi2")]
    unsafe fn split<K: Key>(v: &mut [i64], pivot: i64, equal: bool) -> usize {
        assert!(v.len() > FEW);
        const WIDTH: usize = BLOCK * LANES;
        let (n, p) = (v.len(), v.as_mut_ptr());
        let middle = _mm512_set1_epi64(pivot);
        let below = |x: __m512i| -> __mmask8 {
            let (a, b) = (floats(x), floats(middle));
            match (K::FLOAT, equal) {
                (true, true) => _mm512_cmp_pd_mask::<_CMP_LE_OQ>(a, b),
                (true, false) => _mm512_cmp_pd_mask::<_CMP_LT_OQ>(a, b),
                (false, true) => _mm512_cmple_epi64_mask(x, middle),
                (false, false) => _mm512_cmplt_epi64_mask(x, middle),
            }
        };
        // The keys that go to the front come first in the register it gives, the others last.
        let parted = |x: __m512i| {
            let low = below(x);
            // SAFETY: an entry of the table has 8 bytes.
            let order = unsafe { _mm_loadl_epi64(ORDERS[low as usize].as_ptr().cast()) };
            let x = _mm512_permutexvar_epi64(_mm512_cvtepu8_epi64(order), x);
            (x, low.count_ones() as usize)
        };
        // Keys `from..to` are still to be read, and `front` and `back` are where those read go, to
        // the front and the back of `v`. The blocks at both ends wait aside, which leaves room for
        // two blocks between reading and writing. The next block is read at the end that has less
        // of this room: then there is room for one at both ends.
        let mut aside = [0i64; 3 * WIDTH];
        aside[..WIDTH].copy_from_slice(&v[..WIDTH]);
        aside[WIDTH..2 * WIDTH].copy_from_slice(&v[n - WIDTH..]);
        let (mut from, mut to) = (WIDTH, n - WIDTH);
        let (mut front, mut back) = (0, n);
        // SAFETY: `from + WIDTH <= to` before a block is read. As above, after it is, there are
        // `WIDTH` places free after `front` and before `back`, of which each of its registers
        // takes `LANES` in all, and is written whole at both ends.
        unsafe {
            while from + WIDTH <= to {
                let at = if front + (back - to) < from {
                    to -= WIDTH;
                    to
                } else {
                    from += WIDTH;
                    from - WIDTH
                };
                let mut block = [_mm512_setzero_si512(); BLOCK];
                for (k, x) in block.iter_mut().enumerate() {
                    *x = _mm512_loadu_si512(p.add(at + k * LANES).cast());
                }
                for x in block {
                    let (x, count) = parted(x);
                    _mm512_storeu_si512(p.add(front).cast(), x);
                    _mm512_storeu_si512(p.add(back - LANES).cast(), x);
                    front += count;
                    back -= LANES - count;
                }
            }
        }
        // All that is not written yet, for which there is just the room between `front` and `back`.
        let rest = to - from;
        aside[2 * WIDTH..][..rest].copy_from_slice(&v[from..to]);
        let (whole, last) = aside[..2 * WIDTH + rest].as_chunks::<LANES>();
        for x in whole {
            // SAFETY: `x` has a register of keys, and the lanes that are not masked are the keys
            // for each end.
            unsafe {
                let (x, count) = parted(_mm512_loadu_si512(x.as_ptr().cast()));
                let low = ((1u32 << count) - 1) as __mmask8;
                _mm512_mask_storeu_epi64(p.add(front), low, x);
                _mm512_mask_storeu_epi64(p.add(back - LANES), !low, x);
                front += count;
                back -= LANES - count;
            }
        }
        for &x in last {
            if below(_mm512_set1_epi64(x)) != 0 {
                v[front] = x;
                front += 1;
            } else {
                back -= 1;
                v[back] = x;
            }
        }
        debug_assert_eq!(front, back);
        front
    }

    /// Two parts of `v`, not both of them empty, with no key of the first above one of the
    /// second, as `(start of the second, whether the first holds one key only, many times)`.
    ///
    /// # Safety
    /// As for [`split`].
    #[target_feature(enable = "avx512f,popcnt,bmi2")]
    pub(super) unsafe fn halves<K: Key>(v: &mut [i64]) -> (usize, bool) {
        // SAFETY: the caller's promises.
        unsafe {
            let middle = pivot::<K>(v);
            match split::<K>(v, middle, false) {
                // The pivot is the least key: those that equal it are in place at the front.
                0 => (split::<K>(v, middle, true), true),
                at => (at, false),
            }
        }
    }

    /// # Safety
    /// As for [`split`].
    #[target_feature(enable = "avx512f,popcnt,bmi2")]
    pub(super) unsafe fn sort<K: Key>(mut v: &mut [i64], mut depth: u32) {
        // SAFETY: the caller's promises, which hold for parts of `v` too.
        unsafe {
            while v.len() > FEW {
                if depth == 0 {
                    return v.sort_unstable_by(compare::<K>);
                }
                depth -= 1;
                let (at, done) = halves::<K>(v);
                let (first, second) = v.split_at_mut(at);
                if !done {
                    sort::<K>(first, depth);
                }
                v = second;
            }
            few::<K>(v);
        }
    }

    /// # Safety
    /// As for [`split`], and `k < v.len()`.
    #[target_feature(enable = "avx512f,popcnt,bmi2")]
    pub(super) unsafe fn select<K: Key>(mut v: &mut [i64], mut k: usize, mut depth: u32) {
        // SAFETY: the caller's promises, which hold for the part of `v` that has `k`.
        unsafe {
            while v.len() > FEW {
                if depth == 0 {
                    v.select_nth_unstable_by(k, compare::<K>);
                    return;
                }
                depth -= 1;
                let (at, done) = halves::<K>(v);
                let (first, second) = v.split_at_mut(at);
                if k < at {
                    if done {
                        return;
                    }
                    v = first;
                } else {
                    k -= at;
                    v = second;
                }
            }
            few::<K>(v);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sides_split_as_a_stable_partition() {
        let mut state = 7u64;
        for n in [0, 1, 7, 8, 9, 100, 1003] {
            let v: Vec<f64> = (0..n)
                .map(|_| {
                    state = state
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    match state >> 60 {
                        0 => f64::NAN,
                        1 => -0.0,
                        k => k as f64 - 2.0,
                    }
                })
                .collect();
            for middle in [0.0, 5.0, 100.0, -1.0] {
                let want: Vec<usize> = (0..n)
                    .filter(|&i| v[i] < middle)
                    .chain((0..n).filter(|&i| v[i] == middle))
                    .chain((0..n).filter(|&i| v[i] > middle || v[i].is_nan()))
                    .collect();
                assert_eq!(sides(&v, middle), want, "{n} {middle}");
                let ints: Vec<i64> = v.iter().map(|&x| x as i64).collect();
                let middle = middle as i64;
                let got = sides(&ints, middle);
                assert!(got.windows(2).all(|w| {
                    let key = |i: usize| (ints[i].cmp(&middle), i);
                    key(w[0]) < key(w[1])
                }));
            }
        }
    }

    fn keys(n: usize, kinds: u64) -> Vec<i64> {
        let mut x = n as u64 + 1;
        let mut next = || {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((x >> 11) % kinds) as i64 - (kinds / 2) as i64
        };
        (0..n).map(|_| next()).collect()
    }

    #[test]
    fn sorts_and_selects_as_the_standard_library() {
        if !available() {
            return;
        }
        let sizes = (0..140).chain([255, 256, 257, 1000, 4097, 30_000]);
        for n in sizes {
            for kinds in [1, 2, 9, 1 << 50] {
                let given = keys(n, kinds);
                let mut want = given.clone();
                want.sort_unstable();
                let mut got = given.clone();
                sort(&mut got);
                assert_eq!(got, want, "n={n} kinds={kinds}");
                sort(&mut got);
                assert_eq!(got, want, "sorted, n={n} kinds={kinds}");
                got.reverse();
                sort(&mut got);
                assert_eq!(got, want, "reversed, n={n} kinds={kinds}");
                let mut floats: Vec<f64> = given.iter().map(|&x| x as f64).collect();
                sort(&mut floats);
                assert!(floats.iter().zip(&want).all(|(&x, &y)| x == y as f64));
                if n == 0 {
                    continue;
                }
                let at = [0, n / 3, n / 2, n - 1];
                let mut got = given.clone();
                select(&mut got, &at);
                for p in at {
                    assert_eq!(got[p], want[p]);
                    assert!(got[..p].iter().all(|&x| x <= want[p]));
                    assert!(got[p..].iter().all(|&x| x >= want[p]));
                }
                got.sort_unstable();
                assert_eq!(got, want);
            }
        }
    }

    /// A network that sorts every sequence of zeros and ones sorts everything.
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn the_networks_sort() {
        for &(n, network) in x86::NETWORKS {
            for given in 0u32..1 << n {
                let mut x = given;
                for &(i, j) in network {
                    if x >> i & 1 > x >> j & 1 {
                        x ^= 1 << i | 1 << j;
                    }
                }
                let ones = x.count_ones();
                assert_eq!(x, ((1 << ones) - 1) << (n as u32 - ones));
            }
        }
    }

    #[test]
    fn floats_sort_in_their_total_order_with_nans_last() {
        if !available() {
            return;
        }
        let odd = [
            f64::NAN,
            -f64::NAN,
            -0.0,
            0.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            -1e-310,
        ];
        for n in [3, 60, 700] {
            let mut v: Vec<f64> = keys(n, 40).iter().map(|&x| x as f64 / 3.0).collect();
            v.iter_mut()
                .step_by(5)
                .zip(odd.iter().cycle())
                .for_each(|(x, &y)| *x = y);
            let mut want = v.clone();
            want.sort_by(|a, b| a.is_nan().cmp(&b.is_nan()).then(a.total_cmp(b)));
            // NaNs with the sign bit go behind those without, in the order of the kernel.
            let nans = want.iter().position(|x| x.is_nan()).unwrap_or(n);
            assert!(!sort_floats(&mut v, true) && sort_floats(&mut v, false));
            let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&v[..nans]), bits(&want[..nans]));
            assert!(v[nans..].iter().all(|x| x.is_nan()));
            assert!(!select_floats(&mut v, &[1]));
        }
    }
}
