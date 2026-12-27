//! Loops over strided memory.

use super::element::BLOCK;
use crate::layout::MAX_NDIM;

/// The axes from outermost to innermost, in the order that walks memory best.
///
/// This is NumPy's "K" order, so it also tells which layout NumPy would give the result.
pub fn axis_order(ndim: usize, strides: &[&[isize]]) -> [usize; MAX_NDIM] {
    // `order` is built innermost first and reversed at the end.
    let mut order = [0; MAX_NDIM];
    for (i, axis) in order[..ndim].iter_mut().enumerate() {
        *axis = ndim - 1 - i;
    }
    for i in 1..ndim {
        let axis = order[i];
        let mut pos = i;
        for j in (0..i).rev() {
            let inner = order[j];
            let mut swap = None;
            for s in strides {
                let (x, y) = (s[axis].unsigned_abs(), s[inner].unsigned_abs());
                if x != 0 && y != 0 {
                    if y <= x {
                        swap = Some(false);
                    } else if swap.is_none() {
                        swap = Some(true);
                    }
                }
            }
            match swap {
                Some(true) => pos = j,
                Some(false) => break,
                None => {}
            }
        }
        order[pos..=i].rotate_right(1);
    }
    order[..ndim].reverse();
    order
}

/// Calls `run(offsets, len, steps)` for straight runs of elements that together cover `shape`.
///
/// `strides` has one entry per array, the first decides ties in the order of the axes.
#[inline]
pub(crate) fn walk<const N: usize>(
    shape: &[usize],
    strides: [&[isize]; N],
    mut run: impl FnMut([isize; N], usize, [isize; N]),
) {
    if let Some((n, step)) = flat(shape, strides) {
        if n > 0 {
            run([0; N], n, step);
        }
        return;
    }
    if let Some(plan) = Plan::new(shape, strides) {
        plan.range(0, plan.len(), &mut |at, len, step, rows, next| {
            each_row(at, len, step, rows, next, &mut run)
        });
    }
}

/// The length and steps of a walk of at most one axis, without a [`Plan`], which sets up room
/// for every axis there could be; `None` for more axes.
#[inline(always)]
fn flat<const N: usize>(shape: &[usize], strides: [&[isize]; N]) -> Option<(usize, [isize; N])> {
    match *shape {
        [] => Some((1, [0; N])),
        [1] => Some((1, [0; N])),
        [n] => Some((n, strides.map(|s| s[0]))),
        _ => None,
    }
}

/// Elements per thread, at least: fewer take longer to hand over than to compute.
pub(crate) const GRAIN: usize = 1 << 16;

/// [`GRAIN`] for functions that take some 10 ns an element, such as `sinh` or `arcsin` of the C
/// library: handing a piece to a thread pays off with fewer of them.
pub(crate) const SLOW_GRAIN: usize = 1 << 14;

/// [`walk`], with pieces of large arrays on several threads, unless the first array, which is
/// written, has elements that share memory.
///
/// # Safety
/// `run` may be called from several threads at once, for different elements.
#[inline]
pub(crate) unsafe fn walk_par<const N: usize>(
    shape: &[usize],
    strides: [&[isize]; N],
    run: impl Fn([isize; N], usize, [isize; N]),
) {
    // SAFETY: as the caller promises.
    unsafe { walk_par_outs(shape, strides, 1, run) }
}

/// [`walk`], splitting large arrays across threads unless any of the first `outs` arrays has
/// elements that share memory. Strides count elements.
///
/// # Safety
/// `run` may be called from several threads at once, for different elements.
#[inline]
pub(crate) unsafe fn walk_par_outs<const N: usize>(
    shape: &[usize],
    strides: [&[isize]; N],
    outs: usize,
    run: impl Fn([isize; N], usize, [isize; N]),
) {
    // SAFETY: as the caller promises.
    unsafe { walk_par_grain(shape, strides, outs, GRAIN, run) }
}

/// [`walk_par_outs`] in pieces of at least `grain` elements.
///
/// # Safety
/// `run` may be called from several threads at once, for different elements.
#[inline]
pub(crate) unsafe fn walk_par_grain<const N: usize>(
    shape: &[usize],
    strides: [&[isize]; N],
    outs: usize,
    grain: usize,
    run: impl Fn([isize; N], usize, [isize; N]),
) {
    let block = |at, len, step, rows, next| each_row(at, len, step, rows, next, &run);
    // SAFETY: as the caller promises.
    unsafe { walk_par_dyn(shape, strides, outs, grain, &block) }
}

/// Calls `run` for `rows` runs that lie `next` apart. Compiled for every loop, so that `run` is
/// inlined here: the shared walks call a trait object once for a block of rows, not for each.
#[inline]
fn each_row<const N: usize>(
    mut at: [isize; N],
    len: usize,
    step: [isize; N],
    rows: usize,
    next: [isize; N],
    mut run: impl FnMut([isize; N], usize, [isize; N]),
) {
    for _ in 0..rows {
        run(at, len, step);
        for k in 0..N {
            at[k] += next[k];
        }
    }
}

/// The body of [`walk_par_grain`], compiled once for each `N` rather than for every loop: only
/// `run`, which does a whole block of rows a call, is worth a copy of its own.
///
/// # Safety
/// As for [`walk_par_grain`].
unsafe fn walk_par_dyn<const N: usize>(
    shape: &[usize],
    strides: [&[isize]; N],
    outs: usize,
    grain: usize,
    run: &dyn Fn([isize; N], usize, [isize; N], usize, [isize; N]),
) {
    if let Some((n, step)) = flat(shape, strides) {
        if n == 0 {
            return;
        }
        if n > 1 && step[..outs].contains(&0) {
            return run([0; N], n, step, 1, [0; N]);
        }
        // SAFETY: as the caller promises.
        return unsafe {
            crate::kernels::par::pieces(n, grain, |from, to| {
                run(step.map(|s| s * from as isize), to - from, step, 1, [0; N])
            })
        };
    }
    let Some(plan) = Plan::new(shape, strides) else {
        return;
    };
    let n = plan.len();
    let shared = |k: usize| {
        let axes = (0..=plan.inner).map(|axis| (plan.dims[axis], plan.steps[axis][k]));
        !crate::layout::elements_distinct(1, axes)
    };
    if (0..outs).any(shared) {
        return plan.range(0, n, &mut { run });
    }
    // SAFETY: as the caller promises.
    unsafe { crate::kernels::par::pieces(n, grain, |from, to| plan.range(from, to, &mut { run })) };
}

/// The axes of a walk, outermost first: in the order that walks memory best, without those of
/// length 1, and with neighbours that are contiguous in memory merged.
pub(crate) struct Plan<const N: usize> {
    pub(crate) dims: [usize; MAX_NDIM],
    steps: [[isize; N]; MAX_NDIM],
    /// The last axis, which runs are along.
    pub(crate) inner: usize,
}

impl<const N: usize> Plan<N> {
    pub(crate) fn new(shape: &[usize], strides: [&[isize]; N]) -> Option<Self> {
        if shape.contains(&0) {
            return None;
        }
        // The stride of an axis of length 1 means nothing and must not influence the order.
        let mut used = [[0; MAX_NDIM]; N];
        for (used, s) in used.iter_mut().zip(strides) {
            for i in (0..shape.len()).filter(|&i| shape[i] != 1) {
                used[i] = s[i];
            }
        }
        let strides = used.each_ref().map(|s| &s[..shape.len()]);
        let mut dims = [1usize; MAX_NDIM];
        let mut steps = [[0isize; N]; MAX_NDIM];
        let mut n = 0;
        for &axis in &axis_order(shape.len(), &strides)[..shape.len()] {
            let (len, step) = (shape[axis], strides.map(|s| s[axis]));
            if len == 1 {
                continue;
            }
            if n > 0 && (0..N).all(|k| steps[n - 1][k] == step[k] * len as isize) {
                dims[n - 1] *= len;
                steps[n - 1] = step;
            } else {
                dims[n] = len;
                steps[n] = step;
                n += 1;
            }
        }
        let inner = n.saturating_sub(1);
        Some(Plan { dims, steps, inner })
    }

    pub(crate) fn len(&self) -> usize {
        self.dims[..=self.inner].iter().product()
    }

    /// Calls `run` for the elements from number `from` to before `to`, in the order of the walk:
    /// with the first run of a block, the length and steps of its runs, their number, and the steps
    /// from one to the next. `run` is a trait object, so this is not compiled for every loop.
    #[allow(clippy::type_complexity)]
    fn range(
        &self,
        from: usize,
        to: usize,
        run: &mut dyn FnMut([isize; N], usize, [isize; N], usize, [isize; N]),
    ) {
        let (dims, steps, inner) = (&self.dims, &self.steps, self.inner);
        let mut index = [0usize; MAX_NDIM];
        let mut at = [0isize; N];
        let mut rest = from;
        for axis in (0..=inner).rev() {
            index[axis] = rest % dims[axis];
            rest /= dims[axis];
            for k in 0..N {
                at[k] += steps[axis][k] * index[axis] as isize;
            }
        }
        let mut left = to - from;
        while left > 0 {
            let len = (dims[inner] - index[inner]).min(left);
            // Whole rows that follow one another along the axis before go in one call.
            let (mut rows, mut next) = (1, [0; N]);
            if inner > 0 && len == dims[inner] {
                (rows, next) = (
                    (dims[inner - 1] - index[inner - 1]).min(left / len),
                    steps[inner - 1],
                );
            }
            run(at, len, steps[inner], rows, next);
            if rows > 1 {
                index[inner - 1] += rows - 1;
                for k in 0..N {
                    at[k] += next[k] * (rows - 1) as isize;
                }
            }
            left -= len * rows;
            if left == 0 {
                return;
            }
            for k in 0..N {
                at[k] -= steps[inner][k] * index[inner] as isize;
            }
            index[inner] = 0;
            // The next row: there is one, as elements are left.
            let mut axis = inner;
            loop {
                axis -= 1;
                index[axis] += 1;
                for k in 0..N {
                    at[k] += steps[axis][k];
                }
                if index[axis] < dims[axis] {
                    break;
                }
                for k in 0..N {
                    at[k] -= steps[axis][k] * dims[axis] as isize;
                }
                index[axis] = 0;
            }
        }
    }
}

/// Calls `run(index, offsets)` for the start of every row along the last axis, in row-major order.
/// `index` is the position on all axes but the last.
pub fn lines<const N: usize>(
    shape: &[usize],
    strides: [&[isize]; N],
    mut run: impl FnMut(&[usize], [isize; N]),
) {
    if shape.contains(&0) {
        return;
    }
    let outer = shape.len().saturating_sub(1);
    let (mut index, mut at) = ([0; MAX_NDIM], [0; N]);
    loop {
        run(&index[..outer], at);
        let mut axis = outer;
        loop {
            if axis == 0 {
                return;
            }
            axis -= 1;
            index[axis] += 1;
            let wraps = index[axis] == shape[axis];
            for k in 0..N {
                let back = if wraps { shape[axis] as isize } else { 0 };
                at[k] += strides[k][axis] * (1 - back);
            }
            if !wraps {
                break;
            }
            index[axis] = 0;
        }
    }
}

/// The vector instructions the loops are compiled for. Every level gives the same results, only
/// faster: the compiler never fuses `a * b + c` by itself, only `mul_add` does.
/// x86-64 only: elsewhere the loops are compiled once, for the target.
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Level {
    Generic,
    /// AVX2 and FMA, x86-64-v3.
    Avx2,
    /// AVX-512 F, CD, BW, DQ and VL on top, x86-64-v4.
    Avx512,
}

/// The best level the processor has, or a lower one that `NUMERS_CPU` (`generic`, `avx2`) asks
/// for, to test the others.
#[cfg(target_arch = "x86_64")]
pub(crate) fn level() -> Level {
    static LEVEL: std::sync::OnceLock<Level> = std::sync::OnceLock::new();
    *LEVEL.get_or_init(|| {
        let cap = match std::env::var("NUMERS_CPU").as_deref() {
            Ok("generic") => Level::Generic,
            Ok("avx2") => Level::Avx2,
            _ => Level::Avx512,
        };
        {
            use std::arch::is_x86_feature_detected as has;
            let avx2 = has!("avx2") && has!("fma");
            let avx512 = avx2
                && has!("avx512f")
                && has!("avx512cd")
                && has!("avx512bw")
                && has!("avx512dq")
                && has!("avx512vl");
            let best = match (avx512, avx2) {
                (true, _) => Level::Avx512,
                (_, true) => Level::Avx2,
                _ => Level::Generic,
            };
            best.min(cap)
        }
    })
}

/// Runs `f`, compiled for [`level`]. `f` must be `#[inline(always)]`, so that it becomes part of
/// the function with the target features.
#[inline(always)]
pub(crate) fn simd<R>(f: impl FnOnce() -> R) -> R {
    #[cfg(target_arch = "x86_64")]
    match level() {
        // SAFETY: the processor has what the level needs.
        Level::Avx512 => return unsafe { avx512(f) },
        Level::Avx2 => return unsafe { avx2(f) },
        Level::Generic => {}
    }
    f()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn avx2<R>(f: impl FnOnce() -> R) -> R {
    f()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512cd,avx512bw,avx512dq,avx512vl,avx2,fma")]
unsafe fn avx512<R>(f: impl FnOnce() -> R) -> R {
    f()
}

/// Writes `f(a)` to `out` for every element. Strides count elements.
///
/// # Safety
/// All strides must have the length of `shape`. Every element they reach must be aligned and valid
/// for reads (`a`) or writes (`out`, which may be uninitialized). `out` must not overlap `a`, except
/// that it may be the very same elements of the same size, visited in the same order. Large arrays
/// are split between threads, so no element of `out` may be visited twice.
#[inline]
pub unsafe fn unary<A: Copy, O>(
    shape: &[usize],
    a: (*const A, &[isize]),
    out: (*mut O, &[isize]),
    f: impl Fn(A) -> O + Sync,
) {
    // SAFETY: the caller's promises; `f` is `Sync`.
    unsafe {
        walk_par(shape, [out.1, a.1], |at, len, step| {
            let (o, a) = (out.0.offset(at[0]), a.0.offset(at[1]));
            simd(
                #[inline(always)]
                || unary_run(o, a, len, step, &f),
            )
        })
    }
}

#[inline(always)]
unsafe fn unary_run<A: Copy, O>(
    o: *mut O,
    a: *const A,
    len: usize,
    step: [isize; 2],
    f: &impl Fn(A) -> O,
) {
    unsafe {
        match step {
            // In place: one pointer, so that the compiler sees that nothing else overlaps.
            [1, 1] if o.cast_const().cast() == a => {
                for i in 0..len {
                    let p = o.add(i);
                    p.write((*f)(p.cast::<A>().read()));
                }
            }
            [1, 1] => {
                for i in 0..len {
                    o.add(i).write((*f)(*a.add(i)));
                }
            }
            [so, sa] => {
                for i in 0..len as isize {
                    o.offset(i * so).write((*f)(*a.offset(i * sa)));
                }
            }
        }
    }
}

/// Writes `f(a, b)` to `out` for every element. Strides count elements.
///
/// # Safety
/// As for [`unary`], for both inputs.
#[inline]
pub unsafe fn binary<A: Copy, B: Copy, O>(
    shape: &[usize],
    a: (*const A, &[isize]),
    b: (*const B, &[isize]),
    out: (*mut O, &[isize]),
    f: impl Fn(A, B) -> O + Sync,
) {
    // SAFETY: the caller's promises; `f` is `Sync`.
    unsafe {
        walk_par(shape, [out.1, a.1, b.1], |at, len, step| {
            let (o, a, b) = (out.0.offset(at[0]), a.0.offset(at[1]), b.0.offset(at[2]));
            simd(
                #[inline(always)]
                || binary_run(o, a, b, len, step, &f),
            )
        })
    }
}

#[inline(always)]
unsafe fn binary_run<A: Copy, B: Copy, O>(
    o: *mut O,
    a: *const A,
    b: *const B,
    len: usize,
    step: [isize; 3],
    f: &impl Fn(A, B) -> O,
) {
    unsafe {
        match step {
            [1, 1, 1] if o.cast_const().cast() == a => {
                for i in 0..len {
                    let p = o.add(i);
                    p.write((*f)(p.cast::<A>().read(), *b.add(i)));
                }
            }
            [1, 1, 0] if o.cast_const().cast() == a => {
                let y = *b;
                for i in 0..len {
                    let p = o.add(i);
                    p.write((*f)(p.cast::<A>().read(), y));
                }
            }
            [1, 1, 1] => {
                for i in 0..len {
                    o.add(i).write((*f)(*a.add(i), *b.add(i)));
                }
            }
            [1, 0, 1] => {
                let x = *a;
                for i in 0..len {
                    o.add(i).write((*f)(x, *b.add(i)));
                }
            }
            [1, 1, 0] => {
                let y = *b;
                for i in 0..len {
                    o.add(i).write((*f)(*a.add(i), y));
                }
            }
            [so, sa, sb] => {
                for i in 0..len as isize {
                    o.offset(i * so)
                        .write((*f)(*a.offset(i * sa), *b.offset(i * sb)));
                }
            }
        }
    }
}

/// How many elements [`unary_fp`] and [`binary_fp`] compute before they check the results.
const FP_BLOCK: usize = 256;

/// [`unary`] that also returns the floating-point flags `fp(a, out)` gives. It computes blocks of
/// elements in a loop the compiler can vectorize, and only when `quiet` is false for a result of
/// the block (a NaN, an infinity, a subnormal) does it call `fp` on each element of the block.
///
/// # Safety
/// As for [`unary`].
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn unary_fp<A: Copy, O: Copy>(
    shape: &[usize],
    a: (*const A, &[isize]),
    out: (*mut O, &[isize]),
    f: impl Fn(A) -> O + Sync,
    block: Option<crate::kernels::avx512::Block<A, O>>,
    quiet: impl Fn(O) -> bool + Sync,
    fp: impl Fn(A, O) -> u8 + Sync,
    grain: usize,
) -> u8 {
    let flags = std::sync::atomic::AtomicU8::new(0);
    // SAFETY: the caller's promises; the closures are `Sync`.
    unsafe {
        walk_par_grain(shape, [out.1, a.1], 1, grain, |at, len, step| {
            let (o, a) = (out.0.offset(at[0]), a.0.offset(at[1]));
            let fl = match (step, block) {
                ([1, 1], Some(block)) => simd(
                    #[inline(always)]
                    || unary_fp_block_run(o, a, len, block, &quiet, &fp),
                ),
                // Not a single number, which operators on scalars compute with `f` too.
                ([so, sa], Some(block)) if sa != 0 => simd(
                    #[inline(always)]
                    || unary_fp_gather_run(o, a, len, [so, sa], block, &f, &quiet, &fp),
                ),
                _ => simd(
                    #[inline(always)]
                    || match step {
                        [1, 1] => unary_fp_run(o, a, len, 1, 1, &f, &quiet, &fp),
                        [so, sa] => unary_fp_run(o, a, len, so, sa, &f, &quiet, &fp),
                    },
                ),
            };
            if fl != 0 {
                flags.fetch_or(fl, std::sync::atomic::Ordering::Relaxed);
            }
        })
    }
    flags.into_inner()
}

/// The loop of [`unary_fp`] for contiguous elements with a kernel of whole vectors: the kernel
/// writes a block of results, which are then checked as in [`unary_fp_run`].
#[inline(always)]
unsafe fn unary_fp_block_run<A: Copy, O: Copy>(
    o: *mut O,
    a: *const A,
    len: usize,
    block: crate::kernels::avx512::Block<A, O>,
    quiet: &impl Fn(O) -> bool,
    fp: &impl Fn(A, O) -> u8,
) -> u8 {
    let mut flags = 0;
    let in_place = o.cast_const().cast::<u8>() == a.cast::<u8>();
    let mut i = 0;
    while i < len {
        let n = FP_BLOCK.min(len - i);
        // SAFETY: the caller's promises: elements `i..i + n` are valid in both. In place, the
        // inputs are copied first, for the checks.
        unsafe {
            let first = *a.add(i);
            let mut xs = [first; FP_BLOCK];
            let src = if in_place {
                std::ptr::copy_nonoverlapping(a.add(i), xs.as_mut_ptr(), n);
                xs.as_ptr()
            } else {
                a.add(i)
            };
            block(src, o.add(i), n);
            let mut ok = true;
            for k in 0..n {
                ok &= quiet(*o.add(i + k));
            }
            if !ok {
                for k in 0..n {
                    flags |= fp(*src.add(k), *o.add(i + k));
                }
            }
        }
        i += n;
    }
    flags
}

/// [`unary_fp_block_run`] for strided elements, copied to where they are contiguous and back.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn unary_fp_gather_run<A: Copy, O: Copy>(
    o: *mut O,
    a: *const A,
    len: usize,
    [so, sa]: [isize; 2],
    block: crate::kernels::avx512::Block<A, O>,
    f: &impl Fn(A) -> O,
    quiet: &impl Fn(O) -> bool,
    fp: &impl Fn(A, O) -> u8,
) -> u8 {
    let mut flags = 0;
    // SAFETY: the caller's promises: elements `0..len` are valid in both.
    unsafe {
        let (mut xs, mut ys) = ([*a; FP_BLOCK], [f(*a); FP_BLOCK]);
        for i in (0..len).step_by(FP_BLOCK) {
            let n = FP_BLOCK.min(len - i);
            for (k, x) in xs[..n].iter_mut().enumerate() {
                *x = *a.offset((i + k) as isize * sa);
            }
            flags |= unary_fp_block_run(ys.as_mut_ptr(), xs.as_ptr(), n, block, quiet, fp);
            for (k, &y) in ys[..n].iter().enumerate() {
                o.offset((i + k) as isize * so).write(y);
            }
        }
    }
    flags
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn unary_fp_run<A: Copy, O: Copy>(
    o: *mut O,
    a: *const A,
    len: usize,
    so: isize,
    sa: isize,
    f: &impl Fn(A) -> O,
    quiet: &impl Fn(O) -> bool,
    fp: &impl Fn(A, O) -> u8,
) -> u8 {
    let mut flags = 0;
    if o.cast_const().cast::<u8>() != a.cast::<u8>() {
        // `out` is not `a`: the results go straight there, and are read back for the checks.
        let mut i = 0;
        while i < len {
            let n = FP_BLOCK.min(len - i);
            let mut ok = true;
            for k in i..i + n {
                // SAFETY: the caller's promises: element `k` is valid in both.
                unsafe {
                    let y = f(*a.offset(k as isize * sa));
                    ok &= quiet(y);
                    o.offset(k as isize * so).write(y);
                }
            }
            if !ok {
                for k in i..i + n {
                    // SAFETY: as above; `out` was just written.
                    unsafe { flags |= fp(*a.offset(k as isize * sa), *o.offset(k as isize * so)) };
                }
            }
            i += n;
        }
        return flags;
    }
    let mut i = 0;
    while i < len {
        let n = FP_BLOCK.min(len - i);
        // SAFETY: the caller's promises: elements `i..i + n` are valid. The inputs are copied
        // first, so that `out` may be `a` itself.
        let first = unsafe { *a.offset(i as isize * sa) };
        let mut xs = [first; FP_BLOCK];
        for (k, x) in xs[..n].iter_mut().enumerate() {
            *x = unsafe { *a.offset((i + k) as isize * sa) };
        }
        let mut ys = [f(first); FP_BLOCK];
        let mut ok = true;
        for (y, &x) in ys[..n].iter_mut().zip(&xs[..n]) {
            *y = f(x);
            ok &= quiet(*y);
        }
        for (k, &y) in ys[..n].iter().enumerate() {
            unsafe { o.offset((i + k) as isize * so).write(y) };
        }
        if !ok {
            for (&x, &y) in xs[..n].iter().zip(&ys[..n]) {
                flags |= fp(x, y);
            }
        }
        i += n;
    }
    flags
}

/// The loop of [`unary_fp`] that computes a block with `fast` unless `full` is needed for one of its
/// elements, as `needs_full` says: for a function whose general version is much slower and only
/// needed for rare inputs.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn unary_fp_split_run<A: Copy, O: Copy>(
    o: *mut O,
    a: *const A,
    len: usize,
    so: isize,
    sa: isize,
    fast: &impl Fn(A) -> O,
    full: &impl Fn(A) -> O,
    needs_full: &impl Fn(A) -> bool,
    quiet: &impl Fn(O) -> bool,
    fp: &impl Fn(A, O) -> u8,
) -> u8 {
    let mut flags = 0;
    let mut i = 0;
    while i < len {
        let n = FP_BLOCK.min(len - i);
        // SAFETY: the caller's promises: elements `i..i + n` are valid. The inputs are copied
        // first, so that `out` may be `a` itself.
        let first = unsafe { *a.offset(i as isize * sa) };
        let mut xs = [first; FP_BLOCK];
        for (k, x) in xs[..n].iter_mut().enumerate() {
            *x = unsafe { *a.offset((i + k) as isize * sa) };
        }
        let mut any = false;
        for &x in &xs[..n] {
            any |= needs_full(x);
        }
        let mut ys = [fast(first); FP_BLOCK];
        if any {
            for (y, &x) in ys[..n].iter_mut().zip(&xs[..n]) {
                *y = full(x);
            }
        } else {
            for (y, &x) in ys[..n].iter_mut().zip(&xs[..n]) {
                *y = fast(x);
            }
        }
        // In a loop of its own: in the one above it keeps the compiler from vectorizing sin and cos.
        let mut ok = true;
        for &y in &ys[..n] {
            ok &= quiet(y);
        }
        for (k, &y) in ys[..n].iter().enumerate() {
            unsafe { o.offset((i + k) as isize * so).write(y) };
        }
        if !ok {
            for (&x, &y) in xs[..n].iter().zip(&ys[..n]) {
                flags |= fp(x, y);
            }
        }
        i += n;
    }
    flags
}

/// [`unary_fp`] with a fast version of `f` for blocks where `needs_full` is false for every
/// element: see [`unary_fp_split_run`].
///
/// # Safety
/// As for [`unary`].
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn unary_fp_split<A: Copy, O: Copy>(
    shape: &[usize],
    a: (*const A, &[isize]),
    out: (*mut O, &[isize]),
    fast: impl Fn(A) -> O + Sync,
    full: impl Fn(A) -> O + Sync,
    needs_full: impl Fn(A) -> bool + Sync,
    quiet: impl Fn(O) -> bool + Sync,
    fp: impl Fn(A, O) -> u8 + Sync,
    grain: usize,
) -> u8 {
    let flags = std::sync::atomic::AtomicU8::new(0);
    // SAFETY: the caller's promises; the closures are `Sync`.
    unsafe {
        walk_par_grain(shape, [out.1, a.1], 1, grain, |at, len, step| {
            let (o, a) = (out.0.offset(at[0]), a.0.offset(at[1]));
            let fl = simd(
                #[inline(always)]
                || match step {
                    [1, 1] => {
                        unary_fp_split_run(o, a, len, 1, 1, &fast, &full, &needs_full, &quiet, &fp)
                    }
                    [so, sa] => unary_fp_split_run(
                        o,
                        a,
                        len,
                        so,
                        sa,
                        &fast,
                        &full,
                        &needs_full,
                        &quiet,
                        &fp,
                    ),
                },
            );
            if fl != 0 {
                flags.fetch_or(fl, std::sync::atomic::Ordering::Relaxed);
            }
        })
    }
    flags.into_inner()
}

/// [`binary`] that also returns the floating-point flags `fp(a, b, out)` gives, checked as in
/// [`unary_fp`]. `settled(a, b, out)` is true where `fp` can only give none, a cheap second test for
/// blocks that hold results `quiet` alone cannot clear, such as the zeros of a product with a mask.
///
/// # Safety
/// As for [`unary`], for both inputs.
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn binary_fp<A: Copy, B: Copy, O: Copy>(
    shape: &[usize],
    a: (*const A, &[isize]),
    b: (*const B, &[isize]),
    out: (*mut O, &[isize]),
    f: impl Fn(A, B) -> O + Sync,
    block: Option<crate::kernels::avx512::Pair<A, B, O>>,
    quiet: impl Fn(O) -> bool + Sync,
    settled: impl Fn(A, B, O) -> bool + Sync,
    fp: impl Fn(A, B, O) -> u8 + Sync,
    grain: usize,
) -> u8 {
    let flags = std::sync::atomic::AtomicU8::new(0);
    // SAFETY: the caller's promises; the closures are `Sync`.
    unsafe {
        walk_par_grain(shape, [out.1, a.1, b.1], 1, grain, |at, len, step| {
            let (o, a, b) = (out.0.offset(at[0]), a.0.offset(at[1]), b.0.offset(at[2]));
            let fl = match (step, block) {
                ([1, sa @ (0 | 1), sb @ (0 | 1)], Some(block)) if sa + sb > 0 => simd(
                    #[inline(always)]
                    || binary_fp_block_run(o, a, b, len, [sa, sb], block, &quiet, &settled, &fp),
                ),
                // One value for all stays one: `power` has shortcuts for it.
                // Not for two single numbers, which operators on scalars compute with `f` too.
                (step, Some(block)) if step[1] != 0 || step[2] != 0 => simd(
                    #[inline(always)]
                    || {
                        binary_fp_gather_run(
                            o,
                            a,
                            b,
                            len,
                            step,
                            #[inline(always)]
                            |x, z, y, n| {
                                block(
                                    x.as_ptr(),
                                    usize::from(step[1] != 0),
                                    z.as_ptr(),
                                    usize::from(step[2] != 0),
                                    y.as_mut_ptr(),
                                    n,
                                )
                            },
                            &f,
                            &quiet,
                            &settled,
                            &fp,
                        )
                    },
                ),
                // The compiler vectorizes the loop over local arrays where it gives up on the one over
                // pointers: for arctan2 and other slow functions, next to which a copy costs
                // little, and for products of complex numbers (more than one number an element).
                (step, None) if grain == SLOW_GRAIN || size_of::<O>() > align_of::<O>() => simd(
                    #[inline(always)]
                    || {
                        binary_fp_gather_run(
                            o,
                            a,
                            b,
                            len,
                            step,
                            #[inline(always)]
                            |x, z, y, n| {
                                for ((y, &x), &z) in y[..n].iter_mut().zip(&x[..n]).zip(&z[..n]) {
                                    *y = f(x, z);
                                }
                            },
                            &f,
                            &quiet,
                            &settled,
                            &fp,
                        )
                    },
                ),
                _ => simd(
                    #[inline(always)]
                    || match step {
                        [1, 1, 1] => {
                            binary_fp_run(o, a, b, len, [1, 1, 1], &f, &quiet, &settled, &fp)
                        }
                        [1, 1, 0] => {
                            binary_fp_run(o, a, b, len, [1, 1, 0], &f, &quiet, &settled, &fp)
                        }
                        [1, 0, 1] => {
                            binary_fp_run(o, a, b, len, [1, 0, 1], &f, &quiet, &settled, &fp)
                        }
                        s => binary_fp_run(o, a, b, len, s, &f, &quiet, &settled, &fp),
                    },
                ),
            };
            if fl != 0 {
                flags.fetch_or(fl, std::sync::atomic::Ordering::Relaxed);
            }
        })
    }
    flags.into_inner()
}

/// The flags `fp` gives for a block of `n` elements `of(k)` that were not all quiet: none, by a
/// loop that vectorizes, where `settled` is true for each of them.
#[inline(always)]
fn block_flags<A, B, O>(
    n: usize,
    of: impl Fn(usize) -> (A, B, O),
    settled: &impl Fn(A, B, O) -> bool,
    fp: &impl Fn(A, B, O) -> u8,
) -> u8 {
    let mut ok = true;
    for k in 0..n {
        let (x, z, y) = of(k);
        ok &= settled(x, z, y);
    }
    if ok {
        return 0;
    }
    (0..n).fold(0, |flags, k| {
        let (x, z, y) = of(k);
        flags | fp(x, z, y)
    })
}

/// The loop of [`binary_fp`] for contiguous elements (an input may be one element, step 0) with
/// a kernel of whole vectors: the kernel writes a block of results, which are then checked as in
/// [`binary_fp_run`].
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn binary_fp_block_run<A: Copy, B: Copy, O: Copy>(
    o: *mut O,
    a: *const A,
    b: *const B,
    len: usize,
    [sa, sb]: [isize; 2],
    block: crate::kernels::avx512::Pair<A, B, O>,
    quiet: &impl Fn(O) -> bool,
    settled: &impl Fn(A, B, O) -> bool,
    fp: &impl Fn(A, B, O) -> u8,
) -> u8 {
    let mut flags = 0;
    let out = o.cast_const().cast::<u8>();
    let in_place = out == a.cast::<u8>() || out == b.cast::<u8>();
    let mut i = 0;
    while i < len {
        let n = FP_BLOCK.min(len - i);
        // SAFETY: the caller's promises: elements `i..i + n` are valid in all three. In place,
        // the inputs are copied first, for the checks.
        unsafe {
            let (pa, pb) = (a.offset(i as isize * sa), b.offset(i as isize * sb));
            let (mut xs, mut zs) = ([*pa; FP_BLOCK], [*pb; FP_BLOCK]);
            let (src_a, src_b) = if in_place {
                if sa == 1 {
                    std::ptr::copy_nonoverlapping(pa, xs.as_mut_ptr(), n);
                }
                if sb == 1 {
                    std::ptr::copy_nonoverlapping(pb, zs.as_mut_ptr(), n);
                }
                (xs.as_ptr(), zs.as_ptr())
            } else {
                (pa, pb)
            };
            block(src_a, sa as usize, src_b, sb as usize, o.add(i), n);
            let mut ok = true;
            for k in 0..n {
                ok &= quiet(*o.add(i + k));
            }
            if !ok {
                let of = |k: usize| {
                    let (x, z) = (*src_a.add(k * sa as usize), *src_b.add(k * sb as usize));
                    (x, z, *o.add(i + k))
                };
                flags |= block_flags(n, of, settled, fp);
            }
        }
        i += n;
    }
    flags
}

/// Copies elements `step` apart, from `a` on, to `out`; one element stays what it is.
///
/// # Safety
/// `out.len()` elements are valid at `a`, none of them in `out`.
#[inline(always)]
unsafe fn gather<A: Copy>(a: *const A, step: isize, out: &mut [A]) {
    // SAFETY: the caller's promise.
    unsafe {
        match step {
            0 => out.fill(*a),
            1 => std::ptr::copy_nonoverlapping(a, out.as_mut_ptr(), out.len()),
            _ => {
                for (k, x) in out.iter_mut().enumerate() {
                    *x = *a.offset(k as isize * step);
                }
            }
        }
    }
}

/// The loop of [`binary_fp`] that copies blocks of the inputs to local arrays, gives them to
/// `run(a, b, out, n)`, and checks and copies out the results.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn binary_fp_gather_run<A: Copy, B: Copy, O: Copy>(
    o: *mut O,
    a: *const A,
    b: *const B,
    len: usize,
    [so, sa, sb]: [isize; 3],
    run: impl Fn(&[A; FP_BLOCK], &[B; FP_BLOCK], &mut [O; FP_BLOCK], usize),
    f: &impl Fn(A, B) -> O,
    quiet: &impl Fn(O) -> bool,
    settled: &impl Fn(A, B, O) -> bool,
    fp: &impl Fn(A, B, O) -> u8,
) -> u8 {
    let mut flags = 0;
    // SAFETY: the caller's promises: elements `0..len` are valid in all three.
    unsafe {
        let (mut xs, mut zs) = ([*a; FP_BLOCK], [*b; FP_BLOCK]);
        let mut ys = [f(*a, *b); FP_BLOCK];
        for i in (0..len).step_by(FP_BLOCK) {
            let n = FP_BLOCK.min(len - i);
            gather(a.offset(i as isize * sa), sa, &mut xs[..n]);
            gather(b.offset(i as isize * sb), sb, &mut zs[..n]);
            run(&xs, &zs, &mut ys, n);
            let mut ok = true;
            for &y in &ys[..n] {
                ok &= quiet(y);
            }
            if so == 1 {
                std::ptr::copy_nonoverlapping(ys.as_ptr(), o.add(i), n);
            } else {
                for (k, &y) in ys[..n].iter().enumerate() {
                    o.offset((i + k) as isize * so).write(y);
                }
            }
            if !ok {
                flags |= block_flags(n, |k| (xs[k], zs[k], ys[k]), settled, fp);
            }
        }
    }
    flags
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn binary_fp_run<A: Copy, B: Copy, O: Copy>(
    o: *mut O,
    a: *const A,
    b: *const B,
    len: usize,
    [so, sa, sb]: [isize; 3],
    f: &impl Fn(A, B) -> O,
    quiet: &impl Fn(O) -> bool,
    settled: &impl Fn(A, B, O) -> bool,
    fp: &impl Fn(A, B, O) -> u8,
) -> u8 {
    let mut flags = 0;
    let out = o.cast_const().cast::<u8>();
    if out != a.cast::<u8>() && out != b.cast::<u8>() {
        // `out` is neither input: the results go straight there, and are read back for the checks.
        let mut i = 0;
        while i < len {
            let n = FP_BLOCK.min(len - i);
            let mut ok = true;
            for k in i..i + n {
                // SAFETY: the caller's promises: element `k` is valid in all three.
                unsafe {
                    let y = f(*a.offset(k as isize * sa), *b.offset(k as isize * sb));
                    ok &= quiet(y);
                    o.offset(k as isize * so).write(y);
                }
            }
            if !ok {
                // SAFETY: as above; `out` was just written.
                let of = |k: usize| unsafe {
                    let k = (i + k) as isize;
                    (*a.offset(k * sa), *b.offset(k * sb), *o.offset(k * so))
                };
                flags |= block_flags(n, of, settled, fp);
            }
            i += n;
        }
        return flags;
    }
    let mut i = 0;
    while i < len {
        let n = FP_BLOCK.min(len - i);
        // SAFETY: the caller's promises: elements `i..i + n` are valid. The inputs are copied
        // first, so that `out` may be `a` or `b` itself.
        let (fa, fb) = unsafe { (*a.offset(i as isize * sa), *b.offset(i as isize * sb)) };
        let mut xs = [fa; FP_BLOCK];
        let mut zs = [fb; FP_BLOCK];
        for k in 0..n {
            unsafe {
                xs[k] = *a.offset((i + k) as isize * sa);
                zs[k] = *b.offset((i + k) as isize * sb);
            }
        }
        let mut ys = [f(fa, fb); FP_BLOCK];
        let mut ok = true;
        for k in 0..n {
            ys[k] = f(xs[k], zs[k]);
            ok &= quiet(ys[k]);
        }
        for (k, &y) in ys[..n].iter().enumerate() {
            unsafe { o.offset((i + k) as isize * so).write(y) };
        }
        if !ok {
            flags |= block_flags(n, |k| (xs[k], zs[k], ys[k]), settled, fp);
        }
        i += n;
    }
    flags
}

/// Writes `f(a, b, c)` to `out` for every element. Strides count elements.
///
/// # Safety
/// As for [`unary`], for all inputs.
#[inline]
pub unsafe fn ternary<A: Copy, B: Copy, C: Copy, O>(
    shape: &[usize],
    a: (*const A, &[isize]),
    b: (*const B, &[isize]),
    c: (*const C, &[isize]),
    out: (*mut O, &[isize]),
    f: impl Fn(A, B, C) -> O + Sync,
) {
    // SAFETY: the caller's promises; `f` is `Sync`.
    unsafe {
        walk_par(shape, [out.1, a.1, b.1, c.1], |at, len, step| {
            let inputs = (a.0.offset(at[1]), b.0.offset(at[2]), c.0.offset(at[3]));
            let o = out.0.offset(at[0]);
            simd(
                #[inline(always)]
                || ternary_run(o, inputs, len, step, &f),
            )
        })
    }
}

#[inline(always)]
unsafe fn ternary_run<A: Copy, B: Copy, C: Copy, O>(
    o: *mut O,
    (a, b, c): (*const A, *const B, *const C),
    len: usize,
    step: [isize; 4],
    f: &impl Fn(A, B, C) -> O,
) {
    // One loop, compiled for each common combination of strides.
    macro_rules! run {
        ($so:expr, $sa:expr, $sb:expr, $sc:expr) => {
            for i in 0..len as isize {
                unsafe {
                    let x = (*f)(*a.offset(i * $sa), *b.offset(i * $sb), *c.offset(i * $sc));
                    o.offset(i * $so).write(x);
                }
            }
        };
    }
    match step {
        [1, 1, 1, 1] => run!(1, 1, 1, 1),
        [1, 1, 1, 0] => run!(1, 1, 1, 0),
        [1, 1, 0, 1] => run!(1, 1, 0, 1),
        [1, 1, 0, 0] => run!(1, 1, 0, 0),
        [so, sa, sb, sc] => run!(so, sa, sb, sc),
    }
}

/// Writes both fields of `f(a)` to `out1` and `out2` for every element. Strides count elements.
///
/// # Safety
/// As for [`unary`], for both outputs.
#[inline]
pub unsafe fn unary2<A: Copy, O1, O2>(
    shape: &[usize],
    a: (*const A, &[isize]),
    out1: (*mut O1, &[isize]),
    out2: (*mut O2, &[isize]),
    f: impl Fn(A) -> (O1, O2) + Sync,
) {
    // SAFETY: the caller's promises; `f` is `Sync`.
    unsafe {
        walk_par_outs(shape, [out1.1, out2.1, a.1], 2, |at, len, step| {
            let (o1, o2, a) = (
                out1.0.offset(at[0]),
                out2.0.offset(at[1]),
                a.0.offset(at[2]),
            );
            simd(
                #[inline(always)]
                || unary2_run(o1, o2, a, len, step, &f),
            )
        })
    }
}

#[inline(always)]
unsafe fn unary2_run<A: Copy, O1, O2>(
    o1: *mut O1,
    o2: *mut O2,
    a: *const A,
    len: usize,
    step: [isize; 3],
    f: &impl Fn(A) -> (O1, O2),
) {
    macro_rules! run {
        ($so1:expr, $so2:expr, $sa:expr) => {
            for i in 0..len as isize {
                unsafe {
                    let x = *a.offset(i * $sa);
                    let (y1, y2) = (*f)(x);
                    o1.offset(i * $so1).write(y1);
                    o2.offset(i * $so2).write(y2);
                }
            }
        };
    }
    match step {
        [1, 1, 1] => run!(1, 1, 1),
        [so1, so2, sa] => run!(so1, so2, sa),
    }
}

/// Writes both fields of `f(a, b)` to `out1` and `out2` for every element. Strides count elements.
/// `block` is tried first for blocks of contiguous elements; `f` does those for which it gives none.
///
/// # Safety
/// As for [`binary`], for both outputs.
#[inline]
pub unsafe fn binary2<A: Copy, B: Copy, O1, O2>(
    shape: &[usize],
    a: (*const A, &[isize]),
    b: (*const B, &[isize]),
    out1: (*mut O1, &[isize]),
    out2: (*mut O2, &[isize]),
    block: impl Fn(&[A; BLOCK], &[B; BLOCK]) -> Option<([O1; BLOCK], [O2; BLOCK])> + Sync,
    f: impl Fn(A, B) -> (O1, O2) + Sync,
) {
    // SAFETY: the caller's promises; `f` is `Sync`.
    unsafe {
        walk_par_outs(shape, [out1.1, out2.1, a.1, b.1], 2, |at, len, step| {
            let (o1, o2) = (out1.0.offset(at[0]), out2.0.offset(at[1]));
            let (a, b) = (a.0.offset(at[2]), b.0.offset(at[3]));
            simd(
                #[inline(always)]
                || binary2_run(o1, o2, a, b, len, step, &block, &f),
            )
        })
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn binary2_run<A: Copy, B: Copy, O1, O2>(
    mut o1: *mut O1,
    mut o2: *mut O2,
    mut a: *const A,
    mut b: *const B,
    mut len: usize,
    step: [isize; 4],
    block: &impl Fn(&[A; BLOCK], &[B; BLOCK]) -> Option<([O1; BLOCK], [O2; BLOCK])>,
    f: &impl Fn(A, B) -> (O1, O2),
) {
    if let [1, 1, sa @ (0 | 1), sb @ (0 | 1)] = step {
        while len >= BLOCK {
            // SAFETY: the caller's promises, for the next `BLOCK` elements.
            unsafe {
                let (mut x, mut y) = ([*a; BLOCK], [*b; BLOCK]);
                if sa == 1 {
                    a.copy_to_nonoverlapping(x.as_mut_ptr(), BLOCK);
                }
                if sb == 1 {
                    b.copy_to_nonoverlapping(y.as_mut_ptr(), BLOCK);
                }
                if let Some((r1, r2)) = block(&x, &y) {
                    o1.cast::<[O1; BLOCK]>().write(r1);
                    o2.cast::<[O2; BLOCK]>().write(r2);
                } else {
                    for k in 0..BLOCK {
                        let (r1, r2) = f(x[k], y[k]);
                        o1.add(k).write(r1);
                        o2.add(k).write(r2);
                    }
                }
                (a, b) = (a.offset(BLOCK as isize * sa), b.offset(BLOCK as isize * sb));
                (o1, o2) = (o1.add(BLOCK), o2.add(BLOCK));
            }
            len -= BLOCK;
        }
    }
    macro_rules! run {
        ($so1:expr, $so2:expr, $sa:expr, $sb:expr) => {
            for i in 0..len as isize {
                unsafe {
                    let (x, y) = (*a.offset(i * $sa), *b.offset(i * $sb));
                    let (z1, z2) = (*f)(x, y);
                    o1.offset(i * $so1).write(z1);
                    o2.offset(i * $so2).write(z2);
                }
            }
        };
    }
    match step {
        [1, 1, 1, 1] => run!(1, 1, 1, 1),
        [1, 1, 1, 0] => run!(1, 1, 1, 0),
        [1, 1, 0, 1] => run!(1, 1, 0, 1),
        [so1, so2, sa, sb] => run!(so1, so2, sa, sb),
    }
}

#[cfg(test)]
mod tests {
    use super::{Plan, each_row};

    #[test]
    fn every_piece_of_a_walk_visits_its_elements_in_order() {
        // Axes that do not merge, so that the walk has blocks of rows.
        let (shape, strides) = ([3, 4, 2], [20, 3, 1]);
        let all: Vec<isize> = (0..3)
            .flat_map(|i| (0..4).flat_map(move |j| (0..2).map(move |k| 20 * i + 3 * j + k)))
            .collect();
        let plan = Plan::new(&shape, [&strides[..]]).unwrap();
        for from in 0..=all.len() {
            for to in from..=all.len() {
                let mut seen = Vec::new();
                plan.range(from, to, &mut |at, len, step, rows, next| {
                    each_row(at, len, step, rows, next, |at, len, step| {
                        seen.extend((0..len as isize).map(|i| at[0] + i * step[0]));
                    });
                });
                assert_eq!(seen, all[from..to], "{from}..{to}");
            }
        }
    }
}
