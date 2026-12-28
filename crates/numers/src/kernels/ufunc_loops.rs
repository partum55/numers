//! The ufunc inner loops: the raw-pointer side of [`crate::ufunc`].
//!
//! Loops only ever see a [`Call`], which nothing outside this file can build: [`run_loop`] makes
//! one from arrays after checking shapes, dtypes, writability and aliasing, and every loop checks
//! that its element types are the dtypes the `Call` was made for.

use std::borrow::Cow;
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};

use crate::dtype::{DType, Item};
use crate::error::{Error, Result};
use crate::kernels::complex::Complex;
use crate::kernels::element::{BLOCK, Cast, RawBool};
use crate::kernels::walk::{binary, binary2, simd, unary, unary2, walk_par};
use crate::layout::{MAX_NDIM, Order, broadcast_strides};
use crate::{Array, Scalar};

/// Evaluates `$body` with `$t` as the Rust type of `$dtype`, one of the real types.
macro_rules! with_real {
    ($dtype:expr, $t:ident => $body:expr, $else:expr) => {
        match $dtype {
            $crate::dtype::DType::Bool => {
                type $t = $crate::kernels::element::RawBool;
                $body
            }
            $crate::dtype::DType::I8 => {
                type $t = i8;
                $body
            }
            $crate::dtype::DType::U8 => {
                type $t = u8;
                $body
            }
            $crate::dtype::DType::I16 => {
                type $t = i16;
                $body
            }
            $crate::dtype::DType::U16 => {
                type $t = u16;
                $body
            }
            $crate::dtype::DType::I32 => {
                type $t = i32;
                $body
            }
            $crate::dtype::DType::U32 => {
                type $t = u32;
                $body
            }
            $crate::dtype::DType::I64 => {
                type $t = i64;
                $body
            }
            $crate::dtype::DType::U64 => {
                type $t = u64;
                $body
            }
            $crate::dtype::DType::F32 => {
                type $t = f32;
                $body
            }
            $crate::dtype::DType::F64 => {
                type $t = f64;
                $body
            }
            _ => $else,
        }
    };
}
pub(crate) use with_real;

/// What a loop gets. Strides count elements.
pub(crate) struct Call<'a> {
    shape: &'a [usize],
    a: (*const u8, &'a [isize]),
    b: (*const u8, &'a [isize]),
    out: (*mut u8, &'a [isize]),
    mask: Option<(*const RawBool, &'a [isize])>,
    track_fp: bool,
    /// The dtype of `a` and `b`.
    input: DType,
    /// The dtype of `out`.
    output: DType,
}

impl Call<'_> {
    /// Panics unless `A` and `O` are the element types this call was made for.
    #[inline]
    fn check<A: Item, O: Item>(&self) {
        assert!(
            A::DTYPE == self.input && O::DTYPE == self.output,
            "ufunc loop run on the wrong dtypes"
        );
    }
}

/// Returns `(ok, fp_flag_bits)`.
pub(crate) type Loop = fn(&Call) -> (bool, u8);

/// One element of any numeric dtype: 16 bytes, 8-byte aligned, wide enough for `C128`.
pub(crate) type Slot = [u64; 2];

/// Stores `v` at the start of `slot`.
pub(crate) fn slot_put<T: Item>(slot: &mut Slot, v: T) {
    const { assert!(size_of::<T>() <= size_of::<Slot>() && align_of::<T>() <= align_of::<Slot>()) };
    // SAFETY: `slot` is big and aligned enough for `T` (checked above).
    unsafe { slot.as_mut_ptr().cast::<T>().write(v) }
}

/// Stores `s` at the start of `slot` as its own dtype.
pub(crate) fn slot_put_scalar(slot: &mut Slot, s: Scalar) {
    // SAFETY: every numeric dtype fits in 16 bytes with alignment at most 8.
    unsafe { s.write_to(slot.as_mut_ptr().cast::<u8>()) }
}

/// Reads the element of `dtype` at the start of `slot`.
pub(crate) fn slot_get(slot: &Slot, dtype: DType) -> Result<Scalar> {
    // SAFETY: `slot` is initialized, 16 bytes and 8-byte aligned, and every bit pattern is a
    // valid numeric element; `read_from` refuses opaque dtypes.
    unsafe { Scalar::read_from(dtype, slot.as_ptr().cast::<u8>()) }
}

/// An input of [`run_loop`]: an array, or one element of the run dtype in a [`Slot`].
#[derive(Clone, Copy)]
pub(crate) enum Operand<'a> {
    Array(&'a Array),
    Slot(&'a Slot),
}

/// [`run_loop`] into a new array of `result`, `shape` and the memory order of `inputs` (as
/// [`Array::alloc_k_order`]), which is not cleared first: the loop writes every element.
pub(crate) fn run_loop_fresh(
    f: Loop,
    run: DType,
    result: DType,
    ops: &[Operand<'_>],
    shape: &[usize],
    inputs: &[&Array],
    track_fp: bool,
) -> Result<(Array, bool, u8)> {
    if let Some((n, inputs)) = flat_inputs(run, ops, shape) {
        // SAFETY: the loop writes all `n` elements before anything reads them.
        let target = unsafe { Array::uninit(result, shape, Order::C)? };
        if n == 0 {
            return Ok((target, true, 0));
        }
        let (ok, flags) = f(&Call {
            shape: &[n],
            a: (inputs[0].0, &inputs[0].1),
            b: (inputs[1].0, &inputs[1].1),
            out: (target.as_ptr(), &[1]),
            mask: None,
            track_fp,
            input: run,
            output: result,
        });
        return Ok((target, ok, flags));
    }
    // SAFETY: without a mask, every loop writes every element of the target before anything
    // reads it; on an error the array is dropped unread.
    let target = unsafe { Array::alloc_k_order_uninit(result, shape, inputs)? };
    let (ok, flags) = run_loop(f, run, result, ops, &target, None, track_fp)?;
    Ok((target, ok, flags))
}

/// The address of an input and the step between its elements.
type Input = (*const u8, [isize; 1]);

/// Where the inputs begin and how far apart their elements are, for the usual call, which needs no
/// plan: arrays of `run` in C order with the `shape` of the result (`n` elements), and scalars.
fn flat_inputs(run: DType, ops: &[Operand<'_>], shape: &[usize]) -> Option<(usize, [Input; 2])> {
    let input = |op: &Operand<'_>| match *op {
        Operand::Slot(s) => Some((s.as_ptr().cast::<u8>(), [0])),
        Operand::Array(a) => {
            let usual = a.dtype() == run
                && a.shape() == shape
                && a.is_c_contiguous()
                // An array in both orders may leave the order of the result to the other input.
                && (shape.len() < 2 || !a.is_f_contiguous());
            usual.then(|| (a.as_ptr().cast_const(), [1]))
        }
    };
    let (first, last) = match ops {
        [a] => (input(a)?, input(a)?),
        [a, b] => (input(a)?, input(b)?),
        _ => return None,
    };
    (run.is_numeric() && shape.len() <= crate::MAX_NDIM)
        .then(|| (shape.iter().product(), [first, last]))
}

/// Runs `f` (a loop over `run` producing `result`) on `ops` into `target`, where `mask` is
/// true. Array inputs of another dtype are cast to `run` on the fly. Inputs and `mask` must
/// broadcast to `target`'s shape; one that aliases `target` other than element for element is
/// read from a copy.
pub(crate) fn run_loop(
    f: Loop,
    run: DType,
    result: DType,
    ops: &[Operand<'_>],
    target: &Array,
    mask: Option<&Array>,
    track_fp: bool,
) -> Result<(bool, u8)> {
    if ops.is_empty() || ops.len() > 2 || !run.is_numeric() || !result.is_numeric() {
        return Err(Error::InvalidValue);
    }
    if target.dtype() != result {
        return Err(Error::IncompatibleDType {
            expected: result,
            got: target.dtype(),
        });
    }
    if !target.is_writeable() {
        return Err(Error::ReadOnly);
    }
    if target.has_internal_overlap() {
        return Err(Error::InvalidValue);
    }
    if target.is_empty() {
        return Ok((true, 0));
    }
    let shape = target.shape();
    let ndim = shape.len();

    let mut detached: [Option<Array>; 2] = [None, None];
    let mut ptrs = [std::ptr::null::<u8>(); 2];
    let mut src_dtypes = [run; 2];
    let mut strides = [[0isize; MAX_NDIM]; 2];
    let mut needs_cast = [false; 2];
    for (i, op) in ops.iter().enumerate() {
        let Operand::Array(a) = *op else {
            if let Operand::Slot(s) = *op {
                ptrs[i] = s.as_ptr().cast::<u8>();
            }
            continue;
        };
        a.dtype().numeric("this ufunc")?;
        if target.may_overlap(a) && !(a.dtype() == run && target.same_layout(a)) {
            detached[i] = Some(a.try_copy(Order::C)?);
        }
        let a = detached[i].as_ref().unwrap_or(a);
        let bs = broadcast_strides(a.shape(), &a.element_strides(), shape)?;
        strides[i][..ndim].copy_from_slice(&bs);
        ptrs[i] = a.as_ptr().cast_const();
        src_dtypes[i] = a.dtype();
        needs_cast[i] = a.dtype() != run;
    }

    let mask_owned;
    let mask_strides;
    let mask_ptr = match mask {
        Some(m) => {
            if m.dtype() != DType::Bool {
                return Err(Error::IncompatibleDType {
                    expected: DType::Bool,
                    got: m.dtype(),
                });
            }
            mask_owned = if target.may_overlap(m) {
                Cow::Owned(m.try_copy(Order::C)?)
            } else {
                Cow::Borrowed(m)
            };
            mask_strides =
                broadcast_strides(mask_owned.shape(), &mask_owned.element_strides(), shape)?;
            Some((
                mask_owned.as_ptr().cast_const().cast::<RawBool>(),
                &mask_strides[..],
            ))
        }
        None => None,
    };

    let last = ops.len() - 1;
    let so = target.element_strides();
    if !needs_cast[0] && !needs_cast[last] {
        let c = Call {
            shape,
            a: (ptrs[0], &strides[0][..ndim]),
            b: (ptrs[last], &strides[last][..ndim]),
            out: (target.as_ptr(), &so[..ndim]),
            mask: mask_ptr,
            track_fp,
            input: run,
            output: result,
        };
        return Ok(f(&c));
    }
    if mask_ptr.is_some() {
        // Materialize cast inputs once when masked so mask filtering stays exact and simple.
        let mut cast: [Option<Array>; 2] = [None, None];
        let (mut pc, mut sc) = (ptrs, strides);
        for (i, op) in ops.iter().enumerate() {
            if let (true, Operand::Array(a)) = (needs_cast[i], *op) {
                let ca = detached[i].as_ref().unwrap_or(a).astype(run)?;
                let bs = broadcast_strides(ca.shape(), &ca.element_strides(), shape)?;
                sc[i][..ndim].copy_from_slice(&bs);
                pc[i] = ca.as_ptr().cast_const();
                cast[i] = Some(ca);
            }
        }
        let c = Call {
            shape,
            a: (pc[0], &sc[0][..ndim]),
            b: (pc[last], &sc[last][..ndim]),
            out: (target.as_ptr(), &so[..ndim]),
            mask: mask_ptr,
            track_fp,
            input: run,
            output: result,
        };
        return Ok(f(&c));
    }
    // Unmasked L1 chunked cast-on-the-fly path (supports up to 16-byte C128 via `[u64; 2]`). The
    // buffers are not cleared, which would take longer than the loop itself on a small array.
    const CHUNK: usize = 1024;
    const BYTES: usize = 16 * CHUNK;
    type Buffer = MaybeUninit<[u64; BYTES / 8]>;
    let chunk = (BYTES / 2 / run.size()).max(CHUNK);
    let out_size = result.size() as isize;
    let in_size = run.size() as isize;
    let ok = AtomicBool::new(true);
    let fp_acc = AtomicU8::new(0);
    if ops.len() == 1 {
        // SAFETY: inputs needing a cast do not alias `target` (detached above); `ptrs` and
        // `strides` reach only elements of the inputs; the loops check their dtypes. A chunk of
        // elements of `run` fits in a buffer, and the loop reads the ones that a cast wrote.
        unsafe {
            walk_par(
                shape,
                [&so[..ndim], &strides[0][..ndim]],
                |at, len, step| {
                    let mut buf = Buffer::uninit();
                    let buf_ptr = buf.as_mut_ptr().cast::<u8>();
                    let mut done = 0usize;
                    while done < len {
                        let n = (len - done).min(chunk);
                        let a_ptr = ptrs[0].offset(
                            (at[1] + done as isize * step[1]) * src_dtypes[0].size() as isize,
                        );
                        let o_ptr = target
                            .as_ptr()
                            .offset((at[0] + done as isize * step[0]) * out_size);
                        cast_1d(src_dtypes[0], run, a_ptr, step[1], buf_ptr, n);
                        let c = Call {
                            shape: &[n],
                            a: (buf_ptr, &[1]),
                            b: (buf_ptr, &[1]),
                            out: (o_ptr, &[step[0]]),
                            mask: None,
                            track_fp,
                            input: run,
                            output: result,
                        };
                        let (step_ok, fl) = f(&c);
                        if !step_ok {
                            ok.store(false, Ordering::Relaxed);
                        }
                        if fl != 0 {
                            fp_acc.fetch_or(fl, Ordering::Relaxed);
                        }
                        done += n;
                    }
                },
            );
        }
    } else {
        // SAFETY: as above.
        unsafe {
            walk_par(
                shape,
                [&so[..ndim], &strides[0][..ndim], &strides[1][..ndim]],
                |at, len, step| {
                    let mut buf_a = Buffer::uninit();
                    let mut buf_b = Buffer::uninit();
                    let pa_buf = buf_a.as_mut_ptr().cast::<u8>();
                    let pb_buf = buf_b.as_mut_ptr().cast::<u8>();
                    if needs_cast[0] && step[1] == 0 {
                        let a_ptr = ptrs[0].offset(at[1] * src_dtypes[0].size() as isize);
                        cast_1d(src_dtypes[0], run, a_ptr, 0, pa_buf, 1);
                    }
                    if needs_cast[1] && step[2] == 0 {
                        let b_ptr = ptrs[1].offset(at[2] * src_dtypes[1].size() as isize);
                        cast_1d(src_dtypes[1], run, b_ptr, 0, pb_buf, 1);
                    }
                    let mut done = 0usize;
                    while done < len {
                        let n = (len - done).min(chunk);
                        let (a_ptr, sa) = if !needs_cast[0] {
                            (
                                ptrs[0].offset((at[1] + done as isize * step[1]) * in_size),
                                step[1],
                            )
                        } else if step[1] == 0 {
                            (pa_buf.cast_const(), 0)
                        } else {
                            let src = ptrs[0].offset(
                                (at[1] + done as isize * step[1]) * src_dtypes[0].size() as isize,
                            );
                            cast_1d(src_dtypes[0], run, src, step[1], pa_buf, n);
                            (pa_buf.cast_const(), 1)
                        };
                        let (b_ptr, sb) = if !needs_cast[1] {
                            (
                                ptrs[1].offset((at[2] + done as isize * step[2]) * in_size),
                                step[2],
                            )
                        } else if step[2] == 0 {
                            (pb_buf.cast_const(), 0)
                        } else {
                            let src = ptrs[1].offset(
                                (at[2] + done as isize * step[2]) * src_dtypes[1].size() as isize,
                            );
                            cast_1d(src_dtypes[1], run, src, step[2], pb_buf, n);
                            (pb_buf.cast_const(), 1)
                        };
                        let o_ptr = target
                            .as_ptr()
                            .offset((at[0] + done as isize * step[0]) * out_size);
                        let c = Call {
                            shape: &[n],
                            a: (a_ptr, &[sa]),
                            b: (b_ptr, &[sb]),
                            out: (o_ptr, &[step[0]]),
                            mask: None,
                            track_fp,
                            input: run,
                            output: result,
                        };
                        let (step_ok, fl) = f(&c);
                        if !step_ok {
                            ok.store(false, Ordering::Relaxed);
                        }
                        if fl != 0 {
                            fp_acc.fetch_or(fl, Ordering::Relaxed);
                        }
                        done += n;
                    }
                },
            );
        }
    }
    Ok((ok.into_inner(), fp_acc.into_inner()))
}

pub(crate) fn one<A: Item, O: Item>(c: &Call, f: impl Fn(A) -> O + Sync) -> (bool, u8) {
    c.check::<A, O>();
    if let Some(m) = c.mask {
        // SAFETY: `run_loop` validated shapes, strides, mask and output; `check` the dtypes.
        unsafe {
            walk_par(c.shape, [c.out.1, c.a.1, m.1], |at, len, step| {
                let (o, a, mp) = (
                    c.out.0.cast::<O>().offset(at[0]),
                    c.a.0.cast::<A>().offset(at[1]),
                    m.0.offset(at[2]),
                );
                for i in 0..len as isize {
                    if bool::from(*mp.offset(i * step[2])) {
                        o.offset(i * step[0]).write(f(*a.offset(i * step[1])));
                    }
                }
            });
        }
        return (true, 0);
    }
    // SAFETY: `run_loop` validated shapes, strides and output; `check` the dtypes.
    unsafe {
        unary(
            c.shape,
            (c.a.0.cast(), c.a.1),
            (c.out.0.cast::<O>(), c.out.1),
            f,
        )
    };
    (true, 0)
}

pub(crate) fn two<A: Item, O: Item>(c: &Call, f: impl Fn(A, A) -> O + Sync) -> (bool, u8) {
    c.check::<A, O>();
    if let Some(m) = c.mask {
        // SAFETY: `run_loop` validated shapes, strides, mask and output; `check` the dtypes.
        unsafe {
            walk_par(c.shape, [c.out.1, c.a.1, c.b.1, m.1], |at, len, step| {
                let (o, a, b, mp) = (
                    c.out.0.cast::<O>().offset(at[0]),
                    c.a.0.cast::<A>().offset(at[1]),
                    c.b.0.cast::<A>().offset(at[2]),
                    m.0.offset(at[3]),
                );
                for i in 0..len as isize {
                    if bool::from(*mp.offset(i * step[3])) {
                        o.offset(i * step[0])
                            .write(f(*a.offset(i * step[1]), *b.offset(i * step[2])));
                    }
                }
            });
        }
        return (true, 0);
    }
    // SAFETY: `run_loop` validated shapes, strides and output; `check` the dtypes.
    unsafe {
        binary(
            c.shape,
            (c.a.0.cast(), c.a.1),
            (c.b.0.cast(), c.b.1),
            (c.out.0.cast::<O>(), c.out.1),
            f,
        )
    };
    (true, 0)
}

pub(crate) fn one_fp<A: Item, O: Item>(
    c: &Call,
    f: impl Fn(A) -> O + Sync,
    quiet: impl Fn(O) -> bool + Sync,
    fp: impl Fn(A, O) -> u8 + Sync,
) -> (bool, u8) {
    one_fp_grain(c, f, None, quiet, fp, crate::kernels::walk::GRAIN)
}

/// [`one_fp`] with a kernel of whole vectors for contiguous runs, when there is one.
pub(crate) fn one_fp_block<A: Item, O: Item>(
    c: &Call,
    f: impl Fn(A) -> O + Sync,
    block: Option<crate::kernels::avx512::Block<A, O>>,
    quiet: impl Fn(O) -> bool + Sync,
    fp: impl Fn(A, O) -> u8 + Sync,
) -> (bool, u8) {
    one_fp_grain(c, f, block, quiet, fp, crate::kernels::walk::GRAIN)
}

/// [`one_fp`] in pieces of at least `grain` elements for threads.
pub(crate) fn one_fp_grain<A: Item, O: Item>(
    c: &Call,
    f: impl Fn(A) -> O + Sync,
    block: Option<crate::kernels::avx512::Block<A, O>>,
    quiet: impl Fn(O) -> bool + Sync,
    fp: impl Fn(A, O) -> u8 + Sync,
    grain: usize,
) -> (bool, u8) {
    c.check::<A, O>();
    if !c.track_fp && block.is_none() {
        return one::<A, O>(c, f);
    }
    let track = c.track_fp;
    let flags = AtomicU8::new(0);
    if let Some(m) = c.mask {
        unsafe {
            walk_par(c.shape, [c.out.1, c.a.1, m.1], |at, len, step| {
                let (o, a, mp) = (
                    c.out.0.cast::<O>().offset(at[0]),
                    c.a.0.cast::<A>().offset(at[1]),
                    m.0.offset(at[2]),
                );
                let mut local = 0u8;
                for i in 0..len as isize {
                    if bool::from(*mp.offset(i * step[2])) {
                        let x = *a.offset(i * step[1]);
                        let y = f(x);
                        local |= fp(x, y);
                        o.offset(i * step[0]).write(y);
                    }
                }
                if local != 0 {
                    flags.fetch_or(local, Ordering::Relaxed);
                }
            });
        }
        return (true, if track { flags.into_inner() } else { 0 });
    }
    // SAFETY: `run_loop` validated shapes, strides and output; `check` the dtypes.
    let flags = unsafe {
        crate::kernels::walk::unary_fp::<A, O>(
            c.shape,
            (c.a.0.cast(), c.a.1),
            (c.out.0.cast::<O>(), c.out.1),
            f,
            block,
            #[inline(always)]
            move |o| !track | quiet(o),
            fp,
            grain,
        )
    };
    (true, if track { flags } else { 0 })
}

/// [`one_fp`] for a function with a fast version, used for blocks where `needs_full` is false for
/// every element; masked calls use `full` throughout.
pub(crate) fn one_fp_split<A: Item, O: Item>(
    c: &Call,
    fast: impl Fn(A) -> O + Sync,
    full: impl Fn(A) -> O + Sync + Copy,
    needs_full: impl Fn(A) -> bool + Sync,
    quiet: impl Fn(O) -> bool + Sync + Copy,
    fp: impl Fn(A, O) -> u8 + Sync + Copy,
    grain: usize,
) -> (bool, u8) {
    c.check::<A, O>();
    if c.mask.is_some() {
        return one_fp::<A, O>(c, full, quiet, fp);
    }
    let track = c.track_fp;
    // SAFETY: `run_loop` validated shapes, strides and output; `check` the dtypes.
    let flags = unsafe {
        crate::kernels::walk::unary_fp_split::<A, O>(
            c.shape,
            (c.a.0.cast(), c.a.1),
            (c.out.0.cast::<O>(), c.out.1),
            fast,
            full,
            needs_full,
            #[inline(always)]
            // By value and without a branch: a flag the compiler cannot see apart from the output
            // pointer keeps the loop from being vectorized.
            move |o| !track | quiet(o),
            fp,
            grain,
        )
    };
    (true, if track { flags } else { 0 })
}

pub(crate) fn two_fp<A: Item, O: Item>(
    c: &Call,
    f: impl Fn(A, A) -> O + Sync,
    quiet: impl Fn(O) -> bool + Sync,
    settled: impl Fn(A, A, O) -> bool + Sync,
    fp: impl Fn(A, A, O) -> u8 + Sync,
) -> (bool, u8) {
    two_fp_grain(c, f, quiet, settled, fp, crate::kernels::walk::GRAIN)
}

/// [`two_fp`] in pieces of at least `grain` elements for threads.
pub(crate) fn two_fp_grain<A: Item, O: Item>(
    c: &Call,
    f: impl Fn(A, A) -> O + Sync,
    quiet: impl Fn(O) -> bool + Sync,
    settled: impl Fn(A, A, O) -> bool + Sync,
    fp: impl Fn(A, A, O) -> u8 + Sync,
    grain: usize,
) -> (bool, u8) {
    two_fp_with(c, f, None, quiet, settled, fp, grain)
}

/// [`two_fp`] for a slow function (some 3 ns an element even with a kernel), with a kernel of
/// whole vectors for contiguous runs when there is one, in pieces of
/// [`crate::kernels::walk::SLOW_GRAIN`] for threads; of [`crate::kernels::walk::GRAIN`] where
/// `b` is one value for which the kernel is `cheap`.
pub(crate) fn two_fp_block<A: Item, O: Item>(
    c: &Call,
    f: impl Fn(A, A) -> O + Sync,
    block: Option<crate::kernels::avx512::Pair<A, A, O>>,
    cheap: impl Fn(A) -> bool,
    quiet: impl Fn(O) -> bool + Sync,
    settled: impl Fn(A, A, O) -> bool + Sync,
    fp: impl Fn(A, A, O) -> u8 + Sync,
) -> (bool, u8) {
    c.check::<A, O>();
    let one_b = c.shape.iter().all(|&n| n > 0) && c.b.1.iter().all(|&s| s == 0);
    // SAFETY: the shape is not empty, so `b` holds the element it points at.
    let grain = if block.is_some() && one_b && cheap(unsafe { *c.b.0.cast::<A>() }) {
        crate::kernels::walk::GRAIN
    } else {
        crate::kernels::walk::SLOW_GRAIN
    };
    two_fp_with(c, f, block, quiet, settled, fp, grain)
}

pub(crate) fn two_fp_with<A: Item, O: Item>(
    c: &Call,
    f: impl Fn(A, A) -> O + Sync,
    block: Option<crate::kernels::avx512::Pair<A, A, O>>,
    quiet: impl Fn(O) -> bool + Sync,
    settled: impl Fn(A, A, O) -> bool + Sync,
    fp: impl Fn(A, A, O) -> u8 + Sync,
    grain: usize,
) -> (bool, u8) {
    c.check::<A, O>();
    if !c.track_fp && block.is_none() {
        return two::<A, O>(c, f);
    }
    let track = c.track_fp;
    let flags = AtomicU8::new(0);
    if let Some(m) = c.mask {
        unsafe {
            walk_par(c.shape, [c.out.1, c.a.1, c.b.1, m.1], |at, len, step| {
                let (o, a, b, mp) = (
                    c.out.0.cast::<O>().offset(at[0]),
                    c.a.0.cast::<A>().offset(at[1]),
                    c.b.0.cast::<A>().offset(at[2]),
                    m.0.offset(at[3]),
                );
                let mut local = 0u8;
                for i in 0..len as isize {
                    if bool::from(*mp.offset(i * step[3])) {
                        let av = *a.offset(i * step[1]);
                        let bv = *b.offset(i * step[2]);
                        let y = f(av, bv);
                        local |= fp(av, bv, y);
                        o.offset(i * step[0]).write(y);
                    }
                }
                if local != 0 {
                    flags.fetch_or(local, Ordering::Relaxed);
                }
            });
        }
        return (true, if track { flags.into_inner() } else { 0 });
    }
    // SAFETY: `run_loop` validated shapes, strides and output; `check` the dtypes.
    let flags = unsafe {
        crate::kernels::walk::binary_fp::<A, A, O>(
            c.shape,
            (c.a.0.cast(), c.a.1),
            (c.b.0.cast(), c.b.1),
            (c.out.0.cast::<O>(), c.out.1),
            f,
            block,
            #[inline(always)]
            move |o| !track | quiet(o),
            settled,
            fp,
            grain,
        )
    };
    (true, if track { flags } else { 0 })
}

/// A binary loop that checks integer or float failure conditions and records FP flags.
pub(crate) fn checked<A: Item>(
    c: &Call,
    flag_fn: impl Fn(A, A, A) -> u8 + Sync,
    f: impl Fn(A, A) -> A + Sync,
) -> (bool, u8) {
    let failed = AtomicBool::new(false);
    let flags = AtomicU8::new(0);
    two::<A, A>(c, |a, b| {
        let y = f(a, b);
        let fl = flag_fn(a, b, y);
        if fl != 0 {
            failed.store(true, Ordering::Relaxed);
            flags.fetch_or(fl, Ordering::Relaxed);
        }
        y
    });
    (!failed.into_inner(), flags.into_inner())
}

/// Checks that `o1` and `o2` are writable, disjoint outputs of `d1` and `d2` with one shape.
fn check_outs(o1: &Array, d1: DType, o2: &Array, d2: DType) -> Result<()> {
    for (o, d) in [(o1, d1), (o2, d2)] {
        if o.dtype() != d {
            return Err(Error::IncompatibleDType {
                expected: d,
                got: o.dtype(),
            });
        }
        if !o.is_writeable() {
            return Err(Error::ReadOnly);
        }
        if o.has_internal_overlap() {
            return Err(Error::InvalidValue);
        }
    }
    if o1.shape() != o2.shape() {
        return Err(Error::ShapeMismatch);
    }
    if o1.may_overlap(o2) {
        return Err(Error::InvalidValue);
    }
    Ok(())
}

/// `a` of dtype `d`, broadcast to `o1`'s shape, read from a copy if it aliases `o1` or `o2`
/// (except element for element with `o1` when `same_ok`).
fn input_for<'a>(
    a: &'a Array,
    d: DType,
    o1: &Array,
    o2: &Array,
    same_ok: bool,
) -> Result<Cow<'a, Array>> {
    if a.dtype() != d {
        return Err(Error::IncompatibleDType {
            expected: d,
            got: a.dtype(),
        });
    }
    let a = a.broadcast_to(o1.shape())?;
    let aliased = (o1.may_overlap(&a) && !(same_ok && o1.same_layout(&a))) || o2.may_overlap(&a);
    Ok(if aliased {
        Cow::Owned(a.try_copy(Order::C)?)
    } else {
        Cow::Owned(a)
    })
}

/// Writes both fields of `f(a)` to `o1` and `o2`, broadcasting `a`.
pub(crate) fn unary2_into<A: Item, O1: Item, O2: Item>(
    a: &Array,
    o1: &Array,
    o2: &Array,
    f: impl Fn(A) -> (O1, O2) + Sync,
) -> Result<()> {
    check_outs(o1, O1::DTYPE, o2, O2::DTYPE)?;
    let a = input_for(a, A::DTYPE, o1, o2, true)?;
    if o1.is_empty() {
        return Ok(());
    }
    let (sa, s1, s2) = (
        a.element_strides(),
        o1.element_strides(),
        o2.element_strides(),
    );
    // SAFETY: dtypes checked; `a` is broadcast to the outputs' shape and aliases them at most
    // element for element; the outputs are writable, disjoint and without internal overlap.
    unsafe {
        unary2::<A, O1, O2>(
            o1.shape(),
            (a.as_ptr().cast_const().cast(), &sa),
            (o1.as_ptr().cast(), &s1),
            (o2.as_ptr().cast(), &s2),
            f,
        )
    }
    Ok(())
}

/// Writes both fields of `f(a, b)` to `o1` and `o2`, broadcasting `a` and `b`.
///
/// `block` may do a block of contiguous elements at once.
pub(crate) fn binary2_into<A: Item, B: Item, O1: Item, O2: Item>(
    a: &Array,
    b: &Array,
    o1: &Array,
    o2: &Array,
    block: impl Fn(&[A; BLOCK], &[B; BLOCK]) -> Option<([O1; BLOCK], [O2; BLOCK])> + Sync,
    f: impl Fn(A, B) -> (O1, O2) + Sync,
) -> Result<()> {
    check_outs(o1, O1::DTYPE, o2, O2::DTYPE)?;
    let a = input_for(a, A::DTYPE, o1, o2, false)?;
    let b = input_for(b, B::DTYPE, o1, o2, false)?;
    if o1.is_empty() {
        return Ok(());
    }
    let (sa, sb) = (a.element_strides(), b.element_strides());
    let (s1, s2) = (o1.element_strides(), o2.element_strides());
    // SAFETY: dtypes checked; inputs are broadcast to the outputs' shape and do not alias them;
    // the outputs are writable, disjoint and without internal overlap.
    unsafe {
        binary2::<A, B, O1, O2>(
            o1.shape(),
            (a.as_ptr().cast_const().cast(), &sa),
            (b.as_ptr().cast_const().cast(), &sb),
            (o1.as_ptr().cast(), &s1),
            (o2.as_ptr().cast(), &s2),
            block,
            f,
        )
    }
    Ok(())
}

/// Casts `len` elements of `src` (with element stride `step`) from `from` to `to` into `dst`.
///
/// # Safety
/// `src` must be valid for `len` elements separated by `step`; `dst` must be writable for `len`
/// contiguous elements of `to`.
unsafe fn cast_1d(from: DType, to: DType, src: *const u8, step: isize, dst: *mut u8, len: usize) {
    /// `f` of every element.
    ///
    /// # Safety
    /// As for `cast_1d`, with elements of `I` and `O`.
    unsafe fn fill<I: Copy, O: Copy>(
        src: *const I,
        step: isize,
        dst: *mut O,
        len: usize,
        f: impl Fn(I) -> O,
    ) {
        // As slices, which the compiler knows to be apart, so that it takes many at a time.
        // SAFETY: the caller's promises; what is about to be written may hold nothing yet.
        let to = unsafe { std::slice::from_raw_parts_mut(dst.cast::<MaybeUninit<O>>(), len) };
        simd(
            #[inline(always)]
            move || unsafe {
                if step == 1 {
                    let from = std::slice::from_raw_parts(src, len);
                    for (o, &x) in to.iter_mut().zip(from) {
                        o.write(f(x));
                    }
                } else if step == 0 {
                    to.fill(MaybeUninit::new(f(*src)));
                } else {
                    for (i, o) in to.iter_mut().enumerate() {
                        o.write(f(*src.offset(i as isize * step)));
                    }
                }
            },
        );
    }
    let real = |d: DType| !d.is_complex() && d != DType::F16;
    // SAFETY: the caller's promises.
    unsafe {
        match (from, to) {
            (_, DType::C64) if real(from) => {
                with_real!(from, I => fill(src.cast::<I>(), step, dst.cast(), len, #[inline(always)] |x| {
                    Complex::new(Cast::<f64>::cast(x) as f32, 0.0)
                }), unreachable!("{from:?}"));
                return;
            }
            (_, DType::C128) if real(from) => {
                with_real!(from, I => fill(src.cast::<I>(), step, dst.cast(), len, #[inline(always)] |x| {
                    Complex::new(Cast::<f64>::cast(x), 0.0)
                }), unreachable!("{from:?}"));
                return;
            }
            (DType::C64, DType::C128) => {
                return fill(
                    src.cast(),
                    step,
                    dst.cast(),
                    len,
                    #[inline(always)]
                    |z: Complex<f32>| Complex::new(f64::from(z.re), f64::from(z.im)),
                );
            }
            _ if real(from) && real(to) => {
                with_real!(to, O => with_real!(from, I => fill(
                    src.cast::<I>(), step, dst.cast::<O>(), len, #[inline(always)] |x| Cast::<O>::cast(x)
                ), unreachable!("{from:?}")), unreachable!("{to:?}"));
                return;
            }
            _ => {}
        }
    }
    // Conversions of float16, one scalar at a time.
    for i in 0..len as isize {
        unsafe {
            let s = Scalar::read_from(from, src.offset(i * step * from.size() as isize))
                .expect("valid numeric dtype");
            let c = s.cast_unsafe(to).expect("valid numeric cast");
            c.write_to(dst.offset(i * to.size() as isize));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const NEG: Loop = |c| one::<f64, f64>(c, |x: f64| -x);

    #[test]
    fn run_loop_detaches_aliased_input_and_casts() -> Result<()> {
        let a = Array::from_vec(vec![0.0f64, 1.0, 2.0, 3.0, 4.0], &[5])?;
        let rev = a.flip(None)?;
        run_loop(
            NEG,
            DType::F64,
            DType::F64,
            &[Operand::Array(&rev)],
            &a,
            None,
            false,
        )?;
        assert_eq!(a.to_vec::<f64>(), Some(vec![-4.0, -3.0, -2.0, -1.0, -0.0]));

        let ints = Array::from_vec(vec![1i32, 2, 3], &[3])?;
        let out = Array::zeros(DType::F64, &[3], Order::C)?;
        let mask = Array::from_vec(vec![RawBool(1), RawBool(0), RawBool(1)], &[3])?;
        run_loop(
            NEG,
            DType::F64,
            DType::F64,
            &[Operand::Array(&ints)],
            &out,
            None,
            false,
        )?;
        assert_eq!(out.to_vec::<f64>(), Some(vec![-1.0, -2.0, -3.0]));
        let out = Array::zeros(DType::F64, &[3], Order::C)?;
        let m = Some(&mask);
        run_loop(
            NEG,
            DType::F64,
            DType::F64,
            &[Operand::Array(&ints)],
            &out,
            m,
            false,
        )?;
        assert_eq!(out.to_vec::<f64>(), Some(vec![-1.0, 0.0, -3.0]));
        Ok(())
    }

    #[test]
    #[should_panic(expected = "wrong dtypes")]
    fn loop_on_wrong_dtype_panics() {
        let a = Array::from_vec(vec![1.0f32], &[1]).unwrap();
        let _ = run_loop(
            NEG,
            DType::F32,
            DType::F32,
            &[Operand::Array(&a)],
            &a,
            None,
            false,
        );
    }

    /// New results are not cleared before the loop runs, so every element must be written: Miri
    /// reports a read of one that is not. This also runs the blocked checks of float errors.
    #[test]
    fn fresh_results_are_written_in_full() -> Result<()> {
        use crate::ufunc::{Arg, Ufunc, call};
        let v: Vec<f64> = (0..300).map(|i| f64::from(i) * 1.5 - 200.0).collect();
        let a = Array::from_vec(v, &[20, 15])?;
        let t = a.transpose(None)?;
        let ints = Array::from_vec((0..15i32).collect(), &[15])?;
        let cases = [
            (Ufunc::Square, vec![Arg::Array(&a)]),
            (Ufunc::Sqrt, vec![Arg::Array(&t)]),
            (Ufunc::Add, vec![Arg::Array(&a), Arg::Array(&ints)]),
            (Ufunc::Multiply, vec![Arg::Array(&t), Arg::Float(1e-320)]),
            (Ufunc::Divide, vec![Arg::Array(&a), Arg::Array(&a)]),
            (Ufunc::Negative, vec![Arg::Array(&ints)]),
        ];
        for (op, args) in cases {
            let done = call(op, &args, None)?;
            let out = done.array.astype(DType::F64)?.copy(Order::C);
            let vals = out.to_vec::<f64>().expect("float64");
            assert_eq!(vals.len(), out.len());
            assert!(
                vals.iter().all(|x| !x.is_nan() || op != Ufunc::Square),
                "{op:?}"
            );
        }
        Ok(())
    }
}
