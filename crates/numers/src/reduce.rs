#![forbid(unsafe_code)]
//! Reductions, cumulative operations, averages, and NaN-skipping reductions on [`Array`].
//!
//! Consolidates standard reductions (`sum`, `prod`, `mean`, `var`, `std`, `min`, `max`, `any`,
//! `all`, `argmax`, `argmin`, `norm`, bitwise/logical reductions) and NaN-skipping reductions
//! (`nansum`, `nanprod`, `nanmin`, `nanmax`, `nanmean`, `nanvar`, `nanstd`, `nanargmax`,
//! `nanargmin`, `nanmedian`, `nanquantile`, `nanpercentile`, `nancumsum`, `nancumprod`, `ptp`,
//! `average`) onto unified [`Array`] and [`Scalar`], with full 64D axis support, `C64`/`C128`
//! complex support, `where_` masks, `initial`, `out`, and [`crate::err_state::report`] wiring.
//!
//! ```
//! use numers::reduce::{Reduction, reduce};
//! use numers::{Array, DType, Scalar};
//!
//! let a = Array::from_vec(vec![1i8, 2, 3, 4, 5, 6], &[2, 3])?;
//! let s = reduce(&a, Reduction::Sum, Some(&[0]), false, 0)?;
//! assert_eq!(s.dtype(), DType::I64);
//! assert_eq!(s.to_vec::<i64>(), Some(vec![5, 7, 9]));
//! let m = reduce(&a, Reduction::Mean, None, false, 0)?;
//! assert_eq!(m.get_scalar(&[])?, Scalar::F64(3.5));
//! # Ok::<(), numers::Error>(())
//! ```

use std::cmp::Ordering;
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};

use crate::array::ArrayMut;
use crate::dtype::{Casting, DType, INTP, Item, can_cast, promote_types};
use crate::err_state::{FpFlags, report};
use crate::error::{Error, Result};
use crate::float128_fn;
use crate::half::{f16, narrow, widen};
use crate::kernels::complex::{Complex, ComplexFloat, cmp_complex};
use crate::kernels::element::{Bits, Cast, Element, Float, Number, RawBool, Reduce};
use crate::kernels::extreme;
use crate::kernels::reduce::NUMPY_BUFFER;
use crate::layout::{MAX_NDIM, Order, axis_order, normalize_axes, resolve_axis};
use crate::signals::reporting_arithmetic;
use crate::ufunc::{assign, through_native};
use crate::{Array, Scalar};

/// What [`reduce`] computes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Reduction {
    Sum,
    Prod,
    Max,
    Min,
    Mean,
    Var,
    Std,
    Any,
    All,
    Argmax,
    Argmin,
    /// Euclidean norm (`numpy.linalg.norm`).
    Norm,
    BitwiseAnd,
    BitwiseOr,
    BitwiseXor,
    LogicalXor,
    Fmax,
    Fmin,
}

use Reduction::*;

/// What [`nan_reduce`] computes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NanOp {
    Sum,
    Prod,
    Min,
    Max,
    Mean,
    Var,
    Std,
    /// `numpy.ptp` (peak-to-peak `max - min`, propagates NaN).
    Ptp,
}

impl NanOp {
    /// The ufunc that NumPy's version does its arithmetic with, as its warnings name it.
    pub const fn ufunc_name(self) -> &'static str {
        match self {
            NanOp::Var | NanOp::Std => "multiply",
            _ => "reduce",
        }
    }

    /// NumPy's `RuntimeWarning` for a slice without a result, which `errstate` does not govern;
    /// `None` for the reductions that have one for every slice.
    pub const fn empty_slice_warning(self) -> Option<&'static str> {
        match self {
            NanOp::Min | NanOp::Max => Some("All-NaN slice encountered"),
            NanOp::Mean => Some("Mean of empty slice"),
            NanOp::Var | NanOp::Std => Some("Degrees of freedom <= 0 for slice."),
            NanOp::Sum | NanOp::Prod | NanOp::Ptp => None,
        }
    }
}

/// Optional parameters for [`reduce_with`].
#[derive(Debug, Default)]
pub struct ReduceOptions<'a> {
    pub keepdims: bool,
    /// What `Var` and `Std` subtract from the count before they divide by it.
    pub ddof: f64,
    pub dtype: Option<DType>,
    pub out: Option<ArrayMut<'a>>,
    pub initial: Option<Scalar>,
    pub where_: Option<&'a Array>,
}

impl<'a> ReduceOptions<'a> {
    pub(crate) fn out(&self) -> Option<&'a Array> {
        self.out.as_ref().map(ArrayMut::peek)
    }

    /// A copy, for the library to call itself with.
    pub(crate) fn dup(&self) -> Self {
        ReduceOptions {
            out: self.out().map(ArrayMut::alias),
            keepdims: self.keepdims,
            ddof: self.ddof,
            dtype: self.dtype,
            initial: self.initial,
            where_: self.where_,
        }
    }
}

/// Alias for [`ReduceOptions`].
pub type Options<'a> = ReduceOptions<'a>;

/// The result dtype of `what` for elements of `dtype`, following NumPy rules.
/// Returns `None` for unsupported combinations (such as bitwise on floats/complex or opaque dtypes).
pub fn result_dtype(what: Reduction, dtype: DType) -> Option<DType> {
    if !dtype.is_numeric() {
        return None;
    }
    let is_complex = dtype.is_complex();
    let is_float = dtype.is_float();
    Some(match what {
        Sum | Prod => match dtype {
            DType::F16
            | DType::F32
            | DType::F64
            | DType::C64
            | DType::C128
            | DType::I64
            | DType::U64 => dtype,
            DType::U8 | DType::U16 | DType::U32 => DType::U64,
            DType::Bool | DType::I8 | DType::I16 | DType::I32 => DType::I64,
            crate::dtype::not_numeric!() => return None,
        },
        Max | Min | Fmax | Fmin => dtype,
        Mean => {
            if is_float || is_complex {
                dtype
            } else {
                DType::F64
            }
        }
        Var | Std | Norm => match dtype {
            DType::F16 => DType::F16,
            DType::C64 | DType::F32 => DType::F32,
            DType::C128 | DType::F64 => DType::F64,
            _ => DType::F64,
        },
        Any | All | LogicalXor => DType::Bool,
        Argmax | Argmin => INTP,
        BitwiseAnd | BitwiseOr | BitwiseXor => {
            if is_float || is_complex {
                return None;
            }
            dtype
        }
    })
}

fn sum_dtype(dtype: DType) -> Result<DType> {
    result_dtype(Sum, dtype).ok_or(Error::InvalidValue)
}

fn real_of(dtype: DType) -> DType {
    match dtype {
        DType::C64 | DType::F32 => DType::F32,
        _ => DType::F64,
    }
}

/// Pairwise 8-lane reduction over a contiguous slice, matching NumPy's `NUMPY_BUFFER` accuracy.
pub(crate) fn pairwise_fold<T: Copy>(slice: &[T], mut op: impl FnMut(T, T) -> T) -> T {
    fn rec<T: Copy>(s: &[T], op: &mut impl FnMut(T, T) -> T) -> T {
        if s.len() <= 128 {
            if s.len() < 8 {
                return s[1..].iter().copied().fold(s[0], &mut *op);
            }
            let mut r = [s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]];
            let even = s.len() - (s.len() % 8);
            for chunk in s[8..even].as_chunks::<8>().0 {
                for j in 0..8 {
                    r[j] = op(r[j], chunk[j]);
                }
            }
            for j in 0..4 {
                r[j] = op(r[2 * j], r[2 * j + 1]);
            }
            for j in 0..2 {
                r[j] = op(r[2 * j], r[2 * j + 1]);
            }
            let mut acc = op(r[0], r[1]);
            for &x in &s[even..] {
                acc = op(acc, x);
            }
            return acc;
        }
        let mid = s.len() / 2 - (s.len() / 2) % 8;
        let a = rec(&s[..mid], op);
        let b = rec(&s[mid..], op);
        op(a, b)
    }
    rec(slice, &mut op)
}

/// The leaf of [`pairwise_fold`] (at most 128 elements, not empty), loading each with `load`.
#[inline(always)]
fn pairwise_leaf<T: Copy, R: Copy>(s: &[T], load: &impl Fn(T) -> R, op: &impl Fn(R, R) -> R) -> R {
    if s.len() < 8 {
        return s[1..].iter().fold(load(s[0]), |a, &x| op(a, load(x)));
    }
    let mut r: [R; 8] = std::array::from_fn(|j| load(s[j]));
    let even = s.len() - (s.len() % 8);
    for chunk in s[8..even].as_chunks::<8>().0 {
        for j in 0..8 {
            r[j] = op(r[j], load(chunk[j]));
        }
    }
    for j in 0..4 {
        r[j] = op(r[2 * j], r[2 * j + 1]);
    }
    for j in 0..2 {
        r[j] = op(r[2 * j], r[2 * j + 1]);
    }
    let mut acc = op(r[0], r[1]);
    for &x in &s[even..] {
        acc = op(acc, load(x));
    }
    acc
}

/// Where [`pairwise_fold`] splits `len` elements, down to its leaves or `depth` levels, whichever
/// comes first.
fn pairwise_nodes(at: usize, len: usize, depth: u32, out: &mut Vec<(usize, usize)>) {
    if len <= 128 || depth == 0 {
        out.push((at, len));
    } else {
        let mid = len / 2 - (len / 2) % 8;
        pairwise_nodes(at, mid, depth - 1, out);
        pairwise_nodes(at + mid, len - mid, depth - 1, out);
    }
}

/// Combines the sums of the nodes [`pairwise_nodes`] gave for `len` and `depth`, as
/// [`pairwise_fold`] does.
fn pairwise_combine<R: Copy>(
    len: usize,
    depth: u32,
    sums: &mut impl Iterator<Item = R>,
    op: &impl Fn(R, R) -> R,
) -> R {
    if len <= 128 || depth == 0 {
        return sums.next().expect("one sum per node");
    }
    let mid = len / 2 - (len / 2) % 8;
    let a = pairwise_combine(mid, depth - 1, sums, op);
    let b = pairwise_combine(len - mid, depth - 1, sums, op);
    op(a, b)
}

/// [`pairwise_fold`] of `s` (not empty) with each element loaded by `load`. The leaves are bound by
/// the latency of their additions, not by the width of the registers, so plain code is as fast
/// here as vectorized code.
fn pairwise_tree<T: Copy, R: Copy>(s: &[T], load: &impl Fn(T) -> R, op: &impl Fn(R, R) -> R) -> R {
    if s.len() <= 128 {
        return pairwise_leaf(s, load, op);
    }
    let mid = s.len() / 2 - (s.len() / 2) % 8;
    op(
        pairwise_tree(&s[..mid], load, op),
        pairwise_tree(&s[mid..], load, op),
    )
}

/// `start` combined with `s` (contiguous, its elements loaded with `load`) as NumPy sums it:
/// pairwise over the whole slice when `whole` (no cast, so NumPy hands its loop the whole array),
/// otherwise in blocks of [`NUMPY_BUFFER`] (NumPy's cast buffer) each summed pairwise and added in
/// order. Large inputs are cut into a fixed number of subtrees summed on threads and combined in
/// the same order, so the result does not depend on the number of threads.
pub(crate) fn pairwise_slice<T: Copy + Sync, R: Copy + Send>(
    s: &[T],
    whole: bool,
    start: R,
    load: impl Fn(T) -> R + Sync,
    op: impl Fn(R, R) -> R + Sync,
) -> R {
    const PIECE: usize = 1 << 17;
    if s.is_empty() {
        return start;
    }
    if !whole {
        let blocks = s.len().div_ceil(NUMPY_BUFFER);
        let sums = crate::kernels::par::map_pieces(blocks, PIECE / NUMPY_BUFFER, |from, to| {
            (from..to)
                .map(|b| {
                    let end = ((b + 1) * NUMPY_BUFFER).min(s.len());
                    pairwise_tree(&s[b * NUMPY_BUFFER..end], &load, &op)
                })
                .collect::<Vec<R>>()
        });
        return sums.into_iter().flatten().fold(start, &op);
    }
    let depth = if s.len() >= 2 * PIECE { 4 } else { 0 };
    let mut nodes = Vec::new();
    pairwise_nodes(0, s.len(), depth, &mut nodes);
    let sums = crate::kernels::par::map_pieces(nodes.len(), 1, |from, to| {
        nodes[from..to]
            .iter()
            .map(|&(at, len)| pairwise_tree(&s[at..at + len], &load, &op))
            .collect::<Vec<R>>()
    });
    let total = pairwise_combine(s.len(), depth, &mut sums.into_iter().flatten(), &op);
    op(start, total)
}

/// Whether `test` holds for some element of `s`: blocks of elements tested in vectorized loops
/// without branches, stopping at the first block that has one.
fn any_of<T: Copy>(s: &[T], test: impl Fn(T) -> bool) -> bool {
    s.chunks(1024).any(|block| {
        crate::kernels::walk::simd(
            #[inline(always)]
            || block.iter().fold(false, |acc, &x| acc | test(x)),
        )
    })
}

/// Accumulates elements in chunks of [`NUMPY_BUFFER`] and reduces each chunk pairwise.
struct BufferedAcc<T: Copy> {
    acc: T,
    buf: Vec<T>,
}

impl<T: Copy> BufferedAcc<T> {
    fn new(init: T) -> Self {
        Self {
            acc: init,
            buf: Vec::with_capacity(NUMPY_BUFFER.min(1024)),
        }
    }

    #[inline]
    fn push(&mut self, val: T, mut op: impl FnMut(T, T) -> T) {
        self.buf.push(val);
        if self.buf.len() >= NUMPY_BUFFER {
            let chunk = pairwise_fold(&self.buf, &mut op);
            self.acc = op(self.acc, chunk);
            self.buf.clear();
        }
    }

    fn finish(mut self, mut op: impl FnMut(T, T) -> T) -> T {
        if !self.buf.is_empty() {
            let chunk = pairwise_fold(&self.buf, &mut op);
            self.acc = op(self.acc, chunk);
            self.buf.clear();
        }
        self.acc
    }
}

/// Reduces `a` with `what` over `axes` (all axes when `None`).
pub fn reduce(
    a: &Array,
    what: Reduction,
    axes: Option<&[isize]>,
    keepdims: bool,
    ddof: impl Into<f64>,
) -> Result<Array> {
    reduce_with(
        a,
        what,
        axes,
        ReduceOptions {
            keepdims,
            ddof: ddof.into(),
            ..Default::default()
        },
    )
}

/// Reduces `a` with `what` over `axes`, supporting `keepdims`, `ddof`, `dtype`, `out`, `initial`,
/// and `where_`.
pub fn reduce_with(
    a: &Array,
    what: Reduction,
    axes: Option<&[isize]>,
    opts: ReduceOptions<'_>,
) -> Result<Array> {
    if let Some(out) = opts.out().filter(|o| !o.dtype().is_native()) {
        return through_native(out, |out| {
            let out = Some(ArrayMut::alias(out));
            reduce_with(a, what, axes, ReduceOptions { out, ..opts.dup() })
        });
    }
    if !a.dtype().is_native() {
        return reduce_with(&a.to_native()?, what, axes, opts.dup());
    }
    if !a.dtype().is_numeric() {
        return crate::element::reduce(a, what, axes, opts.dup());
    }
    let arithmetic = !matches!(what, Any | All | Argmax | Argmin);
    if arithmetic && float128_fn::wanted(a.dtype(), opts.dtype, opts.out()) {
        return crate::element::reduce(&a.astype(DType::F128)?, what, axes, opts.dup());
    }
    crate::element::numbers_only("dtype=", [opts.dtype])?;
    crate::element::numbers_only("out=", [opts.out().map(Array::dtype)])?;
    let to_f16 = opts.dtype == Some(DType::F16)
        && !a.dtype().is_complex()
        && matches!(what, Sum | Prod | Mean | Var | Std);
    if to_f16 || a.dtype() == DType::F16 && opts.dtype.is_none_or(|d| d == DType::F16) {
        return reduce_f16(a, what, axes, opts);
    }
    let default_dtype = result_dtype(what, a.dtype()).ok_or(Error::InvalidValue)?;
    if let Some(dt) = opts.dtype
        && dt != default_dtype
    {
        return reduce_cast_dtype(a, what, axes, opts, dt);
    }
    reduce_inner(a, what, axes, opts, default_dtype)
}

/// NumPy's float16 reductions: `sum`, `prod` and `mean` accumulate in float32 and round once;
/// `var` and `std` follow `_methods._var` step by step in float16. Other dtypes of `a` are cast, but for
/// the deviations from the mean.
fn reduce_f16(
    a: &Array,
    what: Reduction,
    axes: Option<&[isize]>,
    opts: ReduceOptions<'_>,
) -> Result<Array> {
    use crate::ufunc::{Input, Ufunc, call_inputs};
    let ufunc =
        |op, x: &[Input]| call_inputs(op, x, None, None, Casting::SameKind).map(|d| d.array);
    let r = match what {
        Norm => return Err(Error::NotImplemented("norm of float16")),
        Var | Std => {
            if opts.initial.is_some() {
                return Err(Error::InvalidValue);
            }
            let keep = ReduceOptions {
                keepdims: true,
                where_: opts.where_,
                dtype: Some(DType::F16),
                ..Default::default()
            };
            let shape = plan_reduction(a, axes, opts.keepdims)?.left_shape;
            let count = count_included(
                a,
                axes,
                ReduceOptions {
                    dtype: None,
                    ..keep.dup()
                },
            )?;
            let mean = divide_f16(&reduce_with(a, Sum, axes, keep.dup())?, &count)?;
            let dev = ufunc(Ufunc::Subtract, &[Input::Array(a), Input::Array(&mean)])?;
            let sq = ufunc(Ufunc::Multiply, &[Input::Array(&dev), Input::Array(&dev)])?;
            let total = reduce_with(&sq, Sum, axes, keep.dup())?;
            let free = ufunc(
                Ufunc::Subtract,
                &[Input::Array(&count), Input::Float(opts.ddof)],
            )?;
            let free = ufunc(Ufunc::Maximum, &[Input::Array(&free), Input::Float(0.0)])?;
            let var = divide_f16(&total, &free)?
                .try_copy(Order::C)?
                .reshape(&shape)
                .ok_or(Error::InvalidValue)?;
            if what == Var {
                var
            } else {
                ufunc(Ufunc::Sqrt, &[Input::Array(&var)])?
            }
        }
        // With `dtype=` the sum rounds to float16 before the division.
        Mean if opts.dtype.is_some() => {
            let keep = ReduceOptions {
                keepdims: opts.keepdims,
                where_: opts.where_,
                ..Default::default()
            };
            let sum = ReduceOptions {
                dtype: opts.dtype,
                ..keep.dup()
            };
            divide_f16(
                &reduce_with(a, Sum, axes, sum)?,
                &count_included(a, axes, keep)?,
            )?
        }
        _ => {
            let initial = opts
                .initial
                .map(|s| s.cast_unsafe(DType::F32))
                .transpose()?;
            let a = match a.dtype() {
                DType::F16 => a.clone(),
                _ => a.astype(DType::F16)?,
            };
            let wide = reduce_with(
                &widen(&a)?,
                what,
                axes,
                ReduceOptions {
                    dtype: None,
                    out: None,
                    initial,
                    ..opts.dup()
                },
            )?;
            let mut flags = 0u8;
            if wide.dtype() == DType::F32 {
                wide.for_each_strided::<f32>(|x| flags |= crate::ufunc::narrow_f16(x).1)?;
            }
            if flags != 0 {
                report(FpFlags::from_bits(flags), op_name(what))?;
            }
            narrow(wide)?
        }
    };
    write_out_or_return(r, opts.out(), what)
}

/// The number of elements of `a` that each result of a reduction with `opts` includes.
fn count_included(a: &Array, axes: Option<&[isize]>, opts: ReduceOptions<'_>) -> Result<Array> {
    let ones = Array::from_scalar(Scalar::I64(1))?.broadcast_to(a.shape())?;
    reduce_with(&ones, Sum, axes, opts.dup())
}

/// `numpy.var(a, mean=mean)` over `axes`, from `dev`, the `a - mean` that the subtraction ufunc
/// gives (so `mean` broadcasts and promotes as it does there); `std` with `what`
/// [`Reduction::Std`]. As in NumPy, the divisor counts the elements of `a`, not those of `dev`.
/// The flag says that a slice had no degrees of freedom left, which NumPy warns about.
pub fn moment_about(
    a: &Array,
    dev: &Array,
    what: Reduction,
    axes: Option<&[isize]>,
    opts: ReduceOptions<'_>,
) -> Result<(Array, bool)> {
    use crate::ufunc::{Input, Ufunc, call_inputs};
    let ufunc =
        |op, x: &[Input]| call_inputs(op, x, None, None, Casting::SameKind).map(|d| d.array);
    let real = a.dtype().is_integer() || a.dtype().is_float();
    let sq = if dev.dtype().is_complex() && !real {
        let conj = crate::complex::conj(dev, None)?;
        let sq = ufunc(Ufunc::Multiply, &[Input::Array(dev), Input::Array(&conj)])?;
        crate::complex::real(&sq)?
    } else {
        // Integers are squared in their own dtype, wrapping as NumPy's do; timedelta has no square.
        ufunc(Ufunc::Multiply, &[Input::Array(dev), Input::Array(dev)])?
    };
    let keep = ReduceOptions {
        keepdims: opts.keepdims,
        where_: opts.where_,
        ..Default::default()
    };
    let exact = a.dtype().is_integer() || a.dtype() == DType::Bool;
    let total = reduce_with(
        &sq,
        Sum,
        axes,
        ReduceOptions {
            dtype: opts.dtype.or(exact.then_some(DType::F64)),
            ..keep.dup()
        },
    )?;
    let count = count_included(a, axes, keep)?;
    let free = ufunc(
        Ufunc::Subtract,
        &[Input::Array(&count), Input::Float(opts.ddof)],
    )?;
    let bad = ufunc(Ufunc::LessEqual, &[Input::Array(&free), Input::Float(0.0)])?
        .to_vec::<RawBool>()
        .is_some_and(|b| b.contains(&RawBool::from(true)));
    let free = ufunc(Ufunc::Maximum, &[Input::Array(&free), Input::Float(0.0)])?;
    let mut r = ufunc(Ufunc::Divide, &[Input::Array(&total), Input::Array(&free)])?
        .astype(total.dtype())?;
    if what == Std {
        r = ufunc(Ufunc::Sqrt, &[Input::Array(&r)])?;
    }
    Ok((write_out_or_return(r, opts.out(), what)?, bad))
}

/// float16 `sums` divided by int64 `counts`: in float64, as NumPy promotes the two.
fn divide_f16(sums: &Array, counts: &Array) -> Result<Array> {
    use crate::ufunc::{Arg, Ufunc, call};
    let args = [Arg::Array(sums), Arg::Array(counts)];
    call(Ufunc::Divide, &args, None)?.array.astype(DType::F16)
}

fn reduce_cast_dtype(
    a: &Array,
    what: Reduction,
    axes: Option<&[isize]>,
    opts: ReduceOptions<'_>,
    dtype: DType,
) -> Result<Array> {
    dtype.numeric("reductions")?;
    match what {
        Sum | Prod => {
            if dtype == DType::Bool {
                let converted = a.astype(DType::Bool)?;
                let bool_op = if what == Sum { Any } else { All };
                return reduce_inner(
                    &converted,
                    bool_op,
                    axes,
                    ReduceOptions {
                        dtype: None,
                        ..opts.dup()
                    },
                    DType::Bool,
                );
            }
            if matches!(
                dtype,
                DType::F32 | DType::F64 | DType::C64 | DType::C128 | DType::I64 | DType::U64
            ) {
                let converted = a.astype(dtype)?;
                return reduce_inner(
                    &converted,
                    what,
                    axes,
                    ReduceOptions {
                        dtype: None,
                        ..opts.dup()
                    },
                    dtype,
                );
            }
            // Narrow integers: validate initial against `dtype`, reduce in 64-bit modular arithmetic,
            // then narrow back to `dtype`.
            if let Some(s) = opts.initial {
                validate_scalar_for(s, dtype)?;
            }
            let converted = a.astype(dtype)?;
            let wide = if dtype.is_unsigned() {
                DType::U64
            } else {
                DType::I64
            };
            let wide_init = opts.initial.map(|s| s.cast_unsafe(wide).unwrap_or(s));
            let tmp = reduce_inner(
                &converted,
                what,
                axes,
                ReduceOptions {
                    dtype: None,
                    out: None,
                    initial: wide_init,
                    ..opts.dup()
                },
                wide,
            )?;
            let narrowed = tmp.astype(dtype)?;
            write_out_or_return(narrowed, opts.out(), what)
        }
        Mean if matches!(dtype, DType::F32 | DType::F64 | DType::C64 | DType::C128) => {
            let converted = a.astype(dtype)?;
            reduce_inner(
                &converted,
                what,
                axes,
                ReduceOptions {
                    dtype: None,
                    ..opts.dup()
                },
                dtype,
            )
        }
        // Computed as complex numbers, and the real result given as one.
        Var | Std if dtype.is_complex() => {
            let bare = ReduceOptions {
                dtype: None,
                out: None,
                ..opts.dup()
            };
            let r = reduce_inner(&a.astype(dtype)?, what, axes, bare, real_of(dtype))?;
            write_out_or_return(r.astype(dtype)?, opts.out(), what)
        }
        Var | Std | Norm if matches!(dtype, DType::F32 | DType::F64) => {
            let target_in = if a.dtype().is_complex() {
                if dtype == DType::F32 {
                    DType::C64
                } else {
                    DType::C128
                }
            } else {
                dtype
            };
            let converted = a.astype(target_in)?;
            reduce_inner(
                &converted,
                what,
                axes,
                ReduceOptions {
                    dtype: None,
                    ..opts.dup()
                },
                dtype,
            )
        }
        BitwiseAnd | BitwiseOr | BitwiseXor if dtype.is_integer() || dtype == DType::Bool => {
            let converted = a.astype(dtype)?;
            reduce_inner(
                &converted,
                what,
                axes,
                ReduceOptions {
                    dtype: None,
                    ..opts.dup()
                },
                dtype,
            )
        }
        Max | Min | Fmax | Fmin => {
            let converted = a.astype(dtype)?;
            reduce_inner(
                &converted,
                what,
                axes,
                ReduceOptions {
                    dtype: None,
                    ..opts.dup()
                },
                dtype,
            )
        }
        _ => Err(Error::InvalidValue),
    }
}

fn validate_scalar_for(s: Scalar, dtype: DType) -> Result<Scalar> {
    s.dtype().numeric("initial=")?;
    if dtype == DType::Bool {
        return Ok(Scalar::Bool(s.to_bool()));
    }
    if dtype.is_complex() {
        let c = s.complex("initial=")?;
        return Ok(if dtype == DType::C64 {
            Scalar::C64(Complex::new(c.re as f32, c.im as f32))
        } else {
            Scalar::C128(c)
        });
    }
    if matches!(dtype, DType::F32 | DType::F64) {
        let x = s.to_f64().ok_or(Error::InvalidValue)?;
        return Ok(if dtype == DType::F32 {
            Scalar::F32(x as f32)
        } else {
            Scalar::F64(x)
        });
    }
    // Integer target: check finite float truncation or int bounds.
    match s {
        Scalar::F32(f) => Scalar::F64(f64::from(f)).cast_checked_trunc(dtype),
        Scalar::F64(f) => Scalar::F64(f).cast_checked_trunc(dtype),
        other => other.cast_checked(dtype),
    }
}

trait ScalarTruncExt {
    fn cast_checked_trunc(self, to: DType) -> Result<Scalar>;
}

impl ScalarTruncExt for Scalar {
    fn cast_checked_trunc(self, to: DType) -> Result<Scalar> {
        let f = self.to_f64().ok_or(Error::InvalidValue)?;
        if !f.is_finite() {
            return Err(Error::InvalidValue);
        }
        let t = f.trunc();
        if to == DType::U64 {
            if (0.0..18446744073709551616.0).contains(&t) {
                return Ok(Scalar::U64(t as u64));
            }
            return Err(Error::InvalidValue);
        }
        if t >= i64::MIN as f64 && t <= i64::MAX as f64 {
            Scalar::I64(t as i64).cast_checked(to)
        } else {
            Err(Error::InvalidValue)
        }
    }
}

fn check_out(out: &Array, shape: &[usize], what: Reduction) -> Result<()> {
    if out.shape() != shape {
        return Err(Error::ShapeMismatch);
    }
    if !out.is_writeable() {
        return Err(Error::ReadOnly);
    }
    if out.has_internal_overlap() || !out.dtype().is_numeric() {
        return Err(Error::InvalidValue);
    }
    if matches!(what, Argmax | Argmin) && out.dtype() != INTP {
        return Err(Error::InvalidValue);
    }
    Ok(())
}

fn write_out_or_return(result: Array, out: Option<&Array>, what: Reduction) -> Result<Array> {
    let Some(out) = out else {
        return Ok(result);
    };
    check_out(out, result.shape(), what)?;
    assign(ArrayMut::alias(out), &result)?;
    Ok(out.clone())
}

struct ReductionPlan {
    lost: [bool; MAX_NDIM],
    left_shape: Vec<usize>,
    left_strides: Vec<isize>,
    count: usize,
}

/// Computes `lost` flags, `out_shape`, `out_strides_k` (for K-order allocation), and reduced `count`.
fn plan_reduction(a: &Array, axes: Option<&[isize]>, keepdims: bool) -> Result<ReductionPlan> {
    let ndim = a.ndim();
    let shape = a.shape();
    let mut lost = [false; MAX_NDIM];
    match axes {
        None => lost[..ndim].fill(true),
        // As NumPy's reductions, which take axis 0 and -1 of a 0-d array.
        Some([0 | -1]) if ndim == 0 => {}
        Some(ax) => {
            let norm = normalize_axes(ax, ndim)?;
            for &i in norm.iter() {
                lost[i] = true;
            }
        }
    }
    let mut left_shape = Vec::new();
    let mut left_strides = Vec::new();
    let es = a.element_strides();
    let mut count = 1usize;
    for i in 0..ndim {
        if lost[i] {
            count = count.saturating_mul(shape[i]);
            if keepdims {
                left_shape.push(1);
                left_strides.push(0);
            }
        } else {
            left_shape.push(shape[i]);
            let st = if shape[i] == 1 { 0 } else { es[i] };
            left_strides.push(st);
        }
    }
    Ok(ReductionPlan {
        lost,
        left_shape,
        left_strides,
        count,
    })
}

fn alloc_reduced_k_order(
    dtype: DType,
    left_shape: &[usize],
    left_strides: &[isize],
    is_arg: bool,
) -> Result<Array> {
    if left_shape.is_empty() || is_arg {
        return Array::zeros(dtype, left_shape, Order::C);
    }
    let kept = left_shape.len();
    let order = axis_order(kept, &[left_strides])?;
    let mut long = order.iter().filter(|&&i| left_shape[i] != 1);
    if long.clone().is_sorted() {
        Array::zeros(dtype, left_shape, Order::C)
    } else if long.by_ref().rev().is_sorted() {
        Array::zeros(dtype, left_shape, Order::F)
    } else {
        let laid: Vec<usize> = order.iter().map(|&i| left_shape[i]).collect();
        let mut back = vec![0usize; kept];
        for (i, &ax) in order.iter().enumerate() {
            back[ax] = i;
        }
        Array::zeros(dtype, &laid, Order::C)?.permute(&back)
    }
}

fn prepare_where_mask(mask: &Array, target_shape: &[usize]) -> Result<Array> {
    if mask.dtype() != DType::Bool && !can_cast(mask.dtype(), DType::Bool, Casting::Safe) {
        return Err(Error::CastError {
            from: mask.dtype(),
            to: DType::Bool,
        });
    }
    let b = mask.broadcast_to(target_shape)?;
    if b.dtype() == DType::Bool {
        Ok(b)
    } else {
        b.astype(DType::Bool)
    }
}

/// Builds permutation `[kept..., lost...]` and returns `(permuted, n_kept, inner_rows)` where
/// `inner_rows` is the product of all lost axes except the last lost axis.
fn permute_for_reduction(a: &Array, lost: &[bool]) -> Result<(Array, usize, usize)> {
    let ndim = a.ndim();
    let mut perm = Vec::with_capacity(ndim);
    let mut n_kept = 0usize;
    for (i, &is_lost) in lost[..ndim].iter().enumerate() {
        if !is_lost {
            perm.push(i);
            n_kept += 1;
        }
    }
    let mut lost_axes = Vec::new();
    for (i, &is_lost) in lost[..ndim].iter().enumerate() {
        if is_lost {
            perm.push(i);
            lost_axes.push(i);
        }
    }
    let inner_rows = if lost_axes.len() <= 1 {
        1
    } else {
        lost_axes[..lost_axes.len() - 1]
            .iter()
            .map(|&ax| a.shape()[ax])
            .product()
    };
    Ok((a.permute(&perm)?, n_kept, inner_rows))
}

fn reduce_inner(
    a: &Array,
    what: Reduction,
    axes: Option<&[isize]>,
    opts: ReduceOptions<'_>,
    dtype: DType,
) -> Result<Array> {
    // The whole array to one number, which leaves nothing to plan.
    if !a.is_empty()
        && !opts.keepdims
        && opts.initial.is_none()
        && opts.where_.is_none()
        && opts.out().is_none()
        && (axes.is_none() || axes == Some(&[0]) || axes == Some(&[-1]))
        && (a.ndim() == 1 || a.ndim() > 1 && axes.is_none() && !matches!(what, Argmax | Argmin))
    {
        let inner_rows = a.shape()[..a.ndim() - 1].iter().product();
        let run = || dispatch_reduce(a, what, dtype, 1, 0, inner_rows, opts.ddof, None, None);
        // NumPy's variance squares the deviations with a ufunc of its own, which reports.
        let (one, flags) = match what {
            Var | Std => reporting_arithmetic("square", run)?,
            _ => run()?,
        };
        report(flags, op_name(what))?;
        return one.view(0, &[], &[]);
    }
    let ReductionPlan {
        lost,
        left_shape,
        left_strides,
        count,
    } = plan_reduction(a, axes, opts.keepdims)?;
    let ndim = a.ndim();
    let gone = lost[..ndim].iter().filter(|&&x| x).count();
    let is_arg = matches!(what, Argmax | Argmin);
    if is_arg && ((ndim > 1 && gone != 1) || (ndim == 1 && gone == 0)) {
        return Err(Error::InvalidValue);
    }
    if opts.initial.is_some() && matches!(what, Mean | Var | Std | Norm | Argmax | Argmin) {
        return Err(Error::InvalidValue);
    }
    let init_scalar = opts
        .initial
        .map(|s| {
            let target = match what {
                Sum | Prod => dtype,
                Any | All | LogicalXor => DType::Bool,
                _ => a.dtype(),
            };
            validate_scalar_for(s, target)
        })
        .transpose()?;

    if let Some(out) = opts.out() {
        check_out(out, &left_shape, what)?;
    }

    let empty_extreme = count == 0
        && ((opts.initial.is_none() && matches!(what, Max | Min | Fmax | Fmin))
            || matches!(what, Argmax | Argmin));
    if empty_extreme {
        return Err(Error::Empty);
    }

    let mask_bcast = opts
        .where_
        .map(|m| prepare_where_mask(m, a.shape()))
        .transpose()?;

    // No axis reduced (`axes = Some(&[])`): every element is a reduction of its own.
    if gone == 0 && ndim > 0 && !is_arg {
        let plain = mask_bcast.is_none() && init_scalar.is_none();
        let res = if plain && !matches!(what, Var | Std | Norm) {
            if a.dtype() == dtype {
                a.try_copy(Order::C)?
            } else {
                a.astype(dtype)?
            }
        } else {
            let mask = match &mask_bcast {
                Some(m) => Some(m.values::<RawBool>()?),
                None => None,
            };
            let mut flags = FpFlags::NONE;
            let mut vals = Vec::with_capacity(a.len());
            let mut failed = None;
            a.for_each_scalar(|_, v| {
                let active = mask.as_ref().is_none_or(|m| bool::from(m[vals.len()]));
                match reduce_0d(what, v, active, init_scalar, opts.ddof, dtype) {
                    Ok((v, f)) => {
                        flags.insert(f);
                        vals.push(v);
                    }
                    Err(e) => {
                        failed = Some(e);
                        vals.push(v);
                    }
                }
            })?;
            if let Some(e) = failed {
                return Err(e);
            }
            report(flags, op_name(what))?;
            Array::from_scalars(&vals, a.shape(), dtype)?
        };
        return write_out_or_return(res, opts.out(), what);
    }

    let results: usize = left_shape.iter().product();
    let k_out = alloc_reduced_k_order(dtype, &left_shape, &left_strides, is_arg)?;

    // 0-d input array.
    if ndim == 0 {
        let val = a.get_scalar(&[])?;
        let active = match &mask_bcast {
            Some(m) => m.get_scalar(&[])?.to_bool(),
            None => true,
        };
        let (out_scalar, flags) = reduce_0d(what, val, active, init_scalar, opts.ddof, dtype)?;
        report(flags, op_name(what))?;
        let res = Array::from_scalar(out_scalar.cast_unsafe(dtype)?)?;
        return write_out_or_return(res, opts.out(), what);
    }

    let (perm_a, n_kept, inner_rows) = permute_for_reduction(a, &lost)?;
    let mask_rows = if let Some(m) = &mask_bcast {
        let (perm_m, _, _) = permute_for_reduction(m, &lost)?;
        Some(perm_m.values::<RawBool>()?)
    } else {
        None
    };

    let dispatch = || {
        dispatch_reduce(
            &perm_a,
            what,
            dtype,
            results,
            n_kept,
            inner_rows,
            opts.ddof,
            init_scalar,
            mask_rows.as_deref(),
        )
    };
    // NumPy's variance squares the deviations with a ufunc of its own, which reports.
    let (flat_result, flags) = match what {
        Var | Std => reporting_arithmetic("square", dispatch)?,
        _ => dispatch()?,
    };
    report(flags, op_name(what))?;

    // Move flat C-order result into K-order layout (or directly into `opts.out()` if safe).
    let shaped = flat_result
        .reshape(&left_shape)
        .ok_or(Error::InvalidValue)?;
    if let Some(out) = opts.out() {
        check_out(out, &left_shape, what)?;
        assign(ArrayMut::alias(out), &shaped)?;
        return Ok(out.clone());
    }
    if k_out.is_c_contiguous() {
        return Ok(shaped);
    }
    assign(ArrayMut::alias(&k_out), &shaped)?;
    Ok(k_out)
}

trait ScalarNanExt: Sized {
    fn from_nan_of(dtype: DType) -> Result<Self>;
}

impl ScalarNanExt for Scalar {
    fn from_nan_of(dtype: DType) -> Result<Self> {
        Ok(match dtype {
            DType::F16 => Scalar::F16(f16::from_f32(f32::NAN)),
            DType::F32 => Scalar::F32(f32::NAN),
            DType::F64 => Scalar::F64(f64::NAN),
            DType::C64 => Scalar::C64(Complex::new(f32::NAN, f32::NAN)),
            DType::C128 => Scalar::C128(Complex::new(f64::NAN, f64::NAN)),
            DType::Timedelta(unit) => Scalar::Timedelta(i64::MIN, unit),
            _ => return Err(Error::InvalidValue),
        })
    }
}

trait ArrayExt {
    fn from_scalars(vals: &[Scalar], shape: &[usize], dtype: DType) -> Result<Array>;
}

impl ArrayExt for Array {
    fn from_scalars(vals: &[Scalar], shape: &[usize], dtype: DType) -> Result<Array> {
        let out = Array::zeros(dtype, shape, Order::C)?;
        if out.is_empty() {
            return Ok(out);
        }
        macro_rules! fill_typed {
            ($t:ty, $extract:expr) => {{
                let mut vec = Vec::with_capacity(vals.len());
                for &s in vals {
                    vec.push($extract(s));
                }
                Array::from_vec(vec, shape)
            }};
        }
        match dtype {
            DType::Bool => fill_typed!(RawBool, |s: Scalar| RawBool::from(s.to_bool())),
            DType::I8 => fill_typed!(i8, |s: Scalar| match s.cast_unsafe(DType::I8).unwrap() {
                Scalar::I8(v) => v,
                _ => unreachable!(),
            }),
            DType::U8 => fill_typed!(u8, |s: Scalar| match s.cast_unsafe(DType::U8).unwrap() {
                Scalar::U8(v) => v,
                _ => unreachable!(),
            }),
            DType::I16 => fill_typed!(i16, |s: Scalar| match s.cast_unsafe(DType::I16).unwrap() {
                Scalar::I16(v) => v,
                _ => unreachable!(),
            }),
            DType::U16 => fill_typed!(u16, |s: Scalar| match s.cast_unsafe(DType::U16).unwrap() {
                Scalar::U16(v) => v,
                _ => unreachable!(),
            }),
            DType::I32 => fill_typed!(i32, |s: Scalar| match s.cast_unsafe(DType::I32).unwrap() {
                Scalar::I32(v) => v,
                _ => unreachable!(),
            }),
            DType::U32 => fill_typed!(u32, |s: Scalar| match s.cast_unsafe(DType::U32).unwrap() {
                Scalar::U32(v) => v,
                _ => unreachable!(),
            }),
            DType::I64 => fill_typed!(i64, |s: Scalar| match s.cast_unsafe(DType::I64).unwrap() {
                Scalar::I64(v) => v,
                _ => unreachable!(),
            }),
            DType::U64 => fill_typed!(u64, |s: Scalar| match s.cast_unsafe(DType::U64).unwrap() {
                Scalar::U64(v) => v,
                _ => unreachable!(),
            }),
            DType::F16 => fill_typed!(f16, |s: Scalar| match s.cast_unsafe(DType::F16).unwrap() {
                Scalar::F16(v) => v,
                _ => unreachable!(),
            }),
            DType::F32 => fill_typed!(f32, |s: Scalar| match s.cast_unsafe(DType::F32).unwrap() {
                Scalar::F32(v) => v,
                _ => unreachable!(),
            }),
            DType::F64 => fill_typed!(f64, |s: Scalar| match s.cast_unsafe(DType::F64).unwrap() {
                Scalar::F64(v) => v,
                _ => unreachable!(),
            }),
            DType::C64 => fill_typed!(Complex<f32>, |s: Scalar| match s
                .cast_unsafe(DType::C64)
                .unwrap()
            {
                Scalar::C64(v) => v,
                _ => unreachable!(),
            }),
            DType::C128 => fill_typed!(Complex<f64>, |s: Scalar| match s
                .cast_unsafe(DType::C128)
                .unwrap()
            {
                Scalar::C128(v) => v,
                _ => unreachable!(),
            }),
            d @ crate::dtype::not_numeric!() => Err(Error::NotYet {
                op: "reductions",
                dtype: d,
            }),
        }
    }
}

fn default_identity(what: Reduction, dtype: DType) -> Result<Scalar> {
    match what {
        Sum | LogicalXor | BitwiseOr | BitwiseXor => Scalar::zero(dtype),
        Prod | All => Scalar::one(dtype),
        Any => Ok(Scalar::Bool(false)),
        BitwiseAnd => Ok(match dtype {
            DType::Bool => Scalar::Bool(true),
            DType::I8 => Scalar::I8(-1),
            DType::U8 => Scalar::U8(u8::MAX),
            DType::I16 => Scalar::I16(-1),
            DType::U16 => Scalar::U16(u16::MAX),
            DType::I32 => Scalar::I32(-1),
            DType::U32 => Scalar::U32(u32::MAX),
            DType::I64 => Scalar::I64(-1),
            DType::U64 => Scalar::U64(u64::MAX),
            _ => return Err(Error::InvalidValue),
        }),
        _ => Scalar::zero(dtype),
    }
}

fn reduce_0d(
    what: Reduction,
    val: Scalar,
    active: bool,
    initial: Option<Scalar>,
    ddof: f64,
    dtype: DType,
) -> Result<(Scalar, FpFlags)> {
    let mut flags = FpFlags::NONE;
    if matches!(what, Argmax | Argmin) {
        return Ok((Scalar::I64(0).cast_unsafe(INTP)?, flags));
    }
    if !active {
        return match what {
            Max | Min | Fmax | Fmin => {
                if let Some(s) = initial {
                    Ok((s, flags))
                } else {
                    Err(Error::Empty)
                }
            }
            Mean | Var | Std => {
                flags.insert(FpFlags::INVALID);
                Ok((Scalar::from_nan_of(dtype)?, flags))
            }
            _ => Ok((initial.unwrap_or(default_identity(what, dtype)?), flags)),
        };
    }
    let out = match what {
        Sum => match initial {
            Some(init) => add_scalar(init, val, dtype)?,
            None => val.cast_unsafe(dtype)?,
        },
        Prod => match initial {
            Some(init) => mul_scalar(init, val, dtype)?,
            None => val.cast_unsafe(dtype)?,
        },
        Max | Min | Fmax | Fmin => match initial {
            Some(init) => extreme_scalar(init, val, what)?,
            None => val,
        },
        Mean => val.cast_unsafe(dtype)?,
        Var | Std => {
            if ddof >= 1.0 || !val.is_finite() {
                if !val.is_nan() {
                    flags.insert(FpFlags::INVALID);
                }
                Scalar::from_nan_of(dtype)?
            } else {
                Scalar::zero(dtype)?
            }
        }
        Norm => norm_scalar(val, dtype)?,
        Any => Scalar::Bool(initial.is_some_and(|s| s.to_bool()) || val.to_bool()),
        All => Scalar::Bool(initial.is_none_or(|s| s.to_bool()) && val.to_bool()),
        LogicalXor => Scalar::Bool(initial.is_some_and(|s| s.to_bool()) ^ val.to_bool()),
        BitwiseAnd | BitwiseOr | BitwiseXor => {
            let init = initial.unwrap_or(default_identity(what, dtype)?);
            bitwise_scalar(init, val, what, dtype)?
        }
        Argmax | Argmin => unreachable!(),
    };
    Ok((out, flags))
}

fn add_scalar(a: Scalar, b: Scalar, dtype: DType) -> Result<Scalar> {
    let a = a.cast_unsafe(dtype)?;
    let b = b.cast_unsafe(dtype)?;
    Ok(match (a, b) {
        (Scalar::I64(x), Scalar::I64(y)) => Scalar::I64(x.wrapping_add(y)),
        (Scalar::U64(x), Scalar::U64(y)) => Scalar::U64(x.wrapping_add(y)),
        (Scalar::F32(x), Scalar::F32(y)) => Scalar::F32(x + y),
        (Scalar::F64(x), Scalar::F64(y)) => Scalar::F64(x + y),
        (Scalar::C64(x), Scalar::C64(y)) => Scalar::C64(x + y),
        (Scalar::C128(x), Scalar::C128(y)) => Scalar::C128(x + y),
        _ => return Err(Error::InvalidValue),
    })
}

fn mul_scalar(a: Scalar, b: Scalar, dtype: DType) -> Result<Scalar> {
    let a = a.cast_unsafe(dtype)?;
    let b = b.cast_unsafe(dtype)?;
    Ok(match (a, b) {
        (Scalar::I64(x), Scalar::I64(y)) => Scalar::I64(x.wrapping_mul(y)),
        (Scalar::U64(x), Scalar::U64(y)) => Scalar::U64(x.wrapping_mul(y)),
        (Scalar::F32(x), Scalar::F32(y)) => Scalar::F32(x * y),
        (Scalar::F64(x), Scalar::F64(y)) => Scalar::F64(x * y),
        (Scalar::C64(x), Scalar::C64(y)) => Scalar::C64(x * y),
        (Scalar::C128(x), Scalar::C128(y)) => Scalar::C128(x * y),
        _ => return Err(Error::InvalidValue),
    })
}

fn extreme_scalar(a: Scalar, b: Scalar, what: Reduction) -> Result<Scalar> {
    macro_rules! cmp_prim {
        ($x:expr, $y:expr, $wrap:expr) => {
            Ok($wrap(match what {
                Max => Element::maximum($x, $y),
                Min => Element::minimum($x, $y),
                Fmax => Element::fmax($x, $y),
                Fmin => Element::fmin($x, $y),
                _ => unreachable!(),
            }))
        };
    }
    match (a, b) {
        (Scalar::Bool(x), Scalar::Bool(y)) => cmp_prim!(x, y, Scalar::Bool),
        (Scalar::I8(x), Scalar::I8(y)) => cmp_prim!(x, y, Scalar::I8),
        (Scalar::U8(x), Scalar::U8(y)) => cmp_prim!(x, y, Scalar::U8),
        (Scalar::I16(x), Scalar::I16(y)) => cmp_prim!(x, y, Scalar::I16),
        (Scalar::U16(x), Scalar::U16(y)) => cmp_prim!(x, y, Scalar::U16),
        (Scalar::I32(x), Scalar::I32(y)) => cmp_prim!(x, y, Scalar::I32),
        (Scalar::U32(x), Scalar::U32(y)) => cmp_prim!(x, y, Scalar::U32),
        (Scalar::I64(x), Scalar::I64(y)) => cmp_prim!(x, y, Scalar::I64),
        (Scalar::U64(x), Scalar::U64(y)) => cmp_prim!(x, y, Scalar::U64),
        (Scalar::F32(x), Scalar::F32(y)) => cmp_prim!(x, y, Scalar::F32),
        (Scalar::F64(x), Scalar::F64(y)) => cmp_prim!(x, y, Scalar::F64),
        (Scalar::C64(x), Scalar::C64(y)) => Ok(Scalar::C64(complex_extreme(x, y, what))),
        (Scalar::C128(x), Scalar::C128(y)) => Ok(Scalar::C128(complex_extreme(x, y, what))),
        _ => Err(Error::InvalidValue),
    }
}

fn norm_scalar(val: Scalar, dtype: DType) -> Result<Scalar> {
    Ok(match (val, dtype) {
        (Scalar::C64(z), DType::F32) => Scalar::F32(z.abs()),
        (Scalar::C128(z), DType::F64) => Scalar::F64(z.abs()),
        (_, DType::F32) => Scalar::F32((val.to_f64().unwrap_or(0.0) as f32).abs()),
        (_, DType::F64) => Scalar::F64(val.to_f64().unwrap_or(0.0).abs()),
        _ => return Err(Error::InvalidValue),
    })
}

fn bitwise_scalar(a: Scalar, b: Scalar, what: Reduction, dtype: DType) -> Result<Scalar> {
    let a = a.cast_unsafe(dtype)?;
    let b = b.cast_unsafe(dtype)?;
    let op_i = |x: i64, y: i64| match what {
        BitwiseAnd => x & y,
        BitwiseOr => x | y,
        BitwiseXor => x ^ y,
        _ => unreachable!(),
    };
    let op_u = |x: u64, y: u64| match what {
        BitwiseAnd => x & y,
        BitwiseOr => x | y,
        BitwiseXor => x ^ y,
        _ => unreachable!(),
    };
    Ok(match (a, b) {
        (Scalar::Bool(x), Scalar::Bool(y)) => Scalar::Bool(match what {
            BitwiseAnd => x & y,
            BitwiseOr => x | y,
            BitwiseXor => x ^ y,
            _ => unreachable!(),
        }),
        (Scalar::I8(x), Scalar::I8(y)) => Scalar::I8(op_i(x as i64, y as i64) as i8),
        (Scalar::U8(x), Scalar::U8(y)) => Scalar::U8(op_u(x as u64, y as u64) as u8),
        (Scalar::I16(x), Scalar::I16(y)) => Scalar::I16(op_i(x as i64, y as i64) as i16),
        (Scalar::U16(x), Scalar::U16(y)) => Scalar::U16(op_u(x as u64, y as u64) as u16),
        (Scalar::I32(x), Scalar::I32(y)) => Scalar::I32(op_i(x as i64, y as i64) as i32),
        (Scalar::U32(x), Scalar::U32(y)) => Scalar::U32(op_u(x as u64, y as u64) as u32),
        (Scalar::I64(x), Scalar::I64(y)) => Scalar::I64(op_i(x, y)),
        (Scalar::U64(x), Scalar::U64(y)) => Scalar::U64(op_u(x, y)),
        _ => return Err(Error::InvalidValue),
    })
}

fn complex_extreme<T: ComplexFloat>(a: Complex<T>, b: Complex<T>, what: Reduction) -> Complex<T> {
    let largest = matches!(what, Max | Fmax);
    let ignore_nan = matches!(what, Fmax | Fmin);
    match (a.is_nan(), b.is_nan()) {
        (true, true) => a,
        (true, false) => {
            if ignore_nan {
                b
            } else {
                a
            }
        }
        (false, true) => {
            if ignore_nan {
                a
            } else {
                b
            }
        }
        (false, false) => {
            let ord = cmp_complex(&a, &b);
            if (largest && ord != Ordering::Less) || (!largest && ord != Ordering::Greater) {
                a
            } else {
                b
            }
        }
    }
}

fn op_name(what: Reduction) -> &'static str {
    match what {
        Sum => "sum",
        Prod => "prod",
        Max => "max",
        Min => "min",
        Mean => "mean",
        Var => "var",
        Std => "std",
        Any => "any",
        All => "all",
        Argmax => "argmax",
        Argmin => "argmin",
        Norm => "norm",
        BitwiseAnd => "bitwise_and",
        BitwiseOr => "bitwise_or",
        BitwiseXor => "bitwise_xor",
        LogicalXor => "logical_xor",
        Fmax => "fmax",
        Fmin => "fmin",
    }
}

#[allow(clippy::too_many_arguments)]
fn dispatch_reduce(
    perm_a: &Array,
    what: Reduction,
    out_dtype: DType,
    results: usize,
    n_kept: usize,
    inner_rows: usize,
    ddof: f64,
    initial: Option<Scalar>,
    mask_rows: Option<&[RawBool]>,
) -> Result<(Array, FpFlags)> {
    if matches!(what, BitwiseAnd | BitwiseOr | BitwiseXor) {
        return match perm_a.dtype() {
            DType::Bool => run_bits::<RawBool>(
                perm_a, what, results, n_kept, inner_rows, initial, mask_rows,
            ),
            DType::I8 => run_bits::<i8>(
                perm_a, what, results, n_kept, inner_rows, initial, mask_rows,
            ),
            DType::U8 => run_bits::<u8>(
                perm_a, what, results, n_kept, inner_rows, initial, mask_rows,
            ),
            DType::I16 => run_bits::<i16>(
                perm_a, what, results, n_kept, inner_rows, initial, mask_rows,
            ),
            DType::U16 => run_bits::<u16>(
                perm_a, what, results, n_kept, inner_rows, initial, mask_rows,
            ),
            DType::I32 => run_bits::<i32>(
                perm_a, what, results, n_kept, inner_rows, initial, mask_rows,
            ),
            DType::U32 => run_bits::<u32>(
                perm_a, what, results, n_kept, inner_rows, initial, mask_rows,
            ),
            DType::I64 => run_bits::<i64>(
                perm_a, what, results, n_kept, inner_rows, initial, mask_rows,
            ),
            DType::U64 => run_bits::<u64>(
                perm_a, what, results, n_kept, inner_rows, initial, mask_rows,
            ),
            _ => Err(Error::InvalidValue),
        };
    }

    macro_rules! go_real {
        ($t:ty) => {
            run_real::<$t>(
                perm_a, what, out_dtype, results, n_kept, inner_rows, ddof, initial, mask_rows,
            )
        };
    }
    match perm_a.dtype() {
        DType::Bool => go_real!(RawBool),
        DType::I8 => go_real!(i8),
        DType::U8 => go_real!(u8),
        DType::I16 => go_real!(i16),
        DType::U16 => go_real!(u16),
        DType::I32 => go_real!(i32),
        DType::U32 => go_real!(u32),
        DType::I64 => go_real!(i64),
        DType::U64 => go_real!(u64),
        DType::F32 => go_real!(f32),
        DType::F64 => go_real!(f64),
        DType::C64 => run_complex::<f32>(
            perm_a, what, out_dtype, results, n_kept, inner_rows, ddof, initial, mask_rows,
        ),
        DType::C128 => run_complex::<f64>(
            perm_a, what, out_dtype, results, n_kept, inner_rows, ddof, initial, mask_rows,
        ),
        // float16 is reduced in float32 by `reduce_with`.
        d @ (DType::F16 | crate::dtype::not_numeric!()) => Err(Error::NotYet {
            op: "reductions",
            dtype: d,
        }),
    }
}

fn run_bits<T: Bits + Item>(
    perm_a: &Array,
    what: Reduction,
    results: usize,
    n_kept: usize,
    inner_rows: usize,
    initial: Option<Scalar>,
    mask_rows: Option<&[RawBool]>,
) -> Result<(Array, FpFlags)> {
    let start = match initial {
        Some(s) => extract_item::<T>(s)?,
        None => match what {
            BitwiseAnd => T::default().invert(),
            BitwiseOr | BitwiseXor => T::default(),
            _ => unreachable!(),
        },
    };
    let op: fn(T, T) -> T = match what {
        BitwiseAnd => T::bitwise_and,
        BitwiseOr => T::bitwise_or,
        BitwiseXor => T::bitwise_xor,
        _ => unreachable!(),
    };
    let out = fold_permuted::<T, T>(
        perm_a,
        results,
        n_kept,
        inner_rows,
        start,
        |x| x,
        op,
        mask_rows,
    )?;
    Ok((Array::from_vec(out, &[results])?, FpFlags::NONE))
}

#[allow(clippy::too_many_arguments)]
fn run_real<T: Reduce + Item>(
    perm_a: &Array,
    what: Reduction,
    _out_dtype: DType,
    results: usize,
    n_kept: usize,
    inner_rows: usize,
    ddof: f64,
    initial: Option<Scalar>,
    mask_rows: Option<&[RawBool]>,
) -> Result<(Array, FpFlags)>
where
    T::Sum: Item + Default + Cast<f64>,
    T::Mean: Item + Default,
{
    let mut flags = FpFlags::NONE;
    match what {
        Sum => {
            let start = match initial {
                Some(s) => extract_item::<T::Sum>(s)?,
                None => T::Sum::default(),
            };
            // One lost axis that comes first in memory (as `sum(a, axis=0)` of a C-contiguous
            // array) and more than one result: rows added into the results in turn, as NumPy
            // does, in a loop over contiguous results the compiler vectorizes. (With one result
            // NumPy sums pairwise, as below.)
            if mask_rows.is_none()
                && n_kept > 0
                && inner_rows == 1
                && let Some(q) = lost_axis_first(perm_a, n_kept)
                && let Some(s) = q.as_slice::<T>()
                && results > 1
            {
                let mut out = vec![start; results];
                for row in s.chunks_exact(results) {
                    for (o, &x) in out.iter_mut().zip(row) {
                        *o = T::Sum::add(*o, T::cast(x));
                    }
                }
                if T::FLOAT {
                    let out_nan = out.iter().any(|&x| Cast::<f64>::cast(x).is_nan());
                    let out_inf = out.iter().any(|&x| Cast::<f64>::cast(x).is_infinite());
                    check_float_sum_flags(perm_a, out_nan, out_inf, &mut flags)?;
                }
                return Ok((Array::from_vec(out, &[results])?, flags));
            }
            let out = if T::FLOAT {
                fold_permuted_pairwise::<T, T::Sum>(
                    perm_a,
                    results,
                    n_kept,
                    inner_rows,
                    start,
                    T::cast,
                    T::Sum::add,
                    mask_rows,
                )?
            } else {
                fold_permuted::<T, T::Sum>(
                    perm_a,
                    results,
                    n_kept,
                    inner_rows,
                    start,
                    T::cast,
                    T::Sum::add,
                    mask_rows,
                )?
            };
            if T::FLOAT {
                let out_nan = out.iter().any(|&x| Cast::<f64>::cast(x).is_nan());
                let out_inf = out.iter().any(|&x| Cast::<f64>::cast(x).is_infinite());
                check_float_sum_flags(perm_a, out_nan, out_inf, &mut flags)?;
            }
            Ok((Array::from_vec(out, &[results])?, flags))
        }
        Prod => {
            let start = match initial {
                Some(s) => extract_item::<T::Sum>(s)?,
                None => T::ONE,
            };
            let out = fold_permuted::<T, T::Sum>(
                perm_a,
                results,
                n_kept,
                inner_rows,
                start,
                T::cast,
                T::Sum::multiply,
                mask_rows,
            )?;
            if T::FLOAT {
                let out_nan = out.iter().any(|&x| Cast::<f64>::cast(x).is_nan());
                let out_inf = out.iter().any(|&x| Cast::<f64>::cast(x).is_infinite());
                check_float_prod_flags(perm_a, out_nan, out_inf, &mut flags)?;
            }
            Ok((Array::from_vec(out, &[results])?, flags))
        }
        Max | Min | Fmax | Fmin => {
            let ignore_nan = matches!(what, Fmax | Fmin);
            let largest = matches!(what, Max | Fmax);
            let start = match initial {
                Some(s) => Some(extract_item::<T>(s)?),
                None => None,
            };
            if mask_rows.is_none() {
                let fast = match (largest, ignore_nan) {
                    (true, false) => {
                        fast_extreme(perm_a, n_kept, inner_rows, results, T::maximum, start)
                    }
                    (false, false) => {
                        fast_extreme(perm_a, n_kept, inner_rows, results, T::minimum, start)
                    }
                    (true, true) => {
                        fast_extreme(perm_a, n_kept, inner_rows, results, T::fmax, start)
                    }
                    (false, true) => {
                        fast_extreme(perm_a, n_kept, inner_rows, results, T::fmin, start)
                    }
                };
                if let Some(out) = fast {
                    return Ok((Array::from_vec(out, &[results])?, flags));
                }
            }
            let mut out = vec![start.unwrap_or_default(); results];
            let mut counts = vec![0usize; results];
            let op = match (largest, ignore_nan) {
                (true, false) => T::maximum,
                (false, false) => T::minimum,
                (true, true) => T::fmax,
                (false, true) => T::fmin,
            };
            visit_permuted::<T>(perm_a, n_kept, inner_rows, mask_rows, |slot, row, mask| {
                for (j, &x) in row.iter().enumerate() {
                    if mask.is_some_and(|m| !bool::from(m[j])) {
                        continue;
                    }
                    if counts[slot] == 0 && start.is_none() {
                        out[slot] = x;
                    } else {
                        out[slot] = op(out[slot], x);
                    }
                    counts[slot] += 1;
                }
            })?;
            if start.is_none() && counts.contains(&0) {
                return Err(Error::Empty);
            }
            Ok((Array::from_vec(out, &[results])?, flags))
        }
        Mean => {
            let (sums, counts) = sum_and_counts::<T>(
                perm_a,
                results,
                n_kept,
                inner_rows,
                mask_rows,
                None::<fn(T) -> bool>,
            )?;
            let mut out = Vec::with_capacity(results);
            for (&sum, &cnt) in sums.iter().zip(counts.iter()) {
                if cnt == 0 {
                    flags.insert(FpFlags::INVALID);
                    out.push(T::Mean::from_f64(f64::NAN));
                } else {
                    out.push(T::average(sum, cnt as f64));
                }
            }
            if T::FLOAT {
                let out_nan = out.iter().any(|&x| Cast::<f64>::cast(x).is_nan());
                let out_inf = out.iter().any(|&x| Cast::<f64>::cast(x).is_infinite());
                check_float_sum_flags(perm_a, out_nan, out_inf, &mut flags)?;
            }
            Ok((Array::from_vec(out, &[results])?, flags))
        }
        Var | Std => {
            let (sums, counts) = sum_and_counts::<T>(
                perm_a,
                results,
                n_kept,
                inner_rows,
                mask_rows,
                None::<fn(T) -> bool>,
            )?;
            let means: Vec<T::Mean> = sums
                .iter()
                .zip(counts.iter())
                .map(|(&s, &c)| {
                    if c == 0 {
                        T::Mean::from_f64(f64::NAN)
                    } else {
                        T::average(s, c as f64)
                    }
                })
                .collect();
            let sq_sums = sum_sq_devs::<T>(
                perm_a,
                &means,
                results,
                n_kept,
                inner_rows,
                mask_rows,
                None::<fn(T) -> bool>,
            )?;
            let mut out = Vec::with_capacity(results);
            for (&sq, &cnt) in sq_sums.iter().zip(counts.iter()) {
                let denom = cnt as f64 - ddof;
                if cnt == 0 || denom <= 0.0 {
                    // Divided by 0: infinite, or NaN if there is no deviation.
                    let var = T::average(sq, 0.0);
                    flags.insert(match var.isinf() {
                        true => FpFlags::DIVIDE,
                        false => FpFlags::INVALID,
                    });
                    out.push(var);
                } else {
                    let var = T::average(sq, denom);
                    out.push(if what == Std { var.sqrt() } else { var });
                }
            }
            Ok((Array::from_vec(out, &[results])?, flags))
        }
        Norm => {
            let out = fold_permuted_pairwise::<T, T::Mean>(
                perm_a,
                results,
                n_kept,
                inner_rows,
                T::Mean::default(),
                |x| {
                    let m: T::Mean = x.cast();
                    m.multiply(m)
                },
                T::Mean::add,
                mask_rows,
            )?
            .into_iter()
            .map(Float::sqrt)
            .collect();
            Ok((Array::from_vec(out, &[results])?, flags))
        }
        Any => {
            let init = initial.is_some_and(|s| s.to_bool());
            let mut out = vec![RawBool::from(init); results];
            if !init
                && results == 1
                && n_kept == 0
                && mask_rows.is_none()
                && let Some(s) = perm_a.as_slice::<T>()
            {
                out[0] = RawBool::from(any_of(
                    s,
                    #[inline(always)]
                    |x| x.truthy(),
                ));
            } else if !init {
                visit_permuted::<T>(perm_a, n_kept, inner_rows, mask_rows, |slot, row, mask| {
                    if bool::from(out[slot]) {
                        return;
                    }
                    for (j, &x) in row.iter().enumerate() {
                        if mask.is_none_or(|m| bool::from(m[j])) && x.truthy() {
                            out[slot] = RawBool(1);
                            break;
                        }
                    }
                })?;
            }
            Ok((Array::from_vec(out, &[results])?, flags))
        }
        All => {
            let init = initial.is_none_or(|s| s.to_bool());
            let mut out = vec![RawBool::from(init); results];
            if init
                && results == 1
                && n_kept == 0
                && mask_rows.is_none()
                && let Some(s) = perm_a.as_slice::<T>()
            {
                out[0] = RawBool::from(!any_of(
                    s,
                    #[inline(always)]
                    |x| !x.truthy(),
                ));
            } else if init {
                visit_permuted::<T>(perm_a, n_kept, inner_rows, mask_rows, |slot, row, mask| {
                    if !bool::from(out[slot]) {
                        return;
                    }
                    for (j, &x) in row.iter().enumerate() {
                        if mask.is_none_or(|m| bool::from(m[j])) && !x.truthy() {
                            out[slot] = RawBool(0);
                            break;
                        }
                    }
                })?;
            }
            Ok((Array::from_vec(out, &[results])?, flags))
        }
        LogicalXor => {
            let init = initial.is_some_and(|s| s.to_bool());
            let out = fold_permuted::<T, bool>(
                perm_a,
                results,
                n_kept,
                inner_rows,
                init,
                T::truthy,
                |a, b| a ^ b,
                mask_rows,
            )?
            .into_iter()
            .map(RawBool::from)
            .collect();
            Ok((Array::from_vec(out, &[results])?, flags))
        }
        Argmax | Argmin => {
            let largest = what == Argmax;
            let fast = mask_rows
                .is_none()
                .then(|| fast_arg::<T>(perm_a, n_kept, inner_rows, results, largest))
                .flatten();
            let mut out = vec![0usize; results];
            let mut best = vec![T::default(); results];
            let mut has = vec![fast.is_some(); results];
            if let Some(fast) = fast {
                out = fast;
            } else {
                visit_permuted::<T>(perm_a, n_kept, inner_rows, mask_rows, |slot, row, mask| {
                    for (j, &x) in row.iter().enumerate() {
                        if mask.is_some_and(|m| !bool::from(m[j])) {
                            continue;
                        }
                        if !has[slot] {
                            best[slot] = x;
                            out[slot] = j;
                            has[slot] = true;
                            continue;
                        }
                        if T::FLOAT && best[slot].is_nan() {
                            continue;
                        }
                        let better = (T::FLOAT && x.is_nan())
                            || if largest {
                                x > best[slot]
                            } else {
                                x < best[slot]
                            };
                        if better {
                            best[slot] = x;
                            out[slot] = j;
                        }
                    }
                })?;
            }
            if has.contains(&false) {
                return Err(Error::Empty);
            }
            let pos: Array = if INTP == DType::I64 {
                Array::from_vec(out.into_iter().map(|i| i as i64).collect(), &[results])?
            } else {
                Array::from_vec(out.into_iter().map(|i| i as i32).collect(), &[results])?
            };
            Ok((pos, flags))
        }
        BitwiseAnd | BitwiseOr | BitwiseXor => unreachable!(),
    }
}

#[allow(clippy::too_many_arguments)]
fn run_complex<T: ComplexFloat + Item + Default>(
    perm_a: &Array,
    what: Reduction,
    _out_dtype: DType,
    results: usize,
    n_kept: usize,
    inner_rows: usize,
    ddof: f64,
    initial: Option<Scalar>,
    mask_rows: Option<&[RawBool]>,
) -> Result<(Array, FpFlags)>
where
    Complex<T>: Item,
{
    let mut flags = FpFlags::NONE;
    let zero_c = Complex::new(T::ZERO, T::ZERO);
    let one_c = Complex::new(T::ONE, T::ZERO);
    let nan_c = Complex::new(T::from_f64_val(f64::NAN), T::from_f64_val(f64::NAN));

    match what {
        Sum => {
            let start = match initial {
                Some(s) => extract_complex::<T>(s)?,
                None => zero_c,
            };
            let out = fold_permuted_pairwise::<Complex<T>, Complex<T>>(
                perm_a,
                results,
                n_kept,
                inner_rows,
                start,
                |z| z,
                |a, b| a + b,
                mask_rows,
            )?;
            check_complex_flags(perm_a, &out, &mut flags)?;
            Ok((Array::from_vec(out, &[results])?, flags))
        }
        Prod => {
            let start = match initial {
                Some(s) => extract_complex::<T>(s)?,
                None => one_c,
            };
            let out = fold_permuted::<Complex<T>, Complex<T>>(
                perm_a,
                results,
                n_kept,
                inner_rows,
                start,
                |z| z,
                |a, b| a * b,
                mask_rows,
            )?;
            check_complex_flags(perm_a, &out, &mut flags)?;
            Ok((Array::from_vec(out, &[results])?, flags))
        }
        Mean => {
            let mut sums = vec![zero_c; results];
            let mut counts = vec![0usize; results];
            if n_kept == 0 && mask_rows.is_none() {
                let mut acc = BufferedAcc::new(zero_c);
                let mut cnt = 0usize;
                perm_a.for_each_strided::<Complex<T>>(|z| {
                    acc.push(z, |a, b| a + b);
                    cnt += 1;
                })?;
                if results > 0 {
                    sums[0] = acc.finish(|a, b| a + b);
                    counts[0] = cnt;
                }
            } else {
                visit_permuted::<Complex<T>>(
                    perm_a,
                    n_kept,
                    inner_rows,
                    mask_rows,
                    |slot, row, mask| {
                        let (sum, cnt) = sum_row_complex(row, mask, |_| false);
                        sums[slot] += sum;
                        counts[slot] += cnt;
                    },
                )?;
            }
            let mut out = Vec::with_capacity(results);
            for (&s, &c) in sums.iter().zip(counts.iter()) {
                if c == 0 {
                    flags.insert(FpFlags::INVALID);
                    out.push(nan_c);
                } else {
                    let denom = T::from_f64_val(c as f64);
                    out.push(Complex::new(s.re / denom, s.im / denom));
                }
            }
            check_complex_flags(perm_a, &out, &mut flags)?;
            Ok((Array::from_vec(out, &[results])?, flags))
        }
        Var | Std => {
            let mut sums = vec![zero_c; results];
            let mut counts = vec![0usize; results];
            visit_permuted::<Complex<T>>(
                perm_a,
                n_kept,
                inner_rows,
                mask_rows,
                |slot, row, mask| {
                    let (sum, cnt) = sum_row_complex(row, mask, |_| false);
                    sums[slot] += sum;
                    counts[slot] += cnt;
                },
            )?;
            let means: Vec<Complex<T>> = sums
                .iter()
                .zip(counts.iter())
                .map(|(&s, &c)| {
                    if c == 0 {
                        nan_c
                    } else {
                        let d = T::from_f64_val(c as f64);
                        Complex::new(s.re / d, s.im / d)
                    }
                })
                .collect();
            let mut sq_sums = vec![T::ZERO; results];
            visit_permuted::<Complex<T>>(
                perm_a,
                n_kept,
                inner_rows,
                mask_rows,
                |slot, row, mask| {
                    let m = means[slot];
                    let mut acc = T::ZERO;
                    for (j, &z) in row.iter().enumerate() {
                        if mask.is_some_and(|mk| !bool::from(mk[j])) {
                            continue;
                        }
                        let dr = z.re - m.re;
                        let di = z.im - m.im;
                        acc = acc + dr * dr + di * di;
                    }
                    sq_sums[slot] = sq_sums[slot] + acc;
                },
            )?;
            let mut out = Vec::with_capacity(results);
            for (&sq, &c) in sq_sums.iter().zip(counts.iter()) {
                let denom = c as f64 - ddof;
                if c == 0 || denom <= 0.0 {
                    let var = sq / T::ZERO;
                    flags.insert(match var.isinf() {
                        true => FpFlags::DIVIDE,
                        false => FpFlags::INVALID,
                    });
                    out.push(var);
                } else {
                    let var = sq / T::from_f64_val(denom);
                    out.push(if what == Std { var.sqrt() } else { var });
                }
            }
            Ok((Array::from_vec(out, &[results])?, flags))
        }
        Norm => {
            let sq = fold_permuted_pairwise::<Complex<T>, T>(
                perm_a,
                results,
                n_kept,
                inner_rows,
                T::ZERO,
                |z| z.re * z.re + z.im * z.im,
                |a, b| a + b,
                mask_rows,
            )?;
            let out: Vec<T> = sq.into_iter().map(Float::sqrt).collect();
            Ok((Array::from_vec(out, &[results])?, flags))
        }
        Max | Min | Fmax | Fmin => {
            let start = initial.map(extract_complex::<T>).transpose()?;
            let mut out = vec![start.unwrap_or(zero_c); results];
            let mut counts = vec![0usize; results];
            visit_permuted::<Complex<T>>(
                perm_a,
                n_kept,
                inner_rows,
                mask_rows,
                |slot, row, mask| {
                    for (j, &z) in row.iter().enumerate() {
                        if mask.is_some_and(|m| !bool::from(m[j])) {
                            continue;
                        }
                        if counts[slot] == 0 && start.is_none() {
                            out[slot] = z;
                        } else {
                            out[slot] = complex_extreme(out[slot], z, what);
                        }
                        counts[slot] += 1;
                    }
                },
            )?;
            if start.is_none() && counts.contains(&0) {
                return Err(Error::Empty);
            }
            Ok((Array::from_vec(out, &[results])?, flags))
        }
        Any => {
            let init = initial.is_some_and(|s| s.to_bool());
            let mut out = vec![RawBool::from(init); results];
            if !init
                && results == 1
                && n_kept == 0
                && mask_rows.is_none()
                && let Some(s) = perm_a.as_slice::<Complex<T>>()
            {
                out[0] = RawBool::from(any_of(
                    s,
                    #[inline(always)]
                    |z| (z.re != T::ZERO) | (z.im != T::ZERO),
                ));
            } else if !init {
                visit_permuted::<Complex<T>>(
                    perm_a,
                    n_kept,
                    inner_rows,
                    mask_rows,
                    |slot, row, mask| {
                        if bool::from(out[slot]) {
                            return;
                        }
                        for (j, &z) in row.iter().enumerate() {
                            if mask.is_none_or(|m| bool::from(m[j]))
                                && (z.re != T::ZERO || z.im != T::ZERO)
                            {
                                out[slot] = RawBool(1);
                                break;
                            }
                        }
                    },
                )?;
            }
            Ok((Array::from_vec(out, &[results])?, flags))
        }
        All => {
            let init = initial.is_none_or(|s| s.to_bool());
            let mut out = vec![RawBool::from(init); results];
            if init
                && results == 1
                && n_kept == 0
                && mask_rows.is_none()
                && let Some(s) = perm_a.as_slice::<Complex<T>>()
            {
                out[0] = RawBool::from(!any_of(
                    s,
                    #[inline(always)]
                    |z| (z.re == T::ZERO) & (z.im == T::ZERO),
                ));
            } else if init {
                visit_permuted::<Complex<T>>(
                    perm_a,
                    n_kept,
                    inner_rows,
                    mask_rows,
                    |slot, row, mask| {
                        if !bool::from(out[slot]) {
                            return;
                        }
                        for (j, &z) in row.iter().enumerate() {
                            if mask.is_none_or(|m| bool::from(m[j]))
                                && z.re == T::ZERO
                                && z.im == T::ZERO
                            {
                                out[slot] = RawBool(0);
                                break;
                            }
                        }
                    },
                )?;
            }
            Ok((Array::from_vec(out, &[results])?, flags))
        }
        LogicalXor => {
            let init = initial.is_some_and(|s| s.to_bool());
            let out = fold_permuted::<Complex<T>, bool>(
                perm_a,
                results,
                n_kept,
                inner_rows,
                init,
                |z| z.re != T::ZERO || z.im != T::ZERO,
                |a, b| a ^ b,
                mask_rows,
            )?
            .into_iter()
            .map(RawBool::from)
            .collect();
            Ok((Array::from_vec(out, &[results])?, flags))
        }
        Argmax | Argmin => {
            let largest = what == Argmax;
            let mut out = vec![0usize; results];
            let mut best = vec![zero_c; results];
            let mut has = vec![false; results];
            visit_permuted::<Complex<T>>(
                perm_a,
                n_kept,
                inner_rows,
                mask_rows,
                |slot, row, mask| {
                    for (j, &z) in row.iter().enumerate() {
                        if mask.is_some_and(|m| !bool::from(m[j])) {
                            continue;
                        }
                        if !has[slot] {
                            best[slot] = z;
                            out[slot] = j;
                            has[slot] = true;
                            continue;
                        }
                        if best[slot].is_nan() {
                            continue;
                        }
                        let better = z.is_nan()
                            || if largest {
                                cmp_complex(&z, &best[slot]) == Ordering::Greater
                            } else {
                                cmp_complex(&z, &best[slot]) == Ordering::Less
                            };
                        if better {
                            best[slot] = z;
                            out[slot] = j;
                        }
                    }
                },
            )?;
            if has.contains(&false) {
                return Err(Error::Empty);
            }
            let pos: Array = if INTP == DType::I64 {
                Array::from_vec(out.into_iter().map(|i| i as i64).collect(), &[results])?
            } else {
                Array::from_vec(out.into_iter().map(|i| i as i32).collect(), &[results])?
            };
            Ok((pos, flags))
        }
        BitwiseAnd | BitwiseOr | BitwiseXor => unreachable!(),
    }
}

fn sum_row_complex<T: ComplexFloat>(
    row: &[Complex<T>],
    mask: Option<&[RawBool]>,
    skip: impl Fn(Complex<T>) -> bool,
) -> (Complex<T>, usize) {
    let mut acc = Complex::new(T::ZERO, T::ZERO);
    let mut cnt = 0usize;
    if let Some(m) = mask {
        for (j, &z) in row.iter().enumerate() {
            if bool::from(m[j]) && !skip(z) {
                acc += z;
                cnt += 1;
            }
        }
    } else {
        let mut buf = Vec::new();
        for &z in row {
            if !skip(z) {
                buf.push(z);
                cnt += 1;
            }
        }
        if !buf.is_empty() {
            acc = pairwise_fold(&buf, |a, b| a + b);
        }
    }
    (acc, cnt)
}

fn check_float_sum_flags(
    a: &Array,
    out_has_nan: bool,
    out_has_inf: bool,
    flags: &mut FpFlags,
) -> Result<()> {
    if !out_has_nan && !out_has_inf {
        return Ok(());
    }
    let mut in_has_nan = false;
    let mut in_has_pos_inf = false;
    let mut in_has_neg_inf = false;
    if let Some(t) = match a.dtype() {
        DType::F32 => Some(0u8),
        DType::F64 => Some(1u8),
        _ => None,
    } {
        if t == 0 {
            a.for_each_strided::<f32>(|x| {
                in_has_nan |= x.is_nan();
                in_has_pos_inf |= x == f32::INFINITY;
                in_has_neg_inf |= x == f32::NEG_INFINITY;
            })?;
        } else {
            a.for_each_strided::<f64>(|x| {
                in_has_nan |= x.is_nan();
                in_has_pos_inf |= x == f64::INFINITY;
                in_has_neg_inf |= x == f64::NEG_INFINITY;
            })?;
        }
    }
    if out_has_nan && !in_has_nan && in_has_pos_inf && in_has_neg_inf {
        flags.insert(FpFlags::INVALID);
    }
    if out_has_inf && !in_has_pos_inf && !in_has_neg_inf {
        flags.insert(FpFlags::OVER);
    }
    Ok(())
}

fn check_float_prod_flags(
    a: &Array,
    out_has_nan: bool,
    out_has_inf: bool,
    flags: &mut FpFlags,
) -> Result<()> {
    if !out_has_nan && !out_has_inf {
        return Ok(());
    }
    let mut in_has_nan = false;
    let mut in_has_inf = false;
    if a.dtype() == DType::F32 {
        a.for_each_strided::<f32>(|x| {
            in_has_nan |= x.is_nan();
            in_has_inf |= x.is_infinite();
        })?;
    } else if a.dtype() == DType::F64 {
        a.for_each_strided::<f64>(|x| {
            in_has_nan |= x.is_nan();
            in_has_inf |= x.is_infinite();
        })?;
    }
    if out_has_nan && !in_has_nan {
        flags.insert(FpFlags::INVALID);
    }
    if out_has_inf && !in_has_inf {
        flags.insert(FpFlags::OVER);
    }
    Ok(())
}

fn check_complex_flags<T: ComplexFloat>(
    a: &Array,
    out: &[Complex<T>],
    flags: &mut FpFlags,
) -> Result<()>
where
    Complex<T>: Item,
{
    let out_has_nan = out.iter().any(|z| z.is_nan());
    let out_has_inf = out.iter().any(|z| z.re.isinf() || z.im.isinf());
    if !out_has_nan && !out_has_inf {
        return Ok(());
    }
    let mut in_has_nan = false;
    let mut in_has_inf = false;
    a.for_each_strided::<Complex<T>>(|z| {
        in_has_nan |= z.is_nan();
        in_has_inf |= z.re.isinf() || z.im.isinf();
    })?;
    if out_has_nan && !in_has_nan {
        flags.insert(FpFlags::INVALID);
    }
    if out_has_inf && !in_has_inf {
        flags.insert(FpFlags::OVER);
    }
    Ok(())
}

fn extract_item<T: Item>(s: Scalar) -> Result<T> {
    let casted = s.cast_unsafe(T::DTYPE)?;
    let arr = Array::from_scalar(casted)?;
    Ok(arr.as_slice::<T>().expect("0-d slice")[0])
}

fn extract_complex<T: ComplexFloat>(s: Scalar) -> Result<Complex<T>> {
    let c = s.complex("initial=")?;
    Ok(Complex::new(T::from_f64_val(c.re), T::from_f64_val(c.im)))
}

/// `max`, `min`, `fmax` or `fmin` (as `op`) of contiguous data in one pass that vectorizes: the
/// whole array (`n_kept == 0`), its rows when the reduced axis is the last in memory, or its
/// columns when it is the first. `None` for other layouts.
fn fast_extreme<T: Reduce + Item>(
    perm_a: &Array,
    n_kept: usize,
    inner_rows: usize,
    results: usize,
    op: impl Fn(T, T) -> T + Copy + Sync,
    start: Option<T>,
) -> Option<Vec<T>> {
    if perm_a.is_empty() || (n_kept > 0 && inner_rows != 1) {
        return None;
    }
    let seed = |r: T| start.map_or(r, |s| op(s, r));
    if let Some(v) = perm_a.as_slice::<T>() {
        if results == 1 {
            return Some(vec![seed(extreme::fold(v, op))]);
        }
        let mut out = vec![T::default(); results];
        extreme::fold_each(v, &mut out, op);
        return Some(out.into_iter().map(seed).collect());
    }
    let m = lost_axis_first(perm_a, n_kept)?;
    let v = m.as_slice::<T>()?;
    let mut out = v[..results].to_vec();
    extreme::fold_rows(&v[results..], &mut out, op);
    Some(out.into_iter().map(seed).collect())
}

/// `argmax` (`largest`) or `argmin` of contiguous data, laid out as for [`fast_extreme`].
fn fast_arg<T: Reduce + Item>(
    perm_a: &Array,
    n_kept: usize,
    inner_rows: usize,
    results: usize,
    largest: bool,
) -> Option<Vec<usize>> {
    if perm_a.is_empty() || (n_kept > 0 && inner_rows != 1) {
        return None;
    }
    if let Some(v) = perm_a.as_slice::<T>() {
        if results == 1 {
            return Some(vec![extreme::arg(v, largest)]);
        }
        let mut at = vec![0; results];
        extreme::arg_each(v, &mut at, largest);
        return Some(at);
    }
    let m = lost_axis_first(perm_a, n_kept)?;
    let v = m.as_slice::<T>()?;
    let (mut best, mut at) = (vec![T::default(); results], vec![0; results]);
    extreme::arg_rows(v, &mut best, &mut at, largest);
    Some(at)
}

/// `perm_a`, whose one reduced axis is last, with that axis moved to the front: the array as laid
/// out in memory when that axis is its first.
fn lost_axis_first(perm_a: &Array, n_kept: usize) -> Option<Array> {
    if n_kept == 0 {
        return None;
    }
    let last = perm_a.ndim() - 1;
    let back: Vec<usize> = std::iter::once(last).chain(0..last).collect();
    perm_a.permute(&back).ok()
}

fn visit_permuted<T: Item>(
    perm_a: &Array,
    n_kept: usize,
    inner_rows: usize,
    mask_rows: Option<&[RawBool]>,
    mut f: impl FnMut(usize, &[T], Option<&[RawBool]>),
) -> Result<()> {
    if perm_a.is_empty() {
        return Ok(());
    }
    let last_ax = (perm_a.ndim() - 1) as isize;
    let row_len = perm_a.shape()[perm_a.ndim() - 1];
    let mut row_idx = 0usize;
    let denom = inner_rows.max(1);
    perm_a.for_each_row::<T>(last_ax, |_idx, row| {
        let slot = if n_kept == 0 { 0 } else { row_idx / denom };
        let mask_slice = mask_rows.map(|m| &m[row_idx * row_len..(row_idx + 1) * row_len]);
        f(slot, row, mask_slice);
        row_idx += 1;
    })
}

#[allow(clippy::too_many_arguments)]
fn fold_permuted<T: Item, R: Copy>(
    perm_a: &Array,
    results: usize,
    n_kept: usize,
    inner_rows: usize,
    start: R,
    load: impl Fn(T) -> R,
    op: impl Fn(R, R) -> R,
    mask_rows: Option<&[RawBool]>,
) -> Result<Vec<R>> {
    let mut out = vec![start; results];
    if mask_rows.is_none()
        && let Some(s) = perm_a.as_slice::<T>()
        && !s.is_empty()
    {
        // The elements of one result after those of another: folded where they lie.
        crate::kernels::walk::simd(
            #[inline(always)]
            || {
                for (acc, own) in out.iter_mut().zip(s.chunks_exact(s.len() / results)) {
                    *acc = own.iter().fold(*acc, |acc, &x| op(acc, load(x)));
                }
            },
        );
        return Ok(out);
    }
    if n_kept == 0 && mask_rows.is_none() {
        if results > 0 {
            let mut acc = start;
            perm_a.for_each_strided::<T>(|x| acc = op(acc, load(x)))?;
            out[0] = acc;
        }
        return Ok(out);
    }
    visit_permuted::<T>(perm_a, n_kept, inner_rows, mask_rows, |slot, row, mask| {
        let mut acc = out[slot];
        for (j, &x) in row.iter().enumerate() {
            if mask.is_some_and(|m| !bool::from(m[j])) {
                continue;
            }
            acc = op(acc, load(x));
        }
        out[slot] = acc;
    })?;
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn fold_permuted_pairwise<T: Item + 'static, R: Copy + Send + 'static>(
    perm_a: &Array,
    results: usize,
    n_kept: usize,
    inner_rows: usize,
    start: R,
    load: impl Fn(T) -> R + Sync,
    op: impl Fn(R, R) -> R + Sync,
    mask_rows: Option<&[RawBool]>,
) -> Result<Vec<R>> {
    let mut out = vec![start; results];
    if n_kept == 0 && mask_rows.is_none() {
        if results > 0
            && let Some(s) = perm_a.as_slice::<T>()
        {
            let whole = std::any::TypeId::of::<T>() == std::any::TypeId::of::<R>();
            out[0] = pairwise_slice(s, whole, start, load, op);
            return Ok(out);
        }
        if results > 0 {
            let mut acc = BufferedAcc::new(start);
            if perm_a.ndim() == 1 && perm_a.len() <= NUMPY_BUFFER {
                acc.buf.reserve(perm_a.len());
                perm_a.for_each_strided::<T>(|x| acc.buf.push(load(x)))?;
            } else {
                perm_a.for_each_strided::<T>(|x| acc.push(load(x), &op))?;
            }
            out[0] = acc.finish(&op);
        }
        return Ok(out);
    }
    if mask_rows.is_none()
        && let Some(s) = perm_a.as_slice::<T>()
        && !s.is_empty()
    {
        // Rows of contiguous elements, those of one result after another: summed where they lie,
        // on threads.
        let row = perm_a.shape()[perm_a.ndim() - 1];
        let each = inner_rows.max(1) * row;
        let grain = (crate::kernels::walk::GRAIN / each).max(1);
        crate::kernels::par::chunks(&mut out, 1, grain, true, |first, part| {
            for (i, acc) in part.iter_mut().enumerate() {
                let rows = &s[(first + i) * each..(first + i + 1) * each];
                for row in rows.chunks_exact(row) {
                    *acc = op(*acc, pairwise_tree(row, &load, &op));
                }
            }
        });
        return Ok(out);
    }
    let mut tmp = Vec::new();
    visit_permuted::<T>(perm_a, n_kept, inner_rows, mask_rows, |slot, row, mask| {
        tmp.clear();
        if let Some(m) = mask {
            for (j, &x) in row.iter().enumerate() {
                if bool::from(m[j]) {
                    tmp.push(load(x));
                }
            }
        } else {
            tmp.extend(row.iter().copied().map(&load));
        }
        if !tmp.is_empty() {
            let chunk = pairwise_fold(&tmp, &op);
            out[slot] = op(out[slot], chunk);
        }
    })?;
    Ok(out)
}

fn sum_and_counts<T: Reduce + Item>(
    perm_a: &Array,
    results: usize,
    n_kept: usize,
    inner_rows: usize,
    mask_rows: Option<&[RawBool]>,
    skip: Option<impl Fn(T) -> bool + Sync>,
) -> Result<(Vec<T::Mean>, Vec<usize>)>
where
    T::Mean: Default + Send,
{
    let mut sums = vec![T::Mean::default(); results];
    let mut counts = vec![0usize; results];
    if n_kept == 0 && mask_rows.is_none() {
        if results > 0
            && let Some(s) = perm_a.as_slice::<T>()
        {
            // NumPy's nan functions sum a copy with the skipped elements replaced by zero.
            let skipped = |x| skip.as_ref().is_some_and(|f| f(x));
            let whole = std::any::TypeId::of::<T>() == std::any::TypeId::of::<T::Mean>();
            let load = |x: T| {
                if skipped(x) {
                    T::Mean::default()
                } else {
                    x.cast()
                }
            };
            sums[0] = pairwise_slice(s, whole, T::Mean::default(), load, T::Mean::add);
            counts[0] = match &skip {
                Some(f) => s.iter().filter(|&&x| !f(x)).count(),
                None => s.len(),
            };
            return Ok((sums, counts));
        }
        if results > 0 {
            let skip = |x| skip.as_ref().is_some_and(|f| f(x));
            let mut acc = BufferedAcc::new(T::Mean::default());
            let mut cnt = 0usize;
            perm_a.for_each_strided::<T>(|x| {
                if !skip(x) {
                    acc.push(x.cast(), T::Mean::add);
                    cnt += 1;
                }
            })?;
            sums[0] = acc.finish(T::Mean::add);
            counts[0] = cnt;
        }
        return Ok((sums, counts));
    }
    let all = skip.is_none();
    let skip = |x| skip.as_ref().is_some_and(|f| f(x));
    let mut tmp = Vec::new();
    visit_permuted::<T>(perm_a, n_kept, inner_rows, mask_rows, |slot, row, mask| {
        if all && mask.is_none() && !row.is_empty() {
            let chunk = pairwise_tree(row, &|x: T| x.cast(), &T::Mean::add);
            sums[slot] = sums[slot].add(chunk);
            counts[slot] += row.len();
            return;
        }
        tmp.clear();
        for (j, &x) in row.iter().enumerate() {
            if mask.is_none_or(|m| bool::from(m[j])) && !skip(x) {
                tmp.push(x.cast());
                counts[slot] += 1;
            }
        }
        if !tmp.is_empty() {
            let chunk = pairwise_fold(&tmp, T::Mean::add);
            sums[slot] = sums[slot].add(chunk);
        }
    })?;
    Ok((sums, counts))
}

fn sum_sq_devs<T: Reduce + Item>(
    perm_a: &Array,
    means: &[T::Mean],
    results: usize,
    n_kept: usize,
    inner_rows: usize,
    mask_rows: Option<&[RawBool]>,
    skip: Option<impl Fn(T) -> bool + Sync>,
) -> Result<Vec<T::Mean>>
where
    T::Mean: Default + Send + Sync,
{
    let mut sq = vec![T::Mean::default(); results];
    if n_kept == 0
        && mask_rows.is_none()
        && results > 0
        && let Some(s) = perm_a.as_slice::<T>()
    {
        let m = means[0];
        let dev = |x: T| {
            if skip.as_ref().is_some_and(|f| f(x)) {
                return T::Mean::default();
            }
            let d = Cast::<T::Mean>::cast(x).subtract(m);
            d.multiply(d)
        };
        // NumPy sums an array of the deviations (zero where skipped), which needs no cast.
        sq[0] = pairwise_slice(s, true, T::Mean::default(), dev, T::Mean::add);
        return Ok(sq);
    }
    let skip = |x| skip.as_ref().is_some_and(|f| f(x));
    if n_kept == 0 && mask_rows.is_none() {
        if results > 0 {
            let m = means[0];
            let mut acc = BufferedAcc::new(T::Mean::default());
            perm_a.for_each_strided::<T>(|x| {
                if !skip(x) {
                    let d = Cast::<T::Mean>::cast(x).subtract(m);
                    acc.push(d.multiply(d), T::Mean::add);
                }
            })?;
            sq[0] = acc.finish(T::Mean::add);
        }
        return Ok(sq);
    }
    let mut tmp = Vec::new();
    visit_permuted::<T>(perm_a, n_kept, inner_rows, mask_rows, |slot, row, mask| {
        let m = means[slot];
        tmp.clear();
        for (j, &x) in row.iter().enumerate() {
            if mask.is_none_or(|mk| bool::from(mk[j])) && !skip(x) {
                let d = Cast::<T::Mean>::cast(x).subtract(m);
                tmp.push(d.multiply(d));
            }
        }
        if !tmp.is_empty() {
            let chunk = pairwise_fold(&tmp, T::Mean::add);
            sq[slot] = sq[slot].add(chunk);
        }
    })?;
    Ok(sq)
}

/// Cumulative sum along `axis` (or flattened array when `axis` is `None`).
pub fn cumsum(
    a: &Array,
    axis: Option<isize>,
    dtype: Option<DType>,
    out: Option<ArrayMut<'_>>,
) -> Result<Array> {
    let out = out.map(ArrayMut::get);
    cumulate_impl(a, axis, false, false, dtype, out, false)
}

/// Cumulative product along `axis` (or flattened array when `axis` is `None`).
pub fn cumprod(
    a: &Array,
    axis: Option<isize>,
    dtype: Option<DType>,
    out: Option<ArrayMut<'_>>,
) -> Result<Array> {
    let out = out.map(ArrayMut::get);
    cumulate_impl(a, axis, true, false, dtype, out, false)
}

/// `numpy.cumulative_sum` / `numpy.cumulative_prod` along `axis`, optionally prepending the
/// identity (`include_initial`).
pub fn cumulative(
    a: &Array,
    axis: isize,
    multiply: bool,
    include_initial: bool,
    dtype: Option<DType>,
    out: Option<ArrayMut<'_>>,
) -> Result<Array> {
    let out = out.map(ArrayMut::get);
    cumulate_impl(a, Some(axis), multiply, include_initial, dtype, out, false)
}

/// `numpy.nancumsum` / `numpy.nancumprod` along `axis` (or flattened array when `None`),
/// replacing NaNs with `0` (sum) or `1` (prod).
pub fn nan_cumulate(a: &Array, axis: Option<isize>, multiply: bool) -> Result<Array> {
    if a.dtype().is_time() {
        return nan_cumulate_with(a, axis, multiply, None, None);
    }
    cumulate_impl(a, axis, multiply, false, None, None, true)
}

/// [`nan_cumulate`] in `dtype`, into `out` if given.
pub fn nan_cumulate_with(
    a: &Array,
    axis: Option<isize>,
    multiply: bool,
    dtype: Option<DType>,
    out: Option<ArrayMut<'_>>,
) -> Result<Array> {
    let out = out.map(ArrayMut::get);
    // NaN is replaced before the cast: integers have none.
    let a = nan_replaced(&a.to_native()?, Scalar::I64(i64::from(multiply)))?;
    cumulate_impl(&a, axis, multiply, false, dtype, out, false)
}

/// `a` with `value` in place of every NaN.
fn nan_replaced(a: &Array, value: Scalar) -> Result<Array> {
    use crate::ufunc::{Arg, Ufunc, call};
    if let DType::Timedelta(unit) = a.dtype() {
        let nat = crate::datetime::isnat(a)?;
        return nat.where_select(Scalar::Timedelta(value.to_i64().unwrap_or(0), unit), a);
    }
    let quad = a.dtype() == DType::F128;
    if !quad && !a.dtype().is_float() && !a.dtype().is_complex() {
        return Ok(a.clone());
    }
    let isnan = call(Ufunc::Isnan, &[Arg::Array(a)], None)?.array;
    if quad {
        return isnan.where_select(value, a);
    }
    isnan.where_select(value.cast_unsafe(a.dtype())?, a)
}

fn cumulate_impl(
    a: &Array,
    axis: Option<isize>,
    multiply: bool,
    include_initial: bool,
    dtype: Option<DType>,
    out: Option<&Array>,
    skip_nan: bool,
) -> Result<Array> {
    if let Some(out) = out.filter(|o| !o.dtype().is_native()) {
        return through_native(out, |out| {
            let out = Some(out);
            cumulate_impl(a, axis, multiply, include_initial, dtype, out, skip_nan)
        });
    }
    if !a.dtype().is_native() {
        let a = a.to_native()?;
        return cumulate_impl(&a, axis, multiply, include_initial, dtype, out, skip_nan);
    }
    if a.dtype() != DType::F128 && float128_fn::wanted(a.dtype(), dtype, out) {
        let a = a.astype(DType::F128)?;
        return cumulate_impl(&a, axis, multiply, include_initial, dtype, out, skip_nan);
    }
    if a.dtype() == DType::F128 && (multiply || include_initial || skip_nan) {
        let (a, axis) = float128_fn::along(a, axis)?;
        let r = float128_fn::cumulate(&a, axis, multiply, include_initial, skip_nan)?;
        let r = r.astype(dtype.unwrap_or(DType::F128))?;
        return match out {
            None => Ok(r),
            Some(out) => {
                crate::manip::copyto(ArrayMut::alias(out), &r, Casting::SameKind, None)?;
                Ok(out.clone())
            }
        };
    }
    if !a.dtype().is_numeric() {
        if let (DType::VString(_), false, true, false) =
            (a.dtype(), multiply, include_initial, skip_nan)
        {
            let opts = ReduceOptions {
                dtype,
                ..Default::default()
            };
            let sums = crate::element::cumulate(a, axis, opts)?;
            let ax = resolve_axis(axis.unwrap_or(0), sums.ndim())?;
            let mut shape = sums.shape().to_vec();
            shape[ax] = 1;
            let none = Array::zeros(sums.dtype(), &shape, Order::C)?;
            let mode = crate::shape::JoinMode::Concatenate(Some(ax as isize));
            let out = out.map(ArrayMut::alias);
            return crate::shape::join_with(&[&none, &sums], mode, None, out, Casting::SameKind);
        }
        if multiply || include_initial || skip_nan {
            return Err(Error::NotYet {
                op: "this cumulative function",
                dtype: a.dtype(),
            });
        }
        let opts = ReduceOptions {
            dtype,
            out: out.map(ArrayMut::alias),
            ..Default::default()
        };
        return crate::element::cumulate(a, axis, opts);
    }
    crate::element::numbers_only("dtype=", [dtype])?;
    crate::element::numbers_only("out=", [out.map(Array::dtype)])?;
    let default_dt = if skip_nan {
        match a.dtype() {
            DType::F32 | DType::F64 | DType::C64 | DType::C128 => a.dtype(),
            _ if !a.dtype().is_complex() => sum_dtype(a.dtype())?,
            _ => return Err(Error::InvalidValue),
        }
    } else {
        sum_dtype(a.dtype())?
    };
    let target_dt = dtype.unwrap_or(default_dt);

    let (src, ax) = match axis {
        None => {
            // Only read, so an array already in this order needs no copy.
            let flat = match a.is_c_contiguous() {
                true => a.clone(),
                false => a.try_copy(Order::C)?,
            };
            let n = flat.len();
            let flat = flat.reshape(&[n]).ok_or(Error::InvalidValue)?;
            (flat, 0usize)
        }
        Some(ax) => (a.clone(), resolve_axis(ax, a.ndim())?),
    };

    let mut out_shape = src.shape().to_vec();
    if include_initial {
        out_shape[ax] += 1;
    }

    if let Some(o) = out {
        if o.shape() != out_shape.as_slice() {
            return Err(Error::ShapeMismatch);
        }
        if !o.is_writeable() {
            return Err(Error::ReadOnly);
        }
        if o.has_internal_overlap() || !o.dtype().is_numeric() {
            return Err(Error::InvalidValue);
        }
    }

    let cast_src = if src.dtype() == target_dt {
        src.clone()
    } else {
        src.astype(target_dt)?
    };
    let result = Array::alloc_k_order(target_dt, &out_shape, &[&cast_src])?;
    if result.is_empty() {
        if let Some(o) = out {
            assign(ArrayMut::alias(o), &result)?;
            return Ok(o.clone());
        }
        return Ok(result);
    }

    reporting_arithmetic("accumulate", || {
        if !include_initial {
            return run_cumulate_typed(&cast_src, &result, ax, multiply, skip_nan);
        }
        // Compute regular cumulative into `result` shifted by 1 along `ax`, and set index 0 to identity.
        let init_val = if multiply {
            Scalar::one(target_dt)?
        } else {
            Scalar::zero(target_dt)?
        };
        let first_slice = result.slice(ax, 0, 1, 1)?;
        fill_array_scalar(&first_slice, init_val)?;
        if src.shape()[ax] > 0 {
            let tail = result.slice(ax, 1, 1, src.shape()[ax])?;
            run_cumulate_typed(&cast_src, &tail, ax, multiply, skip_nan)?;
        }
        Ok(())
    })?;

    if let Some(o) = out {
        assign(ArrayMut::alias(o), &result)?;
        return Ok(o.clone());
    }
    Ok(result)
}

fn fill_array_scalar(arr: &Array, val: Scalar) -> Result<()> {
    let v = val.cast_unsafe(arr.dtype())?;
    macro_rules! go {
        ($t:ty, $val:expr) => {
            arr.update_each::<$t>(|slot| *slot = $val)
        };
    }
    match v {
        Scalar::Bool(b) => go!(RawBool, RawBool::from(b)),
        Scalar::I8(x) => go!(i8, x),
        Scalar::U8(x) => go!(u8, x),
        Scalar::I16(x) => go!(i16, x),
        Scalar::U16(x) => go!(u16, x),
        Scalar::I32(x) => go!(i32, x),
        Scalar::U32(x) => go!(u32, x),
        Scalar::I64(x) => go!(i64, x),
        Scalar::U64(x) => go!(u64, x),
        Scalar::F16(x) => go!(f16, x),
        Scalar::F32(x) => go!(f32, x),
        Scalar::F64(x) => go!(f64, x),
        Scalar::C64(x) => go!(Complex<f32>, x),
        Scalar::C128(x) => go!(Complex<f64>, x),
        Scalar::Datetime(..) | Scalar::Timedelta(..) => Err(Error::NotYet {
            op: "cumulative sums",
            dtype: arr.dtype(),
        }),
    }
}

/// `out[i] = op(out[i - 1], load(row[i]))`, from `load(row[0])`.
#[inline]
fn running<T: Copy>(row: &[T], out: &mut [T], load: impl Fn(T) -> T, op: impl Fn(T, T) -> T) {
    let (Some((&first, row)), Some((slot, out))) = (row.split_first(), out.split_first_mut())
    else {
        return;
    };
    let mut acc = load(first);
    *slot = acc;
    for (o, &x) in out.iter_mut().zip(row) {
        acc = op(acc, load(x));
        *o = acc;
    }
}

fn run_cumulate_typed(
    src: &Array,
    dst: &Array,
    axis: usize,
    multiply: bool,
    skip_nan: bool,
) -> Result<()> {
    macro_rules! run_prim {
        ($t:ty, $nan_check:expr, $zero:expr, $one:expr, $add:expr, $mul:expr) => {{
            // Each loop is compiled for its operation: a test of `multiply` for every element, and
            // the lanes gathered in a list first, took longer than the sums.
            let load = |v: $t| match skip_nan && $nan_check(v) {
                true if multiply => $one,
                true => $zero,
                false => v,
            };
            src.zip_lanes_into::<$t, $t, ()>(
                ArrayMut::alias(dst),
                axis,
                src.shape()[axis],
                || (),
                |(), row, out| match (multiply, skip_nan) {
                    (false, false) => running(row, out, |x| x, $add),
                    (true, false) => running(row, out, |x| x, $mul),
                    (false, true) => running(row, out, load, $add),
                    (true, true) => running(row, out, load, $mul),
                },
            )
        }};
    }
    match src.dtype() {
        DType::Bool => run_prim!(
            RawBool,
            |_| false,
            RawBool(0),
            RawBool(1),
            RawBool::add,
            RawBool::multiply
        ),
        DType::I8 => run_prim!(i8, |_| false, 0i8, 1i8, i8::wrapping_add, i8::wrapping_mul),
        // NumPy's float16 accumulate rounds every step.
        DType::F16 => run_prim!(
            f16,
            f16::is_nan,
            f16::from_bits(0),
            f16::from_bits(0x3c00),
            |a: f16, b: f16| f16::from_f32(a.to_f32() + b.to_f32()),
            |a: f16, b: f16| f16::from_f32(a.to_f32() * b.to_f32())
        ),
        DType::U8 => run_prim!(u8, |_| false, 0u8, 1u8, u8::wrapping_add, u8::wrapping_mul),
        DType::I16 => run_prim!(
            i16,
            |_| false,
            0i16,
            1i16,
            i16::wrapping_add,
            i16::wrapping_mul
        ),
        DType::U16 => run_prim!(
            u16,
            |_| false,
            0u16,
            1u16,
            u16::wrapping_add,
            u16::wrapping_mul
        ),
        DType::I32 => run_prim!(
            i32,
            |_| false,
            0i32,
            1i32,
            i32::wrapping_add,
            i32::wrapping_mul
        ),
        DType::U32 => run_prim!(
            u32,
            |_| false,
            0u32,
            1u32,
            u32::wrapping_add,
            u32::wrapping_mul
        ),
        DType::I64 => run_prim!(
            i64,
            |_| false,
            0i64,
            1i64,
            i64::wrapping_add,
            i64::wrapping_mul
        ),
        DType::U64 => run_prim!(
            u64,
            |_| false,
            0u64,
            1u64,
            u64::wrapping_add,
            u64::wrapping_mul
        ),
        DType::F32 => run_prim!(f32, f32::is_nan, 0.0f32, 1.0f32, |a, b| a + b, |a, b| a * b),
        DType::F64 => run_prim!(f64, f64::is_nan, 0.0f64, 1.0f64, |a, b| a + b, |a, b| a * b),
        DType::C64 => run_prim!(
            Complex<f32>,
            Complex::<f32>::is_nan,
            Complex::new(0.0f32, 0.0f32),
            Complex::new(1.0f32, 0.0f32),
            |a, b| a + b,
            |a, b| a * b
        ),
        DType::C128 => run_prim!(
            Complex<f64>,
            Complex::<f64>::is_nan,
            Complex::new(0.0f64, 0.0f64),
            Complex::new(1.0f64, 0.0f64),
            |a, b| a + b,
            |a, b| a * b
        ),
        d @ crate::dtype::not_numeric!() => Err(Error::NotYet {
            op: "cumulative sums",
            dtype: d,
        }),
    }
}

/// Weighted or unweighted average `(average, sum_of_weights)` over `axes` (all axes if `None`).
pub fn average(
    a: &Array,
    weights: Option<&Array>,
    axes: Option<&[isize]>,
    keepdims: bool,
) -> Result<(Array, Array)> {
    let quad = float128_fn::any(&[a]) || weights.is_some_and(|w| float128_fn::any(&[a, w]));
    if !quad {
        a.dtype().numeric("average")?;
    }
    let Some(w) = weights else {
        let ReductionPlan {
            left_shape, count, ..
        } = plan_reduction(a, axes, keepdims)?;
        let avg = reduce(a, Mean, axes, keepdims, 0)?;
        let w_dt = avg.dtype();
        let sow = if quad {
            Array::full(DType::F64, &left_shape, Scalar::F64(count as f64), Order::C)?
                .astype(w_dt)?
        } else {
            let w_scalar = Scalar::F64(count as f64).cast_unsafe(w_dt)?;
            Array::full(w_dt, &left_shape, w_scalar, Order::C)?
        };
        return Ok((avg, sow));
    };

    if !quad {
        w.dtype().numeric("average")?;
    }
    let ReductionPlan {
        lost,
        left_shape,
        left_strides,
        count,
    } = plan_reduction(a, axes, keepdims)?;
    if count == 0 {
        report(FpFlags::INVALID, "average")?;
        return Err(Error::Empty);
    }
    let ndim = a.ndim();
    let promoted = promote_types(a.dtype(), w.dtype())?;
    let dtype = match promoted {
        DType::F32 => DType::F32,
        DType::C64 => DType::C64,
        DType::C128 => DType::C128,
        _ => DType::F64,
    };

    // Align weights to `a.shape()`.
    let w_aligned = if w.shape() == a.shape() {
        w.clone()
    } else if w.ndim() == 1 {
        let lost_axes: Vec<usize> = (0..ndim).filter(|&i| lost[i]).collect();
        if lost_axes.len() != 1 || w.len() != a.shape()[lost_axes[0]] {
            return Err(Error::ShapeMismatch);
        }
        let ax = lost_axes[0];
        let mut w_shape = vec![1usize; ndim];
        w_shape[ax] = w.len();
        let mut w_strides = vec![0isize; ndim];
        w_strides[ax] = w.strides()[0];
        w.view(0, &w_shape, &w_strides)?.broadcast_to(a.shape())?
    } else {
        return Err(Error::ShapeMismatch);
    };

    if quad {
        return float128_fn::average(a, &w_aligned, axes, keepdims);
    }
    let x_cast = a.astype(dtype)?;
    let w_cast = w_aligned.astype(dtype)?;
    let prod =
        match dtype {
            DType::F32 => x_cast.map_binary::<f32, f32, f32>(&w_cast, |u, v| u * v)?,
            DType::F64 => x_cast.map_binary::<f64, f64, f64>(&w_cast, |u, v| u * v)?,
            DType::C64 => x_cast
                .map_binary::<Complex<f32>, Complex<f32>, Complex<f32>>(&w_cast, |u, v| u * v)?,
            DType::C128 => x_cast
                .map_binary::<Complex<f64>, Complex<f64>, Complex<f64>>(&w_cast, |u, v| u * v)?,
            _ => unreachable!(),
        };
    let num = reduce_with(
        &prod,
        Sum,
        axes,
        ReduceOptions {
            keepdims,
            ..Default::default()
        },
    )?;
    let den = reduce_with(
        &w_cast,
        Sum,
        axes,
        ReduceOptions {
            keepdims,
            ..Default::default()
        },
    )?;

    let zero_den = AtomicBool::new(false);
    let avg = match dtype {
        DType::F32 => num.map_binary::<f32, f32, f32>(&den, |n, d| {
            if d == 0.0 {
                zero_den.store(true, AtomicOrdering::Relaxed);
            }
            n / d
        })?,
        DType::F64 => num.map_binary::<f64, f64, f64>(&den, |n, d| {
            if d == 0.0 {
                zero_den.store(true, AtomicOrdering::Relaxed);
            }
            n / d
        })?,
        DType::C64 => {
            num.map_binary::<Complex<f32>, Complex<f32>, Complex<f32>>(&den, |n, d| {
                if d.re == 0.0 && d.im == 0.0 {
                    zero_den.store(true, AtomicOrdering::Relaxed);
                }
                n / d
            })?
        }
        DType::C128 => {
            num.map_binary::<Complex<f64>, Complex<f64>, Complex<f64>>(&den, |n, d| {
                if d.re == 0.0 && d.im == 0.0 {
                    zero_den.store(true, AtomicOrdering::Relaxed);
                }
                n / d
            })?
        }
        _ => unreachable!(),
    };
    if zero_den.into_inner() {
        report(FpFlags::DIVIDE, "average")?;
        return Err(Error::InvalidValue);
    }
    let _ = (left_shape, left_strides);
    Ok((avg, den))
}

/// NaN-skipping reduction (`nansum`, `nanprod`, `nanmin`, `nanmax`, `nanmean`, `nanvar`, `nanstd`)
/// and `ptp` over `axes` (all axes when `None`).
pub fn nan_reduce(
    a: &Array,
    what: NanOp,
    axes: Option<&[isize]>,
    keepdims: bool,
    ddof: impl Into<f64>,
) -> Result<Array> {
    let ddof = ddof.into();
    let dtype = a.dtype();
    if dtype.is_time() {
        return nan_reduce_time(a, what, axes, keepdims);
    }
    if dtype == DType::F128 {
        return float128_fn::nan_reduce(a, what, axes, keepdims, ddof);
    }
    dtype.numeric("nan functions")?;
    if dtype == DType::F16 {
        return match what {
            NanOp::Mean | NanOp::Var | NanOp::Std => nan_moment_f16(a, what, axes, keepdims, ddof),
            _ => narrow(nan_reduce(&widen(a)?, what, axes, keepdims, ddof)?),
        };
    }
    if what == NanOp::Ptp {
        if dtype == DType::Bool {
            return Err(Error::InvalidValue);
        }
        let hi = reduce(a, Max, axes, keepdims, 0)?;
        let lo = reduce(a, Min, axes, keepdims, 0)?;
        return ptp_subtract(&hi, &lo);
    }

    // Non-floating/non-complex types have no NaNs; delegate directly to `reduce`.
    if !dtype.is_float() && !dtype.is_complex() {
        let r_op = match what {
            NanOp::Sum => Sum,
            NanOp::Prod => Prod,
            NanOp::Min => Min,
            NanOp::Max => Max,
            NanOp::Mean => Mean,
            NanOp::Var => Var,
            NanOp::Std => Std,
            NanOp::Ptp => unreachable!(),
        };
        return reduce(a, r_op, axes, keepdims, ddof);
    }

    let ReductionPlan {
        lost,
        left_shape,
        left_strides,
        count,
    } = plan_reduction(a, axes, keepdims)?;
    let results: usize = left_shape.iter().product();
    let out_dtype = match what {
        NanOp::Var | NanOp::Std => real_of(dtype),
        _ => dtype,
    };

    if matches!(what, NanOp::Min | NanOp::Max) && count == 0 {
        return Err(Error::Empty);
    }

    if a.ndim() == 0 {
        let s = a.get_scalar(&[])?;
        let mut flags = FpFlags::NONE;
        let out_s = match what {
            NanOp::Sum => {
                if s.is_nan() {
                    Scalar::zero(out_dtype)?
                } else {
                    s
                }
            }
            NanOp::Prod => {
                if s.is_nan() {
                    Scalar::one(out_dtype)?
                } else {
                    s
                }
            }
            NanOp::Min | NanOp::Max => {
                if s.is_nan() {
                    flags.insert(FpFlags::INVALID);
                }
                s
            }
            NanOp::Mean => {
                if s.is_nan() {
                    flags.insert(FpFlags::INVALID);
                }
                s
            }
            NanOp::Var | NanOp::Std => {
                if s.is_nan() || ddof >= 1.0 {
                    flags.insert(FpFlags::INVALID);
                    Scalar::from_nan_of(out_dtype)?
                } else {
                    Scalar::zero(out_dtype)?
                }
            }
            NanOp::Ptp => unreachable!(),
        };
        report(flags, nan_op_name(what))?;
        return Array::from_scalar(out_s);
    }

    let (perm_a, n_kept, inner_rows) = permute_for_reduction(a, &lost)?;
    let (flat_res, flags) = match dtype {
        DType::F32 => run_nan_float::<f32>(&perm_a, what, results, n_kept, inner_rows, ddof)?,
        DType::F64 => run_nan_float::<f64>(&perm_a, what, results, n_kept, inner_rows, ddof)?,
        DType::C64 => run_nan_complex::<f32>(&perm_a, what, results, n_kept, inner_rows, ddof)?,
        DType::C128 => run_nan_complex::<f64>(&perm_a, what, results, n_kept, inner_rows, ddof)?,
        _ => unreachable!(),
    };
    report(flags, nan_op_name(what))?;

    let shaped = flat_res.reshape(&left_shape).ok_or(Error::InvalidValue)?;
    let k_out = alloc_reduced_k_order(out_dtype, &left_shape, &left_strides, false)?;
    if k_out.is_c_contiguous() {
        return Ok(shaped);
    }
    assign(ArrayMut::alias(&k_out), &shaped)?;
    Ok(k_out)
}

/// `nanmean` of times: the sum of those that are not NaT by their number, and NaT where there is none.
fn nan_mean_time(a: &Array, axes: Option<&[isize]>, opts: ReduceOptions<'_>) -> Result<Array> {
    use crate::ufunc::{Arg, Ufunc, call};
    let a = &crate::datetime::in_unit_of(a, opts.out())?;
    let nat = crate::datetime::isnat(a)?;
    let given = call(Ufunc::LogicalNot, &[Arg::Array(&nat)], None)?.array;
    let part = |x: &Array| {
        let opts = ReduceOptions {
            keepdims: opts.keepdims,
            where_: opts.where_,
            ..Default::default()
        };
        reduce_with(x, Sum, axes, opts)
    };
    let (sum, count) = (
        part(&nan_replaced(a, Scalar::I64(0))?)?,
        part(&given.astype(DType::I64)?)?,
    );
    let mut empty = false;
    count.for_each_scalar(|_, n| empty |= n.to_i64() == Some(0))?;
    // The empty ones are 0 / 1 first, so that nothing is divided by 0.
    let none = call(Ufunc::LogicalNot, &[Arg::Array(&count)], None)?.array;
    let count = none.where_select(Scalar::I64(1), &count)?;
    let mean = call(Ufunc::Divide, &[Arg::Array(&sum), Arg::Array(&count)], None)?.array;
    if !empty {
        return Ok(mean);
    }
    report(FpFlags::INVALID, nan_op_name(NanOp::Mean))?;
    none.where_select(Scalar::from_nan_of(mean.dtype())?, &mean)
}

/// [`nan_reduce`] of times, without their NaT.
fn nan_reduce_time(
    a: &Array,
    what: NanOp,
    axes: Option<&[isize]>,
    keepdims: bool,
) -> Result<Array> {
    use crate::ufunc::Ufunc;
    let op = match what {
        NanOp::Sum => return reduce(&nan_replaced(a, Scalar::I64(0))?, Sum, axes, keepdims, 0),
        NanOp::Mean => {
            let opts = ReduceOptions {
                keepdims,
                ..Default::default()
            };
            return nan_mean_time(a, axes, opts);
        }
        NanOp::Min => Ufunc::Fmin,
        NanOp::Max => Ufunc::Fmax,
        NanOp::Ptp => {
            let hi = reduce(a, Max, axes, keepdims, 0)?;
            let lo = reduce(a, Min, axes, keepdims, 0)?;
            return ptp_subtract(&hi, &lo);
        }
        _ => {
            a.dtype().numeric("nan functions")?;
            return Err(Error::InvalidValue);
        }
    };
    let opts = ReduceOptions {
        keepdims,
        ..Default::default()
    };
    let r = op.reduce(a, axes, opts.dup())?;
    let mut all_nat = false;
    r.for_each_scalar(|_, s| all_nat |= s.is_nan())?;
    if all_nat {
        report(FpFlags::INVALID, nan_op_name(what))?;
    }
    Ok(r)
}

/// [`nan_reduce`] with all options of a reduction. `ptp` takes only `out` and `keepdims`, and only
/// `Sum`, `Prod`, `Min` and `Max` take `initial`.
///
/// ```
/// use numers::reduce::{NanOp, ReduceOptions, nan_reduce_with};
/// use numers::{Array, DType, RawBool, Scalar};
///
/// let a = Array::from_vec(vec![1.0f64, f64::NAN, 3.0, 8.0], &[4])?;
/// let mask = Array::from_vec([true, true, true, false].map(RawBool::from).to_vec(), &[4])?;
/// let opts = ReduceOptions { where_: Some(&mask), dtype: Some(DType::F32), ..Default::default() };
/// let mean = nan_reduce_with(&a, NanOp::Mean, None, opts)?;
/// assert_eq!(mean.get_scalar(&[])?, Scalar::F32(2.0));
/// # Ok::<(), numers::Error>(())
/// ```
pub fn nan_reduce_with(
    a: &Array,
    what: NanOp,
    axes: Option<&[isize]>,
    opts: ReduceOptions<'_>,
) -> Result<Array> {
    let run = || nan_reduce_opts(a, what, axes, opts);
    match what {
        // The others compare with NaN, and report nothing but their empty slices.
        NanOp::Min | NanOp::Max | NanOp::Ptp => run(),
        _ => reporting_arithmetic(what.ufunc_name(), run),
    }
}

/// [`reduce_with`] with a `float128` as `initial`, which no [`Scalar`] is; that of `opts` is not
/// used.
pub fn reduce_from(
    a: &Array,
    what: Reduction,
    axes: Option<&[isize]>,
    opts: ReduceOptions<'_>,
    initial: crate::f128,
) -> Result<Array> {
    let a = a.to_native()?;
    if a.dtype() == DType::F128 || float128_fn::wanted(a.dtype(), opts.dtype, opts.out()) {
        let a = a.astype(DType::F128)?;
        return crate::float128::reduce_from(&a, what, axes, opts, Some(initial));
    }
    let initial = Some(Scalar::F64(initial.to_f64()));
    reduce_with(
        &a,
        what,
        axes,
        ReduceOptions {
            initial,
            ..opts.dup()
        },
    )
}

fn nan_reduce_opts(
    a: &Array,
    what: NanOp,
    axes: Option<&[isize]>,
    opts: ReduceOptions<'_>,
) -> Result<Array> {
    use crate::ufunc::Ufunc;
    let d = a.dtype();
    let plain = opts.dtype.is_none() && opts.initial.is_none() && opts.where_.is_none();
    let plain = plain && !(d.is_time() && what == NanOp::Mean); // it looks at the unit of `out`
    if d.is_numeric() && float128_fn::wanted(d, opts.dtype, opts.out()) {
        return nan_reduce_opts(&a.astype(DType::F128)?, what, axes, opts);
    }
    let has_nan = d.is_float() || d.is_complex() || d == DType::F128;
    let inexact = |d: DType| d.is_float() || d.is_complex() || d == DType::F128;
    if matches!(what, NanOp::Mean | NanOp::Var | NanOp::Std)
        && has_nan
        && opts.out().is_some_and(|o| !inexact(o.dtype()))
    {
        return Err(Error::Type(
            "If a is inexact, then out must be inexact".into(),
        ));
    }
    let r = match what {
        _ if plain => nan_reduce(a, what, axes, opts.keepdims, opts.ddof)?,
        NanOp::Ptp => return Err(Error::InvalidValue),
        NanOp::Sum => return reduce_with(&nan_replaced(a, Scalar::I64(0))?, Sum, axes, opts.dup()),
        NanOp::Prod => {
            return reduce_with(&nan_replaced(a, Scalar::I64(1))?, Prod, axes, opts.dup());
        }
        NanOp::Min | NanOp::Max => {
            let op = if what == NanOp::Min {
                Ufunc::Fmin
            } else {
                Ufunc::Fmax
            };
            let r = op.reduce(a, axes, opts.dup())?;
            let mut all_nan = false;
            let near = match r.dtype() {
                DType::F128 => r.astype(DType::F64)?,
                _ => r.clone(),
            };
            near.for_each_scalar(|_, s| all_nan |= s.is_nan())?;
            if all_nan {
                report(FpFlags::INVALID, nan_op_name(what))?;
            }
            return Ok(r);
        }
        _ if opts.initial.is_some() => return Err(Error::InvalidValue),
        NanOp::Mean if d.is_time() => nan_mean_time(a, axes, opts.dup())?,
        NanOp::Mean if !has_nan => return reduce_with(a, Mean, axes, opts.dup()),
        NanOp::Var if !has_nan => return reduce_with(a, Var, axes, opts.dup()),
        NanOp::Std if !has_nan => return reduce_with(a, Std, axes, opts.dup()),
        NanOp::Mean | NanOp::Var | NanOp::Std => {
            // Excluded elements are skipped as NaN.
            let mut x = a.clone();
            if let Some(m) = opts.where_ {
                let m = prepare_where_mask(m, a.shape())?;
                x = m.where_select(a, Scalar::from_nan_of(a.dtype())?)?;
            }
            if let Some(d) = opts.dtype {
                if !d.is_float() && !d.is_complex() && d != DType::F128 {
                    return Err(Error::UnsupportedDType {
                        op: nan_op_name(what),
                        dtype: d,
                    });
                }
                x = x.astype(d)?;
            }
            let r = nan_reduce(&x, what, axes, opts.keepdims, opts.ddof)?;
            match opts.dtype {
                Some(d) => r.astype(d)?, // NumPy's variance in a complex dtype is complex too.
                None => r,
            }
        }
    };
    let Some(out) = opts.out() else {
        return Ok(r);
    };
    assign(ArrayMut::alias(out), &r)?;
    Ok(out.clone())
}

/// `var`, or with `root` its square root `std`, about a `mean` that is given (NumPy's `mean=`): the
/// squared distances to it, summed and divided by the count less `ddof`. With `skip_nan` (`nanvar`)
/// the NaNs of `a` add nothing and are not counted, the distances are rounded to the dtype of `a`,
/// and a result without degrees of freedom is NaN. Also says whether there is such a result.
///
/// ```
/// use numers::reduce::{ReduceOptions, var_about};
/// use numers::Array;
///
/// let a = Array::from_vec(vec![1.0, f64::NAN, 3.0], &[3])?;
/// let mean = Array::from_vec(vec![1.0], &[])?;
/// let (var, bad) = var_about(&a, &mean, None, ReduceOptions::default(), false, true)?;
/// assert_eq!((var.to_vec::<f64>(), bad), (Some(vec![2.0]), false));
/// # Ok::<(), numers::Error>(())
/// ```
pub fn var_about(
    a: &Array,
    mean: &Array,
    axes: Option<&[isize]>,
    opts: ReduceOptions<'_>,
    root: bool,
    skip_nan: bool,
) -> Result<(Array, bool)> {
    use crate::ufunc::{Arg, Ufunc, call};
    if !float128_fn::any(&[a, mean]) {
        a.dtype().numeric("var")?;
        mean.dtype().numeric("var")?;
    }
    let inexact = |d: DType| d.is_float() || d.is_complex() || d == DType::F128;
    let skip_nan = skip_nan && inexact(a.dtype());
    if skip_nan && opts.dtype.is_some_and(|d| !inexact(d)) {
        return Err(Error::Type(
            "If a is inexact, then dtype must be inexact".into(),
        ));
    }
    if skip_nan && opts.out().is_some_and(|o| !inexact(o.dtype())) {
        return Err(Error::Type(
            "If a is inexact, then out must be inexact".into(),
        ));
    }
    let binary = |op, x: &Array, y: Arg| Ok::<_, Error>(call(op, &[Arg::Array(x), y], None)?.array);
    let mut x = binary(Ufunc::Subtract, a, Arg::Array(mean))?;
    if x.shape() != a.shape() {
        return Err(Error::ShapeMismatch);
    }
    if skip_nan {
        x = x.astype(a.dtype())?;
    }
    let squares = if x.dtype().is_complex() {
        let conjugate = call(Ufunc::Conjugate, &[Arg::Array(&x)], None)?.array;
        binary(Ufunc::Multiply, &x, Arg::Array(&conjugate))?.astype(real_of(x.dtype()))?
    } else {
        binary(Ufunc::Multiply, &x, Arg::Array(&x))?
    };
    let mut keep = opts
        .where_
        .map(|m| prepare_where_mask(m, a.shape()))
        .transpose()?;
    if skip_nan {
        // NaN is what does not equal itself.
        let numbers = binary(Ufunc::Equal, a, Arg::Array(a))?;
        keep = Some(match keep {
            Some(m) => binary(Ufunc::LogicalAnd, &m, Arg::Array(&numbers))?,
            None => numbers,
        });
    }
    let kept = ReduceOptions {
        keepdims: opts.keepdims,
        where_: keep.as_ref(),
        ..Default::default()
    };
    // NumPy adds up integers and booleans in float64.
    let total = reduce_with(
        &squares,
        Sum,
        axes,
        ReduceOptions {
            dtype: opts.dtype.or((!inexact(a.dtype())).then_some(DType::F64)),
            ..kept.dup()
        },
    )?;
    let count = count_included(a, axes, kept)?;
    let dof = binary(Ufunc::Subtract, &count, Arg::Float(opts.ddof))?;
    let none_left = binary(Ufunc::LessEqual, &dof, Arg::Int(0))?;
    let bad = none_left
        .to_vec::<RawBool>()
        .is_some_and(|b| b.contains(&RawBool::from(true)));
    let dof = none_left.where_select(Scalar::F64(0.0), &dof)?;
    let quiet = crate::ErrState {
        divide: crate::ErrAction::Ignore,
        invalid: crate::ErrAction::Ignore,
        ..crate::get_err()
    };
    let mut r = crate::with_errstate(quiet, || binary(Ufunc::Divide, &total, Arg::Array(&dof)))?
        .astype(total.dtype())?;
    if bad && skip_nan {
        r = none_left.where_select(Scalar::from_nan_of(r.dtype())?, &r)?;
    }
    if root {
        r = call(Ufunc::Sqrt, &[Arg::Array(&r)], None)?.array;
    }
    let Some(out) = opts.out() else {
        return Ok((r, bad));
    };
    assign(ArrayMut::alias(out), &r)?;
    Ok((out.clone(), bad))
}

/// `nanmean`, `nanvar` and `nanstd` of float16, rounding after the same steps as NumPy.
fn nan_moment_f16(
    a: &Array,
    what: NanOp,
    axes: Option<&[isize]>,
    keepdims: bool,
    ddof: f64,
) -> Result<Array> {
    use crate::ufunc::{Arg, Ufunc, call};
    let name = nan_op_name(what);
    let binary = |op, x: &Array, y: Arg| Ok(call(op, &[Arg::Array(x), y], None)?.array);
    let included = binary(Ufunc::Equal, a, Arg::Array(a))?;
    let keep = ReduceOptions {
        keepdims: true,
        ..Default::default()
    };
    let shape = plan_reduction(a, axes, keepdims)?.left_shape;
    let mut count = count_included(
        a,
        axes,
        ReduceOptions {
            where_: Some(&included),
            ..keep.dup()
        },
    )?;
    let x = nan_replaced(a, Scalar::I64(0))?;
    // Division by a count of 0 is reported once, as an invalid value.
    let quiet = crate::ErrState {
        divide: crate::ErrAction::Ignore,
        invalid: crate::ErrAction::Ignore,
        ..crate::get_err()
    };
    let divide = |x: &Array, n: &Array| crate::with_errstate(quiet, || divide_f16(x, n));
    let mut r = divide(&reduce_with(&x, Sum, axes, keep.dup())?, &count)?;
    if what != NanOp::Mean {
        let dev = binary(Ufunc::Subtract, &x, Arg::Array(&r))?;
        let dev = included.where_select(&dev, Scalar::zero(DType::F16)?)?;
        let sq = binary(Ufunc::Multiply, &dev, Arg::Array(&dev))?;
        count = binary(Ufunc::Subtract, &count, Arg::Float(ddof))?;
        r = divide(&reduce_with(&sq, Sum, axes, keep.dup())?, &count)?;
    }
    let bad = binary(Ufunc::LessEqual, &count, Arg::Int(0))?;
    if bad
        .to_vec::<RawBool>()
        .is_some_and(|b| b.contains(&RawBool::from(true)))
    {
        report(FpFlags::INVALID, name)?;
        r = bad.where_select(Scalar::from_nan_of(DType::F16)?, &r)?;
    }
    if what == NanOp::Std {
        r = call(Ufunc::Sqrt, &[Arg::Array(&r)], None)?.array;
    }
    r.try_copy(Order::C)?
        .reshape(&shape)
        .ok_or(Error::InvalidValue)
}

fn nan_op_name(what: NanOp) -> &'static str {
    match what {
        NanOp::Sum => "nansum",
        NanOp::Prod => "nanprod",
        NanOp::Min => "nanmin",
        NanOp::Max => "nanmax",
        NanOp::Mean => "nanmean",
        NanOp::Var => "nanvar",
        NanOp::Std => "nanstd",
        NanOp::Ptp => "ptp",
    }
}

fn ptp_subtract(hi: &Array, lo: &Array) -> Result<Array> {
    let mut flags = FpFlags::NONE;
    let res = match hi.dtype() {
        DType::I8 => hi.map_binary::<i8, i8, i8>(lo, i8::wrapping_sub)?,
        DType::U8 => hi.map_binary::<u8, u8, u8>(lo, u8::wrapping_sub)?,
        DType::I16 => hi.map_binary::<i16, i16, i16>(lo, i16::wrapping_sub)?,
        DType::U16 => hi.map_binary::<u16, u16, u16>(lo, u16::wrapping_sub)?,
        DType::I32 => hi.map_binary::<i32, i32, i32>(lo, i32::wrapping_sub)?,
        DType::U32 => hi.map_binary::<u32, u32, u32>(lo, u32::wrapping_sub)?,
        DType::I64 => hi.map_binary::<i64, i64, i64>(lo, i64::wrapping_sub)?,
        DType::U64 => hi.map_binary::<u64, u64, u64>(lo, u64::wrapping_sub)?,
        DType::F32 => hi.map_binary::<f32, f32, f32>(lo, |h, l| h - l)?,
        DType::F64 => hi.map_binary::<f64, f64, f64>(lo, |h, l| h - l)?,
        DType::C64 => {
            hi.map_binary::<Complex<f32>, Complex<f32>, Complex<f32>>(lo, |h, l| h - l)?
        }
        DType::C128 => {
            hi.map_binary::<Complex<f64>, Complex<f64>, Complex<f64>>(lo, |h, l| h - l)?
        }
        _ => return Err(Error::InvalidValue),
    };
    if hi.dtype() == DType::F32 {
        check_ptp_float_flags::<f32>(hi, lo, &res, &mut flags)?;
    } else if hi.dtype() == DType::F64 {
        check_ptp_float_flags::<f64>(hi, lo, &res, &mut flags)?;
    }
    report(flags, "ptp")?;
    Ok(res)
}

fn check_ptp_float_flags<T: Float + Item>(
    hi: &Array,
    lo: &Array,
    res: &Array,
    flags: &mut FpFlags,
) -> Result<()> {
    let mut hs = Vec::new();
    let mut ls = Vec::new();
    let mut rs = Vec::new();
    hi.for_each_strided::<T>(|v| hs.push(v))?;
    lo.for_each_strided::<T>(|v| ls.push(v))?;
    res.for_each_strided::<T>(|v| rs.push(v))?;
    for ((&h, &l), &r) in hs.iter().zip(ls.iter()).zip(rs.iter()) {
        if !h.isnan() && !l.isnan() {
            if r.isnan() {
                flags.insert(FpFlags::INVALID);
            } else if r.isinf() && h.isfinite() && l.isfinite() {
                flags.insert(FpFlags::OVER);
            }
        }
    }
    Ok(())
}

fn run_nan_float<T: Float + Reduce + Item>(
    perm_a: &Array,
    what: NanOp,
    results: usize,
    n_kept: usize,
    inner_rows: usize,
    ddof: f64,
) -> Result<(Array, FpFlags)>
where
    T::Mean: Item + Default,
{
    let mut flags = FpFlags::NONE;
    let zero = T::from_f64(0.0);
    let one = T::from_f64(1.0);
    let nan_t = T::from_f64(f64::NAN);

    match what {
        NanOp::Sum => {
            let out = fold_permuted_pairwise::<T, T>(
                perm_a,
                results,
                n_kept,
                inner_rows,
                zero,
                |x| if x.isnan() { zero } else { x },
                T::add,
                None,
            )?;
            Ok((Array::from_vec(out, &[results])?, flags))
        }
        NanOp::Prod => {
            let out = fold_permuted::<T, T>(
                perm_a,
                results,
                n_kept,
                inner_rows,
                one,
                |x| if x.isnan() { one } else { x },
                T::multiply,
                None,
            )?;
            Ok((Array::from_vec(out, &[results])?, flags))
        }
        NanOp::Min | NanOp::Max => {
            let op = if what == NanOp::Max { T::fmax } else { T::fmin };
            // `op` is a pointer here: give the fast path the functions themselves to inline.
            let fast = if what == NanOp::Max {
                fast_extreme(perm_a, n_kept, inner_rows, results, T::fmax, None)
            } else {
                fast_extreme(perm_a, n_kept, inner_rows, results, T::fmin, None)
            };
            let out = match fast {
                Some(out) => out,
                None => fold_permuted::<T, T>(
                    perm_a,
                    results,
                    n_kept,
                    inner_rows,
                    nan_t,
                    |x| x,
                    op,
                    None,
                )?,
            };
            if out.iter().any(|x| x.isnan()) {
                flags.insert(FpFlags::INVALID);
            }
            Ok((Array::from_vec(out, &[results])?, flags))
        }
        NanOp::Mean => {
            let (sums, counts) = sum_and_counts::<T>(
                perm_a,
                results,
                n_kept,
                inner_rows,
                None,
                Some(|x: T| x.isnan()),
            )?;
            let mut out = Vec::with_capacity(results);
            for (&s, &c) in sums.iter().zip(counts.iter()) {
                if c == 0 {
                    flags.insert(FpFlags::INVALID);
                    out.push(T::Mean::from_f64(f64::NAN));
                } else {
                    out.push(T::average(s, c as f64));
                }
            }
            Ok((Array::from_vec(out, &[results])?, flags))
        }
        NanOp::Var | NanOp::Std => {
            let (sums, counts) = sum_and_counts::<T>(
                perm_a,
                results,
                n_kept,
                inner_rows,
                None,
                Some(|x: T| x.isnan()),
            )?;
            let means: Vec<T::Mean> = sums
                .iter()
                .zip(counts.iter())
                .map(|(&s, &c)| {
                    if c == 0 {
                        T::Mean::from_f64(f64::NAN)
                    } else {
                        T::average(s, c as f64)
                    }
                })
                .collect();
            let sq_sums = sum_sq_devs::<T>(
                perm_a,
                &means,
                results,
                n_kept,
                inner_rows,
                None,
                Some(|x: T| x.isnan()),
            )?;
            let mut out = Vec::with_capacity(results);
            for (&sq, &c) in sq_sums.iter().zip(counts.iter()) {
                let denom = c as f64 - ddof;
                if c == 0 || denom <= 0.0 {
                    flags.insert(FpFlags::INVALID);
                    out.push(T::Mean::from_f64(f64::NAN));
                } else {
                    let var = T::average(sq, denom);
                    out.push(if what == NanOp::Std { var.sqrt() } else { var });
                }
            }
            Ok((Array::from_vec(out, &[results])?, flags))
        }
        NanOp::Ptp => unreachable!(),
    }
}

fn run_nan_complex<T: ComplexFloat + Item + Default>(
    perm_a: &Array,
    what: NanOp,
    results: usize,
    n_kept: usize,
    inner_rows: usize,
    ddof: f64,
) -> Result<(Array, FpFlags)>
where
    Complex<T>: Item,
{
    let mut flags = FpFlags::NONE;
    let zero_c = Complex::new(T::ZERO, T::ZERO);
    let one_c = Complex::new(T::ONE, T::ZERO);
    let nan_c = Complex::new(T::from_f64_val(f64::NAN), T::from_f64_val(f64::NAN));
    let nan_r = T::from_f64_val(f64::NAN);

    match what {
        NanOp::Sum => {
            let out = fold_permuted_pairwise::<Complex<T>, Complex<T>>(
                perm_a,
                results,
                n_kept,
                inner_rows,
                zero_c,
                |z| if z.is_nan() { zero_c } else { z },
                |a, b| a + b,
                None,
            )?;
            Ok((Array::from_vec(out, &[results])?, flags))
        }
        NanOp::Prod => {
            let out = fold_permuted::<Complex<T>, Complex<T>>(
                perm_a,
                results,
                n_kept,
                inner_rows,
                one_c,
                |z| if z.is_nan() { one_c } else { z },
                |a, b| a * b,
                None,
            )?;
            Ok((Array::from_vec(out, &[results])?, flags))
        }
        NanOp::Min | NanOp::Max => {
            let r_what = if what == NanOp::Max { Fmax } else { Fmin };
            let out = fold_permuted::<Complex<T>, Complex<T>>(
                perm_a,
                results,
                n_kept,
                inner_rows,
                nan_c,
                |z| z,
                |a, b| complex_extreme(a, b, r_what),
                None,
            )?;
            if out.iter().any(|z| z.is_nan()) {
                flags.insert(FpFlags::INVALID);
            }
            Ok((Array::from_vec(out, &[results])?, flags))
        }
        NanOp::Mean => {
            let mut sums = vec![zero_c; results];
            let mut counts = vec![0usize; results];
            visit_permuted::<Complex<T>>(perm_a, n_kept, inner_rows, None, |slot, row, _| {
                let (s, c) = sum_row_complex(row, None, |z| z.is_nan());
                sums[slot] += s;
                counts[slot] += c;
            })?;
            let mut out = Vec::with_capacity(results);
            for (&s, &c) in sums.iter().zip(counts.iter()) {
                if c == 0 {
                    flags.insert(FpFlags::INVALID);
                    out.push(nan_c);
                } else {
                    let d = T::from_f64_val(c as f64);
                    out.push(Complex::new(s.re / d, s.im / d));
                }
            }
            Ok((Array::from_vec(out, &[results])?, flags))
        }
        NanOp::Var | NanOp::Std => {
            let mut sums = vec![zero_c; results];
            let mut counts = vec![0usize; results];
            visit_permuted::<Complex<T>>(perm_a, n_kept, inner_rows, None, |slot, row, _| {
                let (s, c) = sum_row_complex(row, None, |z| z.is_nan());
                sums[slot] += s;
                counts[slot] += c;
            })?;
            let means: Vec<Complex<T>> = sums
                .iter()
                .zip(counts.iter())
                .map(|(&s, &c)| {
                    if c == 0 {
                        nan_c
                    } else {
                        let d = T::from_f64_val(c as f64);
                        Complex::new(s.re / d, s.im / d)
                    }
                })
                .collect();
            let mut sq_sums = vec![T::ZERO; results];
            visit_permuted::<Complex<T>>(perm_a, n_kept, inner_rows, None, |slot, row, _| {
                let m = means[slot];
                let mut acc = T::ZERO;
                for &z in row {
                    if !z.is_nan() {
                        let dr = z.re - m.re;
                        let di = z.im - m.im;
                        acc = acc + dr * dr + di * di;
                    }
                }
                sq_sums[slot] = sq_sums[slot] + acc;
            })?;
            let mut out = Vec::with_capacity(results);
            for (&sq, &c) in sq_sums.iter().zip(counts.iter()) {
                let denom = c as f64 - ddof;
                if c == 0 || denom <= 0.0 {
                    flags.insert(FpFlags::INVALID);
                    out.push(nan_r);
                } else {
                    let var = sq / T::from_f64_val(denom);
                    out.push(if what == NanOp::Std { var.sqrt() } else { var });
                }
            }
            Ok((Array::from_vec(out, &[results])?, flags))
        }
        NanOp::Ptp => unreachable!(),
    }
}

/// `numpy.nanargmin` (`largest == false`) or `numpy.nanargmax` (`largest == true`) along `axis`,
/// or over the flattened array when `axis` is `None`. Returns [`Error::Empty`] on empty axes or
/// all-NaN slices.
pub fn nan_arg(a: &Array, axis: Option<isize>, keepdims: bool, largest: bool) -> Result<Array> {
    if a.dtype() == DType::F128 {
        return float128_fn::nan_arg(a, axis, keepdims, largest);
    }
    if !a.dtype().is_time() {
        a.dtype().numeric("nanargmax and nanargmin")?;
    }
    let orig_ndim = a.ndim();
    let (src, ax) = match axis {
        None => {
            let flat = a.try_copy(Order::C)?;
            let n = flat.len();
            if n == 0 {
                return Err(Error::Empty);
            }
            (flat.reshape(&[n]).ok_or(Error::InvalidValue)?, 0usize)
        }
        Some(ax) => {
            let resolved = resolve_axis(ax, orig_ndim)?;
            if a.shape()[resolved] == 0 {
                return Err(Error::Empty);
            }
            (a.clone(), resolved)
        }
    };

    let out_shape: Vec<usize> = if axis.is_none() {
        if keepdims {
            vec![1; orig_ndim]
        } else {
            Vec::new()
        }
    } else {
        src.shape()
            .iter()
            .enumerate()
            .filter_map(|(i, &d)| {
                if i == ax {
                    keepdims.then_some(1)
                } else {
                    Some(d)
                }
            })
            .collect()
    };

    // Times are their counts here, and NaT the least of them.
    let time = src.dtype().is_time();
    let src = match time {
        true => src.astype(DType::I64)?,
        false => src,
    };

    let mut positions = Vec::new();
    let mut all_valid = true;

    macro_rules! scan_real {
        ($t:ty, $skip:expr) => {
            src.for_each_row::<$t>(ax as isize, |_, row| {
                let mut best: Option<(usize, $t)> = None;
                for (i, &v) in row.iter().enumerate() {
                    if $skip(v) {
                        continue;
                    }
                    let take = match best {
                        None => true,
                        Some((_, b)) => {
                            if largest {
                                v > b
                            } else {
                                v < b
                            }
                        }
                    };
                    if take {
                        best = Some((i, v));
                    }
                }
                match best {
                    Some((idx, _)) => positions.push(idx),
                    None => {
                        all_valid = false;
                        positions.push(0);
                    }
                }
            })?
        };
    }

    macro_rules! scan_complex {
        ($t:ty) => {
            src.for_each_row::<Complex<$t>>(ax as isize, |_, row| {
                let mut best: Option<(usize, Complex<$t>)> = None;
                for (i, &z) in row.iter().enumerate() {
                    if z.is_nan() {
                        continue;
                    }
                    let take = match best {
                        None => true,
                        Some((_, b)) => {
                            let ord = cmp_complex(&z, &b);
                            if largest {
                                ord == Ordering::Greater
                            } else {
                                ord == Ordering::Less
                            }
                        }
                    };
                    if take {
                        best = Some((i, z));
                    }
                }
                match best {
                    Some((idx, _)) => positions.push(idx),
                    None => {
                        all_valid = false;
                        positions.push(0);
                    }
                }
            })?
        };
    }

    match src.dtype() {
        DType::Bool => scan_real!(RawBool, |_: RawBool| false),
        DType::I8 => scan_real!(i8, |_: i8| false),
        DType::U8 => scan_real!(u8, |_: u8| false),
        DType::I16 => scan_real!(i16, |_: i16| false),
        DType::U16 => scan_real!(u16, |_: u16| false),
        DType::I32 => scan_real!(i32, |_: i32| false),
        DType::U32 => scan_real!(u32, |_: u32| false),
        DType::I64 => scan_real!(i64, |v: i64| time && v == i64::MIN),
        DType::U64 => scan_real!(u64, |_: u64| false),
        DType::F32 => scan_real!(f32, |v: f32| v.is_nan()),
        DType::F16 => return nan_arg(&widen(a)?, axis, keepdims, largest),
        DType::F64 => scan_real!(f64, |v: f64| v.is_nan()),
        DType::C64 => scan_complex!(f32),
        DType::C128 => scan_complex!(f64),
        d @ crate::dtype::not_numeric!() => {
            return Err(Error::NotYet {
                op: "nanargmax and nanargmin",
                dtype: d,
            });
        }
    }

    if !all_valid {
        return Err(Error::Empty);
    }

    if INTP == DType::I64 {
        Array::from_vec(
            positions.into_iter().map(|i| i as i64).collect(),
            &out_shape,
        )
    } else {
        Array::from_vec(
            positions.into_iter().map(|i| i as i32).collect(),
            &out_shape,
        )
    }
}

/// Self-contained `numpy.nanmedian(a, axis, keepdims)`.
pub fn nan_median(a: &Array, axis: Option<isize>, keepdims: bool) -> Result<Array> {
    nan_quantile(a, &[0.5], false, axis, keepdims)
}

/// Self-contained `numpy.nanpercentile(a, q, axis, keepdims)` with `q` in `0.0..=100.0`.
pub fn nan_percentile(
    a: &Array,
    qs: &[f64],
    many: bool,
    axis: Option<isize>,
    keepdims: bool,
) -> Result<Array> {
    if qs.is_empty() || qs.iter().any(|q| !(0.0..=100.0).contains(q)) {
        return Err(Error::InvalidValue);
    }
    let scaled: Vec<f64> = qs.iter().map(|&q| q / 100.0).collect();
    nan_quantile(a, &scaled, many, axis, keepdims)
}

/// Self-contained `numpy.nanquantile(a, qs, axis, keepdims)` (`method="linear"`),
/// without importing `sort_dyn`.
pub fn nan_quantile(
    a: &Array,
    qs: &[f64],
    many: bool,
    axis: Option<isize>,
    keepdims: bool,
) -> Result<Array> {
    if qs.is_empty() || qs.iter().any(|q| !(0.0..=1.0).contains(q)) {
        return Err(Error::InvalidValue);
    }
    if a.dtype().is_complex() || !a.dtype().is_numeric() {
        return Err(Error::InvalidValue);
    }
    let out_dtype = if a.dtype() == DType::F32 && !many {
        DType::F32
    } else {
        DType::F64
    };

    let orig_ndim = a.ndim();
    let (src, ax) = match axis {
        None => {
            let flat = a.try_copy(Order::C)?;
            let n = flat.len();
            if n == 0 {
                let shape = if keepdims {
                    let mut s = if many { vec![qs.len()] } else { Vec::new() };
                    s.extend(std::iter::repeat_n(1, orig_ndim));
                    s
                } else if many {
                    vec![qs.len()]
                } else {
                    Vec::new()
                };
                report(FpFlags::INVALID, "nanquantile")?;
                return Array::full(out_dtype, &shape, Scalar::from_nan_of(out_dtype)?, Order::C);
            }
            (flat.reshape(&[n]).ok_or(Error::InvalidValue)?, 0usize)
        }
        Some(ax) => {
            let resolved = resolve_axis(ax, orig_ndim)?;
            (a.clone(), resolved)
        }
    };

    let mut out_shape = if many { vec![qs.len()] } else { Vec::new() };
    let mut row_shape = Vec::new();
    if axis.is_none() {
        if keepdims {
            out_shape.extend(std::iter::repeat_n(1, orig_ndim));
            row_shape.extend(std::iter::repeat_n(1, orig_ndim));
        }
    } else {
        for (i, &dim) in src.shape().iter().enumerate() {
            if i != ax {
                out_shape.push(dim);
                row_shape.push(dim);
            } else if keepdims {
                out_shape.push(1);
                row_shape.push(1);
            }
        }
    }
    if out_shape.len() > MAX_NDIM {
        return Err(Error::TooManyDims(out_shape.len()));
    }

    let n_rows: usize = row_shape.iter().product();
    if src.shape()[ax] == 0 {
        if n_rows > 0 {
            report(FpFlags::INVALID, "nanquantile")?;
        }
        return Array::full(
            out_dtype,
            &out_shape,
            Scalar::from_nan_of(out_dtype)?,
            Order::C,
        );
    }

    let mut all_nan_seen = false;
    let mut per_q_results: Vec<Vec<f64>> = vec![Vec::with_capacity(n_rows); qs.len()];
    let mut scratch: Vec<f64> = Vec::new();

    macro_rules! collect_rows {
        ($t:ty, $to_f64:expr, $is_nan:expr) => {
            src.for_each_row::<$t>(ax as isize, |_, row| {
                scratch.clear();
                for &v in row {
                    if !$is_nan(v) {
                        scratch.push($to_f64(v));
                    }
                }
                if scratch.is_empty() {
                    all_nan_seen = true;
                    for slot in &mut per_q_results {
                        slot.push(f64::NAN);
                    }
                    return;
                }
                let m = scratch.len();
                let mut indices = Vec::with_capacity(qs.len() * 2);
                for &q in qs {
                    let (lo, hi, _) = quantile_at(m, q);
                    indices.push(lo);
                    indices.push(hi);
                }
                indices.sort_unstable();
                indices.dedup();
                select_f64(&mut scratch, &indices);
                for (qi, &q) in qs.iter().enumerate() {
                    let (lo, hi, t) = quantile_at(m, q);
                    let a_val = scratch[lo];
                    let b_val = scratch[hi];
                    let val = lerp_f64(a_val, b_val, t);
                    per_q_results[qi].push(val);
                }
            })?
        };
    }

    match src.dtype() {
        DType::Bool => collect_rows!(RawBool, |b: RawBool| f64::from(bool::from(b)), |_| false),
        DType::I8 => collect_rows!(i8, f64::from, |_| false),
        DType::U8 => collect_rows!(u8, f64::from, |_| false),
        DType::I16 => collect_rows!(i16, f64::from, |_| false),
        DType::U16 => collect_rows!(u16, f64::from, |_| false),
        DType::I32 => collect_rows!(i32, f64::from, |_| false),
        DType::U32 => collect_rows!(u32, f64::from, |_| false),
        DType::I64 => collect_rows!(i64, |v| v as f64, |_| false),
        DType::U64 => collect_rows!(u64, |v| v as f64, |_| false),
        DType::F16 => collect_rows!(f16, f16::to_f64, f16::is_nan),
        DType::F32 => collect_rows!(f32, f64::from, f32::is_nan),
        DType::F64 => collect_rows!(f64, |v| v, f64::is_nan),
        d @ (DType::C64 | DType::C128 | crate::dtype::not_numeric!()) => {
            return Err(Error::NotYet {
                op: "nanquantile",
                dtype: d,
            });
        }
    }

    if all_nan_seen {
        report(FpFlags::INVALID, "nanquantile")?;
    }

    let flat: Vec<f64> = per_q_results.into_iter().flatten().collect();
    if out_dtype == DType::F32 {
        let f32s: Vec<f32> = flat.into_iter().map(|v| v as f32).collect();
        Array::from_vec(f32s, &out_shape)
    } else {
        Array::from_vec(flat, &out_shape)
    }
}

fn quantile_at(n: usize, q: f64) -> (usize, usize, f64) {
    let at = (n - 1) as f64 * q;
    if at >= (n - 1) as f64 {
        return (n - 1, n - 1, 0.0);
    }
    let low = at.floor();
    (low as usize, low as usize + 1, at - low)
}

fn lerp_f64(a: f64, b: f64, t: f64) -> f64 {
    if t == 0.0 {
        return a;
    }
    if t == 1.0 {
        return b;
    }
    let diff = b - a;
    if t >= 0.5 {
        b - diff * (1.0 - t)
    } else {
        a + diff * t
    }
}

fn select_f64(row: &mut [f64], positions: &[usize]) {
    if row.len() <= 16 {
        row.sort_unstable_by(f64::total_cmp);
        return;
    }
    let mut from = 0;
    for &p in positions {
        if p >= from && p < row.len() {
            row[from..].select_nth_unstable_by(p - from, f64::total_cmp);
            from = p + 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::err_state::{ErrAction, ErrState, capture_events, with_errstate};

    fn arr<T: Item>(v: Vec<T>, shape: &[usize]) -> Array {
        Array::from_vec(v, shape).unwrap()
    }

    #[test]
    fn basic_and_axis_reductions() {
        let a = arr(vec![1u8, 2, 3, 4, 5, 6], &[2, 3]);
        let s = reduce(&a, Sum, Some(&[1]), false, 0).unwrap();
        assert_eq!(
            (s.dtype(), s.to_vec::<u64>()),
            (DType::U64, Some(vec![6, 15]))
        );

        let neg_ax = reduce(&a, Sum, Some(&[-2]), true, 0).unwrap();
        assert_eq!(neg_ax.shape(), &[1, 3]);
        assert_eq!(neg_ax.to_vec::<u64>(), Some(vec![5, 7, 9]));

        let v = reduce(&a, Var, None, false, 1).unwrap();
        assert_eq!((v.ndim(), v.to_vec::<f64>()), (0, Some(vec![3.5])));

        let p = reduce(&a, Argmax, Some(&[-1]), false, 0).unwrap();
        assert_eq!(p.dtype(), INTP);
        assert_eq!(p.to_vec::<i64>(), Some(vec![2, 2]));
    }

    #[test]
    fn complex_reductions_and_real_var_std() {
        let z = arr(
            vec![
                Complex::new(1.0_f64, 2.0),
                Complex::new(3.0, -2.0),
                Complex::new(5.0, 0.0),
                Complex::new(-1.0, 4.0),
            ],
            &[2, 2],
        );
        let s = reduce(&z, Sum, None, false, 0).unwrap();
        assert_eq!(s.dtype(), DType::C128);
        assert_eq!(
            s.get_scalar(&[]).unwrap(),
            Scalar::C128(Complex::new(8.0, 4.0))
        );

        let p = reduce(&z, Prod, Some(&[0]), false, 0).unwrap();
        assert_eq!(p.dtype(), DType::C128);
        // (1+2j)*(5+0j) = 5+10j; (3-2j)*(-1+4j) = 5+14j
        assert_eq!(
            p.to_vec::<Complex<f64>>(),
            Some(vec![Complex::new(5.0, 10.0), Complex::new(5.0, 14.0)])
        );

        let m = reduce(&z, Mean, None, false, 0).unwrap();
        assert_eq!(m.dtype(), DType::C128);
        assert_eq!(
            m.get_scalar(&[]).unwrap(),
            Scalar::C128(Complex::new(2.0, 1.0))
        );

        // var/std of complex return REAL F32 / F64!
        let v = reduce(&z, Var, None, false, 0).unwrap();
        assert_eq!(v.dtype(), DType::F64);
        let sd = reduce(&z, Std, None, false, 0).unwrap();
        assert_eq!(sd.dtype(), DType::F64);
        // Deviations from (2+1j): (-1+1j)=2, (1-3j)=10, (3-1j)=10, (-3+3j)=18 -> mean = 40/4 = 10
        assert!((v.to_vec::<f64>().unwrap()[0] - 10.0).abs() < 1e-12);
        assert!((sd.to_vec::<f64>().unwrap()[0] - 10.0_f64.sqrt()).abs() < 1e-12);

        let z32 = arr(
            vec![Complex::new(1.0_f32, 0.0), Complex::new(1.0, 2.0)],
            &[2],
        );
        let v32 = reduce(&z32, Var, None, false, 0).unwrap();
        assert_eq!(v32.dtype(), DType::F32);
        assert!((v32.to_vec::<f32>().unwrap()[0] - 1.0).abs() < 1e-6);

        let cs = cumsum(&z, Some(1), None, None).unwrap();
        assert_eq!(
            cs.to_vec::<Complex<f64>>(),
            Some(vec![
                Complex::new(1.0, 2.0),
                Complex::new(4.0, 0.0),
                Complex::new(5.0, 0.0),
                Complex::new(4.0, 4.0),
            ])
        );
        let cp = cumprod(&z, Some(0), None, None).unwrap();
        assert_eq!(
            cp.to_vec::<Complex<f64>>(),
            Some(vec![
                Complex::new(1.0, 2.0),
                Complex::new(3.0, -2.0),
                Complex::new(5.0, 10.0),
                Complex::new(5.0, 14.0),
            ])
        );

        let z_zero = arr(
            vec![Complex::new(0.0_f64, 0.0), Complex::new(0.0, 1.0)],
            &[2],
        );
        assert_eq!(
            reduce(&z_zero, Any, None, false, 0)
                .unwrap()
                .get_scalar(&[])
                .unwrap(),
            Scalar::Bool(true)
        );
        assert_eq!(
            reduce(&z_zero, All, None, false, 0)
                .unwrap()
                .get_scalar(&[])
                .unwrap(),
            Scalar::Bool(false)
        );
    }

    #[test]
    fn high_dimensional_64d_and_where_initial_out() {
        let mut s10 = [1usize; 10];
        s10[3] = 2;
        s10[7] = 3;
        let a10 = Array::from_vec(vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0], &s10).unwrap();
        let r10 = reduce(&a10, Sum, Some(&[3, -3]), false, 0).unwrap();
        assert_eq!(r10.ndim(), 8);
        assert_eq!(r10.to_vec::<f64>(), Some(vec![21.0]));

        let s64 = [1usize; MAX_NDIM];
        let a64 = Array::full(DType::I32, &s64, Scalar::I32(7), Order::C).unwrap();
        let r64 = reduce(&a64, Sum, Some(&[-1, 0]), true, 0).unwrap();
        assert_eq!(r64.ndim(), 64);
        assert_eq!(r64.get_scalar(&[0; 64]).unwrap(), Scalar::I64(7));

        let x = arr(vec![1.0_f64, 100.0, 3.0, 200.0], &[4]);
        let mask = arr(vec![RawBool(1), RawBool(0), RawBool(1), RawBool(0)], &[4]);
        let mut out = Array::zeros(DType::F64, &[], Order::C).unwrap();
        let res = reduce_with(
            &x,
            Sum,
            None,
            ReduceOptions {
                initial: Some(Scalar::F64(10.0)),
                where_: Some(&mask),
                out: Some(out.writer().unwrap()),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(res.get_scalar(&[]).unwrap(), Scalar::F64(14.0));
        assert_eq!(out.get_scalar(&[]).unwrap(), Scalar::F64(14.0));
    }

    #[test]
    fn nan_reductions_and_err_state() {
        let a = arr(vec![1.0_f64, f64::NAN, 3.0, 4.0], &[2, 2]);
        assert_eq!(
            nan_reduce(&a, NanOp::Sum, Some(&[0]), false, 0)
                .unwrap()
                .to_vec::<f64>(),
            Some(vec![4.0, 4.0])
        );
        assert_eq!(
            nan_reduce(&a, NanOp::Mean, Some(&[0, 1]), true, 0)
                .unwrap()
                .to_vec::<f64>(),
            Some(vec![8.0 / 3.0])
        );
        assert_eq!(
            nan_reduce(&a, NanOp::Prod, None, false, 0)
                .unwrap()
                .get_scalar(&[])
                .unwrap(),
            Scalar::F64(12.0)
        );
        assert_eq!(
            nan_reduce(&a, NanOp::Std, None, false, 0)
                .unwrap()
                .to_vec::<f64>()
                .unwrap()[0]
                .round(),
            1.0
        );

        let all_nan = arr(vec![f64::NAN, f64::NAN], &[2]);
        let raise_invalid = ErrState {
            invalid: ErrAction::Raise,
            ..Default::default()
        };
        let warn_invalid = ErrState {
            invalid: ErrAction::Warn,
            ..Default::default()
        };
        let ignore_invalid = ErrState {
            invalid: ErrAction::Ignore,
            ..Default::default()
        };

        with_errstate(raise_invalid, || {
            assert_eq!(
                nan_reduce(&all_nan, NanOp::Mean, None, false, 0).unwrap_err(),
                Error::FloatingPointError(FpFlags::INVALID)
            );
            assert_eq!(
                reduce(&arr(vec![1.0_f64], &[1]), Var, None, false, 1).unwrap_err(),
                Error::FloatingPointError(FpFlags::INVALID)
            );
        });

        let (res, events) = capture_events(|| {
            with_errstate(warn_invalid, || {
                nan_reduce(&all_nan, NanOp::Mean, None, false, 0).unwrap()
            })
        });
        assert!(res.to_vec::<f64>().unwrap()[0].is_nan());
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].flags, FpFlags::INVALID);

        with_errstate(ignore_invalid, || {
            let r = nan_reduce(&all_nan, NanOp::Mean, None, false, 0).unwrap();
            assert!(r.to_vec::<f64>().unwrap()[0].is_nan());
        });

        let z_nan = arr(
            vec![
                Complex::new(1.0_f64, 2.0),
                Complex::new(f64::NAN, 5.0),
                Complex::new(3.0, 4.0),
            ],
            &[3],
        );
        assert_eq!(
            nan_reduce(&z_nan, NanOp::Sum, None, false, 0)
                .unwrap()
                .get_scalar(&[])
                .unwrap(),
            Scalar::C128(Complex::new(4.0, 6.0))
        );
        assert_eq!(
            nan_reduce(&z_nan, NanOp::Mean, None, false, 0)
                .unwrap()
                .get_scalar(&[])
                .unwrap(),
            Scalar::C128(Complex::new(2.0, 3.0))
        );
        let z_nv = nan_reduce(&z_nan, NanOp::Var, None, false, 0).unwrap();
        assert_eq!(z_nv.dtype(), DType::F64);
        assert!((z_nv.to_vec::<f64>().unwrap()[0] - 2.0).abs() < 1e-12);

        let ncs = nan_cumulate(&z_nan, None, false).unwrap();
        assert_eq!(
            ncs.to_vec::<Complex<f64>>(),
            Some(vec![
                Complex::new(1.0, 2.0),
                Complex::new(1.0, 2.0),
                Complex::new(4.0, 6.0),
            ])
        );

        let q_arr = arr(vec![3.0_f64, f64::NAN, 1.0, 2.0], &[4]);
        let med = nan_median(&q_arr, None, false).unwrap();
        assert_eq!(med.get_scalar(&[]).unwrap(), Scalar::F64(2.0));
        let q = nan_quantile(&q_arr, &[0.0, 0.5, 1.0], true, None, false).unwrap();
        assert_eq!(q.to_vec::<f64>(), Some(vec![1.0, 2.0, 3.0]));
        let p = nan_percentile(&q_arr, &[50.0], false, None, false).unwrap();
        assert_eq!(p.get_scalar(&[]).unwrap(), Scalar::F64(2.0));

        let x = arr(vec![1.0_f64, 2.0, 3.0, 4.0], &[2, 2]);
        let w = arr(vec![1.0_f64, 3.0], &[2]);
        let (avg, sow) = average(&x, Some(&w), Some(&[1]), false).unwrap();
        assert_eq!(avg.to_vec::<f64>(), Some(vec![1.75, 3.75]));
        assert_eq!(sow.to_vec::<f64>(), Some(vec![4.0, 4.0]));
    }
}
