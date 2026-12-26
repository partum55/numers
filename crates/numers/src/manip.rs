#![forbid(unsafe_code)]
//! Array manipulation routines on [`Array`]: `copyto`, `astype_with`, `pad`, `append`,
//! `insert`, `delete`, `resize`, `trim_zeros`, `fill_diagonal`, `argwhere`, `extract`,
//! `compress`, `choose`, `select`, `put`, `place`, `putmask`, `take_along_axis`,
//! `put_along_axis`, `ravel_multi_index`, `unravel_index`, `ix`, `packbits`, `unpackbits`,
//! and `all_finite`.

use std::borrow::Cow;

use crate::Array;
use crate::array::ArrayMut;
use crate::create::{
    Space, cast_checked_array, cast_into_array, copy_same_dtype, empty_like, fill_scalar_in_place,
    intp_from_isize, linspace_arrays, vec_from_scalars,
};
use crate::dtype::{Casting, DType, INTP, Operand, can_cast, promote_types, result_type};
use crate::element::put_at;
use crate::error::{Error, Result};
use crate::kernels::bits;
use crate::kernels::complex::Complex;
use crate::kernels::element::RawBool;
use crate::kernels::gather::{Coords, gathered, scatter};
use crate::kernels::manip::{
    BitOrder, IndexMode, PadMode, pad_coord, ravel_multi_index_raw, resolve_index,
    unravel_index_raw,
};
use crate::kernels::mask;
use crate::layout::{
    CopyOrder, MAX_NDIM, Order, broadcast_many, checked_count, resolve_axis, shape_text,
};
use crate::reduce::{ReduceOptions, Reduction, reduce_with};
use crate::scalar::Scalar;
use crate::shape::reshape;
use crate::ufunc::{Arg, Ufunc, call};

/// Dispatches over all 13 non-opaque numeric/boolean `Item` types.
macro_rules! with_item {
    ($dtype:expr, $t:ident => $body:expr) => {
        match $dtype {
            DType::Bool => {
                type $t = RawBool;
                $body
            }
            DType::I8 => {
                type $t = i8;
                $body
            }
            DType::U8 => {
                type $t = u8;
                $body
            }
            DType::I16 => {
                type $t = i16;
                $body
            }
            DType::U16 => {
                type $t = u16;
                $body
            }
            DType::I32 => {
                type $t = i32;
                $body
            }
            DType::U32 => {
                type $t = u32;
                $body
            }
            DType::I64 => {
                type $t = i64;
                $body
            }
            DType::U64 => {
                type $t = u64;
                $body
            }
            DType::F16 => {
                type $t = crate::half::f16;
                $body
            }
            DType::F32 => {
                type $t = f32;
                $body
            }
            DType::F64 => {
                type $t = f64;
                $body
            }
            DType::C64 => {
                type $t = Complex<f32>;
                $body
            }
            DType::C128 => {
                type $t = Complex<f64>;
                $body
            }
            d @ crate::dtype::not_numeric!() => {
                return Err(Error::NotYet {
                    op: "this operation",
                    dtype: d,
                })
            }
        }
    };
}

fn check_writable(a: &Array) -> Result<()> {
    if !a.is_writeable() {
        return Err(Error::ReadOnly);
    }
    if a.has_internal_overlap() {
        return Err(Error::InvalidValue);
    }
    Ok(())
}

fn is_index_dtype(d: DType) -> bool {
    d.is_integer() && d != DType::U64
}

pub(crate) fn ravel_c(a: &Array) -> Result<Array> {
    let n = a.len();
    if a.ndim() == 1 && a.is_c_contiguous() {
        return Ok(a.clone());
    }
    if a.is_c_contiguous() {
        return Ok(a.reshape(&[n]).expect("c-contiguous reshape to 1-D"));
    }
    Ok(a.try_copy(Order::C)?
        .reshape(&[n])
        .expect("fresh c-contiguous reshape to 1-D"))
}

fn read_indices_i64(a: &Array) -> Result<Vec<i64>> {
    if !a.dtype().is_integer() {
        return Err(Error::dtype("only int indices permitted"));
    }
    // An uint64 past int64 turns negative, out of bounds as it was. Else one exact cast and copy, not a scalar per element.
    a.astype(DType::I64)?
        .to_vec::<i64>()
        .ok_or(Error::InvalidValue)
}

/// `m` as truth values in C order.
fn truths(m: &Array) -> Result<Array> {
    let b = cast_checked_array(m, DType::Bool)?;
    Ok(if b.is_c_contiguous() {
        b
    } else {
        b.try_copy(Order::C)?
    })
}

/// The truth values of a C-ordered bool array.
fn bools(t: &Array) -> &[RawBool] {
    t.as_slice::<RawBool>().expect("a bool array in C order")
}

/// `a` in C order, without a copy where it already is.
fn c_order(a: &Array) -> Result<Array> {
    if a.is_c_contiguous() {
        Ok(a.clone())
    } else {
        a.try_copy(Order::C)
    }
}

/// The flat C-order positions where `a` is true.
pub(crate) fn true_positions(a: &Array) -> Result<Vec<usize>> {
    let truth = match a.dtype().fields() {
        Some(_) => crate::structured::truth(a)?,
        None => truths(a)?,
    };
    Ok(mask::positions(bools(&truth)))
}

/// The coordinates of the flat C-order `positions` in `shape`, one column per axis.
pub(crate) fn unravel_positions(positions: &[usize], shape: &[usize]) -> Vec<Vec<usize>> {
    let mut steps = vec![1usize; shape.len()];
    for d in (0..shape.len().saturating_sub(1)).rev() {
        steps[d] = steps[d + 1] * shape[d + 1];
    }
    (0..shape.len())
        .map(|d| {
            let (step, len) = (steps[d], shape[d]);
            if d == 0 {
                positions.iter().map(|&p| p / step).collect()
            } else {
                positions.iter().map(|&p| p / step % len).collect()
            }
        })
        .collect()
}

/// `src[m]` for a bool `m` whose shape is that of the leading axes of `src`: the blocks of the
/// other axes where `m` is true, in order. `None` for dtypes without numbers.
pub(crate) fn mask_select(src: &Array, m: &Array) -> Result<Option<Array>> {
    if !src.dtype().is_numeric() || m.dtype() != DType::Bool {
        return Ok(None);
    }
    let t = truths(m)?;
    let mb = bools(&t);
    let tail = &src.shape()[m.ndim()..];
    let block: usize = tail.iter().product();
    let mut shape = vec![mask::count(mb)];
    shape.extend_from_slice(tail);
    let src = c_order(src)?;
    let mut out = Array::empty(src.dtype(), &shape, Order::C)?;
    with_item!(src.dtype(), T => {
        let s = src.as_slice::<T>().expect("C order");
        let o = out.as_mut_slice::<T>().expect("a new array");
        mask::select(s, mb, block, o);
    });
    Ok(Some(out))
}

/// How many elements of the bool `m` are true, where it is in C order.
pub(crate) fn mask_count(m: &Array) -> Option<usize> {
    m.as_slice::<RawBool>().map(mask::count)
}

/// `dst[m] = value` for a bool `m` whose shape is that of the leading axes of `dst`, where
/// `value` is one value or holds one block per true element of `m` (already cast to the dtype of
/// `dst`). False where `dst` is not in C order or has no numbers, and nothing was done.
pub(crate) fn mask_assign(dst: &Array, m: &Array, value: &Array) -> Result<bool> {
    if !dst.is_c_contiguous() || !dst.dtype().is_numeric() || m.dtype() != DType::Bool {
        return Ok(false);
    }
    if !dst.is_writeable() {
        return Err(Error::ReadOnly);
    }
    let t = truths(&detach_if_shares(dst, m)?)?;
    let mb = bools(&t);
    let block: usize = dst.shape()[m.ndim()..].iter().product();
    let value = c_order(&detach_if_shares(dst, value)?)?;
    let flat = reshape(dst, &[dst.len()], Order::C, Some(false))?;
    with_item!(dst.dtype(), T => {
        let v = value.as_slice::<T>().ok_or(Error::ShapeMismatch)?;
        flat.update_rows::<T>(0, |_, d| match v {
            [one] => mask::fill(d, mb, block, *one),
            _ => mask::place(d, mb, block, v),
        })?;
    });
    Ok(true)
}

fn flat_to_coord(mut flat: usize, shape: &[usize], coord: &mut [usize]) {
    for d in (0..shape.len()).rev() {
        let len = shape[d];
        coord[d] = flat % len;
        flat /= len;
    }
}

fn detach_if_shares(dst: &Array, src: &Array) -> Result<Array> {
    if dst.may_overlap(src) {
        src.try_copy(Order::C)
    } else {
        Ok(src.clone())
    }
}

/// Copies and casts `src` into `dst`, broadcasting `src` and optionally masking via `where_`
/// (`numpy.copyto`). Guards against memory overlap and checks `casting`.
pub fn copyto(
    dst: ArrayMut<'_>,
    src: &Array,
    casting: Casting,
    where_: Option<&Array>,
) -> Result<()> {
    let dst = dst.get();
    check_writable(dst)?;
    if src.dtype() != dst.dtype() && !can_cast(src.dtype(), dst.dtype(), casting) {
        return Err(Error::CastError {
            from: src.dtype(),
            to: dst.dtype(),
        });
    }

    let b_src = src.broadcast_to(dst.shape())?;
    let Some(mask) = where_ else {
        return cast_into_array(&b_src, dst, casting == Casting::Unsafe);
    };

    if mask.dtype() != DType::Bool {
        return Err(Error::IncompatibleDType {
            expected: DType::Bool,
            got: mask.dtype(),
        });
    }
    let b_mask = mask.broadcast_to(dst.shape())?;
    if dst.is_empty() {
        return Ok(());
    }

    let safe_mask = detach_if_shares(dst, &b_mask)?;
    let safe_src = if b_src.dtype() == dst.dtype() {
        detach_if_shares(dst, &b_src)?
    } else {
        let tmp = Array::alloc_k_order(dst.dtype(), dst.shape(), &[&b_src, dst])?;
        // Only the values that are copied can be lost.
        crate::signals::masked_cast(&b_src, &b_mask, dst.dtype(), || {
            cast_into_array(&b_src, &tmp, casting == Casting::Unsafe)
        })?;
        tmp
    };

    if !dst.dtype().is_numeric() {
        let at = true_positions(&safe_mask)?;
        return put_at(dst, &at, &safe_src, at.clone());
    }
    with_item!(dst.dtype(), T => {
        safe_mask.map_ternary_into::<RawBool, T, T, T>(
            &safe_src,
            dst,
            ArrayMut::alias(dst),
            |m, s, d| if bool::from(m) { s } else { d },
        )
    })
}

/// Convenience wrapper for [`copyto`] with a [`Scalar`] source.
pub fn copyto_scalar(
    dst: ArrayMut<'_>,
    src: Scalar,
    casting: Casting,
    where_: Option<&Array>,
) -> Result<()> {
    let dst = dst.get();
    let arr = Array::from_scalar(src)?;
    copyto(ArrayMut::alias(dst), &arr, casting, where_)
}

fn satisfies_copy_order(a: &Array, order: CopyOrder) -> bool {
    match order {
        CopyOrder::C => a.is_c_contiguous(),
        CopyOrder::F => a.is_f_contiguous(),
        CopyOrder::A | CopyOrder::K => true,
    }
}

/// Casts `a` to `dtype` with explicit `order`, `casting`, and `copy` controls (`ndarray.astype`).
pub fn astype_with(
    a: &Array,
    dtype: DType,
    order: CopyOrder,
    casting: Casting,
    copy: bool,
) -> Result<Array> {
    if a.dtype() != dtype && !can_cast(a.dtype(), dtype, casting) {
        return Err(Error::CastError {
            from: a.dtype(),
            to: dtype,
        });
    }
    if !copy && a.dtype() == dtype && satisfies_copy_order(a, order) {
        return Ok(a.clone());
    }
    if a.dtype() == dtype {
        return a.try_copy_with(order);
    }
    let out = empty_like(a, Some(dtype), order, None)?;
    cast_into_array(a, &out, casting == Casting::Unsafe)?;
    Ok(out)
}

/// Pads `a` with `pad_width` `(before, after)` per axis using `mode` (`numpy.pad`).
pub fn pad(
    a: &Array,
    pad_width: &[(usize, usize)],
    mode: PadMode,
    constant: Scalar,
) -> Result<Array> {
    let c = constant.cast_checked(a.dtype())?;
    let constants = vec![(c, c); a.ndim()];
    pad_with_constants(a, pad_width, mode, &constants)
}

/// Pads `a` with per-axis `(before, after)` constant values (`numpy.pad`).
pub fn pad_with_constants(
    a: &Array,
    pad_width: &[(usize, usize)],
    mode: PadMode,
    constants: &[(Scalar, Scalar)],
) -> Result<Array> {
    if constants.len() != a.ndim() {
        return Err(Error::InvalidValue);
    }
    let mut checked = Vec::with_capacity(constants.len());
    for &(c0, c1) in constants {
        checked.push((c0.cast_checked(a.dtype())?, c1.cast_checked(a.dtype())?));
    }
    let opts = PadOptions {
        values: &checked,
        ..Default::default()
    };
    pad_with(a, pad_width, mode, opts)
}

/// Options of [`pad_with`]: one `(before, after)` pair per axis, or nothing for the defaults.
#[derive(Clone, Copy, Debug, Default)]
pub struct PadOptions<'a> {
    /// `constant_values` of `Constant`, `end_values` of `LinearRamp` (0 by default). They are cast
    /// to the dtype of the array as NumPy assigns them: `4.7` becomes `4` in an integer array.
    pub values: &'a [(Scalar, Scalar)],
    /// How many elements at each edge `Maximum`, `Mean`, `Median` and `Minimum` use (`None`: all).
    pub stat_length: &'a [(Option<usize>, Option<usize>)],
    /// Mirror the values too, around the edge (`reflect_type='odd'`), for `Reflect` and
    /// `Symmetric`.
    pub odd: bool,
}

/// `numpy.pad` with all its modes and options. Axes are padded one after another, each on the
/// result of those before.
///
/// ```
/// use numers::manip::{PadOptions, pad_with};
/// use numers::{Array, PadMode};
///
/// let a = Array::from_vec(vec![1i64, 2, 3], &[3])?;
/// let odd = PadOptions { odd: true, ..Default::default() };
/// let r = pad_with(&a, &[(2, 3)], PadMode::Reflect, odd)?;
/// assert_eq!(r.to_vec::<i64>(), Some(vec![-1, 0, 1, 2, 3, 4, 5, 6]));
/// let r = pad_with(&a, &[(2, 0)], PadMode::Maximum, PadOptions::default())?;
/// assert_eq!(r.to_vec::<i64>(), Some(vec![3, 3, 1, 2, 3]));
/// # Ok::<(), numers::Error>(())
/// ```
pub fn pad_with(
    a: &Array,
    pad_width: &[(usize, usize)],
    mode: PadMode,
    opts: PadOptions<'_>,
) -> Result<Array> {
    let (ndim, dt) = (a.ndim(), a.dtype());
    if !dt.is_native() {
        return pad_with(&a.to_native()?, pad_width, mode, opts)?.in_order_of(dt);
    }
    if dt != DType::F128 {
        dt.numeric("pad")?;
    }
    let fits = |len: usize| len == ndim || len == 0;
    if pad_width.len() != ndim || !fits(opts.values.len()) || !fits(opts.stat_length.len()) {
        return Err(Error::InvalidValue);
    }
    if mode == PadMode::Constant && dt.is_integer() {
        for s in opts.values.iter().flat_map(|&(b, e)| [b, e]) {
            match s.to_f64() {
                Some(v) if v.is_nan() => {
                    return Err(Error::value("cannot convert float NaN to integer"));
                }
                Some(v) if v.is_infinite() => return Err(Error::Overflow),
                _ => {}
            }
        }
    }
    let mut out_shape = Vec::with_capacity(ndim);
    for (&dim, &(before, after)) in a.shape().iter().zip(pad_width) {
        out_shape.push(
            dim.checked_add(before)
                .and_then(|v| v.checked_add(after))
                .ok_or(Error::Overflow)?,
        );
    }
    let order = if a.is_f_contiguous() && !a.is_c_contiguous() {
        Order::F
    } else {
        Order::C
    };
    let out = Array::zeros(dt, &out_shape, order)?;
    if a.is_empty() && !matches!(mode, PadMode::Constant | PadMode::Empty) {
        let mut empty = a.shape().iter().zip(pad_width);
        return match empty.position(|(&n, &(b, e))| n == 0 && b + e > 0) {
            Some(axis) => Err(Error::Value(format!(
                "can't extend empty axis {axis} using modes other than 'constant' or 'empty'"
            ))),
            None => Ok(out),
        };
    }
    if out.is_empty() {
        return Ok(out);
    }

    // 1. Copy inner block into `out`.
    if !a.is_empty() {
        let mut inner = out.clone();
        for (ax, (&(before, _), &dim)) in pad_width.iter().zip(a.shape()).enumerate() {
            inner = inner.slice(ax, before, 1, dim)?;
        }
        copy_same_dtype(&inner, a)?;
    }

    // 2. Pad outermost to innermost to match NumPy corner overwrite semantics.
    for ax in 0..ndim {
        let (before, after) = pad_width[ax];
        let checks_length = matches!(mode, PadMode::Maximum | PadMode::Minimum);
        if before == 0 && after == 0 && !checks_length {
            continue;
        }
        let len = a.shape()[ax];
        // The axes after this one are still without padding.
        let mut roi = out.clone();
        for (later, &(at, _)) in pad_width.iter().enumerate().skip(ax + 1) {
            roi = roi.slice(later, at, 1, a.shape()[later])?;
        }
        match mode {
            PadMode::Empty => {}
            PadMode::Maximum | PadMode::Mean | PadMode::Median | PadMode::Minimum => {
                let lengths = opts.stat_length.get(ax).copied().unwrap_or_default();
                pad_stat(&roi, ax, (before, len, after), mode, lengths)?;
            }
            PadMode::LinearRamp => {
                let ends = opts.values.get(ax).copied();
                let zero = Scalar::F64(0.0);
                pad_ramp(&roi, ax, (before, len, after), ends.unwrap_or((zero, zero)))?;
            }
            PadMode::Reflect | PadMode::Symmetric if opts.odd && len > 1 => {
                pad_odd(&roi, ax, (before, len, after), mode == PadMode::Symmetric)?;
            }
            _ => {
                let fill = match opts.values.get(ax) {
                    // Cast where they are written: no scalar holds a float128.
                    Some(&ends) if dt == DType::F128 => ends,
                    None if dt == DType::F128 => (Scalar::F64(0.0), Scalar::F64(0.0)),
                    Some(&(c0, c1)) => (c0.cast_unsafe(dt)?, c1.cast_unsafe(dt)?),
                    None => (Scalar::zero(dt)?, Scalar::zero(dt)?),
                };
                // An axis of length 1 has only its edge to mirror.
                let mode = match mode {
                    PadMode::Reflect | PadMode::Symmetric if len == 1 => PadMode::Edge,
                    m => m,
                };
                if mode == PadMode::Constant {
                    // Both pads in one fill each.
                    for (at, width, v) in [(0, before, fill.0), (before + len, after, fill.1)] {
                        if width > 0 {
                            fill_scalar_in_place(&roi.slice(ax, at, 1, width)?, v)?;
                        }
                    }
                    continue;
                }
                for dst_i in (0..before).chain((before + len)..out_shape[ax]) {
                    let dst_slab = roi.slice(ax, dst_i, 1, 1)?;
                    match pad_coord(dst_i, before, len, mode) {
                        Some(src_rel) => {
                            let src_slab = roi.slice(ax, before + src_rel, 1, 1)?;
                            copy_same_dtype(&dst_slab, &src_slab)?;
                        }
                        None => fill_scalar_in_place(
                            &dst_slab,
                            if dst_i < before { fill.0 } else { fill.1 },
                        )?,
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Writes `src` (which broadcasts) over `width` positions of `axis`, cast like NumPy's assignment.
fn pad_area(roi: &Array, axis: usize, at: usize, width: usize, src: &Array) -> Result<()> {
    if width == 0 {
        return Ok(());
    }
    let dst = roi.slice(axis, at, 1, width)?;
    cast_into_array(&src.broadcast_to(dst.shape())?, &dst, true)
}

/// Pads one axis with a statistic of the elements at its edges.
fn pad_stat(
    roi: &Array,
    axis: usize,
    (before, len, after): (usize, usize, usize),
    mode: PadMode,
    lengths: (Option<usize>, Option<usize>),
) -> Result<()> {
    let (left, right) = (
        lengths.0.unwrap_or(len).min(len),
        lengths.1.unwrap_or(len).min(len),
    );
    if (left == 0 || right == 0) && matches!(mode, PadMode::Maximum | PadMode::Minimum) {
        return Err(Error::value("stat_length of 0 yields no value for padding"));
    }
    let stat = |start: usize, n: usize| -> Result<Array> {
        let chunk = roi.slice(axis, start, 1, n)?;
        let axes = [axis as isize];
        let opts = ReduceOptions {
            keepdims: true,
            ..Default::default()
        };
        let r = match mode {
            PadMode::Maximum => reduce_with(&chunk, Reduction::Max, Some(&axes), opts)?,
            PadMode::Minimum => reduce_with(&chunk, Reduction::Min, Some(&axes), opts)?,
            PadMode::Mean => reduce_with(&chunk, Reduction::Mean, Some(&axes), opts)?,
            _ => crate::sort::median_with(&chunk, Some(&axes), true, false)?,
        };
        if roi.dtype().is_integer() {
            return crate::math_fn::round(&r, 0);
        }
        Ok(r)
    };
    let first = stat(before, left)?;
    let last = if left == len && right == len {
        first.clone()
    } else {
        stat(before + len - right, right)?
    };
    pad_area(roi, axis, 0, before, &first)?;
    pad_area(roi, axis, before + len, after, &last)
}

/// Pads one axis with ramps from `ends` to its edges.
fn pad_ramp(
    roi: &Array,
    axis: usize,
    (before, len, after): (usize, usize, usize),
    ends: (Scalar, Scalar),
) -> Result<()> {
    let ramp = |end: Scalar, edge: usize, width: usize| -> Result<Array> {
        let edge = roi
            .slice(axis, edge, 1, 1)?
            .squeeze(Some(&[axis as isize]))?;
        let space = Space {
            num: width,
            endpoint: false,
            dtype: Some(roi.dtype()),
            axis: axis as isize,
        };
        Ok(linspace_arrays(&Array::from_scalar(end)?, &edge, space)?.0)
    };
    pad_area(roi, axis, 0, before, &ramp(ends.0, before, before)?)?;
    let right = ramp(ends.1, before + len - 1, after)?;
    pad_area(
        roi,
        axis,
        before + len,
        after,
        &right.flip(Some(&[axis as isize]))?,
    )
}

/// Pads one axis with `2 * edge - x` of its reflection, again and again until it is full: each
/// round mirrors whole periods of what is there by then.
fn pad_odd(
    roi: &Array,
    axis: usize,
    (mut before, period, mut after): (usize, usize, usize),
    include_edge: bool,
) -> Result<()> {
    let total = roi.shape()[axis];
    let dt = match roi.dtype() {
        DType::Bool => INTP, // NumPy's `2 * bool`
        d => d,
    };
    while before > 0 || after > 0 {
        let filled = total - before - after;
        let chunk = if include_edge {
            filled / period * period
        } else {
            (filled - 1) / (period - 1) * (period - 1)
        };
        let skip = usize::from(!include_edge);
        let mirrored = |from: usize, n: usize, edge: usize| -> Result<Array> {
            let edge = roi.slice(axis, edge, 1, 1)?.astype(dt)?;
            let part = roi.slice(axis, from, -1, n)?.astype(dt)?;
            let twice = call(Ufunc::Add, &[Arg::Array(&edge), Arg::Array(&edge)], None)?.array;
            Ok(call(
                Ufunc::Subtract,
                &[Arg::Array(&twice), Arg::Array(&part)],
                None,
            )?
            .array)
        };
        if before > 0 {
            let n = chunk.min(before);
            let part = mirrored(before + skip + n - 1, n, before)?;
            pad_area(roi, axis, before - n, n, &part)?;
            before -= n;
        }
        if after > 0 {
            let n = chunk.min(after);
            let end = total - after;
            let part = mirrored(end - 1 - skip, n, end - 1)?;
            pad_area(roi, axis, end, n, &part)?;
            after -= n;
        }
    }
    Ok(())
}

fn concat_axis(arrays: &[&Array], axis: usize) -> Result<Array> {
    let first = arrays.first().ok_or(Error::Empty)?;
    let ndim = first.ndim();
    if axis >= ndim {
        return Err(Error::AxisOutOfRange { axis, ndim });
    }
    let mut dtype = first.dtype();
    let mut out_shape = first.shape().to_vec();
    out_shape[axis] = 0;

    for &arr in arrays {
        if arr.ndim() != ndim {
            return Err(Error::ShapeMismatch);
        }
        for (d, (&a_dim, &b_dim)) in first.shape().iter().zip(arr.shape()).enumerate() {
            if d != axis && a_dim != b_dim {
                return Err(Error::ShapeMismatch);
            }
        }
        dtype = promote_types(dtype, arr.dtype())?;
        out_shape[axis] = out_shape[axis]
            .checked_add(arr.shape()[axis])
            .ok_or(Error::Overflow)?;
    }
    crate::datetime::join_check(arrays, dtype, Casting::SameKind)?;

    let out = Array::zeros(dtype, &out_shape, Order::C)?;
    let mut offset = 0usize;
    for &arr in arrays {
        let len = arr.shape()[axis];
        if len > 0 && !out.is_empty() {
            let dst = out.slice(axis, offset, 1, len)?;
            cast_into_array(arr, &dst, false)?;
        }
        offset += len;
    }
    Ok(out)
}

fn take_axis_indices(src: &Array, indices: &[usize], axis: usize, order: Order) -> Result<Array> {
    let mut out_shape = src.shape().to_vec();
    out_shape[axis] = indices.len();
    if order == Order::C && src.dtype().is_numeric() {
        // The gather kernel of `take`, not a copy per sub-array.
        let at: Vec<i64> = indices.iter().map(|&i| i as i64).collect();
        let at = Array::from_vec(at, &[indices.len()])?;
        let out = src.take(&at, Some(axis as isize))?;
        return Ok(if out.is_c_contiguous() {
            out
        } else {
            out.try_copy(Order::C)?
        });
    }
    let out = Array::zeros(src.dtype(), &out_shape, order)?;
    if out.is_empty() {
        return Ok(out);
    }
    for (dst_i, &src_i) in indices.iter().enumerate() {
        let dst_slab = out.slice(axis, dst_i, 1, 1)?;
        let src_slab = src.slice(axis, src_i, 1, 1)?;
        copy_same_dtype(&dst_slab, &src_slab)?;
    }
    Ok(out)
}

/// Appends `values` to the end of `a` along `axis` (or flattened if `None`, `numpy.append`).
pub fn append(a: &Array, values: &Array, axis: Option<isize>) -> Result<Array> {
    match axis {
        None => {
            let rows = [&ravel_c(a)?, &ravel_c(values)?];
            if a.dtype() == values.dtype() && a.dtype().is_numeric() {
                return crate::shape::concatenate(&rows, Some(0));
            }
            concat_axis(&rows, 0)
        }
        Some(ax) => {
            let axis = resolve_axis(ax, a.ndim())?;
            concat_axis(&[a, values], axis)
        }
    }
}

/// Returns a new array with sub-arrays along `axis` deleted (`numpy.delete`).
pub fn delete(a: &Array, drop: &[usize], axis: Option<isize>) -> Result<Array> {
    let (src, ax) = match axis {
        None => (ravel_c(a)?, 0),
        Some(ax) => (a.clone(), resolve_axis(ax, a.ndim())?),
    };
    let dim = src.shape()[ax];
    let mut keep = vec![true; dim];
    for &i in drop {
        *keep.get_mut(i).ok_or(Error::IndexOutOfRange {
            index: i as isize,
            axis: ax,
            len: dim,
        })? = false;
    }
    if src.ndim() == 1 && src.dtype().is_numeric() {
        // The kept runs copied as slices.
        let src = c_order(&src)?;
        let n = keep.iter().filter(|&&k| k).count();
        with_item!(src.dtype(), T => {
            let s = src.as_slice::<T>().expect("C order");
            let mut out: Vec<T> = Vec::with_capacity(n);
            let mut i = 0;
            while i < dim {
                let start = i;
                while i < dim && keep[i] {
                    i += 1;
                }
                out.extend_from_slice(&s[start..i]);
                while i < dim && !keep[i] {
                    i += 1;
                }
            }
            return Array::from_vec(out, &[n]);
        });
    }
    let at: Vec<usize> = (0..dim).filter(|&i| keep[i]).collect();
    let order = if src.is_f_contiguous() && !src.is_c_contiguous() {
        Order::F
    } else {
        Order::C
    };
    take_axis_indices(&src, &at, ax, order)
}

/// Inserts `values` before indices `at` along `axis` (`numpy.insert`).
///
/// With a single position, all of `values` go before it: the first axis of `values` is the inserted
/// one when `one` is set (a scalar index), else it is `axis` (a list of one index). Several
/// positions, in any order, take one value each.
pub fn insert(
    a: &Array,
    at: &[usize],
    one: bool,
    values: &Array,
    axis: Option<isize>,
) -> Result<Array> {
    let (src, ax) = match axis {
        None => (ravel_c(a)?, 0),
        Some(ax) => (a.clone(), resolve_axis(ax, a.ndim())?),
    };
    let ndim = src.ndim();
    let dim = src.shape()[ax];
    if one && at.len() != 1 {
        return Err(Error::InvalidValue);
    }
    if let Some(&i) = at.iter().find(|&&i| i > dim) {
        return Err(Error::IndexOutOfRange {
            index: i as isize,
            axis: ax,
            len: dim,
        });
    }
    let mut v = cast_checked_array(values, src.dtype())?;
    let block = at.len() == 1;
    if block {
        let k = ndim
            .checked_sub(v.ndim())
            .ok_or_else(|| Error::no_broadcast(values.shape(), src.shape()))?;
        let mut shape = vec![1usize; k];
        shape.extend_from_slice(v.shape());
        let mut strides = vec![0isize; k];
        strides.extend_from_slice(v.strides());
        if one {
            shape[..=ax].rotate_left(1);
            strides[..=ax].rotate_left(1);
        }
        v = v.view(0, &shape, &strides)?;
    }
    let count = if block { v.shape()[ax] } else { at.len() };
    let mut out_shape = src.shape().to_vec();
    out_shape[ax] = dim.checked_add(count).ok_or(Error::Overflow)?;
    let mut val_shape = out_shape.clone();
    val_shape[ax] = count;
    let v = v.broadcast_to(&val_shape).map_err(|_| {
        Error::Value(format!(
            "shape mismatch: value array of shape {} could not be broadcast to indexing result of \
             shape {}",
            shape_text(values.shape()),
            shape_text(&val_shape)
        ))
    })?;
    let order = if axis.is_some() && src.is_f_contiguous() && !src.is_c_contiguous() {
        Order::F
    } else {
        Order::C
    };
    // Where each position of the output comes from: the array, or the values. Positions in
    // `at` are taken in order, ties in the order given.
    let order_of_values: Vec<usize> = if block {
        Vec::new()
    } else {
        let mut sorted: Vec<usize> = (0..at.len()).collect();
        sorted.sort_by_key(|&k| at[k]);
        sorted
    };
    // Runs of the array (`true`, start, length) and single values (`false`, index, 1).
    let mut runs: Vec<(bool, usize, usize)> = Vec::new();
    if block {
        runs.push((true, 0, at[0]));
        runs.extend((0..count).map(|j| (false, j, 1)));
        runs.push((true, at[0], dim - at[0]));
    } else {
        let mut prev = 0;
        for &k in &order_of_values {
            runs.push((true, prev, at[k] - prev));
            runs.push((false, k, 1));
            prev = at[k];
        }
        runs.push((true, prev, dim - prev));
    }
    runs.retain(|&(_, _, len)| len > 0);
    let n = out_shape[ax];

    if ndim == 1 && src.dtype().is_numeric() && n > 0 {
        // The runs copied as slices, with the values between them.
        let (src, v) = (c_order(&src)?, v.try_copy(Order::C)?);
        with_item!(src.dtype(), T => {
            let s = src.as_slice::<T>().expect("C order");
            let vals = v.as_slice::<T>().expect("C order");
            let mut out: Vec<T> = Vec::with_capacity(n);
            for &(from_src, i, len) in &runs {
                out.extend_from_slice(if from_src { &s[i..i + len] } else { &vals[i..i + 1] });
            }
            return Array::from_vec(out, &[n]);
        });
    }
    let out = Array::zeros(src.dtype(), &out_shape, order)?;
    if out.is_empty() {
        return Ok(out);
    }
    let from = runs
        .into_iter()
        .flat_map(|(from_src, i, len)| (i..i + len).map(move |i| (from_src, i)));
    for (k, (from_src, i)) in from.enumerate() {
        let part = if from_src { &src } else { &v };
        let dst_slab = out.slice(ax, k, 1, 1)?;
        let src_slab = part.slice(ax, i, 1, 1)?;
        copy_same_dtype(&dst_slab, &src_slab)?;
    }
    Ok(out)
}

/// Returns a new array with `shape`, repeating `a` cyclically in row-major order (`numpy.resize`).
pub fn resize(a: &Array, shape: &[usize]) -> Result<Array> {
    let out = Array::zeros(a.dtype(), shape, Order::C)?;
    let out_len = out.len();
    let src_len = a.len();
    if out_len == 0 || src_len == 0 {
        return Ok(out);
    }
    if !a.dtype().is_numeric() {
        let at: Vec<usize> = (0..out_len).collect();
        put_at(&out, &at, a, at.iter().map(|i| i % src_len).collect())?;
        return Ok(out);
    }
    with_item!(a.dtype(), T => {
        let flat = ravel_c(a)?;
        let src = flat.as_slice::<T>().ok_or(Error::InvalidValue)?;
        let mut data = Vec::with_capacity(out_len);
        while data.len() < out_len {
            let take = src_len.min(out_len - data.len());
            data.extend_from_slice(&src[..take]);
        }
        Array::from_vec(data, shape)
    })
}

/// The bytes of `a` with two new last axes: the numbers in an element (2 for complex) and the
/// bytes of each.
fn number_bytes(a: &Array) -> Result<Array> {
    let parts = match a.dtype().native() {
        DType::Str(n) => n as usize,
        d if d.is_complex() => 2,
        _ => 1,
    };
    let size = a.itemsize() / parts.max(1);
    let shape: Vec<usize> = a.shape().iter().copied().chain([parts, size]).collect();
    let strides: Vec<isize> = a
        .strides()
        .iter()
        .copied()
        .chain([size as isize, 1])
        .collect();
    a.view_with_dtype(DType::U8, 0, &shape, &strides)
}

/// `a` with the bytes of every number in reverse order (`ndarray.byteswap`); the parts of a
/// complex number are swapped separately.
///
/// ```
/// use numers::{Array, manip::byteswap};
///
/// let a = Array::from_vec(vec![1i16, 256], &[2])?;
/// assert_eq!(byteswap(&a)?.to_vec::<i16>(), Some(vec![256, 1]));
/// # Ok::<(), numers::Error>(())
/// ```
pub fn byteswap(a: &Array) -> Result<Array> {
    let a = &a.with_width()?;
    if matches!(a.dtype(), DType::Bytes(_) | DType::Opaque { .. }) {
        return a.try_copy_with(CopyOrder::K); // single bytes have no order
    }
    if a.dtype().fields().is_some() {
        // Every field, whatever its byte order.
        let mut bytes = a.element_bytes().concat();
        crate::byteorder::swap_bytes(a.dtype().native().swapped(), &mut bytes);
        return Array::from_bytes(a.dtype(), a.shape(), &bytes);
    }
    let out = Array::alloc_k_order(a.dtype(), a.shape(), &[a])?;
    let size = number_bytes(a)?.shape().last().copied().unwrap_or(1);
    if !crate::kernels::shape::byteswap_into(a, &out, size) {
        copy_same_dtype(&number_bytes(&out)?, &number_bytes(a)?.flip(Some(&[-1]))?)?;
    }
    Ok(out)
}

/// [`byteswap`] in place.
pub fn byteswap_in_place(a: ArrayMut<'_>) -> Result<()> {
    let a = a.get();
    check_writable(a)?;
    copy_same_dtype(a, &byteswap(a)?)
}

/// Gives `a` another shape in place (`ndarray.resize`): its elements in memory order, cut off or
/// followed by zeros. Unlike [`resize`], nothing is repeated.
///
/// Fails if `a` is not contiguous ([`Error::InvalidValue`]) and, when the number of elements
/// changes and `refcheck` is set, if its memory is used by another array or exported
/// ([`Error::Shared`]). Without `refcheck` the other users keep the old memory.
///
/// ```
/// use numers::{Array, Error, manip::resize_in_place};
///
/// let mut a = Array::from_vec(vec![1i64, 2, 3, 4], &[2, 2])?;
/// resize_in_place(&mut a, &[2, 3], true)?;
/// assert_eq!(a.to_vec::<i64>(), Some(vec![1, 2, 3, 4, 0, 0]));
/// let view = a.t();
/// assert_eq!(resize_in_place(&mut a, &[2], true), Err(Error::Shared));
/// # drop(view);
/// # Ok::<(), numers::Error>(())
/// ```
pub fn resize_in_place(a: &mut Array, shape: &[usize], refcheck: bool) -> Result<()> {
    let order = match (a.is_c_contiguous(), a.is_f_contiguous()) {
        (true, _) => Order::C,
        (false, true) => Order::F,
        _ => return Err(Error::InvalidValue),
    };
    let len = checked_count(shape).ok_or(Error::Overflow)?;
    if len == a.len() {
        *a = reshape(a, shape, order, Some(false))?;
        return Ok(());
    }
    if a.storage().is_mapped() {
        // The new memory would no longer be the file's.
        return Err(Error::value(
            "cannot resize this array: it does not own its data",
        ));
    }
    if refcheck && (std::sync::Arc::strong_count(a.storage()) > 1 || a.storage().exports() > 0) {
        return Err(Error::Shared);
    }
    let mut out = Array::zeros(a.dtype(), shape, order)?;
    let keep = len.min(a.len());
    if keep > 0 {
        let flat = |x: &Array, n| reshape(x, &[n], order, Some(false))?.slice(0, 0, 1, keep);
        copy_same_dtype(&flat(&out, len)?, &flat(a, a.len())?)?;
    }
    if !a.is_writeable() {
        out.set_read_only();
    }
    *a = out;
    Ok(())
}

fn any_truthy(a: &Array) -> Result<bool> {
    if a.is_empty() {
        return Ok(false);
    }
    let mut a = a.to_native()?;
    if a.dtype() == DType::F128 {
        a = a.astype(DType::Bool)?;
    }
    let mut found = false;
    match a.dtype() {
        DType::Bool => a.for_each_strided::<RawBool>(|v| found |= bool::from(v))?,
        DType::I8 => a.for_each_strided::<i8>(|v| found |= v != 0)?,
        DType::U8 => a.for_each_strided::<u8>(|v| found |= v != 0)?,
        DType::I16 => a.for_each_strided::<i16>(|v| found |= v != 0)?,
        DType::U16 => a.for_each_strided::<u16>(|v| found |= v != 0)?,
        DType::I32 => a.for_each_strided::<i32>(|v| found |= v != 0)?,
        DType::U32 => a.for_each_strided::<u32>(|v| found |= v != 0)?,
        DType::I64 => a.for_each_strided::<i64>(|v| found |= v != 0)?,
        DType::U64 => a.for_each_strided::<u64>(|v| found |= v != 0)?,
        DType::F16 => a.for_each_strided::<crate::half::f16>(|v| found |= v.to_f32() != 0.0)?,
        DType::F32 => a.for_each_strided::<f32>(|v| found |= v != 0.0)?,
        DType::F64 => a.for_each_strided::<f64>(|v| found |= v != 0.0)?,
        DType::C64 => {
            a.for_each_strided::<Complex<f32>>(|v| found |= v.re != 0.0 || v.im != 0.0)?
        }
        DType::C128 => {
            a.for_each_strided::<Complex<f64>>(|v| found |= v.re != 0.0 || v.im != 0.0)?
        }
        d @ crate::dtype::not_numeric!() => {
            return Err(Error::NotYet {
                op: "trim_zeros",
                dtype: d,
            });
        }
    }
    Ok(found)
}

/// Returns a zero-copy view of `a` with leading and/or trailing zero slices trimmed along `axes`
/// (`numpy.trim_zeros`).
pub fn trim_zeros(a: &Array, axes: &[usize], front: bool, back: bool) -> Result<Array> {
    let ndim = a.ndim();
    if ndim == 0 || axes.iter().any(|&ax| ax >= ndim) {
        return Err(Error::InvalidValue);
    }
    if a.dtype().native() != DType::F128 {
        a.dtype().native().numeric("trim_zeros")?;
    }
    let mut cur = a.view(0, a.shape(), a.strides())?;
    if cur.is_empty() {
        return Ok(cur);
    }
    for &ax in axes {
        let len = cur.shape()[ax];
        let mut s = 0usize;
        let mut e = len;
        if front {
            while s < e && !any_truthy(&cur.slice(ax, s, 1, 1)?)? {
                s += 1;
            }
        }
        if back {
            while e > s && !any_truthy(&cur.slice(ax, e - 1, 1, 1)?)? {
                e -= 1;
            }
        }
        cur = cur.slice(ax, s, 1, e - s)?;
    }
    Ok(cur)
}

/// Fills the main diagonal of `a` (`ndim >= 2`) cyclically with values from `val`
/// (`numpy.fill_diagonal`).
pub fn fill_diagonal(a: ArrayMut<'_>, val: &Array, wrap: bool) -> Result<()> {
    let a = a.get();
    let shape = a.shape();
    let ndim = shape.len();
    if ndim < 2 {
        return Err(Error::value("array must be at least 2-d"));
    }
    if ndim > 2 && shape.windows(2).any(|w| w[0] != w[1]) {
        return Err(Error::value(
            "All dimensions of input must be of equal length",
        ));
    }
    check_writable(a)?;
    if !a.dtype().is_numeric() {
        let step = a.shape().iter().rev().scan(1, |n, &d| {
            let s = *n;
            *n *= d;
            Some(s)
        });
        let step: usize = step.sum();
        let end = if ndim == 2 && !wrap {
            (shape[1] * shape[1]).min(a.len())
        } else {
            a.len()
        };
        let at: Vec<usize> = (0..end).step_by(step.max(1)).collect();
        return put_cyclic(a, &at, val, |k, _| k);
    }
    let safe_val = detach_if_shares(a, val)?;
    let casted = cast_checked_array(&safe_val, a.dtype())?;
    let mut vals = Vec::with_capacity(casted.len());
    casted.for_each_scalar(|_, s| vals.push(s))?;
    if vals.is_empty() || a.is_empty() {
        return Ok(());
    }

    if ndim == 2 {
        let (rows, cols) = (shape[0], shape[1]);
        let step_rows = if wrap { cols + 1 } else { rows };
        let mut r = 0usize;
        let mut k = 0usize;
        while r < rows {
            let count = (rows - r).min(cols);
            for i in 0..count {
                a.write_scalar(&[r + i, i], vals[k % vals.len()])?;
                k += 1;
            }
            if !wrap {
                break;
            }
            r += step_rows;
        }
        return Ok(());
    }

    let count = *shape.iter().min().unwrap_or(&0);
    let mut coord = vec![0usize; ndim];
    for i in 0..count {
        coord.fill(i);
        a.write_scalar(&coord, vals[i % vals.len()])?;
    }
    Ok(())
}

/// Convenience wrapper for [`fill_diagonal`] with a [`Scalar`] value.
pub fn fill_diagonal_scalar(a: ArrayMut<'_>, val: Scalar, wrap: bool) -> Result<()> {
    let a = a.get();
    let arr = Array::from_scalar(val)?;
    fill_diagonal(ArrayMut::alias(a), &arr, wrap)
}

/// Indices of non-zero elements, one row per non-zero coordinate (`numpy.argwhere`).
pub fn argwhere(a: &Array) -> Result<Array> {
    let ndim = a.ndim();
    let pos = true_positions(a)?;
    let count = pos.len();
    if ndim == 1 {
        return intp_from_isize(pos.into_iter().map(|p| p as isize).collect(), &[count, 1]);
    }
    let cols = unravel_positions(&pos, a.shape());
    let mut coords = Vec::with_capacity(count * ndim);
    for i in 0..count {
        coords.extend(cols.iter().map(|c| c[i] as isize));
    }
    intp_from_isize(coords, &[count, ndim])
}

/// Elements of `a` where flattened `cond` is true (`numpy.extract`).
pub fn extract(cond: &Array, a: &Array) -> Result<Array> {
    compress(&ravel_c(cond)?, a, None)
}

/// Selected slices of `a` along `axis` where `cond` is true (`numpy.compress`).
pub fn compress(cond: &Array, a: &Array, axis: Option<isize>) -> Result<Array> {
    if cond.ndim() != 1 {
        return Err(Error::value("condition must be a 1-d array"));
    }
    let (src, ax) = match axis {
        None => (ravel_c(a)?, 0),
        Some(ax) => (a.clone(), resolve_axis(ax, a.ndim())?),
    };
    if src.dtype().is_numeric() {
        return compress_mask(cond, &src, ax);
    }
    let at = true_positions(cond)?;
    let len = src.shape()[ax];
    if let Some(&i) = at.iter().find(|&&i| i >= len) {
        return Err(Error::IndexOutOfRange {
            index: i as isize,
            axis: ax,
            len,
        });
    }
    take_axis_indices(&src, &at, ax, Order::C)
}

/// [`compress`] of plain numbers: the slices of `src` along `axis` where `cond` is true.
fn compress_mask(cond: &Array, src: &Array, axis: usize) -> Result<Array> {
    let t = truths(cond)?;
    let mb = bools(&t);
    let len = src.shape()[axis];
    if mb.len() > len
        && let Some(i) = mb[len..].iter().position(|b| b.0 != 0)
    {
        return Err(Error::IndexOutOfRange {
            index: (len + i) as isize,
            axis,
            len,
        });
    }
    let mb = &mb[..mb.len().min(len)];
    let block: usize = src.shape()[axis + 1..].iter().product();
    let count = mask::count(mb);
    let mut shape = src.shape().to_vec();
    shape[axis] = count;
    let src = c_order(src)?;
    let mut out = Array::empty(src.dtype(), &shape, Order::C)?;
    if out.is_empty() {
        return Ok(out);
    }
    with_item!(src.dtype(), T => {
        let s = src.as_slice::<T>().expect("C order");
        let o = out.as_mut_slice::<T>().expect("a new array");
        for (row, part) in o.chunks_exact_mut(count * block).enumerate() {
            let from = row * len * block;
            mask::select(&s[from..from + mb.len() * block], mb, block, part);
        }
    });
    Ok(out)
}

/// Constructs an array from an index array and a sequence of choice arrays (`numpy.choose`).
pub fn choose(idx: &Array, choices: &[Array], mode: IndexMode) -> Result<Array> {
    if choices.is_empty() {
        return Err(Error::value("0-length sequence."));
    }
    if !is_index_dtype(idx.dtype()) {
        return Err(Error::CastError {
            from: idx.dtype(),
            to: INTP,
        });
    }
    let ops: Vec<Operand> = choices.iter().map(|c| Operand::Array(c.dtype())).collect();
    let dtype = result_type(&ops)?;
    let cast: Vec<Array> = choices
        .iter()
        .map(|c| cast_checked_array(c, dtype))
        .collect::<Result<_>>()?;

    let mut shapes: Vec<&[usize]> = Vec::with_capacity(cast.len() + 1);
    shapes.push(idx.shape());
    for c in &cast {
        shapes.push(c.shape());
    }
    let out_shape = broadcast_many(&shapes)?;
    crate::memory::elements::<i64>(&out_shape)?;

    let b_idx = idx.broadcast_to(&out_shape)?;
    let b_choices: Vec<Array> = cast
        .iter()
        .map(|c| c.broadcast_to(&out_shape))
        .collect::<Result<_>>()?;

    if !dtype.is_numeric() {
        let mut picks = vec![Vec::new(); b_choices.len()];
        for (at, &raw) in read_indices_i64(&b_idx)?.iter().enumerate() {
            let c = resolve_index(raw, b_choices.len(), mode)
                .map_err(|_| Error::value("invalid entry in choice array"))?;
            picks[c].push(at);
        }
        return pick(dtype, &out_shape, b_choices.iter().zip(picks));
    }
    // Up to 8 choices: each C-contiguous in the output's shape (copied if needed), then the
    // elements copied by bytes.
    if b_choices.len() <= 8 {
        let mut which = Vec::with_capacity(b_idx.len());
        for &raw in read_indices_i64(&b_idx)?.iter() {
            let c = resolve_index(raw, b_choices.len(), mode)
                .map_err(|_| Error::value("invalid entry in choice array"))?;
            which.push(c as u8);
        }
        let flat: Vec<Array> = b_choices
            .iter()
            .map(|c| {
                if c.is_c_contiguous() {
                    Ok(c.clone())
                } else {
                    c.try_copy(Order::C)
                }
            })
            .collect::<Result<_>>()?;
        let out = Array::empty(dtype, &out_shape, Order::C)?;
        crate::kernels::shape::choose_flat(&out, &which, &flat);
        return Ok(out);
    }
    let mut out_scalars = Vec::with_capacity(b_idx.len());
    let mut err: Option<Error> = None;
    b_idx.for_each_scalar(|coord, s| {
        if err.is_some() {
            return;
        }
        let raw = s.to_i64().expect("integer index");
        match resolve_index(raw, b_choices.len(), mode) {
            Ok(c) => match b_choices[c].get_scalar(coord) {
                Ok(v) => out_scalars.push(v),
                Err(e) => err = Some(e),
            },
            Err(_) => err = Some(Error::value("invalid entry in choice array")),
        }
    })?;
    if let Some(e) = err {
        return Err(e);
    }
    vec_from_scalars(out_scalars, dtype, &out_shape)
}

/// Elements chosen from `choices` depending on boolean `conds`, falling back to `default`
/// (`numpy.select`).
pub fn select(conds: &[Array], choices: &[Array], default: Scalar) -> Result<Array> {
    select_with(conds, choices, &Array::from_scalar(default)?)
}

/// [`select`] with an array of defaults, which broadcasts with the rest.
pub fn select_with(conds: &[Array], choices: &[Array], default: &Array) -> Result<Array> {
    if conds.len() != choices.len() {
        return Err(Error::value(
            "list of cases must be same length as list of conditions",
        ));
    }
    if conds.is_empty() {
        return Err(Error::value(
            "select with an empty condition list is not possible",
        ));
    }
    if let Some(i) = conds.iter().position(|c| c.dtype() != DType::Bool) {
        return Err(Error::Type(format!(
            "invalid entry {i} in condlist: should be boolean ndarray"
        )));
    }
    let mut ops: Vec<Operand> = choices.iter().map(|c| Operand::Array(c.dtype())).collect();
    ops.push(Operand::Array(default.dtype()));
    let dtype = result_type(&ops)?;
    let default = cast_checked_array(default, dtype)?;
    let cast: Vec<Array> = choices
        .iter()
        .map(|c| cast_checked_array(c, dtype))
        .collect::<Result<_>>()?;

    let mut shapes: Vec<&[usize]> = Vec::with_capacity(conds.len() + cast.len());
    for c in conds {
        shapes.push(c.shape());
    }
    for ch in cast.iter().chain([&default]) {
        shapes.push(ch.shape());
    }
    let out_shape = broadcast_many(&shapes)?;
    crate::memory::elements::<Scalar>(&out_shape)?;
    let b_default = default.broadcast_to(&out_shape)?;

    let b_conds: Vec<Array> = conds
        .iter()
        .map(|c| c.broadcast_to(&out_shape))
        .collect::<Result<_>>()?;
    let b_choices: Vec<Array> = cast
        .iter()
        .map(|c| c.broadcast_to(&out_shape))
        .collect::<Result<_>>()?;

    if !dtype.is_numeric() {
        let total: usize = out_shape.iter().product();
        let mut cond_flags: Vec<Vec<RawBool>> = Vec::with_capacity(b_conds.len());
        for c in &b_conds {
            cond_flags.push(c.values::<RawBool>()?);
        }
        let hit = |flat: usize| cond_flags.iter().position(|c| bool::from(c[flat]));
        let mut picks = vec![Vec::new(); b_choices.len() + 1];
        for at in 0..total {
            picks[hit(at).unwrap_or(b_choices.len())].push(at);
        }
        return pick(
            dtype,
            &out_shape,
            b_choices.iter().chain([&b_default]).zip(picks),
        );
    }
    // As NumPy does it: the default, then each choice where its condition holds, the last first,
    // so that the first condition that holds wins.
    let out = b_default.try_copy(Order::C)?;
    for (cond, choice) in b_conds.iter().zip(&b_choices).rev() {
        copyto(ArrayMut::alias(&out), choice, Casting::No, Some(cond))?;
    }
    Ok(out)
}

/// An array of `shape` with the elements of each choice at the positions picked for it.
fn pick<'a>(
    dtype: DType,
    shape: &[usize],
    picks: impl Iterator<Item = (&'a Array, Vec<usize>)>,
) -> Result<Array> {
    let out = Array::zeros(dtype, shape, Order::C)?;
    for (choice, at) in picks {
        put_at(&out, &at, choice, at.clone())?;
    }
    Ok(out)
}

/// Writes `vals` to the flat positions `at` of `a`, of any dtype: to the `k`-th position `p` the
/// value `which(k, p)`, counted around.
fn put_cyclic(
    a: &Array,
    at: &[usize],
    vals: &Array,
    which: impl Fn(usize, usize) -> usize,
) -> Result<()> {
    let v = flat_values(a, vals)?;
    if v.is_empty() || at.is_empty() {
        return Ok(());
    }
    let from = at.iter().enumerate().map(|(k, &p)| which(k, p) % v.len());
    put_at(a, at, &v, from.collect())
}

/// `vals` cast to the dtype of `a`, flat in C order, apart from any memory of `a`.
fn flat_values(a: &Array, vals: &Array) -> Result<Array> {
    let safe = detach_if_shares(a, vals)?;
    c_order(&ravel_c(&cast_checked_array(&safe, a.dtype())?)?)
}

fn values_for(a: &Array, vals: &Array) -> Result<Vec<Scalar>> {
    let safe = detach_if_shares(a, vals)?;
    let casted = cast_checked_array(&safe, a.dtype())?;
    let mut out = Vec::with_capacity(casted.len());
    casted.for_each_scalar(|_, s| out.push(s))?;
    Ok(out)
}

/// Replaces specified flat elements of `a` with `vals` cyclically (`numpy.put`). Without values
/// nothing changes.
pub fn put(a: ArrayMut<'_>, ind: &Array, vals: &Array, mode: IndexMode) -> Result<()> {
    let a = a.get();
    check_writable(a)?;
    let flat_ind = match ind.as_slice::<i64>() {
        Some(at) if !ind.shares_storage(a) => Cow::Borrowed(at),
        _ => Cow::Owned(read_indices_i64(ind)?),
    };
    // Numbers into a C-contiguous array: the values cast once into a C-contiguous array, then
    // copied by bytes.
    let fast = a.dtype().is_numeric() && a.is_c_contiguous();
    let cast = if fast {
        let c = cast_checked_array(&detach_if_shares(a, vals)?, a.dtype())?;
        Some(if c.is_c_contiguous() {
            c
        } else {
            c.try_copy(Order::C)?
        })
    } else {
        None
    };
    let v = if a.dtype().is_numeric() && !fast {
        values_for(a, vals)?
    } else {
        Vec::new()
    };
    if flat_ind.is_empty() || vals.is_empty() {
        return Ok(());
    }
    let total = a.len();
    if total == 0 {
        return Err(Error::index("cannot replace elements of an empty array"));
    }
    let last = total as i64 - 1;
    let usual = flat_ind
        .iter()
        .fold(true, |ok, &raw| ok & (raw >= 0) & (raw <= last));
    let resolved: Vec<usize> = if usual {
        flat_ind.iter().map(|&at| at as usize).collect()
    } else {
        let resolve = |&raw: &i64| {
            let adj = if mode == IndexMode::Raise && raw < 0 {
                raw + total as i64
            } else {
                raw
            };
            resolve_index(adj, total, mode).map_err(|_| Error::IndexOutOfRange {
                index: raw as isize,
                axis: 0,
                len: total,
            })
        };
        flat_ind.iter().map(resolve).collect::<Result<_>>()?
    };
    if !a.dtype().is_numeric() {
        return put_cyclic(a, &resolved, vals, |k, _| k);
    }
    if let Some(c) = cast {
        crate::kernels::shape::put_flat(a, &resolved, &c);
        return Ok(());
    }
    let mut coord = vec![0usize; a.ndim()];
    for (k, &pos) in resolved.iter().enumerate() {
        flat_to_coord(pos, a.shape(), &mut coord);
        a.write_scalar(&coord, v[k % v.len()])?;
    }
    Ok(())
}

/// Convenience wrapper for [`put`] with a [`Scalar`] value.
pub fn put_scalar(a: ArrayMut<'_>, ind: &Array, val: Scalar, mode: IndexMode) -> Result<()> {
    let a = a.get();
    let arr = Array::from_scalar(val)?;
    put(ArrayMut::alias(a), ind, &arr, mode)
}

/// Changes elements of `a` based on conditional `mask` and `vals` (`numpy.place`).
pub fn place(a: ArrayMut<'_>, mask: &Array, vals: &Array) -> Result<()> {
    let a = a.get();
    check_writable(a)?;
    if mask.len() != a.len() {
        return Err(Error::value("place: mask and data must be the same size"));
    }
    let mask = &reshape(mask, a.shape(), Order::C, None)?;
    let safe_mask = detach_if_shares(a, mask)?;
    let bool_mask = cast_checked_array(&safe_mask, DType::Bool)?;
    if !a.dtype().is_numeric() {
        let at = true_positions(&bool_mask)?;
        if vals.is_empty() && !at.is_empty() {
            return Err(Error::value("Cannot insert from an empty array!"));
        }
        return put_cyclic(a, &at, vals, |k, _| k);
    }
    if a.is_c_contiguous() {
        let t = truths(&bool_mask)?;
        let mb = bools(&t);
        let count = mask::count(mb);
        if count == 0 {
            return Ok(());
        }
        let v = flat_values(a, vals)?;
        if v.is_empty() {
            return Err(Error::value("Cannot insert from an empty array!"));
        }
        let flat = reshape(a, &[a.len()], Order::C, Some(false))?;
        with_item!(a.dtype(), T => {
            let vs = v.as_slice::<T>().expect("C order");
            if let [one] = vs {
                flat.update_rows::<T>(0, |_, d| mask::fill(d, mb, 1, *one))?;
                return Ok(());
            }
            let src: Cow<[T]> = if vs.len() >= count {
                Cow::Borrowed(&vs[..count])
            } else {
                Cow::Owned(vs.iter().cycle().take(count).copied().collect())
            };
            flat.update_rows::<T>(0, |_, d| mask::place(d, mb, 1, &src))?;
        });
        return Ok(());
    }
    let v = values_for(a, vals)?;
    let mut k = 0usize;
    let mut err: Option<Error> = None;
    bool_mask.for_each_scalar(|coord, s| {
        if err.is_some() {
            return;
        }
        if s.to_bool() {
            if v.is_empty() {
                err = Some(Error::value("Cannot insert from an empty array!"));
                return;
            }
            if let Err(e) = a.write_scalar(coord, v[k % v.len()]) {
                err = Some(e);
            }
            k += 1;
        }
    })?;
    if let Some(e) = err {
        return Err(e);
    }
    Ok(())
}

/// Changes elements of `a` based on `mask` and `vals`, indexing `vals` by flat position
/// (`numpy.putmask`).
pub fn putmask(a: ArrayMut<'_>, mask: &Array, vals: &Array) -> Result<()> {
    let a = a.get();
    check_writable(a)?;
    let b_mask = if mask.ndim() == 0 {
        mask.broadcast_to(a.shape())?
    } else if mask.len() == a.len() {
        reshape(mask, a.shape(), Order::C, None)?
    } else {
        return Err(Error::value("putmask: mask and data must be the same size"));
    };
    let safe_mask = detach_if_shares(a, &b_mask)?;
    // Times and raw bytes do not cast safely into another kind, though `astype` casts them.
    let raw = a.dtype() == DType::Bool && matches!(vals.dtype(), DType::Opaque { .. });
    if raw || vals.dtype().is_time() && !a.dtype().is_time() {
        return Err(Error::Type(format!(
            "Cannot cast array data from dtype('{}') to dtype('{}') according to the rule 'safe'",
            vals.dtype().typestr(),
            a.dtype().typestr()
        )));
    }
    let bool_mask = cast_checked_array(&safe_mask, DType::Bool)?;
    if !a.dtype().is_numeric() {
        return put_cyclic(a, &true_positions(&bool_mask)?, vals, |_, p| p);
    }
    if a.is_c_contiguous() {
        let v = flat_values(a, vals)?;
        if v.is_empty() {
            return Ok(());
        }
        let t = truths(&bool_mask)?;
        let mb = bools(&t);
        let flat = reshape(a, &[a.len()], Order::C, Some(false))?;
        with_item!(a.dtype(), T => {
            let vs = v.as_slice::<T>().expect("C order");
            flat.update_rows::<T>(0, |_, d| mask::blend(d, mb, vs))?;
        });
        return Ok(());
    }
    let v = values_for(a, vals)?;
    if v.is_empty() {
        return Ok(());
    }
    let mut k = 0usize;
    let mut err: Option<Error> = None;
    bool_mask.for_each_scalar(|coord, s| {
        if err.is_some() {
            return;
        }
        if s.to_bool()
            && let Err(e) = a.write_scalar(coord, v[k % v.len()])
        {
            err = Some(e);
        }
        k += 1;
    })?;
    if let Some(e) = err {
        return Err(e);
    }
    Ok(())
}

fn check_along_axis(idx: &Array) -> Result<()> {
    if !is_index_dtype(idx.dtype()) {
        return Err(Error::index("`indices` must be an integer array"));
    }
    Ok(())
}

fn along_axis_ndim() -> Error {
    Error::value("`indices` and `arr` must have the same number of dimensions")
}

/// Gathers values from `a` along `axis` at 1-D slices specified by `idx` (`numpy.take_along_axis`).
pub fn take_along_axis(a: &Array, idx: &Array, axis: Option<isize>) -> Result<Array> {
    check_along_axis(idx)?;
    let (src, ax) = match axis {
        None if idx.ndim() == 1 => (ravel_c(a)?, 0),
        None => {
            return Err(Error::value(
                "when axis=None, `indices` must have a single dimension.",
            ));
        }
        Some(ax) => (a.clone(), resolve_axis(ax, a.ndim())?),
    };
    let ndim = src.ndim();
    if idx.ndim() != ndim {
        return Err(along_axis_ndim());
    }
    let (sh, ih) = (src.shape(), idx.shape());
    let mut out_shape = Vec::with_capacity(ndim);
    for d in 0..ndim {
        out_shape.push(if d == ax || sh[d] == 1 {
            ih[d]
        } else if ih[d] == sh[d] || ih[d] == 1 {
            sh[d]
        } else {
            return Err(Error::ShapeMismatch);
        });
    }
    if out_shape.contains(&0) {
        return Array::zeros(src.dtype(), &out_shape, Order::C);
    }

    // Broadcast non-axis dimensions of `idx` onto `out_shape`.
    let mut idx_bshape = out_shape.clone();
    idx_bshape[ax] = ih[ax];
    let b_idx = idx.broadcast_to(&idx_bshape)?;
    let coords = along_coords(&b_idx, ax, sh, &out_shape)?;
    gathered(&src, &coords, &out_shape, &out_shape, 0)
}

/// The coordinates in an array of shape `sh` that `*_along_axis` visits, in C order over `shape`:
/// the indices of `b_idx` (of that shape) along `ax`, and the position elsewhere (0 where `sh` has
/// length 1).
fn along_coords(b_idx: &Array, ax: usize, sh: &[usize], shape: &[usize]) -> Result<Vec<Coords>> {
    let count: usize = shape.iter().product();
    let mut inner = count;
    let mut coords = Vec::with_capacity(shape.len());
    for (d, &n) in shape.iter().enumerate() {
        inner /= n;
        coords.push(if d == ax {
            crate::index::read_checked_indices(b_idx, ax, sh[ax])?
        } else {
            let pos = if sh[d] == 1 {
                vec![0; count]
            } else {
                let run: Vec<usize> = (0..n).flat_map(|i| std::iter::repeat_n(i, inner)).collect();
                run.iter().copied().cycle().take(count).collect()
            };
            Coords::new(pos, sh[d]).map_err(|_| Error::ShapeMismatch)?
        });
    }
    Ok(coords)
}

/// Puts values into `a` along `axis` at 1-D slices specified by `idx` (`numpy.put_along_axis`).
pub fn put_along_axis(a: ArrayMut<'_>, idx: &Array, vals: &Array, axis: isize) -> Result<()> {
    let a = a.get();
    check_writable(a)?;
    check_along_axis(idx)?;
    let ndim = a.ndim();
    let ax = resolve_axis(axis, ndim)?;
    if idx.ndim() != ndim {
        return Err(along_axis_ndim());
    }
    let (sh, ih) = (a.shape(), idx.shape());
    let mut iter_shape = Vec::with_capacity(ndim);
    for d in 0..ndim {
        iter_shape.push(if d == ax {
            ih[d]
        } else if ih[d] == sh[d] || ih[d] == 1 {
            sh[d]
        } else if sh[d] == 1 {
            ih[d]
        } else {
            return Err(Error::ShapeMismatch);
        });
    }
    if iter_shape.contains(&0) {
        return Ok(());
    }
    let safe_idx = detach_if_shares(a, idx)?;
    let safe_vals = detach_if_shares(a, vals)?;
    let casted_vals = cast_checked_array(&safe_vals, a.dtype())?;
    let b_idx = safe_idx.broadcast_to(&iter_shape)?;
    let b_vals = casted_vals.broadcast_to(&iter_shape)?;

    let coords = along_coords(&b_idx, ax, sh, &iter_shape)?;
    scatter(&b_vals, &iter_shape, 0, a, &coords)
}

/// Converts a tuple of index arrays into an array of flat indices (`numpy.ravel_multi_index`).
pub fn ravel_multi_index(
    multi: &[Array],
    dims: &[usize],
    mode: IndexMode,
    fortran: bool,
) -> Result<Array> {
    ravel_multi_index_with(multi, dims, &[mode], fortran)
}

/// [`ravel_multi_index`] with a mode for every axis (repeated if there are fewer).
pub fn ravel_multi_index_with(
    multi: &[Array],
    dims: &[usize],
    modes: &[IndexMode],
    fortran: bool,
) -> Result<Array> {
    if multi.len() != dims.len() || dims.is_empty() {
        return Err(Error::Value(format!(
            "parameter multi_index must be a sequence of length {}",
            dims.len()
        )));
    }
    let shapes: Vec<&[usize]> = multi.iter().map(Array::shape).collect();
    let out_shape = broadcast_many(&shapes)?;
    let read = |m| match Array::as_slice::<i64>(m) {
        Some(at) if *m.shape() == *out_shape => Ok(Cow::Borrowed(at)),
        _ => read_indices_i64(&m.broadcast_to(&out_shape)?).map(Cow::Owned),
    };
    let coords: Vec<Cow<[i64]>> = multi.iter().map(read).collect::<Result<_>>()?;
    let slices: Vec<&[i64]> = coords.iter().map(|c| &**c).collect();
    let total: usize = out_shape.iter().product();
    let mut out = vec![0i64; total];
    let size = dims.iter().try_fold(1usize, |n, &d| n.checked_mul(d));
    if size.is_none_or(|n| n > isize::MAX as usize) {
        return Err(Error::value(
            "invalid dims: array size defined by dims is larger than the maximum possible size.",
        ));
    }
    ravel_multi_index_raw(&slices, dims, modes, fortran, &mut out)
        .map_err(|_| Error::value("invalid entry in coordinates array"))?;
    if INTP == DType::I64 {
        Array::from_vec(out, &out_shape)
    } else {
        intp_from_isize(out.into_iter().map(|v| v as isize).collect(), &out_shape)
    }
}

/// Converts a flat index array into a tuple of coordinate arrays (`numpy.unravel_index`).
pub fn unravel_index(idx: &Array, dims: &[usize], fortran: bool) -> Result<Vec<Array>> {
    let flat = match idx.as_slice::<i64>() {
        Some(at) => Cow::Borrowed(at),
        None => Cow::Owned(read_indices_i64(idx)?),
    };
    let size = dims.iter().try_fold(1usize, |n, &d| n.checked_mul(d));
    let size = size.filter(|&n| n <= isize::MAX as usize).ok_or_else(|| {
        Error::value("dimensions are too large; arrays and shapes with a total size greater than 'intp' are not supported.")
    })?;
    if let Some(i) = flat.iter().find(|&&i| i < 0 || i as usize >= size) {
        return Err(Error::Value(format!(
            "index {i} is out of bounds for array with size {size}"
        )));
    }
    if dims.is_empty() && idx.ndim() > 0 {
        return Err(Error::value(
            "multiple indices are not supported for 0d arrays",
        ));
    }
    let mut cols = vec![Vec::new(); dims.len()];
    unravel_index_raw(&flat, dims, fortran, &mut cols).map_err(|_| Error::InvalidValue)?;
    cols.into_iter()
        .map(|c| {
            if INTP == DType::I64 {
                Array::from_vec(c, idx.shape())
            } else {
                intp_from_isize(c.into_iter().map(|v| v as isize).collect(), idx.shape())
            }
        })
        .collect()
}

/// Constructs an open mesh from multiple 1-D sequences (`numpy.ix_`).
pub fn ix(arrays: &[Array]) -> Result<Vec<Array>> {
    let ndim = arrays.len();
    if ndim > MAX_NDIM {
        return Err(Error::TooManyDims(ndim));
    }
    arrays
        .iter()
        .enumerate()
        .map(|(ax, a)| {
            if a.ndim() != 1 {
                return Err(Error::value("Cross index must be 1 dimensional"));
            }
            let col = if a.dtype() == DType::Bool {
                let pos = true_positions(a)?;
                let len = pos.len();
                intp_from_isize(pos.into_iter().map(|p| p as isize).collect(), &[len])?
            } else {
                a.try_copy(Order::C)?
            };
            let mut shape = vec![1usize; ndim];
            shape[ax] = col.len();
            col.reshape(&shape).ok_or(Error::InvalidValue)
        })
        .collect()
}

/// Packs the elements of a binary-valued array into bits in a `uint8` array (`numpy.packbits`).
pub fn packbits(a: &Array, axis: Option<isize>, order: BitOrder) -> Result<Array> {
    if !a.dtype().is_integer() && a.dtype() != DType::Bool {
        return Err(Error::dtype(
            "Expected an input array of integer or boolean data type",
        ));
    }
    let (src, ax) = match axis {
        None => (ravel_c(a)?, 0),
        Some(ax) => (a.clone(), resolve_axis(ax, a.ndim())?),
    };
    let bool_src = cast_checked_array(&src, DType::Bool)?;
    let mut out_shape = bool_src.shape().to_vec();
    out_shape[ax] = out_shape[ax].div_ceil(8);
    if ax + 1 == bool_src.ndim()
        && let Some(flags) = bool_src.as_slice::<RawBool>()
    {
        let flags = bits::bool_bytes(flags);
        let big = matches!(order, BitOrder::Big);
        return bits::rows(&out_shape, bool_src.shape()[ax], true, |src, dst| {
            bits::pack(&flags[src], dst, big)
        });
    }
    let out = Array::zeros(DType::U8, &out_shape, Order::C)?;
    if out.is_empty() {
        return Ok(out);
    }
    let mut packed_rows: Vec<Vec<u8>> = Vec::new();
    bool_src.for_each_row::<RawBool>(ax as isize, |_, row| {
        let out_len = row.len().div_ceil(8);
        let mut packed = Vec::with_capacity(out_len);
        for chunk in row.chunks(8) {
            let mut byte = 0u8;
            for (j, &flag) in chunk.iter().enumerate() {
                if bool::from(flag) {
                    let bit = match order {
                        BitOrder::Big => 7 - j,
                        BitOrder::Little => j,
                    };
                    byte |= 1u8 << bit;
                }
            }
            packed.push(byte);
        }
        packed_rows.push(packed);
    })?;
    let mut row_idx = 0usize;
    out.update_rows::<u8>(ax as isize, |_, row| {
        row.copy_from_slice(&packed_rows[row_idx]);
        row_idx += 1;
    })?;
    Ok(out)
}

/// Unpacks elements of a `uint8` array into a binary-valued `uint8` array (`numpy.unpackbits`).
pub fn unpackbits(
    a: &Array,
    axis: Option<isize>,
    count: Option<isize>,
    order: BitOrder,
) -> Result<Array> {
    if a.dtype() != DType::U8 {
        return Err(Error::dtype(
            "Expected an input array of unsigned byte data type",
        ));
    }
    let (src, ax) = match axis {
        None => (ravel_c(a)?, 0),
        Some(ax) => (a.clone(), resolve_axis(ax, a.ndim())?),
    };
    let bits = src.shape()[ax].checked_mul(8).ok_or(Error::Overflow)?;
    let out_len = match count {
        None => bits,
        Some(c) if c >= 0 => c as usize,
        Some(c) => bits
            .checked_sub(c.unsigned_abs())
            .ok_or_else(|| Error::value("-count larger than number of elements"))?,
    };
    let mut out_shape = src.shape().to_vec();
    out_shape[ax] = out_len;
    if ax + 1 == src.ndim()
        && let Some(bytes) = src.as_slice::<u8>()
    {
        let big = matches!(order, BitOrder::Big);
        return bits::rows(&out_shape, src.shape()[ax], false, |src, dst| {
            bits::unpack(&bytes[src], dst, big)
        });
    }
    let out = Array::zeros(DType::U8, &out_shape, Order::C)?;
    if out.is_empty() {
        return Ok(out);
    }
    let mut unpacked_rows: Vec<Vec<u8>> = Vec::new();
    src.for_each_row::<u8>(ax as isize, |_, row| {
        let copy_bits = out_len.min(row.len() * 8);
        let mut unpacked = vec![0u8; out_len];
        for (bit_idx, slot) in unpacked.iter_mut().enumerate().take(copy_bits) {
            let byte = row[bit_idx / 8];
            let j = bit_idx % 8;
            let shift = match order {
                BitOrder::Big => 7 - j,
                BitOrder::Little => j,
            };
            *slot = (byte >> shift) & 1;
        }
        unpacked_rows.push(unpacked);
    })?;
    let mut row_idx = 0usize;
    out.update_rows::<u8>(ax as isize, |_, row| {
        row.copy_from_slice(&unpacked_rows[row_idx]);
        row_idx += 1;
    })?;
    Ok(out)
}

/// Returns `true` if every element of `a` is finite (`numpy.asarray_chkfinite` predicate).
pub fn all_finite(a: &Array) -> bool {
    let mut ok = true;
    match a.dtype() {
        DType::F32 => {
            let _ = a.for_each_strided::<f32>(|v| ok &= v.is_finite());
        }
        DType::F64 => {
            let _ = a.for_each_strided::<f64>(|v| ok &= v.is_finite());
        }
        DType::C64 => {
            let _ = a.for_each_strided::<Complex<f32>>(|v| {
                ok &= v.re.is_finite() && v.im.is_finite();
            });
        }
        DType::C128 => {
            let _ = a.for_each_strided::<Complex<f64>>(|v| {
                ok &= v.re.is_finite() && v.im.is_finite();
            });
        }
        _ => {}
    }
    ok
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f64_arr(v: Vec<f64>, shape: &[usize]) -> Array {
        Array::from_vec(v, shape).unwrap()
    }

    #[test]
    fn copyto_casting_overlap_and_mask() {
        let dst = Array::zeros(DType::F64, &[2, 3], Order::C).unwrap();
        let src = Array::from_vec(vec![1i32, 2, 3], &[3]).unwrap();
        let mask = Array::from_vec(vec![RawBool(1), RawBool(0), RawBool(1)], &[3]).unwrap();
        copyto(ArrayMut::alias(&dst), &src, Casting::SameKind, Some(&mask)).unwrap();
        assert_eq!(
            dst.to_vec::<f64>().unwrap(),
            vec![1.0, 0.0, 3.0, 1.0, 0.0, 3.0]
        );

        // Casting check rejects unsafe complex -> real under SameKind, allows under Unsafe.
        let c = Array::from_vec(vec![Complex::new(5.0f64, 2.0)], &[]).unwrap();
        assert!(copyto(ArrayMut::alias(&dst), &c, Casting::SameKind, None).is_err());
        copyto(ArrayMut::alias(&dst), &c, Casting::Unsafe, None).unwrap();
        assert_eq!(dst.to_vec::<f64>().unwrap(), vec![5.0; 6]);

        // Overlap safety: copy reversed slice onto forward array.
        let seq = Array::from_vec(vec![1.0f64, 2.0, 3.0, 4.0], &[4]).unwrap();
        let rev = seq.slice(0, 3, -1, 4).unwrap();
        copyto(ArrayMut::alias(&seq), &rev, Casting::No, None).unwrap();
        assert_eq!(seq.to_vec::<f64>().unwrap(), vec![4.0, 3.0, 2.0, 1.0]);

        // Read-only and broadcast internal overlap rejected.
        let bcast = Array::from_scalar(Scalar::F64(1.0))
            .unwrap()
            .broadcast_to(&[2, 2])
            .unwrap();
        assert!(
            copyto_scalar(
                ArrayMut::alias(&bcast),
                Scalar::F64(2.0),
                Casting::Safe,
                None
            )
            .is_err()
        );
        let mut ro = seq.clone();
        ro.set_read_only();
        assert_eq!(
            copyto_scalar(ArrayMut::alias(&ro), Scalar::F64(0.0), Casting::Safe, None).unwrap_err(),
            Error::ReadOnly
        );
    }

    #[test]
    fn astype_with_orders_and_copy() {
        let a = Array::from_vec(vec![1.0f64, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).unwrap();
        let same = astype_with(&a, DType::F64, CopyOrder::C, Casting::Safe, false).unwrap();
        assert!(same.shares_storage(&a));

        let f_copy = astype_with(&a, DType::F64, CopyOrder::F, Casting::Safe, false).unwrap();
        assert!(!f_copy.shares_storage(&a));
        assert!(f_copy.is_f_contiguous());

        let k_cast = astype_with(&f_copy, DType::C128, CopyOrder::K, Casting::Safe, true).unwrap();
        assert!(k_cast.is_f_contiguous());
        assert_eq!(k_cast.dtype(), DType::C128);

        assert!(astype_with(&a, DType::I32, CopyOrder::K, Casting::Safe, true).is_err());
        let u = astype_with(&a, DType::I32, CopyOrder::C, Casting::Unsafe, true).unwrap();
        assert_eq!(u.to_vec::<i32>().unwrap(), vec![1, 2, 3, 4, 5, 6]);
    }

    #[test]
    fn pad_modes_64d_and_shape_ops() {
        let a = f64_arr(vec![10.0, 20.0, 30.0], &[3]);
        let pc = pad(&a, &[(2, 1)], PadMode::Constant, Scalar::F64(-1.0)).unwrap();
        assert_eq!(
            pc.to_vec::<f64>().unwrap(),
            vec![-1.0, -1.0, 10.0, 20.0, 30.0, -1.0]
        );

        let pr = pad(&a, &[(2, 2)], PadMode::Reflect, Scalar::F64(0.0)).unwrap();
        assert_eq!(
            pr.to_vec::<f64>().unwrap(),
            vec![30.0, 20.0, 10.0, 20.0, 30.0, 20.0, 10.0]
        );

        let ps = pad(&a, &[(2, 2)], PadMode::Symmetric, Scalar::F64(0.0)).unwrap();
        assert_eq!(
            ps.to_vec::<f64>().unwrap(),
            vec![20.0, 10.0, 10.0, 20.0, 30.0, 30.0, 20.0]
        );

        let pe = pad(&a, &[(1, 1)], PadMode::Edge, Scalar::F64(0.0)).unwrap();
        assert_eq!(
            pe.to_vec::<f64>().unwrap(),
            vec![10.0, 10.0, 20.0, 30.0, 30.0]
        );

        let pw = pad(&a, &[(1, 2)], PadMode::Wrap, Scalar::F64(0.0)).unwrap();
        assert_eq!(
            pw.to_vec::<f64>().unwrap(),
            vec![30.0, 10.0, 20.0, 30.0, 10.0, 20.0]
        );

        // 2D corner order test (match NumPy)
        let m = f64_arr(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]);
        let pm = pad(&m, &[(1, 0), (1, 0)], PadMode::Edge, Scalar::F64(0.0)).unwrap();
        assert_eq!(pm.shape(), &[3, 3]);
        assert_eq!(
            pm.to_vec::<f64>().unwrap(),
            vec![1.0, 1.0, 2.0, 1.0, 1.0, 2.0, 3.0, 3.0, 4.0]
        );

        let ap = append(&a, &f64_arr(vec![40.0], &[1]), None).unwrap();
        assert_eq!(ap.to_vec::<f64>().unwrap(), vec![10.0, 20.0, 30.0, 40.0]);
        let dl = delete(&ap, &[1, 2], None).unwrap();
        assert_eq!(dl.to_vec::<f64>().unwrap(), vec![10.0, 40.0]);
        let ins = insert(&dl, &[1], false, &f64_arr(vec![99.0], &[1]), None).unwrap();
        assert_eq!(ins.to_vec::<f64>().unwrap(), vec![10.0, 99.0, 40.0]);

        let r = resize(&a, &[2, 2]).unwrap();
        assert_eq!(r.to_vec::<f64>().unwrap(), vec![10.0, 20.0, 30.0, 10.0]);

        let z = f64_arr(vec![0.0, 0.0, 1.0, 0.0, 2.0, 0.0], &[6]);
        let tz = trim_zeros(&z, &[0], true, true).unwrap();
        assert!(tz.shares_storage(&z));
        assert_eq!(tz.to_vec::<f64>().unwrap(), vec![1.0, 0.0, 2.0]);

        let s64 = [1usize; MAX_NDIM];
        let mut pw64 = [(0usize, 0usize); MAX_NDIM];
        pw64[63] = (1, 1);
        let a64 = Array::ones(DType::I32, &s64, Order::C).unwrap();
        let p64 = pad(&a64, &pw64, PadMode::Constant, Scalar::I32(9)).unwrap();
        assert_eq!(p64.ndim(), 64);
        assert_eq!(p64.to_vec::<i32>().unwrap(), vec![9, 1, 9]);
    }

    #[test]
    fn selection_and_writes_with_overlap() {
        let a = f64_arr(vec![0.0, 1.0, 0.0, 2.0], &[2, 2]);
        let w = argwhere(&a).unwrap();
        assert_eq!(w.shape(), &[2, 2]);
        assert_eq!(w.to_vec::<i64>().unwrap(), vec![0, 1, 1, 1]);

        let cond = Array::from_vec(vec![RawBool(0), RawBool(1)], &[2]).unwrap();
        let c = compress(&cond, &a, Some(0)).unwrap();
        assert_eq!(c.to_vec::<f64>().unwrap(), vec![0.0, 2.0]);
        assert_eq!(
            extract(&a, &a).unwrap().to_vec::<f64>().unwrap(),
            vec![1.0, 2.0]
        );

        let idx = Array::from_vec(vec![1i64, 0], &[2]).unwrap();
        let x = f64_arr(vec![0.0, 1.0], &[2]);
        let y = Array::from_vec(vec![10i32, 20], &[2]).unwrap();
        let ch = choose(&idx, &[x.clone(), y], IndexMode::Raise).unwrap();
        assert_eq!(ch.to_vec::<f64>().unwrap(), vec![10.0, 1.0]);

        let sel = select(&[cond], &[x], Scalar::I64(-1)).unwrap();
        assert_eq!(sel.to_vec::<f64>().unwrap(), vec![-1.0, 1.0]);

        // Self-overlapping place & put
        let arr = f64_arr(vec![1.0, 2.0, 3.0, 4.0], &[4]);
        let mask =
            Array::from_vec(vec![RawBool(1), RawBool(0), RawBool(1), RawBool(0)], &[4]).unwrap();
        let rev_vals = arr.slice(0, 3, -1, 4).unwrap();
        place(ArrayMut::alias(&arr), &mask, &rev_vals).unwrap();
        assert_eq!(arr.to_vec::<f64>().unwrap(), vec![4.0, 2.0, 3.0, 4.0]);

        putmask(ArrayMut::alias(&arr), &mask, &f64_arr(vec![8.0, 9.0], &[2])).unwrap();
        assert_eq!(arr.to_vec::<f64>().unwrap(), vec![8.0, 2.0, 8.0, 4.0]);

        put(
            ArrayMut::alias(&arr),
            &Array::from_vec(vec![-1i64, 1], &[2]).unwrap(),
            &f64_arr(vec![5.0], &[1]),
            IndexMode::Raise,
        )
        .unwrap();
        assert_eq!(arr.to_vec::<f64>().unwrap(), vec![8.0, 5.0, 8.0, 5.0]);

        let m = f64_arr(vec![0.0, 1.0, 2.0, 3.0], &[2, 2]);
        let ix_arr = Array::from_vec(vec![1i64, 0], &[2, 1]).unwrap();
        let tk = take_along_axis(&m, &ix_arr, Some(1)).unwrap();
        assert_eq!(tk.to_vec::<f64>().unwrap(), vec![1.0, 2.0]);
        put_along_axis(ArrayMut::alias(&m), &ix_arr, &f64_arr(vec![-1.0], &[1]), 1).unwrap();
        assert_eq!(m.to_vec::<f64>().unwrap(), vec![0.0, -1.0, -1.0, 3.0]);

        let diag_m = Array::zeros(DType::I32, &[3, 3], Order::C).unwrap();
        fill_diagonal(
            ArrayMut::alias(&diag_m),
            &Array::from_vec(vec![7i32, 8], &[2]).unwrap(),
            false,
        )
        .unwrap();
        assert_eq!(
            diag_m.to_vec::<i32>().unwrap(),
            vec![7, 0, 0, 0, 8, 0, 0, 0, 7]
        );
    }

    #[test]
    fn indices_bits_and_all_finite() {
        let r = Array::from_vec(vec![1i64, 2], &[2]).unwrap();
        let c = Array::from_vec(vec![0i64, 3], &[2]).unwrap();
        let flat = ravel_multi_index(&[r, c], &[3, 4], IndexMode::Raise, false).unwrap();
        assert_eq!(flat.to_vec::<i64>().unwrap(), vec![4, 11]);
        let back = unravel_index(&flat, &[3, 4], false).unwrap();
        assert_eq!(back[1].to_vec::<i64>().unwrap(), vec![0, 3]);

        let ixs = ix(&[
            Array::from_vec(vec![RawBool(1), RawBool(0), RawBool(1)], &[3]).unwrap(),
            Array::from_vec(vec![10i32, 20], &[2]).unwrap(),
        ])
        .unwrap();
        assert_eq!(ixs[0].shape(), &[2, 1]);
        assert_eq!(ixs[1].shape(), &[1, 2]);
        assert_eq!(ixs[0].to_vec::<i64>().unwrap(), vec![0, 2]);

        let bits = Array::from_vec(vec![1u8, 0, 1], &[3]).unwrap();
        let p = packbits(&bits, None, BitOrder::Big).unwrap();
        assert_eq!(p.to_vec::<u8>().unwrap(), vec![0b1010_0000]);
        let u = unpackbits(&p, None, Some(3), BitOrder::Big).unwrap();
        assert_eq!(u.to_vec::<u8>().unwrap(), vec![1, 0, 1]);

        let c_nan = Array::from_vec(vec![Complex::new(1.0f32, f32::NAN)], &[1]).unwrap();
        assert!(!all_finite(&c_nan));
        assert!(all_finite(&Array::from_vec(vec![1i32, 2], &[2]).unwrap()));

        // Pad empty axis in constant mode succeeds, non-constant fails.
        let empty = Array::zeros(DType::F64, &[0], Order::C).unwrap();
        let pe = pad(&empty, &[(1, 2)], PadMode::Constant, Scalar::F64(3.0)).unwrap();
        assert_eq!(pe.to_vec::<f64>().unwrap(), vec![3.0, 3.0, 3.0]);
        assert!(pad(&empty, &[(1, 1)], PadMode::Edge, Scalar::F64(0.0)).is_err());

        // 64D copyto with broadcasting & where mask
        let s64 = [1usize; MAX_NDIM];
        let mut dst64 = Array::zeros(DType::C128, &s64, Order::C).unwrap();
        let src64 = Array::from_scalar(Scalar::C64(Complex::new(2.0, -3.0))).unwrap();
        let m64 = Array::from_vec(vec![RawBool(1)], &s64).unwrap();
        copyto(dst64.writer().unwrap(), &src64, Casting::Safe, Some(&m64)).unwrap();
        assert_eq!(
            dst64.get_scalar(&[0; 64]).unwrap(),
            Scalar::C128(Complex::new(2.0, -3.0))
        );
    }
}
