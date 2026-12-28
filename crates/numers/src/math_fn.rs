#![forbid(unsafe_code)]
//! Mathematical, signal, statistical, histogram, and set functions on [`Array`]:
//! `round`, `isposinf`, `isneginf`, `nan_to_num`, `isclose`, `allclose`, `array_equal`,
//! `array_equiv`, `sinc`, `i0`, `unwrap`, `diff`, `ediff1d`, `gradient`, `trapezoid`,
//! `convolve`, `correlate`, `interp`, `cov`, `corrcoef`, `digitize`, `histogram*`, `lexsort`,
//! `isin`, `intersect1d`, `union1d`, `setdiff1d`, `setxor1d`, and `unique_*`.

use std::cmp::Ordering;

use crate::Array;
use crate::array::ArrayMut;
use crate::create::{ScalarConv, cast_checked_array, cast_into_array, intp_from_isize};
use crate::datetime::{NAT, TimeUnit};
use crate::dtype::{Casting, DType, INTP, can_cast, promote_types};
use crate::err_state::{FpFlags, report};
use crate::error::{Error, Result};
use crate::float128_fn;
use crate::half::{f16, narrow, widen};
use crate::kernels::complex::Complex;
use crate::kernels::element::{Element, Float, Number, RawBool};
use crate::kernels::extra::{bins_monotonicity, correlate_len, prepare_periodic_interp};
use crate::layout::{CopyOrder, Order, broadcast_shapes, normalize_axes, resolve_axis};
use crate::manip::ravel_c;
use crate::scalar::Scalar;
use crate::signals::reporting_arithmetic;
use crate::ufunc::{Arg, Input, Ufunc, call, through_native};

pub use crate::kernels::extra::ConvolveMode;

/// Spacing specification along one axis for [`gradient`].
#[derive(Clone, Debug)]
pub enum Spacing {
    /// Uniform step between adjacent samples.
    Uniform(f64),
    /// Explicit coordinate along the axis (length must match `shape[axis]`).
    Coords(Vec<f64>),
}

/// Bin specification for [`histogram`], [`histogram_bin_edges`], [`histogram2d`], and [`histogramdd`].
#[derive(Clone, Copy, Debug)]
pub enum Bins<'a> {
    Count(usize),
    Auto,
    Fd,
    Doane,
    Scott,
    Stone,
    Rice,
    Sturges,
    Sqrt,
    Edges(&'a [f64]),
    Array(&'a Array),
}

/// Result of [`unique_all`].
#[derive(Clone, Debug)]
pub struct UniqueResult {
    pub values: Array,
    pub indices: Array,
    pub inverse: Array,
    pub counts: Array,
}

fn common_float_for(d: DType) -> Result<DType> {
    match d {
        DType::F32 => Ok(DType::F32),
        DType::C64 => Ok(DType::C64),
        DType::C128 => Ok(DType::C128),
        d @ crate::dtype::not_numeric!() => Err(Error::NotYet {
            op: "this function",
            dtype: d,
        }),
        _ => Ok(DType::F64),
    }
}

fn real_float_for(d: DType) -> Result<DType> {
    match d {
        DType::F32 => Ok(DType::F32),
        d @ (DType::C64 | DType::C128 | crate::dtype::not_numeric!()) => Err(Error::NotYet {
            op: "this function",
            dtype: d,
        }),
        _ => Ok(DType::F64),
    }
}

fn to_f64_vec(a: &Array) -> Result<Vec<f64>> {
    if a.dtype().is_complex() || !a.dtype().is_numeric() {
        return Err(Error::InvalidValue);
    }
    let f = cast_checked_array(a, DType::F64)?;
    f.values::<f64>()
}

fn to_c128_vec(a: &Array) -> Result<Vec<Complex<f64>>> {
    a.dtype().numeric("this function")?;
    let c = cast_checked_array(a, DType::C128)?;
    Ok(c.to_vec::<Complex<f64>>().expect("cast to complex128"))
}

/// Rounds elements of `a` to `decimals` decimal places (`numpy.round`), supporting `C64`/`C128`.
pub fn round(a: &Array, decimals: i32) -> Result<Array> {
    reporting_arithmetic("multiply", || rounded(a, decimals))
}

fn rounded(a: &Array, decimals: i32) -> Result<Array> {
    let dtype = a.dtype();
    if dtype == DType::F128 {
        return float128_fn::round(a, decimals);
    }
    dtype.numeric("round")?;
    if dtype == DType::Bool && decimals < 0 {
        return Err(Error::dtype(
            "Cannot cast ufunc 'divide' output from dtype('float64') to dtype('bool') with casting \
             rule 'same_kind'",
        ));
    }
    // Past the range of the dtype the factor is infinite and, as in NumPy, the result NaN. Integers
    // round through f64 and wrap back.
    if dtype == DType::Bool || (decimals >= 0 && dtype.is_integer()) {
        return a.try_copy_with(CopyOrder::K);
    }
    let factor = 10f64.powf(f64::from(decimals).abs());
    match dtype {
        DType::I8 => a.map_unary::<i8, i8>(|x| x.round_decimals(decimals, factor)),
        DType::U8 => a.map_unary::<u8, u8>(|x| x.round_decimals(decimals, factor)),
        DType::I16 => a.map_unary::<i16, i16>(|x| x.round_decimals(decimals, factor)),
        DType::U16 => a.map_unary::<u16, u16>(|x| x.round_decimals(decimals, factor)),
        DType::I32 => a.map_unary::<i32, i32>(|x| x.round_decimals(decimals, factor)),
        DType::U32 => a.map_unary::<u32, u32>(|x| x.round_decimals(decimals, factor)),
        DType::I64 => a.map_unary::<i64, i64>(|x| x.round_decimals(decimals, factor)),
        DType::U64 => a.map_unary::<u64, u64>(|x| x.round_decimals(decimals, factor)),
        // NumPy multiplies, rounds and divides in float16, rounding after each step.
        DType::F16 => {
            let f = f16::from_f64(factor).to_f32();
            let h = |x: f32| f16::from_f32(x).to_f32();
            a.map_unary::<f16, f16>(|x| {
                let x = x.to_f32();
                f16::from_f32(if decimals >= 0 {
                    h(x * f).round_ties_even() / f
                } else {
                    h(x / f).round_ties_even() * f
                })
            })
        }
        DType::F32 => a.map_unary::<f32, f32>(|x| x.round_decimals(decimals, factor)),
        DType::F64 => a.map_unary::<f64, f64>(|x| x.round_decimals(decimals, factor)),
        DType::C64 => a.map_unary::<Complex<f32>, Complex<f32>>(|z| {
            Complex::new(
                z.re.round_decimals(decimals, factor),
                z.im.round_decimals(decimals, factor),
            )
        }),
        DType::C128 => a.map_unary::<Complex<f64>, Complex<f64>>(|z| {
            Complex::new(
                z.re.round_decimals(decimals, factor),
                z.im.round_decimals(decimals, factor),
            )
        }),
        DType::Bool | crate::dtype::not_numeric!() => unreachable!(),
    }
}

fn isinf_signed(a: &Array, positive: bool) -> Result<Array> {
    if a.dtype() == DType::F128 {
        return float128_fn::isinf_signed(a, positive);
    }
    if a.dtype().is_complex() || !a.dtype().is_numeric() {
        return Err(Error::Type(format!(
            "This operation is not supported for {} values because it would be ambiguous.",
            a.dtype().name()
        )));
    }
    match a.dtype() {
        DType::F16 => isinf_signed(&widen(a)?, positive),
        DType::F32 => a.map_unary::<f32, RawBool>(|v| {
            RawBool::from(if positive { v.isposinf() } else { v.isneginf() })
        }),
        DType::F64 => a.map_unary::<f64, RawBool>(|v| {
            RawBool::from(if positive { v.isposinf() } else { v.isneginf() })
        }),
        _ => Array::alloc_k_order(DType::Bool, a.shape(), &[a]),
    }
}

/// Elementwise test for positive infinity (`numpy.isposinf`).
pub fn isposinf(a: &Array) -> Result<Array> {
    isinf_signed(a, true)
}

/// Elementwise test for negative infinity (`numpy.isneginf`).
pub fn isneginf(a: &Array) -> Result<Array> {
    isinf_signed(a, false)
}

fn replace_float<T: Float>(v: T, nan_v: T, pinf_v: T, ninf_v: T) -> T {
    if v.isnan() {
        nan_v
    } else if v.isposinf() {
        pinf_v
    } else if v.isneginf() {
        ninf_v
    } else {
        v
    }
}

/// Replaces NaNs and infinities with finite numbers (`numpy.nan_to_num(..., copy=True)`),
/// supporting `C64`/`C128`.
pub fn nan_to_num(a: &Array, nan: f64, posinf: Option<f64>, neginf: Option<f64>) -> Result<Array> {
    if a.dtype().native() != DType::F128 {
        a.dtype().native().numeric("nan_to_num")?;
    }
    let out = a.try_copy_with(CopyOrder::K)?;
    nan_to_num_in_place(ArrayMut::alias(&out), nan, posinf, neginf)?;
    Ok(out)
}

/// In-place `numpy.nan_to_num(..., copy=False)`, supporting `C64`/`C128`.
pub fn nan_to_num_in_place(
    a: ArrayMut<'_>,
    nan: f64,
    posinf: Option<f64>,
    neginf: Option<f64>,
) -> Result<()> {
    let a = a.get();
    if !a.is_writeable() {
        return Err(Error::ReadOnly);
    }
    if a.has_internal_overlap() {
        return Err(Error::InvalidValue);
    }
    if !a.dtype().is_native() {
        return through_native(a, |a| {
            nan_to_num_in_place(ArrayMut::alias(a), nan, posinf, neginf).map(|()| a.clone())
        })
        .map(drop);
    }
    if a.dtype() == DType::F128 {
        return float128_fn::nan_to_num_in_place(a, nan, posinf, neginf);
    }
    match a.dtype() {
        d @ crate::dtype::not_numeric!() => Err(Error::NotYet {
            op: "nan_to_num",
            dtype: d,
        }),
        DType::F32 => {
            let (nv, pv, qv) = (
                nan as f32,
                posinf.map_or(f32::MAX_FINITE, |v| v as f32),
                neginf.map_or(f32::MIN_FINITE, |v| v as f32),
            );
            a.update_each::<f32>(|v| *v = replace_float(*v, nv, pv, qv))
        }
        DType::F64 => {
            let (nv, pv, qv) = (
                nan,
                posinf.unwrap_or(f64::MAX_FINITE),
                neginf.unwrap_or(f64::MIN_FINITE),
            );
            a.update_each::<f64>(|v| *v = replace_float(*v, nv, pv, qv))
        }
        DType::C64 => {
            let (nv, pv, qv) = (
                nan as f32,
                posinf.map_or(f32::MAX_FINITE, |v| v as f32),
                neginf.map_or(f32::MIN_FINITE, |v| v as f32),
            );
            a.update_each::<Complex<f32>>(|z| {
                z.re = replace_float(z.re, nv, pv, qv);
                z.im = replace_float(z.im, nv, pv, qv);
            })
        }
        DType::C128 => {
            let (nv, pv, qv) = (
                nan,
                posinf.unwrap_or(f64::MAX_FINITE),
                neginf.unwrap_or(f64::MIN_FINITE),
            );
            a.update_each::<Complex<f64>>(|z| {
                z.re = replace_float(z.re, nv, pv, qv);
                z.im = replace_float(z.im, nv, pv, qv);
            })
        }
        _ => Ok(()),
    }
}

#[inline]
fn close_real<T: Float>(x: T, y: T, rtol: T, atol: T, equal_nan: bool) -> bool {
    if x.isnan() || y.isnan() {
        equal_nan && x.isnan() && y.isnan()
    } else if x == y {
        true
    } else if y.isfinite() {
        x.subtract(y).absolute() <= atol.add(rtol.multiply(y.absolute()))
    } else {
        false
    }
}

#[inline]
fn close_complex<T: crate::kernels::complex::ComplexFloat>(
    x: Complex<T>,
    y: Complex<T>,
    rtol: T,
    atol: T,
    equal_nan: bool,
) -> bool {
    if x.is_nan() || y.is_nan() {
        equal_nan && x.is_nan() && y.is_nan()
    } else if x == y {
        true
    } else if y.re.isfinite() && y.im.isfinite() {
        (x - y).abs() <= atol + rtol * y.abs()
    } else {
        false
    }
}

fn close_compare_dtype(a: DType, b: DType) -> Result<DType> {
    a.numeric("isclose")?;
    b.numeric("isclose")?;
    let any_complex = a.is_complex() || b.is_complex();
    let is_small = |d: DType| {
        matches!(
            d,
            DType::Bool | DType::I8 | DType::U8 | DType::I16 | DType::U16 | DType::F32 | DType::C64
        )
    };
    if any_complex {
        let wide = a == DType::C128 || b == DType::C128 || !is_small(a) || !is_small(b);
        Ok(if wide { DType::C128 } else { DType::C64 })
    } else {
        let x_f32 = is_small(a);
        let y_f32 = b == DType::F32 || (!b.is_float() && x_f32);
        Ok(if x_f32 && y_f32 {
            DType::F32
        } else {
            DType::F64
        })
    }
}

/// Elementwise tolerance comparison (`numpy.isclose`), supporting `C64`/`C128`.
pub fn isclose(a: &Array, b: &Array, rtol: f64, atol: f64, equal_nan: bool) -> Result<Array> {
    if float128_fn::any(&[a, b]) {
        return float128_fn::isclose(a, b, rtol, atol, equal_nan);
    }
    let cmp_dt = close_compare_dtype(a.dtype(), b.dtype())?;
    let ac = cast_checked_array(a, cmp_dt)?;
    let bc = cast_checked_array(b, cmp_dt)?;
    match cmp_dt {
        DType::F32 => {
            let (rt, at) = (rtol as f32, atol as f32);
            ac.map_binary::<f32, f32, RawBool>(&bc, |x, y| {
                RawBool::from(close_real(x, y, rt, at, equal_nan))
            })
        }
        DType::F64 => ac.map_binary::<f64, f64, RawBool>(&bc, |x, y| {
            RawBool::from(close_real(x, y, rtol, atol, equal_nan))
        }),
        DType::C64 => {
            let (rt, at) = (rtol as f32, atol as f32);
            ac.map_binary::<Complex<f32>, Complex<f32>, RawBool>(&bc, |x, y| {
                RawBool::from(close_complex(x, y, rt, at, equal_nan))
            })
        }
        DType::C128 => ac.map_binary::<Complex<f64>, Complex<f64>, RawBool>(&bc, |x, y| {
            RawBool::from(close_complex(x, y, rtol, atol, equal_nan))
        }),
        _ => unreachable!(),
    }
}

/// [`isclose`] with arrays of tolerances, which broadcast with the elements.
pub fn isclose_with(
    a: &Array,
    b: &Array,
    rtol: &Array,
    atol: &Array,
    equal_nan: bool,
) -> Result<Array> {
    let op = |op, x: &Array, y: &Array| -> Result<Array> {
        Ok(call(op, &[Arg::Array(x), Arg::Array(y)], None)?.array)
    };
    let one = |op, x: &Array| -> Result<Array> { Ok(call(op, &[Arg::Array(x)], None)?.array) };
    let time = b.dtype().is_time();
    let b = match time {
        true => b.clone(),
        false => cast_checked_array(b, promote_types(b.dtype(), DType::F64)?)?,
    };
    let nan = |x: &Array| match time {
        true => crate::datetime::isnat(x),
        false => one(Ufunc::Isnan, x),
    };
    let far = one(Ufunc::Absolute, &op(Ufunc::Subtract, a, &b)?)?;
    let limit = op(
        Ufunc::Add,
        atol,
        &op(Ufunc::Multiply, rtol, &one(Ufunc::Absolute, &b)?)?,
    )?;
    let close = op(
        Ufunc::LogicalAnd,
        &op(Ufunc::LessEqual, &far, &limit)?,
        &one(Ufunc::Isfinite, &b)?,
    )?;
    let close = op(Ufunc::LogicalOr, &close, &op(Ufunc::Equal, a, &b)?)?;
    if !equal_nan {
        return Ok(close);
    }
    let nans = op(Ufunc::LogicalAnd, &nan(a)?, &nan(&b)?)?;
    op(Ufunc::LogicalOr, &close, &nans)
}

/// Returns `true` if `isclose(a, b, rtol, atol, equal_nan)` holds for every element
/// (`numpy.allclose`), supporting `C64`/`C128`.
pub fn allclose(a: &Array, b: &Array, rtol: f64, atol: f64, equal_nan: bool) -> Result<bool> {
    let flags = isclose(a, b, rtol, atol, equal_nan)?;
    let mut all = true;
    flags.for_each_strided::<RawBool>(|v| all &= bool::from(v))?;
    Ok(all)
}

/// [`equal_broadcast_check`] for two contiguous arrays of one shape and one dtype, compared in
/// place a block at a time, stopping at the first block with a difference: no casts and no array
/// of flags. None for anything else.
fn equal_in_place(a: &Array, b: &Array, equal_nan: bool) -> Option<bool> {
    const BLOCK: usize = 4096;
    if a.dtype() != b.dtype() || a.shape() != b.shape() {
        return None;
    }
    macro_rules! exact {
        ($t:ty) => {{
            let (x, y) = (a.as_slice::<$t>()?, b.as_slice::<$t>()?);
            Some(x.chunks(BLOCK).zip(y.chunks(BLOCK)).all(|(p, q)| p == q))
        }};
    }
    macro_rules! float {
        ($t:ty) => {{
            let (x, y) = (a.as_slice::<$t>()?, b.as_slice::<$t>()?);
            Some(x.chunks(BLOCK).zip(y.chunks(BLOCK)).all(|(p, q)| {
                p.iter().zip(q).fold(true, |all, (&u, &v)| {
                    all & (u == v || equal_nan & u.is_nan() & v.is_nan())
                })
            }))
        }};
    }
    match a.dtype() {
        DType::I8 => exact!(i8),
        DType::U8 => exact!(u8),
        DType::I16 => exact!(i16),
        DType::U16 => exact!(u16),
        DType::I32 => exact!(i32),
        DType::U32 => exact!(u32),
        DType::I64 => exact!(i64),
        DType::U64 => exact!(u64),
        DType::F32 => float!(f32),
        DType::F64 => float!(f64),
        _ => None,
    }
}

fn equal_broadcast_check(a: &Array, b: &Array, equal_nan: bool) -> Result<bool> {
    if a.dtype().is_time() || b.dtype().is_time() {
        return crate::datetime::all_equal(a, b, equal_nan);
    }
    if a.dtype().kind_char() == 'V' || b.dtype().kind_char() == 'V' {
        let mut all = true;
        crate::structured::compare(a, b, false)?
            .for_each_strided::<RawBool>(|v| all &= bool::from(v))?;
        return Ok(all);
    }
    if equal_nan && (a.dtype().is_vstring() || b.dtype().is_vstring()) {
        return all_equal_nan(a, b);
    }
    if !(a.dtype().is_numeric() && b.dtype().is_numeric()) {
        return all_equal(a, b);
    }
    a.dtype().numeric("array_equal")?;
    b.dtype().numeric("array_equal")?;
    if let Some(all) = equal_in_place(a, b, equal_nan) {
        return Ok(all);
    }
    if (a.dtype() == DType::I64 && b.dtype() == DType::U64)
        || (a.dtype() == DType::U64 && b.dtype() == DType::I64)
    {
        let (signed, unsigned) = if a.dtype() == DType::I64 {
            (a, b)
        } else {
            (b, a)
        };
        let flags = signed.map_binary::<i64, u64, RawBool>(unsigned, |x, y| {
            RawBool::from(x >= 0 && x as u64 == y)
        })?;
        let mut all = true;
        flags.for_each_strided::<RawBool>(|v| all &= bool::from(v))?;
        return Ok(all);
    }
    let dt = promote_types(a.dtype(), b.dtype())?;
    let ac = cast_checked_array(a, dt)?;
    let bc = cast_checked_array(b, dt)?;
    let flags = match dt {
        DType::Bool => {
            ac.map_binary::<RawBool, RawBool, RawBool>(&bc, |x, y| RawBool::from(x == y))?
        }
        DType::I8 => ac.map_binary::<i8, i8, RawBool>(&bc, |x, y| RawBool::from(x == y))?,
        DType::U8 => ac.map_binary::<u8, u8, RawBool>(&bc, |x, y| RawBool::from(x == y))?,
        DType::I16 => ac.map_binary::<i16, i16, RawBool>(&bc, |x, y| RawBool::from(x == y))?,
        DType::U16 => ac.map_binary::<u16, u16, RawBool>(&bc, |x, y| RawBool::from(x == y))?,
        DType::I32 => ac.map_binary::<i32, i32, RawBool>(&bc, |x, y| RawBool::from(x == y))?,
        DType::U32 => ac.map_binary::<u32, u32, RawBool>(&bc, |x, y| RawBool::from(x == y))?,
        DType::I64 => ac.map_binary::<i64, i64, RawBool>(&bc, |x, y| RawBool::from(x == y))?,
        DType::U64 => ac.map_binary::<u64, u64, RawBool>(&bc, |x, y| RawBool::from(x == y))?,
        DType::F16 => ac.map_binary::<f16, f16, RawBool>(&bc, |x, y| {
            RawBool::from(x == y || (equal_nan && x.is_nan() && y.is_nan()))
        })?,
        DType::F32 => ac.map_binary::<f32, f32, RawBool>(&bc, |x, y| {
            RawBool::from(x == y || (equal_nan && x.is_nan() && y.is_nan()))
        })?,
        DType::F64 => ac.map_binary::<f64, f64, RawBool>(&bc, |x, y| {
            RawBool::from(x == y || (equal_nan && x.is_nan() && y.is_nan()))
        })?,
        DType::C64 => ac.map_binary::<Complex<f32>, Complex<f32>, RawBool>(&bc, |x, y| {
            RawBool::from(x == y || (equal_nan && x.is_nan() && y.is_nan()))
        })?,
        DType::C128 => ac.map_binary::<Complex<f64>, Complex<f64>, RawBool>(&bc, |x, y| {
            RawBool::from(x == y || (equal_nan && x.is_nan() && y.is_nan()))
        })?,
        crate::dtype::not_numeric!() => unreachable!(),
    };
    let mut all = true;
    flags.for_each_strided::<RawBool>(|v| all &= bool::from(v))?;
    Ok(all)
}

/// Returns `true` if `a` and `b` have identical shapes and elements (`numpy.array_equal`),
/// supporting `C64`/`C128`.
pub fn array_equal(a: &Array, b: &Array, equal_nan: bool) -> Result<bool> {
    if a.shape() != b.shape() {
        return Ok(false);
    }
    equal_broadcast_check(a, b, equal_nan)
}

/// Returns `true` if `a` and `b` are broadcast-compatible and elementwise equal
/// (`numpy.array_equiv`), supporting `C64`/`C128`.
pub fn array_equiv(a: &Array, b: &Array) -> Result<bool> {
    if broadcast_shapes(a.shape(), b.shape()).is_err() {
        return Ok(false);
    }
    equal_broadcast_check(a, b, false)
}

/// Whether `a == b` everywhere, for dtypes that are not numeric; `false` if they do not compare.
fn all_equal(a: &Array, b: &Array) -> Result<bool> {
    if a.is_empty() || b.is_empty() {
        return Ok(true);
    }
    let eq = match call(Ufunc::Equal, &[Arg::Array(a), Arg::Array(b)], None) {
        Ok(eq) => eq.array,
        Err(Error::UnsupportedDType { .. } | Error::Type(_) | Error::Promotion(_)) => {
            return Ok(false);
        }
        Err(e) => return Err(e),
    };
    let mut all = true;
    eq.for_each_strided::<RawBool>(|v| all &= bool::from(v))?;
    Ok(all)
}

/// [`all_equal`] with `equal_nan`: missing strings that are like NaN equal each other.
fn all_equal_nan(a: &Array, b: &Array) -> Result<bool> {
    let shape = crate::layout::broadcast_many(&[a.shape(), b.shape()])?;
    let x = crate::vstring::nan_places(a, &shape)?;
    let y = crate::vstring::nan_places(b, &shape)?;
    let eq = call(Ufunc::Equal, &[Arg::Array(a), Arg::Array(b)], None)?.array;
    let mut held = Vec::with_capacity(eq.len());
    eq.for_each_strided::<RawBool>(|v| held.push(bool::from(v)))?;
    Ok(held
        .iter()
        .zip(x.iter().zip(&y))
        .all(|(&h, (&x, &y))| h || (x && y)))
}

/// The ranks of the elements of `a` and `b` (see [`crate::element::ranks`]), where a NaT of one is
/// no NaT of the other.
fn ranks_of_two(a: &Array, b: &Array) -> Result<[Array; 2]> {
    let mut r = crate::element::ranks(&[a, b])?;
    let (mut y, x) = (r.remove(1), r.remove(0));
    if y.dtype() == DType::U64 && b.dtype().native().is_time() {
        y = y.map_unary::<u64, u64>(|k| k.min(u64::MAX - 1))?;
    }
    Ok([x, y])
}

/// The numeric set routine `f` run on `r`, the ranks of `a` and `b`, of which one is not numeric,
/// with the ranks it returns turned back into elements.
fn by_ranks(
    a: &Array,
    b: &Array,
    r: &[Array],
    f: impl FnOnce(&Array, &Array) -> Result<Array>,
) -> Result<Array> {
    let both = crate::shape::concatenate(&[a, b], None)?;
    let keys = crate::shape::concatenate(&[&r[0], &r[1]], None)?;
    let keys: Vec<i64> = keys
        .astype(DType::I64)?
        .to_vec()
        .ok_or(Error::InvalidValue)?;
    let at: std::collections::HashMap<i64, i64> = keys.into_iter().zip(0..).collect();
    let out = f(&r[0], &r[1])?.astype(DType::I64)?;
    let out: Vec<i64> = out.to_vec().ok_or(Error::InvalidValue)?;
    let picks = Array::from_vec(out.iter().map(|k| at[k]).collect(), &[out.len()])?;
    both.take(&picks, None)
}

/// Normalized sinc function `sin(pi * x) / (pi * x)` (`numpy.sinc`).
pub fn sinc(a: &Array) -> Result<Array> {
    if a.dtype() == DType::F128 {
        return float128_fn::sinc(a);
    }
    if a.dtype() == DType::F16 {
        return narrow(sinc(&widen(a)?)?);
    }
    if a.dtype().is_complex() {
        // 0 counts as a tiny number, whose sinc is 1.
        let tiny = Array::from_scalar(Scalar::F64(1e-20).cast_checked(a.dtype())?)?;
        let x = a.where_select(Input::Array(a), Input::Array(&tiny))?;
        let y = call(
            Ufunc::Multiply,
            &[Arg::Array(&x), Arg::Float(std::f64::consts::PI)],
            None,
        )?
        .array;
        let sin = call(Ufunc::Sin, &[Arg::Array(&y)], None)?.array;
        return Ok(call(Ufunc::TrueDivide, &[Arg::Array(&sin), Arg::Array(&y)], None)?.array);
    }
    let dt = real_float_for(a.dtype())?;
    let conv = cast_checked_array(a, dt)?;
    match dt {
        DType::F32 => conv.map_unary::<f32, f32>(Float::sinc),
        DType::F64 => conv.map_unary::<f64, f64>(Float::sinc),
        _ => unreachable!(),
    }
}

/// Modified Bessel function of the first kind, order 0 (`numpy.i0`).
pub fn i0(a: &Array) -> Result<Array> {
    if a.dtype() == DType::F128 {
        return float128_fn::i0(a);
    }
    if a.dtype() == DType::F16 {
        return narrow(i0(&widen(a)?)?);
    }
    if a.dtype().is_complex() {
        return Err(Error::dtype("i0 not supported for complex values"));
    }
    let dt = real_float_for(a.dtype())?;
    let conv = cast_checked_array(a, dt)?;
    match dt {
        DType::F32 => conv.map_unary::<f32, f32>(Float::i0),
        DType::F64 => conv.map_unary::<f64, f64>(Float::i0),
        _ => unreachable!(),
    }
}

/// Unwraps one lane by NumPy's steps. `half` is `period / 2`, and `between` says that a jump of just
/// that much could go either way. Gives whether a number met one that made it NaN.
#[inline(always)]
#[allow(clippy::eq_op)] // only NaN is not itself
fn unwrap_lane<T: Number>(
    row: &mut [T],
    (period, half, between): (T, T, bool),
    near: impl Fn(T) -> bool,
) -> bool {
    let zero = T::default();
    let low = zero.subtract(half);
    let mut prev = row.first().copied().unwrap_or(zero);
    let (mut total, mut fails) = (zero, false);
    for slot in row.iter_mut().skip(1) {
        let cur = *slot;
        let step = cur.subtract(prev);
        // The usual step is no jump, and needs no remainder.
        if !near(step) {
            let mut back = step.subtract(low).remainder(period).add(low);
            if between && back == low && step > zero {
                back = half;
            }
            let by = back.subtract(step);
            fails |= (by != by) & (cur == cur) & (prev == prev);
            total = total.add(by);
        }
        *slot = cur.add(total);
        prev = cur;
    }
    fails
}

/// Unwraps phase jumps along `axis` that are not below `discont`, by default half of `period`
/// (`numpy.unwrap`).
pub fn unwrap(p: &Array, discont: Option<f64>, axis: isize, period: f64) -> Result<Array> {
    let ax = resolve_axis(axis, p.ndim())?;
    if p.dtype() == DType::F128 {
        return float128_fn::unwrap(p, discont, ax, period);
    }
    let disc = discont.unwrap_or(period / 2.0);
    let dt = match p.dtype() {
        DType::F16 => DType::F16,
        d => real_float_for(d)?,
    };
    let out = p.astype(dt)?.try_copy_with(CopyOrder::K)?;
    let fails = std::sync::atomic::AtomicBool::new(false);
    let note = |f: bool| fails.fetch_or(f, std::sync::atomic::Ordering::Relaxed);
    macro_rules! lanes {
        ($t:ty) => {
            out.update_rows::<$t>(ax as isize, |_, row| {
                crate::kernels::walk::simd(
                    #[inline(always)]
                    || {
                        let per = <$t>::from_f64(period);
                        let parts = (per, per.divide(2.0), true);
                        let disc = <$t>::from_f64(disc);
                        note(unwrap_lane(row, parts, |step: $t| step.absolute() < disc));
                    },
                );
            })?
        };
    }
    match dt {
        DType::F16 => out.update_rows::<f16>(ax as isize, |_, row| {
            note(unwrap_half(row, disc, period));
        })?,
        DType::F32 => lanes!(f32),
        DType::F64 => lanes!(f64),
        _ => unreachable!(),
    }
    if fails.into_inner() {
        report(FpFlags::INVALID, "_unwrap")?;
    }
    Ok(out)
}

/// [`unwrap_lane`] of float16, which NumPy rounds after every step.
fn unwrap_half(row: &mut [f16], discont: f64, period: f64) -> bool {
    let r = |x: f32| f16::from_f32(x).to_f32();
    let period = f16::from_f64(period).to_f32();
    let disc = f64::from(f16::from_f64(discont).to_f32());
    let half = r(period / 2.0);
    let mut prev = row.first().map_or(0.0, |x| x.to_f32());
    let (mut total, mut fails) = (0.0, false);
    for slot in row.iter_mut().skip(1) {
        let cur = slot.to_f32();
        let step = r(cur - prev);
        let near = f64::from(step.abs()) < disc;
        if !near {
            let mut back = r(r(r(step + half).remainder(period)) - half);
            if back == -half && step > 0.0 {
                back = half;
            }
            let by = r(back - step);
            fails |= by.is_nan() && !cur.is_nan() && !prev.is_nan();
            total = r(total + by);
        }
        *slot = f16::from_f32(cur + total);
        prev = cur;
    }
    fails
}

/// [`unwrap`] of signed integers with an integer `period`, in the arithmetic of their dtype.
pub fn unwrap_int(p: &Array, discont: Option<f64>, axis: isize, period: i64) -> Result<Array> {
    let ax = resolve_axis(axis, p.ndim())?;
    let disc = discont.unwrap_or(period as f64 / 2.0);
    if p.dtype().is_integer() && !p.dtype().holds_int(period.into()) {
        return Err(Error::Bounds(format!(
            "Python integer {period} out of bounds for {}",
            p.dtype().name()
        )));
    }
    let out = p.try_copy_with(CopyOrder::K)?;
    macro_rules! lanes {
        ($t:ty) => {
            out.update_rows::<$t>(ax as isize, |_, row| {
                let parts = (period as $t, period.div_euclid(2) as $t, period % 2 == 0);
                unwrap_lane(row, parts, |step: $t| (step as f64).abs() < disc);
            })?
        };
    }
    match p.dtype() {
        DType::I8 => lanes!(i8),
        DType::I16 => lanes!(i16),
        DType::I32 => lanes!(i32),
        DType::I64 => lanes!(i64),
        _ => return Err(Error::InvalidValue),
    }
    if period == 0 && p.shape()[ax] > 1 && !p.is_empty() {
        report(FpFlags::DIVIDE, "_unwrap")?;
    }
    Ok(out)
}

/// `n` times `a[1:] - a[:-1]` along `ax` with the `subtract` ufunc (`not_equal` for booleans), as
/// NumPy does: same values, dtype, warnings and memory order.
fn diff_compute(a: &Array, n: usize, ax: usize) -> Result<Array> {
    let op = if a.dtype() == DType::Bool {
        Ufunc::NotEqual
    } else {
        Ufunc::Subtract
    };
    if n == 0 {
        return a.try_copy_with(CopyOrder::K);
    }
    let mut cur = a.clone();
    for _ in 0..n {
        let len = cur.shape()[ax].saturating_sub(1);
        let hi = cur.slice(ax, 1.min(cur.shape()[ax]), 1, len)?;
        let lo = cur.slice(ax, 0, 1, len)?;
        cur = call(op, &[Arg::Array(&hi), Arg::Array(&lo)], None)?.array;
    }
    Ok(cur)
}

/// Calculates the `n`-th discrete difference along `axis` (`numpy.diff`), supporting `C64`/`C128`.
pub fn diff(
    a: &Array,
    n: usize,
    axis: isize,
    prepend: Option<&Array>,
    append: Option<&Array>,
) -> Result<Array> {
    let nd = a.ndim();
    if nd == 0 {
        return Err(Error::value(
            "diff requires input that is at least one dimensional",
        ));
    }
    let ax = resolve_axis(axis, nd)?;
    if !a.dtype().is_time() && a.dtype() != DType::F128 {
        a.dtype().numeric("diff")?;
    }
    if prepend.is_none() && append.is_none() {
        return diff_compute(a, n, ax);
    }

    let mut dtype = a.dtype();
    for p in prepend.iter().chain(append.iter()) {
        dtype = promote_types(dtype, p.dtype())?;
    }
    let part_len = |p: &Array| -> Result<usize> {
        if p.ndim() == 0 {
            Ok(1)
        } else if p.ndim() == nd && (0..nd).all(|i| i == ax || p.shape()[i] == a.shape()[i]) {
            Ok(p.shape()[ax])
        } else {
            Err(Error::ShapeMismatch)
        }
    };

    let parts = [prepend, Some(a), append];
    let mut combined_shape = a.shape().to_vec();
    combined_shape[ax] = 0;
    for p in parts.iter().flatten() {
        combined_shape[ax] += part_len(p)?;
    }
    let all = Array::zeros(dtype, &combined_shape, Order::C)?;
    let mut at = 0usize;
    for p in parts.into_iter().flatten() {
        let k = part_len(p)?;
        if k > 0 && !all.is_empty() {
            let dst = all.slice(ax, at, 1, k)?;
            cast_into_array(p, &dst, false)?;
        }
        at += k;
    }
    diff_compute(&all, n, ax)
}

/// `weights` of [`crate::reduce::average`] that have one axis for each of `axes`, in their order, as an
/// array that broadcasts over `a`; `None` if their shape does not fit.
pub fn weights_along(weights: &Array, a: &Array, axes: &[isize]) -> Result<Option<Array>> {
    let axes = crate::layout::normalize_axes(axes, a.ndim())?;
    if weights.ndim() != axes.len()
        || (0..axes.len()).any(|i| weights.shape()[i] != a.shape()[axes[i]])
    {
        return Ok(None);
    }
    let (mut shape, mut strides) = (vec![1; a.ndim()], vec![0; a.ndim()]);
    for (i, &ax) in axes.iter().enumerate() {
        shape[ax] = weights.shape()[i];
        strides[ax] = weights.strides()[i];
    }
    weights.view(0, &shape, &strides).map(Some)
}

/// Differences between consecutive elements of flattened `a`, optionally bounded by `to_begin` and
/// `to_end` (`numpy.ediff1d`).
pub fn ediff1d(a: &Array, to_end: Option<&Array>, to_begin: Option<&Array>) -> Result<Array> {
    let dtype = a.dtype();
    if dtype == DType::F128 {
        let ends = [to_begin, to_end].map(|p| p.map(ravel_c).transpose());
        let [begin, end] = ends;
        let (begin, end) = (begin?, end?);
        return diff(&ravel_c(a)?, 1, 0, None, None).and_then(|mid| {
            let parts: Vec<&Array> = begin.iter().chain([&mid]).chain(end.iter()).collect();
            crate::shape::concatenate(&parts, Some(0))?.astype(dtype)
        });
    }
    if dtype == DType::Bool || !dtype.is_numeric() {
        return Err(Error::InvalidValue);
    }
    let check_part = |p: Option<&Array>, name: &str| -> Result<Vec<Scalar>> {
        let Some(p) = p else {
            return Ok(Vec::new());
        };
        if !can_cast(p.dtype(), dtype, Casting::SameKind) {
            return Err(Error::Type(format!(
                "dtype of `{name}` must be compatible with input `ary` under the `same_kind` \
                 casting rule."
            )));
        }
        // As NumPy assigns them: integers that do not fit wrap.
        let c = p.astype(dtype)?;
        let mut out = crate::memory::room(c.len())?;
        c.for_each_scalar(|_, s| out.push(s))?;
        Ok(out)
    };
    let begin = check_part(to_begin, "to_begin")?;
    let end = check_part(to_end, "to_end")?;

    let flat = ravel_c(a)?;
    let n = flat.len();
    let total = begin.len() + n.saturating_sub(1) + end.len();

    let mid = diff_compute(&flat, 1, 0)?;
    if begin.is_empty() && end.is_empty() {
        return Ok(mid);
    }
    macro_rules! build_ediff {
        ($t:ty) => {{
            let mut out = crate::memory::room(total)?;
            for s in begin {
                out.push(ScalarConv::from_scalar(s));
            }
            out.extend_from_slice(mid.as_slice::<$t>().ok_or(Error::InvalidValue)?);
            for s in end {
                out.push(ScalarConv::from_scalar(s));
            }
            Array::from_vec(out, &[total])
        }};
    }
    match dtype {
        DType::I8 => build_ediff!(i8),
        DType::U8 => build_ediff!(u8),
        DType::I16 => build_ediff!(i16),
        DType::U16 => build_ediff!(u16),
        DType::I32 => build_ediff!(i32),
        DType::U32 => build_ediff!(u32),
        DType::I64 => build_ediff!(i64),
        DType::U64 => build_ediff!(u64),
        DType::F16 => build_ediff!(f16),
        DType::F32 => build_ediff!(f32),
        DType::F64 => build_ediff!(f64),
        DType::C64 => build_ediff!(Complex<f32>),
        DType::C128 => build_ediff!(Complex<f64>),
        DType::Bool | crate::dtype::not_numeric!() => unreachable!(),
    }
}

enum GradCoeffs {
    Uniform {
        dx: f64,
        edge_order: usize,
    },
    NonUniform {
        dx0: f64,
        dx_last: f64,
        a_int: Vec<f64>,
        b_int: Vec<f64>,
        c_int: Vec<f64>,
        edge_order: usize,
        left_abc: [f64; 3],
        right_abc: [f64; 3],
    },
}

impl GradCoeffs {
    fn new(n: usize, sp: &Spacing, edge_order: usize) -> Result<Self> {
        if n <= edge_order {
            return Err(Error::value(
                "Shape of array too small to calculate a numerical gradient, at least (edge_order + \
                 1) elements are required.",
            ));
        }
        match sp {
            Spacing::Uniform(dx) => Ok(Self::Uniform {
                dx: *dx,
                edge_order,
            }),
            Spacing::Coords(coords) => {
                if coords.len() != n {
                    return Err(Error::value(
                        "when 1d, distances must match the length of the corresponding dimension",
                    ));
                }
                let dx: Vec<f64> = coords.windows(2).map(|w| w[1] - w[0]).collect();
                if dx.iter().all(|&d| d == dx[0]) {
                    return Ok(Self::Uniform {
                        dx: dx[0],
                        edge_order,
                    });
                }
                let mut a_int = Vec::with_capacity(n.saturating_sub(2));
                let mut b_int = Vec::with_capacity(n.saturating_sub(2));
                let mut c_int = Vec::with_capacity(n.saturating_sub(2));
                for i in 0..n.saturating_sub(2) {
                    let (dx1, dx2) = (dx[i], dx[i + 1]);
                    let sum = dx1 + dx2;
                    let prod = dx1 * dx2;
                    a_int.push(-dx2 / (dx1 * sum));
                    b_int.push((dx2 - dx1) / prod);
                    c_int.push(dx1 / (dx2 * sum));
                }
                let (left_abc, right_abc) = if edge_order == 2 {
                    let (dx1, dx2) = (dx[0], dx[1]);
                    let sum = dx1 + dx2;
                    let left = [
                        -(2.0 * dx1 + dx2) / (dx1 * sum),
                        sum / (dx1 * dx2),
                        -dx1 / (dx2 * sum),
                    ];
                    let (rx1, rx2) = (dx[n - 3], dx[n - 2]);
                    let rsum = rx1 + rx2;
                    let right = [
                        rx2 / (rx1 * rsum),
                        -rsum / (rx1 * rx2),
                        (2.0 * rx2 + rx1) / (rx2 * rsum),
                    ];
                    (left, right)
                } else {
                    ([0.0; 3], [0.0; 3])
                };
                Ok(Self::NonUniform {
                    dx0: dx[0],
                    dx_last: dx[n - 2],
                    a_int,
                    b_int,
                    c_int,
                    edge_order,
                    left_abc,
                    right_abc,
                })
            }
        }
    }

    fn apply_f64(&self, row: &mut [f64]) {
        let orig = row.to_vec();
        let n = orig.len();
        match self {
            Self::Uniform { dx, edge_order } => {
                let two_dx = 2.0 * dx;
                for i in 1..n - 1 {
                    row[i] = (orig[i + 1] - orig[i - 1]) / two_dx;
                }
                if *edge_order == 1 {
                    row[0] = (orig[1] - orig[0]) / dx;
                    row[n - 1] = (orig[n - 1] - orig[n - 2]) / dx;
                } else {
                    row[0] = (-1.5 * orig[0] + 2.0 * orig[1] - 0.5 * orig[2]) / dx;
                    row[n - 1] = (0.5 * orig[n - 3] - 2.0 * orig[n - 2] + 1.5 * orig[n - 1]) / dx;
                }
            }
            Self::NonUniform {
                dx0,
                dx_last,
                a_int,
                b_int,
                c_int,
                edge_order,
                left_abc,
                right_abc,
            } => {
                for i in 1..n - 1 {
                    let k = i - 1;
                    row[i] = a_int[k] * orig[i - 1] + b_int[k] * orig[i] + c_int[k] * orig[i + 1];
                }
                if *edge_order == 1 {
                    row[0] = (orig[1] - orig[0]) / dx0;
                    row[n - 1] = (orig[n - 1] - orig[n - 2]) / dx_last;
                } else {
                    row[0] = left_abc[0] * orig[0] + left_abc[1] * orig[1] + left_abc[2] * orig[2];
                    row[n - 1] = right_abc[0] * orig[n - 3]
                        + right_abc[1] * orig[n - 2]
                        + right_abc[2] * orig[n - 1];
                }
            }
        }
    }

    fn apply_f32(&self, row: &mut [f32]) {
        let mut tmp: Vec<f64> = row.iter().map(|&v| f64::from(v)).collect();
        self.apply_f64(&mut tmp);
        for (dst, src) in row.iter_mut().zip(tmp) {
            *dst = src as f32;
        }
    }
}

/// [`gradient`] of datetimes or timedeltas: timedeltas of the same unit, cut towards zero.
fn time_gradient(
    f: &Array,
    unit: TimeUnit,
    spacing: &[Spacing],
    axes: &[isize],
    edge_order: usize,
) -> Result<Vec<Array>> {
    let counts: Vec<i64> = (f.view_as(DType::I64)?.to_vec()).ok_or(Error::InvalidValue)?;
    // Counted from one of them, so that double precision holds the differences.
    let origin = counts.iter().copied().find(|&v| v != NAT).unwrap_or(0);
    let shifted = counts.iter().map(|&v| match v {
        NAT => f64::NAN,
        v => v.wrapping_sub(origin) as f64,
    });
    let shifted = Array::from_vec(shifted.collect::<Vec<_>>(), f.shape())?;
    let parts = gradient(&shifted, spacing, axes, edge_order)?;
    let back = |part: Array| -> Result<Array> {
        let v: Vec<f64> = part.ravel(Order::C)?.to_vec().ok_or(Error::InvalidValue)?;
        let v: Vec<i64> = v
            .into_iter()
            .map(|x| if x.is_nan() { NAT } else { x as i64 })
            .collect();
        Array::from_vec(v, part.shape())?.view_as(DType::Timedelta(unit))
    };
    parts.into_iter().map(back).collect()
}

/// Numerical gradient along `axes` with `spacing` and `edge_order` (`1` or `2`, `numpy.gradient`).
pub fn gradient(
    f: &Array,
    spacing: &[Spacing],
    axes: &[isize],
    edge_order: usize,
) -> Result<Vec<Array>> {
    if !matches!(edge_order, 1 | 2) {
        return Err(Error::value("'edge_order' greater than 2 not supported"));
    }
    if !f.dtype().is_native() {
        let order = f.dtype();
        let parts = gradient(&f.to_native()?, spacing, axes, edge_order)?;
        // Integers give float64 in native order, as in NumPy.
        let kept = order.native().is_float() || order.native().is_complex();
        return parts
            .into_iter()
            .map(|p| if kept { p.in_order_of(order) } else { Ok(p) })
            .collect();
    }
    if f.dtype() == DType::F16 {
        let wide = gradient(&widen(f)?, spacing, axes, edge_order)?;
        return wide.into_iter().map(narrow).collect();
    }
    if let DType::Datetime(unit) | DType::Timedelta(unit) = f.dtype() {
        return time_gradient(f, unit, spacing, axes, edge_order);
    }
    let quad = f.dtype() == DType::F128;
    if f.dtype() == DType::Bool || !(f.dtype().is_numeric() || quad) {
        return Err(Error::InvalidValue);
    }
    let norm_axes = normalize_axes(axes, f.ndim())?;
    if spacing.len() != norm_axes.len() {
        return Err(Error::dtype("invalid number of arguments"));
    }
    if quad {
        let parts = norm_axes.iter().zip(spacing).map(|(&ax, sp)| {
            GradCoeffs::new(f.shape()[ax], sp, edge_order)?; // for its errors
            float128_fn::gradient(f, sp, ax, edge_order)
        });
        return parts.collect();
    }
    let dtype = common_float_for(f.dtype())?;
    let base = cast_checked_array(f, dtype)?;
    let mut out = Vec::with_capacity(norm_axes.len());
    for (&ax, sp) in norm_axes.iter().zip(spacing) {
        let plan = GradCoeffs::new(f.shape()[ax], sp, edge_order)?;
        let res = base.try_copy_with(CopyOrder::K)?;
        match dtype {
            DType::F32 => res.update_rows::<f32>(ax as isize, |_, row| plan.apply_f32(row))?,
            DType::F64 => res.update_rows::<f64>(ax as isize, |_, row| plan.apply_f64(row))?,
            DType::C64 => res.update_rows::<Complex<f32>>(ax as isize, |_, row| {
                let mut re: Vec<f32> = row.iter().map(|z| z.re).collect();
                let mut im: Vec<f32> = row.iter().map(|z| z.im).collect();
                plan.apply_f32(&mut re);
                plan.apply_f32(&mut im);
                for ((slot, r), i) in row.iter_mut().zip(re).zip(im) {
                    *slot = Complex::new(r, i);
                }
            })?,
            DType::C128 => res.update_rows::<Complex<f64>>(ax as isize, |_, row| {
                let mut re: Vec<f64> = row.iter().map(|z| z.re).collect();
                let mut im: Vec<f64> = row.iter().map(|z| z.im).collect();
                plan.apply_f64(&mut re);
                plan.apply_f64(&mut im);
                for ((slot, r), i) in row.iter_mut().zip(re).zip(im) {
                    *slot = Complex::new(r, i);
                }
            })?,
            _ => unreachable!(),
        }
        out.push(res);
    }
    Ok(out)
}

/// Integrates `y` along `axis` using the composite trapezoidal rule (`numpy.trapezoid`).
pub fn trapezoid(y: &Array, x: Option<&Array>, dx: f64, axis: isize) -> Result<Array> {
    reporting_arithmetic("add", || integrate(y, x, dx, axis))
}

fn integrate(y: &Array, x: Option<&Array>, dx: f64, axis: isize) -> Result<Array> {
    let nd = y.ndim();
    let ax = resolve_axis(axis, nd)?;
    if float128_fn::any(&[y]) || x.is_some_and(|x| float128_fn::any(&[x, y])) {
        return float128_fn::trapezoid(y, x, dx, ax);
    }
    if y.dtype() == DType::Bool
        || !y.dtype().is_numeric()
        || x.is_some_and(|xv| xv.dtype() == DType::Bool || !xv.dtype().is_numeric())
    {
        return Err(Error::InvalidValue);
    }
    let out_dt = match (y.dtype(), x.map(Array::dtype)) {
        (DType::C128, _) | (_, Some(DType::C128)) => DType::C128,
        (DType::C64, Some(DType::F64 | DType::I32 | DType::U32 | DType::I64 | DType::U64)) => {
            DType::C128
        }
        (DType::C64, _) | (_, Some(DType::C64)) => {
            if y.dtype() == DType::F32 || y.dtype() == DType::C64 {
                DType::C64
            } else {
                DType::C128
            }
        }
        (DType::F32, None | Some(DType::F32)) => DType::F32,
        _ => DType::F64,
    };

    let y_conv = cast_checked_array(y, out_dt)?;
    let x_bcast = match x {
        None => None,
        Some(xv) => {
            let x_dt = if out_dt.is_complex() && !xv.dtype().is_complex() {
                if out_dt == DType::C64 {
                    DType::F32
                } else {
                    DType::F64
                }
            } else {
                out_dt
            };
            let xc = cast_checked_array(xv, x_dt)?;
            if xc.ndim() == 1 {
                if xc.len() != y.shape()[ax] {
                    return Err(Error::ShapeMismatch);
                }
                let mut strides = vec![0isize; nd];
                strides[ax] = xc.strides()[0];
                Some(xc.view(0, y.shape(), &strides)?)
            } else {
                if xc.shape().len() > nd {
                    return Err(Error::ShapeMismatch);
                }
                let b = xc.broadcast_to(y.shape())?;
                Some(b)
            }
        }
    };

    let out_shape: Vec<usize> = (0..nd).filter(|&i| i != ax).map(|i| y.shape()[i]).collect();

    if out_dt.is_complex() {
        let mut y_lanes: Vec<Vec<Complex<f64>>> = Vec::new();
        let y128 = cast_checked_array(&y_conv, DType::C128)?;
        y128.for_each_row::<Complex<f64>>(ax as isize, |_, row| y_lanes.push(row.to_vec()))?;
        let x_lanes: Option<Vec<Vec<Complex<f64>>>> = match x_bcast {
            None => None,
            Some(ref xb) => {
                let x128 = cast_checked_array(xb, DType::C128)?;
                let mut v = Vec::new();
                x128.for_each_row::<Complex<f64>>(ax as isize, |_, row| v.push(row.to_vec()))?;
                Some(v)
            }
        };
        let vals: Vec<Complex<f64>> = (0..y_lanes.len())
            .map(|k| {
                let yl = &y_lanes[k];
                let mut acc = Complex::new(0.0, 0.0);
                if yl.len() >= 2 {
                    match &x_lanes {
                        None => {
                            let h = Complex::new(0.5 * dx, 0.0);
                            for w in yl.windows(2) {
                                acc += (w[0] + w[1]) * h;
                            }
                        }
                        Some(xl_all) => {
                            let xl = &xl_all[k];
                            for i in 0..yl.len() - 1 {
                                acc += (yl[i] + yl[i + 1]) * (xl[i + 1] - xl[i]) * 0.5;
                            }
                        }
                    }
                }
                acc
            })
            .collect();
        return if out_dt == DType::C64 {
            Array::from_vec(
                vals.into_iter()
                    .map(|z| Complex::new(z.re as f32, z.im as f32))
                    .collect(),
                &out_shape,
            )
        } else {
            Array::from_vec(vals, &out_shape)
        };
    }

    let mut y_lanes: Vec<Vec<f64>> = Vec::new();
    let yf64 = cast_checked_array(&y_conv, DType::F64)?;
    yf64.for_each_row::<f64>(ax as isize, |_, row| y_lanes.push(row.to_vec()))?;
    let x_lanes: Option<Vec<Vec<f64>>> = match x_bcast {
        None => None,
        Some(ref xb) => {
            let xf64 = cast_checked_array(xb, DType::F64)?;
            let mut v = Vec::new();
            xf64.for_each_row::<f64>(ax as isize, |_, row| v.push(row.to_vec()))?;
            Some(v)
        }
    };
    let vals: Vec<f64> = (0..y_lanes.len())
        .map(|k| {
            let yl = &y_lanes[k];
            let mut acc = 0.0f64;
            if yl.len() >= 2 {
                match &x_lanes {
                    None => {
                        for w in yl.windows(2) {
                            acc += 0.5 * dx * (w[0] + w[1]);
                        }
                    }
                    Some(xl_all) => {
                        let xl = &xl_all[k];
                        for i in 0..yl.len() - 1 {
                            acc += 0.5 * (xl[i + 1] - xl[i]) * (yl[i] + yl[i + 1]);
                        }
                    }
                }
            }
            acc
        })
        .collect();
    if out_dt == DType::F32 {
        Array::from_vec(vals.into_iter().map(|v| v as f32).collect(), &out_shape)
    } else {
        Array::from_vec(vals, &out_shape)
    }
}

fn conv_corr_impl(a: &Array, v: &Array, mode: ConvolveMode, is_convolve: bool) -> Result<Array> {
    if promote_types(a.dtype(), v.dtype()) == Ok(DType::F16) {
        // NumPy's float16 correlate accumulates in float32.
        return narrow(conv_corr_impl(&widen(a)?, &widen(v)?, mode, is_convolve)?);
    }
    let quad = float128_fn::any(&[a, v]);
    let numbers = a.dtype().is_numeric() && v.dtype().is_numeric();
    if a.ndim() > 1 || v.ndim() > 1 || !(numbers || quad) {
        return Err(Error::InvalidValue);
    }
    for (x, name, place) in [(a, "a", "first"), (v, "v", "second")] {
        if x.is_empty() {
            return Err(Error::Value(if is_convolve {
                format!("{name} cannot be empty")
            } else {
                format!("{place} array argument cannot be empty")
            }));
        }
    }
    if quad {
        return float128_fn::convolve(a, v, mode, is_convolve);
    }
    let dtype = promote_types(a.dtype(), v.dtype())?;
    let a_flat = ravel_c(&cast_checked_array(a, dtype)?)?;
    let v_flat = ravel_c(&cast_checked_array(v, dtype)?)?;
    let (n, m) = (a_flat.len(), v_flat.len());
    let out_len = correlate_len(n, m, mode);

    macro_rules! run_1d {
        ($t:ty, $zero:expr, $add:expr, $mul:expr, $conj:expr) => {{
            let mut av = a_flat.values::<$t>()?;
            let mut vv = v_flat.values::<$t>()?;
            if is_convolve {
                if vv.len() > av.len() {
                    std::mem::swap(&mut av, &mut vv);
                }
                vv.reverse();
            } else {
                for x in &mut vv {
                    *x = $conj(*x);
                }
            }
            let (nn, mm) = (av.len(), vv.len());
            let start = match mode {
                ConvolveMode::Full => 0,
                ConvolveMode::Same => {
                    if nn >= mm {
                        (mm - 1) / 2
                    } else {
                        nn / 2
                    }
                }
                ConvolveMode::Valid => nn.min(mm) - 1,
            };
            let mut out = vec![$zero; out_len];
            let edge = |k: usize| {
                let i_lo = (k + 1).saturating_sub(mm);
                let i_hi = nn.min(k + 1);
                let mut acc = $zero;
                for i in i_lo..i_hi {
                    let prod = $mul(av[i], vv[mm - 1 + i - k]);
                    acc = if i == i_lo { prod } else { $add(acc, prod) };
                }
                acc
            };
            // Outputs whose window lies wholly inside `a` (k from mm - 1 to nn - 1): one tap at a
            // time across a block of outputs, a loop the compiler vectorizes. Each output adds the
            // same products in the same order as above, so the results are the same bits.
            let (lo, hi) = ((mm - 1).max(start), (nn.min(start + out_len)).max(mm - 1));
            for (idx, o) in out.iter_mut().enumerate() {
                let k = start + idx;
                if k < lo || k >= hi {
                    *o = edge(k);
                }
            }
            if hi > lo {
                let (av, vv) = (&av[..], &vv[..]);
                crate::kernels::par::chunks(
                    &mut out[lo - start..hi - start],
                    1,
                    1 << 14,
                    true,
                    |from, part| {
                        for (b, block) in part.chunks_mut(2048).enumerate() {
                            // The first input of the window of the block's first output.
                            let first = lo + from + b * 2048 + 1 - mm;
                            crate::kernels::walk::simd(
                                #[inline(always)]
                                || {
                                    let len = block.len();
                                    for (o, &x) in block.iter_mut().zip(&av[first..first + len]) {
                                        *o = $mul(x, vv[0]);
                                    }
                                    for (s, &w) in vv.iter().enumerate().skip(1) {
                                        let a = &av[first + s..first + s + len];
                                        for (o, &x) in block.iter_mut().zip(a) {
                                            *o = $add(*o, $mul(x, w));
                                        }
                                    }
                                },
                            );
                        }
                    },
                );
            }
            Array::from_vec(out, &[out_len])
        }};
    }

    match dtype {
        DType::Bool => run_1d!(
            RawBool,
            RawBool(0),
            |a: RawBool, b| a.add(b),
            |a: RawBool, b| a.multiply(b),
            |x| x
        ),
        DType::I8 => run_1d!(i8, 0i8, i8::wrapping_add, i8::wrapping_mul, |x| x),
        DType::U8 => run_1d!(u8, 0u8, u8::wrapping_add, u8::wrapping_mul, |x| x),
        DType::I16 => run_1d!(i16, 0i16, i16::wrapping_add, i16::wrapping_mul, |x| x),
        DType::U16 => run_1d!(u16, 0u16, u16::wrapping_add, u16::wrapping_mul, |x| x),
        DType::I32 => run_1d!(i32, 0i32, i32::wrapping_add, i32::wrapping_mul, |x| x),
        DType::U32 => run_1d!(u32, 0u32, u32::wrapping_add, u32::wrapping_mul, |x| x),
        DType::I64 => run_1d!(i64, 0i64, i64::wrapping_add, i64::wrapping_mul, |x| x),
        DType::U64 => run_1d!(u64, 0u64, u64::wrapping_add, u64::wrapping_mul, |x| x),
        DType::F32 => run_1d!(f32, 0.0f32, |a, b| a + b, |a, b| a * b, |x| x),
        DType::F64 => run_1d!(f64, 0.0f64, |a, b| a + b, |a, b| a * b, |x| x),
        DType::C64 => run_1d!(
            Complex<f32>,
            Complex::zero(),
            |a, b| a + b,
            |a, b| a * b,
            Complex::conj
        ),
        DType::C128 => run_1d!(
            Complex<f64>,
            Complex::zero(),
            |a, b| a + b,
            |a, b| a * b,
            Complex::conj
        ),
        DType::F16 | crate::dtype::not_numeric!() => unreachable!(),
    }
}

/// Discrete linear convolution of two 1-D sequences (`numpy.convolve`), supporting `C64`/`C128`.
pub fn convolve(a: &Array, v: &Array, mode: ConvolveMode) -> Result<Array> {
    conv_corr_impl(a, v, mode, true)
}

/// Cross-correlation of two 1-D sequences (`numpy.correlate`), conjugating `v` for `C64`/`C128`.
pub fn correlate(a: &Array, v: &Array, mode: ConvolveMode) -> Result<Array> {
    conv_corr_impl(a, v, mode, false)
}

fn interp_scalar(xv: f64, xp: &[f64], fp: &[f64], left: f64, right: f64) -> f64 {
    let n = xp.len();
    if xv.is_nan() {
        return f64::NAN;
    }
    if xv < xp[0] {
        return left;
    }
    if xv > xp[n - 1] {
        return right;
    }
    if xv == xp[n - 1] {
        return fp[n - 1];
    }
    let mut lo = 0usize;
    let mut hi = n;
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if xp[mid] <= xv {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    if xv == xp[lo] {
        return fp[lo];
    }
    let (x0, x1) = (xp[lo], xp[lo + 1]);
    let (y0, y1) = (fp[lo], fp[lo + 1]);
    if y0 == y1 {
        return y0;
    }
    let slope = (y1 - y0) / (x1 - x0);
    let res = y0 + (xv - x0) * slope;
    if res.is_nan() {
        y1 + (xv - x1) * slope
    } else {
        res
    }
}

/// One-dimensional piecewise linear interpolation (`numpy.interp`), supporting up to 64D `x`.
pub fn interp(
    x: &Array,
    xp: &[f64],
    fp: &[f64],
    left: Option<f64>,
    right: Option<f64>,
    period: Option<f64>,
) -> Result<Array> {
    if period == Some(0.0) {
        return Err(Error::value("period must be a non-zero value"));
    }
    if x.dtype().is_complex() || !x.dtype().is_numeric() {
        return Err(Error::Type(format!(
            "Cannot cast array data from dtype('{}') to dtype('float64') according to the rule \
             'safe'",
            x.dtype().name()
        )));
    }
    if period.is_some_and(|p| !p.is_finite()) {
        return Err(Error::InvalidValue);
    }
    // Nothing to look up in nothing is nothing.
    if xp.is_empty() && fp.is_empty() && x.is_empty() {
        return cast_checked_array(x, DType::F64);
    }
    if xp.is_empty() {
        return Err(Error::value("array of sample points is empty"));
    }
    if xp.len() != fp.len() {
        return Err(Error::value("fp and xp are not of the same length."));
    }
    let xf = cast_checked_array(x, DType::F64)?;
    match period {
        Some(p) => {
            let (xp_p, fp_p) = prepare_periodic_interp(xp, fp, p)?;
            let p_abs = p.abs();
            let (l, r) = (fp_p[0], fp_p[fp_p.len() - 1]);
            xf.map_unary::<f64, f64>(|v| interp_scalar(v.rem_euclid(p_abs), &xp_p, &fp_p, l, r))
        }
        None => {
            let l = left.unwrap_or(fp[0]);
            let r = right.unwrap_or(fp[fp.len() - 1]);
            xf.map_unary::<f64, f64>(|v| interp_scalar(v, xp, fp, l, r))
        }
    }
}

/// [`interp`] of complex values: the real and the imaginary parts, each by itself.
pub fn interp_complex(
    x: &Array,
    xp: &[f64],
    fp: &[Complex<f64>],
    left: Option<Complex<f64>>,
    right: Option<Complex<f64>>,
    period: Option<f64>,
) -> Result<Array> {
    let part = |of: fn(Complex<f64>) -> f64| -> Result<Array> {
        let fp: Vec<f64> = fp.iter().copied().map(of).collect();
        interp(x, xp, &fp, left.map(of), right.map(of), period)
    };
    part(|z| z.re)?.map_binary::<f64, f64, Complex<f64>>(&part(|z| z.im)?, Complex::new)
}

fn cov_matrix_impl(
    m: &Array,
    y: Option<&Array>,
    rowvar: bool,
    ddof: isize,
    fweights: Option<&[f64]>,
    aweights: Option<&[f64]>,
    dtype: DType,
) -> Result<(Array, bool)> {
    for (x, name) in [(Some(m), "m"), (y, "y")] {
        if x.is_some_and(|x| x.ndim() > 2) {
            return Err(Error::Value(format!("{name} has more than 2 dimensions")));
        }
    }
    if !dtype.is_float() && !dtype.is_complex() {
        return Err(Error::Type(format!(
            "Cannot cast ufunc 'subtract' output from dtype('float64') to dtype('{}') with casting \
             rule 'same_kind'",
            dtype.name()
        )));
    }
    let is_complex =
        dtype.is_complex() || m.dtype().is_complex() || y.is_some_and(|yv| yv.dtype().is_complex());
    if is_complex && !dtype.is_complex() {
        return Err(Error::CastError {
            from: DType::C128,
            to: dtype,
        });
    }

    if !is_complex && fweights.is_none() && aweights.is_none() {
        return real_cov(m, y, rowvar, ddof, dtype);
    }
    let push_rows = |arr: &Array, buf: &mut Vec<Complex<f64>>| -> Result<(usize, usize)> {
        let vals = to_c128_vec(arr)?;
        let (r, c) = match *arr.shape() {
            [] => (1, 1),
            [n] => (1, n),
            [r, c] => (r, c),
            _ => unreachable!(),
        };
        if !rowvar && arr.ndim() == 2 {
            buf.reserve(r * c);
            for col in 0..c {
                for row in 0..r {
                    buf.push(vals[row * c + col]);
                }
            }
            Ok((c, r))
        } else {
            buf.extend(vals);
            Ok((r, c))
        }
    };

    let mut rows_data = Vec::new();
    let (mut n_vars, n_obs) = push_rows(m, &mut rows_data)?;
    if n_vars == 0 {
        return Ok((Array::zeros(dtype, &[0, 0], Order::C)?, false));
    }
    if let Some(yv) = y {
        let mut y_buf = Vec::new();
        let (y_vars, y_obs) = push_rows(yv, &mut y_buf)?;
        if y_obs != n_obs {
            return Err(Error::ShapeMismatch);
        }
        n_vars += y_vars;
        rows_data.extend(y_buf);
    }

    if let Some(fw) = fweights
        && (fw.len() != n_obs || fw.iter().any(|&v| v < 0.0 || v != v.rint()))
    {
        return Err(Error::ShapeMismatch);
    }
    if let Some(aw) = aweights
        && (aw.len() != n_obs || aw.iter().any(|&v| v < 0.0))
    {
        return Err(Error::ShapeMismatch);
    }
    let w: Option<Vec<f64>> = match (fweights, aweights) {
        (None, None) => None,
        (Some(fw), None) => Some(fw.to_vec()),
        (None, Some(aw)) => Some(aw.to_vec()),
        (Some(fw), Some(aw)) => Some(fw.iter().zip(aw).map(|(&f, &a)| f * a).collect()),
    };
    let w_sum = match &w {
        None => n_obs as f64,
        Some(wv) => wv.iter().sum::<f64>(),
    };
    if w_sum == 0.0 && w.is_some() {
        return Err(Error::value("Weights sum to zero, can't be normalized"));
    }
    let ddof_f = ddof as f64;
    let fact = match (&w, aweights) {
        (None, _) => n_obs as f64 - ddof_f,
        (Some(_), None) => w_sum - ddof_f,
        (Some(_), Some(_)) if ddof == 0 => w_sum,
        (Some(wv), Some(aw)) => {
            let wa_sum: f64 = wv.iter().zip(aw).map(|(&wi, &ai)| wi * ai).sum();
            w_sum - ddof_f * wa_sum / w_sum
        }
    };
    // No degrees of freedom: infinity or NaN, as NumPy's division by 0.
    let fact = fact.max(0.0);
    if fact == 0.0 {
        report(FpFlags::DIVIDE, "divide")?;
    }

    for r in 0..n_vars {
        let slice = &mut rows_data[r * n_obs..(r + 1) * n_obs];
        let sum = match &w {
            None => slice.iter().copied().fold(Complex::zero(), |a, b| a + b),
            Some(wv) => slice
                .iter()
                .zip(wv)
                .fold(Complex::zero(), |a, (&x, &wi)| a + x * wi),
        };
        let avg = Complex::new(sum.re / w_sum, sum.im / w_sum);
        for x in slice.iter_mut() {
            *x -= avg;
        }
    }

    let inv_fact = 1.0 / fact;
    let mut cov_c = vec![Complex::zero(); n_vars * n_vars];
    for i in 0..n_vars {
        for j in 0..=i {
            let ri = &rows_data[i * n_obs..(i + 1) * n_obs];
            let rj = &rows_data[j * n_obs..(j + 1) * n_obs];
            let dot = match &w {
                None => ri
                    .iter()
                    .zip(rj)
                    .fold(Complex::zero(), |acc, (&a, &b)| acc + a * b.conj()),
                Some(wv) => ri
                    .iter()
                    .zip(rj)
                    .zip(wv)
                    .fold(Complex::zero(), |acc, ((&a, &b), &wi)| {
                        acc + (a * b.conj()) * wi
                    }),
            };
            let val = Complex::new(dot.re * inv_fact, dot.im * inv_fact);
            cov_c[i * n_vars + j] = val;
            cov_c[j * n_vars + i] = val.conj();
        }
    }

    finish_cov(cov_c, dtype, n_vars)
}

/// [`cov_matrix_impl`] of real data without weights: the rows read as float64 once, means summed
/// pairwise (as NumPy's `average`), and the products of every pair of rows with the dot kernel
/// (vector lanes, as NumPy's BLAS), the pairs on threads.
fn real_cov(
    m: &Array,
    y: Option<&Array>,
    rowvar: bool,
    ddof: isize,
    dtype: DType,
) -> Result<(Array, bool)> {
    let rows = |arr: &Array| -> Result<(Vec<f64>, usize, usize)> {
        let f = cast_checked_array(arr, DType::F64)?;
        let (r, c) = match *arr.shape() {
            [] => (1, 1),
            [n] => (1, n),
            [r, c] => (r, c),
            _ => unreachable!(),
        };
        if !rowvar && arr.ndim() == 2 {
            let t = f.t().try_copy(Order::C)?;
            Ok((t.values::<f64>()?, c, r))
        } else {
            Ok((f.values::<f64>()?, r, c))
        }
    };
    let (mut data, mut n_vars, n_obs) = rows(m)?;
    if n_vars == 0 {
        return Ok((Array::zeros(dtype, &[0, 0], Order::C)?, false));
    }
    if let Some(yv) = y {
        let (more, y_vars, y_obs) = rows(yv)?;
        if y_obs != n_obs {
            return Err(Error::ShapeMismatch);
        }
        n_vars += y_vars;
        data.extend(more);
    }
    // No degrees of freedom: infinity or NaN, as NumPy's division by 0.
    let fact = (n_obs as f64 - ddof as f64).max(0.0);
    if fact == 0.0 {
        report(FpFlags::DIVIDE, "divide")?;
    }
    for row in data.chunks_exact_mut(n_obs.max(1)) {
        let avg = crate::reduce::pairwise_fold(row, |a, b| a + b) / n_obs as f64;
        for x in row.iter_mut() {
            *x -= avg;
        }
    }
    let pairs: Vec<(usize, usize)> = (0..n_vars)
        .flat_map(|i| (0..=i).map(move |j| (i, j)))
        .collect();
    let row = |i: usize| &data[i * n_obs..(i + 1) * n_obs];
    // Threads only for pairs of 2^16 elements or more in all: waking them costs more below.
    let grain = ((1 << 16) / n_obs.max(1)).max(1);
    let dots = crate::kernels::par::map_pieces(pairs.len(), grain, |from, to| {
        pairs[from..to]
            .iter()
            .map(|&(i, j)| crate::kernels::reduce::dot(row(i), row(j)))
            .collect::<Vec<f64>>()
    });
    let inv_fact = 1.0 / fact;
    let mut cov = vec![Complex::zero(); n_vars * n_vars];
    for (&(i, j), d) in pairs.iter().zip(dots.into_iter().flatten()) {
        let v = Complex::new(d * inv_fact, 0.0);
        cov[i * n_vars + j] = v;
        cov[j * n_vars + i] = v;
    }
    finish_cov(cov, dtype, n_vars)
}

/// The covariance matrix `cov_c` in `dtype`, and whether it is for one variable.
fn finish_cov(cov_c: Vec<Complex<f64>>, dtype: DType, n_vars: usize) -> Result<(Array, bool)> {
    let arr = match dtype {
        DType::C128 => Array::from_vec(cov_c, &[n_vars, n_vars])?,
        DType::C64 => Array::from_vec(
            cov_c
                .into_iter()
                .map(|z| Complex::new(z.re as f32, z.im as f32))
                .collect(),
            &[n_vars, n_vars],
        )?,
        DType::F64 => {
            Array::from_vec(cov_c.into_iter().map(|z| z.re).collect(), &[n_vars, n_vars])?
        }
        DType::F32 => Array::from_vec(
            cov_c.into_iter().map(|z| z.re as f32).collect(),
            &[n_vars, n_vars],
        )?,
        _ => Array::from_vec(
            cov_c.into_iter().map(|z| f16::from_f64(z.re)).collect(),
            &[n_vars, n_vars],
        )?,
    };
    Ok((arr, n_vars == 1))
}

/// Estimates a covariance matrix (`numpy.cov`), returning a 0-d array for a single variable.
pub fn cov(
    m: &Array,
    y: Option<&Array>,
    rowvar: bool,
    ddof: isize,
    fweights: Option<&[f64]>,
    aweights: Option<&[f64]>,
    dtype: Option<DType>,
) -> Result<Array> {
    let quad = |d: Option<DType>| d.is_none_or(|d| d == DType::F128);
    if quad(dtype) && (dtype.is_some() || float128_fn::any(&[m, y.unwrap_or(m)])) {
        return float128_fn::cov(m, y, rowvar, ddof, fweights, aweights);
    }
    crate::element::numbers_only("cov", [Some(m.dtype()), y.map(Array::dtype), dtype])?;
    let base_dt = match y {
        Some(yv) => promote_types(m.dtype(), yv.dtype())?,
        None => m.dtype(),
    };
    let dt = match dtype {
        Some(d) => d,
        None => common_float_for(base_dt)?,
    };
    let (mat, squeeze) = cov_matrix_impl(m, y, rowvar, ddof, fweights, aweights, dt)?;
    if squeeze {
        mat.reshape(&[]).ok_or(Error::InvalidValue)
    } else {
        Ok(mat)
    }
}

/// Pearson product-moment correlation coefficients (`numpy.corrcoef`).
pub fn corrcoef(x: &Array, y: Option<&Array>, rowvar: bool, dtype: Option<DType>) -> Result<Array> {
    let quad = |d: Option<DType>| d.is_none_or(|d| d == DType::F128);
    if quad(dtype) && (dtype.is_some() || float128_fn::any(&[x, y.unwrap_or(x)])) {
        return float128_fn::corrcoef(x, y, rowvar);
    }
    crate::element::numbers_only("corrcoef", [Some(x.dtype()), y.map(Array::dtype), dtype])?;
    if dtype == Some(DType::F16) {
        return narrow(corrcoef(x, y, rowvar, Some(DType::F32))?);
    }
    let base_dt = match y {
        Some(yv) => promote_types(x.dtype(), yv.dtype())?,
        None => x.dtype(),
    };
    let dt = match dtype {
        Some(d) => d,
        None => common_float_for(base_dt)?,
    };
    let (mat, squeeze) = cov_matrix_impl(x, y, rowvar, 1, None, None, dt)?;
    if squeeze {
        let v = mat.get_scalar(&[0, 0])?;
        let out = if dt.is_complex() {
            let z = v.complex("corrcoef")?;
            #[allow(clippy::eq_op)]
            let d = z / z;
            if dt == DType::C64 {
                Scalar::C64(Complex::new(d.re as f32, d.im as f32))
            } else {
                Scalar::C128(d)
            }
        } else {
            let f = v.to_f64().unwrap();
            #[allow(clippy::eq_op)]
            let d = f / f;
            if dt == DType::F32 {
                Scalar::F32(d as f32)
            } else {
                Scalar::F64(d)
            }
        };
        return Array::from_scalar(out);
    }

    let n = mat.shape()[0];
    let c_vals = to_c128_vec(&mat)?;
    let stddev: Vec<f64> = (0..n).map(|i| c_vals[i * n + i].re.sqrt()).collect();
    let mut out = vec![Complex::zero(); n * n];
    for i in 0..n {
        for j in 0..n {
            let d = stddev[i] * stddev[j];
            let mut z = Complex::new(c_vals[i * n + j].re / d, c_vals[i * n + j].im / d);
            if !dt.is_complex() && !z.re.is_nan() {
                z.re = z.re.clamp(-1.0, 1.0);
            }
            out[i * n + j] = z;
        }
    }
    match dt {
        DType::C128 => Array::from_vec(out, &[n, n]),
        DType::C64 => Array::from_vec(
            out.into_iter()
                .map(|z| Complex::new(z.re as f32, z.im as f32))
                .collect(),
            &[n, n],
        ),
        DType::F64 => Array::from_vec(out.into_iter().map(|z| z.re).collect(), &[n, n]),
        DType::F32 => Array::from_vec(out.into_iter().map(|z| z.re as f32).collect(), &[n, n]),
        _ => unreachable!(),
    }
}

/// Returns the indices of the bins to which each value in `x` belongs (`numpy.digitize`).
pub fn digitize(x: &Array, bins: &Array, right: bool) -> Result<Array> {
    if x.dtype().is_complex() {
        return Err(Error::dtype("x may not be complex"));
    }
    if bins.ndim() != 1 {
        return Err(Error::value(match bins.ndim() {
            0 => "object of too small depth for desired array",
            _ => "bins must be one-dimensional",
        }));
    }
    if float128_fn::any(&[x, bins]) {
        let ranks = crate::element::ranks(&[x, bins])?;
        return digitize(&ranks[0], &ranks[1], right);
    }
    if bins.dtype().is_complex() || !x.dtype().is_numeric() || !bins.dtype().is_numeric() {
        return Err(Error::Type(format!(
            "Cannot cast array data from dtype('{}') to dtype('float64') according to the rule \
             'safe'",
            bins.dtype().name()
        )));
    }
    if bins.is_empty() {
        return Array::zeros(INTP, x.shape(), Order::C);
    }
    let dt = promote_types(x.dtype(), bins.dtype())?;
    let bin_keys = array_rank_keys(&cast_checked_array(bins, dt)?)?;
    let mono = bins_monotonicity(&bin_keys);
    if mono == 0 {
        return Err(Error::value(
            "bins must be monotonically increasing or decreasing",
        ));
    }
    let x_keys = array_rank_keys(&cast_checked_array(x, dt)?)?;
    let nb = bin_keys.len();
    let indices: Vec<isize> = if mono == 1 {
        x_keys
            .into_iter()
            .map(|k| {
                if right {
                    bin_keys.partition_point(|b| *b < k) as isize
                } else {
                    bin_keys.partition_point(|b| *b <= k) as isize
                }
            })
            .collect()
    } else {
        let rev: Vec<RankKey> = bin_keys.into_iter().rev().collect();
        x_keys
            .into_iter()
            .map(|k| {
                let pos = if right {
                    rev.partition_point(|b| *b < k)
                } else {
                    rev.partition_point(|b| *b <= k)
                };
                (nb - pos) as isize
            })
            .collect()
    };
    intp_from_isize(indices, x.shape())
}

fn check_monotonic_edges(v: &[f64]) -> Result<()> {
    if v.windows(2).any(|w| w[0] > w[1] || w[0].is_nan()) || v.last().is_some_and(|x| x.is_nan()) {
        return Err(Error::value(
            "`bins` must increase monotonically, when an array",
        ));
    }
    Ok(())
}

fn outer_edges_f64(data: &[f64], range: Option<(f64, f64)>) -> Result<(f64, f64)> {
    let (mut first, mut last) = if let Some((lo, hi)) = range {
        if lo > hi {
            return Err(Error::value(
                "max must be larger than min in range parameter.",
            ));
        }
        if !lo.is_finite() || !hi.is_finite() {
            return Err(Error::Value(format!(
                "supplied range of [{lo}, {hi}] is not finite"
            )));
        }
        (lo, hi)
    } else if data.is_empty() {
        (0.0, 1.0)
    } else {
        use crate::kernels::{element::Element, extreme::fold};
        // Both keep a NaN once met.
        let lo = fold(data, <f64 as Element>::minimum);
        let hi = fold(data, <f64 as Element>::maximum);
        if !lo.is_finite() || !hi.is_finite() {
            let name = |x: f64| {
                if x.is_nan() {
                    "nan".into()
                } else {
                    x.to_string()
                }
            };
            return Err(Error::Value(format!(
                "autodetected range of [{}, {}] is not finite",
                name(lo),
                name(hi)
            )));
        }
        (lo, hi)
    };
    if first == last {
        first -= 0.5;
        last += 0.5;
    }
    Ok((first, last))
}

fn percentile_75_25(sorted: &[f64]) -> (f64, f64) {
    let at = |q: f64| {
        let pos = (sorted.len() - 1) as f64 * q;
        let lo = pos.floor() as usize;
        let hi = (lo + 1).min(sorted.len() - 1);
        let t = pos - lo as f64;
        sorted[lo] + (sorted[hi] - sorted[lo]) * t
    };
    (at(0.75), at(0.25))
}

fn estimate_bin_count(
    data: &[f64],
    bins: Bins<'_>,
    first: f64,
    last: f64,
    has_range: bool,
    integral: bool,
) -> Result<usize> {
    let trimmed: Vec<f64> = if has_range {
        data.iter()
            .copied()
            .filter(|&v| v >= first && v <= last)
            .collect()
    } else {
        data.to_vec()
    };
    if trimmed.is_empty() {
        return Ok(1);
    }
    let n = trimmed.len();
    let n_f = n as f64;
    let ptp = {
        let (mut lo, mut hi) = (trimmed[0], trimmed[0]);
        for &v in &trimmed[1..] {
            lo = lo.min(v);
            hi = hi.max(v);
        }
        hi - lo
    };
    let std_dev = || {
        let mean = trimmed.iter().sum::<f64>() / n_f;
        let var = trimmed
            .iter()
            .map(|&v| (v - mean) * (v - mean))
            .sum::<f64>()
            / n_f;
        (mean, var.sqrt())
    };
    let fd_bw = || {
        let mut s = trimmed.clone();
        s.sort_by(f64::total_cmp);
        let (q75, q25) = percentile_75_25(&s);
        2.0 * (q75 - q25) * n_f.powf(-1.0 / 3.0)
    };
    let sturges_bw = || ptp / (n_f.log2() + 1.0);
    let sqrt_bw = || ptp / n_f.sqrt();
    let scott_bw = || (24.0 * std::f64::consts::PI.sqrt() / n_f).powf(1.0 / 3.0) * std_dev().1;
    let rice_bw = || ptp / (2.0 * n_f.powf(1.0 / 3.0));
    let doane_bw = || {
        if n <= 2 {
            return 0.0;
        }
        let sg1 = (6.0 * (n_f - 2.0) / ((n_f + 1.0) * (n_f + 3.0))).sqrt();
        let (mean, sigma) = std_dev();
        if sigma <= 0.0 {
            return 0.0;
        }
        let g1 = trimmed
            .iter()
            .map(|&v| {
                let z = (v - mean) / sigma;
                z * z * z
            })
            .sum::<f64>()
            / n_f;
        ptp / (1.0 + n_f.log2() + (1.0 + g1.abs() / sg1).log2())
    };
    let mut stone_suboptimal = false;
    let width = match bins {
        Bins::Auto => fd_bw().max(sqrt_bw() / 2.0).min(sturges_bw()),
        Bins::Fd => fd_bw(),
        Bins::Doane => doane_bw(),
        Bins::Scott => scott_bw(),
        Bins::Rice => rice_bw(),
        Bins::Sturges => sturges_bw(),
        Bins::Sqrt => sqrt_bw(),
        Bins::Stone => {
            if n <= 1 || ptp == 0.0 {
                0.0
            } else {
                let upper = 100usize.max(n_f.sqrt() as usize);
                let mut best_k = 1usize;
                let mut best_j = f64::INFINITY;
                let mut counts = Vec::new();
                for nbins in 1..=upper {
                    counts.clear();
                    counts.resize(nbins, 0usize);
                    let w = last - first;
                    let bins_f = nbins as f64;
                    for &x in &trimmed {
                        if !(x >= first && x <= last) {
                            continue;
                        }
                        let mut bin = (((x - first) / w) * bins_f) as usize;
                        if bin >= nbins {
                            bin = nbins - 1;
                        }
                        counts[bin] += 1;
                    }
                    let dot: f64 = counts
                        .iter()
                        .map(|&c| {
                            let p = c as f64 / n_f;
                            p * p
                        })
                        .sum();
                    let j = (2.0 - (n_f + 1.0) * dot) / (ptp / nbins as f64);
                    if j < best_j {
                        best_j = j;
                        best_k = nbins;
                    }
                }
                if best_k == upper {
                    stone_suboptimal = true;
                }
                ptp / best_k as f64
            }
        }
        Bins::Count(_) | Bins::Edges(_) | Bins::Array(_) => unreachable!(),
    };
    if stone_suboptimal {
        report(FpFlags::INVALID, "stone")?; // not an error: a warning of its own in NumPy
    }
    if width == 0.0 || !width.is_finite() {
        return Ok(1);
    }
    // NumPy: a bin of integers is at least one wide.
    let width = if integral { width.max(1.0) } else { width };
    let count = ((last - first) / width).ceil() as usize;
    Ok(count.max(1))
}

/// Computes only the bin edges used by [`histogram`] (`numpy.histogram_bin_edges`).
pub fn histogram_bin_edges(a: &Array, bins: Bins<'_>, range: Option<(f64, f64)>) -> Result<Array> {
    bin_edges(&booleans_as_bytes(a)?, None, bins, range)
}

/// NumPy bins booleans as `uint8` (and says so with a warning).
fn booleans_as_bytes(a: &Array) -> Result<Array> {
    match a.dtype() {
        DType::Bool => a.astype(DType::U8),
        _ => Ok(a.clone()),
    }
}

/// [`histogram_bin_edges`], reading `a` from `flat` (its values as f64) when given.
fn bin_edges(
    a: &Array,
    flat: Option<&[f64]>,
    bins: Bins<'_>,
    range: Option<(f64, f64)>,
) -> Result<Array> {
    if float128_fn::any(&[a]) || matches!(bins, Bins::Array(e) if float128_fn::any(&[a, e])) {
        return float128_fn::bin_edges(a, bins, range);
    }
    if a.dtype() == DType::Bool || a.dtype().is_complex() || !a.dtype().is_numeric() {
        return Err(Error::InvalidValue);
    }
    match bins {
        Bins::Array(e) => {
            if e.ndim() != 1 {
                return Err(Error::value("`bins` must be 1d, when an array"));
            }
            check_monotonic_edges(&to_f64_vec(e)?)?;
            Ok(e.try_copy(Order::C)?)
        }
        Bins::Edges(v) => {
            check_monotonic_edges(v)?;
            Array::from_vec(v.to_vec(), &[v.len()])
        }
        _ => {
            let owned;
            let flat = match (flat, a.as_slice::<f64>()) {
                (Some(f), _) | (None, Some(f)) => f,
                (None, None) => {
                    owned = to_f64_vec(a)?;
                    &owned
                }
            };
            let (first, last) = outer_edges_f64(flat, range)?;
            let n_bins = match bins {
                Bins::Count(0) => return Err(Error::InvalidValue),
                Bins::Count(k) => k,
                other => {
                    let integral = a.dtype().is_integer();
                    estimate_bin_count(flat, other, first, last, range.is_some(), integral)?
                }
            };
            let edges = if matches!(a.dtype(), DType::F16 | DType::F32) {
                // The edges of narrow data come from ends of its dtype, so are computed in it.
                let end = |x: f64| Array::from_vec(vec![x], &[])?.astype(a.dtype());
                let space = crate::create::Space {
                    num: n_bins + 1,
                    endpoint: true,
                    dtype: None,
                    axis: 0,
                };
                crate::create::linspace_arrays(&end(first)?, &end(last)?, space)?.0
            } else {
                crate::create::linspace(
                    Scalar::F64(first),
                    Scalar::F64(last),
                    n_bins + 1,
                    true,
                    Some(DType::F64),
                )?
            };
            let ef = to_f64_vec(&edges)?;
            if ef.windows(2).any(|w| w[0] >= w[1]) {
                return Err(Error::Value(format!(
                    "Too many bins for data range. Cannot create {n_bins} finite-sized bins."
                )));
            }
            Ok(edges)
        }
    }
}

fn find_bin<T: PartialOrd + Copy>(edges: &[T], val: T) -> Option<usize> {
    let nb = edges.len().checked_sub(1)?;
    if nb == 0 || !(val >= edges[0] && val <= edges[nb]) {
        return None;
    }
    if val == edges[nb] {
        return Some(nb - 1);
    }
    let mut lo = 0usize;
    let mut hi = nb;
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if edges[mid] <= val {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Some(lo)
}

/// The histogram of times over given edges, counted in the ticks of their common unit.
fn histogram_time(a: &Array, bins: Bins<'_>) -> Result<(Array, Array)> {
    let Bins::Array(e) = bins else {
        return Err(Error::InvalidValue);
    };
    if e.ndim() != 1 {
        return Err(Error::value("`bins` must be 1d, when an array"));
    }
    let unit = crate::dtype::promote_types(a.dtype(), e.dtype())?;
    let ticks = |x: &Array| -> Result<Vec<i64>> {
        let ticks = x.astype(unit)?.astype(DType::I64)?;
        ticks.to_vec().ok_or(Error::InvalidValue)
    };
    let edges = ticks(e)?;
    if edges.windows(2).any(|w| w[0] > w[1]) {
        return Err(Error::value(
            "`bins` must increase monotonically, when an array",
        ));
    }
    let mut counts = vec![0isize; edges.len().checked_sub(1).ok_or(Error::InvalidValue)?];
    for t in ticks(a)? {
        if let Some(b) = find_bin(&edges, t) {
            counts[b] += 1;
        }
    }
    let n = counts.len();
    Ok((intp_from_isize(counts, &[n])?, e.try_copy(Order::C)?))
}

/// Computes a 1-D histogram `(hist, bin_edges)` (`numpy.histogram`). With `weights` and without
/// `density` the histogram has their dtype.
pub fn histogram(
    a: &Array,
    bins: Bins<'_>,
    range: Option<(f64, f64)>,
    density: bool,
    weights: Option<&Array>,
) -> Result<(Array, Array)> {
    if a.dtype().is_time() && weights.is_none() && !density {
        return histogram_time(a, bins);
    }
    let quad = |x: &Array| float128_fn::any(&[a, x]);
    if quad(a) || weights.is_some_and(quad) || matches!(bins, Bins::Array(e) if quad(e)) {
        return float128_fn::histogram(a, bins, range, density, weights);
    }
    let Some(w) = weights else {
        return histogram_f64(a, bins, range, density, None);
    };
    if w.dtype().is_complex() {
        // The real and the imaginary parts add up on their own.
        let parts: Vec<Complex<f64>> =
            w.astype(DType::C128)?.to_vec().ok_or(Error::InvalidValue)?;
        let part = |f: fn(&Complex<f64>) -> f64| -> Result<(Vec<f64>, Array)> {
            let w = Array::from_vec(parts.iter().map(f).collect(), w.shape())?;
            let (h, edges) = histogram_f64(a, bins, range, false, Some(&w))?;
            Ok((h.to_vec().ok_or(Error::InvalidValue)?, edges))
        };
        let ((re, edges), (im, _)) = (part(|z| z.re)?, part(|z| z.im)?);
        let both: Vec<_> = re
            .into_iter()
            .zip(im)
            .map(|(re, im)| Complex::new(re, im))
            .collect();
        let hist = Array::from_vec(both, &[edges.len() - 1])?.astype(w.dtype())?;
        if !density {
            return Ok((hist, edges));
        }
        // NumPy's `n / diff(edges) / n.sum()`, where the sum is complex.
        let at: Vec<f64> = edges
            .astype(DType::F64)?
            .to_vec()
            .ok_or(Error::InvalidValue)?;
        let widths = Array::from_vec(at.windows(2).map(|e| e[1] - e[0]).collect(), hist.shape())?;
        let divide = |a: &Array, b: &Array| -> Result<Array> {
            use crate::ufunc::{Arg, Ufunc, call};
            Ok(call(Ufunc::Divide, &[Arg::Array(a), Arg::Array(b)], None)?.array)
        };
        let total = crate::reduce::reduce(&hist, crate::reduce::Reduction::Sum, None, false, 0)?;
        let shares = divide(&divide(&hist, &widths)?, &total)?.astype(DType::C128)?;
        return Ok((shares, edges));
    }
    let (hist, edges) = histogram_f64(a, bins, range, density, weights)?;
    let hist = if density {
        hist
    } else {
        hist.astype(w.dtype())?
    };
    Ok((hist, edges))
}

/// [`histogram`] with real weights added up in `float64`.
fn histogram_f64(
    a: &Array,
    bins: Bins<'_>,
    range: Option<(f64, f64)>,
    density: bool,
    weights: Option<&Array>,
) -> Result<(Array, Array)> {
    let a = &booleans_as_bytes(a)?;
    if a.dtype().is_complex() || !a.dtype().is_numeric() {
        return Err(Error::InvalidValue);
    }
    let owned;
    let vals = match a.as_slice::<f64>() {
        Some(v) => v,
        None => {
            owned = to_f64_vec(a)?;
            &owned[..]
        }
    };
    let uniform = !matches!(bins, Bins::Edges(_) | Bins::Array(_));
    let edges = bin_edges(a, Some(vals), bins, range)?;
    let ef = to_f64_vec(&edges)?;
    let nb = ef.len().checked_sub(1).ok_or(Error::InvalidValue)?;
    if nb == 0 {
        return Err(Error::InvalidValue);
    }
    let w_vals = match weights {
        Some(w) => {
            if w.shape() != a.shape() {
                return Err(Error::value("weights should have the same shape as a."));
            }
            Some(to_f64_vec(w)?)
        }
        None => None,
    };
    // Equal bins: the bin is computed, then moved by the edges themselves (NumPy does the
    // same), so rounding never puts a value in a bin its edges exclude.
    let (first, last) = (ef[0], ef[nb]);
    let scale = nb as f64 / (last - first);
    let bin = |v: f64| -> Option<usize> {
        if !uniform {
            return find_bin(&ef, v);
        }
        if !(v >= first && v <= last) {
            return None;
        }
        let mut b = (((v - first) * scale) as usize).min(nb - 1);
        while b > 0 && v < ef[b] {
            b -= 1;
        }
        while b + 1 < nb && v >= ef[b + 1] {
            b += 1;
        }
        Some(b)
    };

    if w_vals.is_none() && !density {
        // Counts are whole numbers, so threads, each counting a piece, change nothing.
        let parts = crate::kernels::par::map_pieces(vals.len(), 1 << 16, |from, to| {
            let mut counts = vec![0isize; nb];
            for &v in &vals[from..to] {
                if let Some(b) = bin(v) {
                    counts[b] += 1;
                }
            }
            counts
        });
        let mut counts = vec![0isize; nb];
        for part in parts {
            for (c, p) in counts.iter_mut().zip(part) {
                *c += p;
            }
        }
        return Ok((intp_from_isize(counts, &[nb])?, edges));
    }

    let mut hist = vec![0.0f64; nb];
    for (i, &v) in vals.iter().enumerate() {
        if let Some(b) = bin(v) {
            hist[b] += w_vals.as_ref().map_or(1.0, |w| w[i]);
        }
    }
    if density {
        let total: f64 = hist.iter().sum();
        if total == 0.0 || !total.is_finite() {
            return Err(Error::InvalidValue);
        }
        for (b, slot) in hist.iter_mut().enumerate() {
            let db = ef[b + 1] - ef[b];
            // As NumPy: `n / db / n.sum()`.
            *slot = *slot / db / total;
            if !slot.is_finite() {
                return Err(Error::InvalidValue);
            }
        }
    }
    Ok((Array::from_vec(hist, &[nb])?, edges))
}

/// The coordinates of the sample of `histogramdd` as NumPy reads it: the columns of an array of
/// shape `(N, D)` (`table`); anything else is `atleast_2d(sample).T`, so that a sequence holds one
/// coordinate in each element.
pub fn histogramdd_coordinates(sample: &Array, table: bool) -> Result<Vec<Array>> {
    let two = match sample.ndim() {
        0 | 1 => crate::shape::reshape(sample, &[1, sample.len()], Order::C, None)?,
        2 if table => sample.t(),
        2 => sample.clone(),
        _ => return Err(Error::value("too many values to unpack (expected 2)")),
    };
    let (d, n) = (two.shape()[0], two.shape()[1]);
    let values = two.copy(Order::C);
    let values = crate::shape::reshape(&values, &[d * n], Order::C, None)?;
    (0..d)
        .map(|i| {
            let at: Vec<i64> = (i * n..(i + 1) * n).map(|k| k as i64).collect();
            values.take(&Array::from_vec(at, &[n])?, Some(0))
        })
        .collect()
}

/// NumPy's checks of `bins` for the `d` coordinates of `histogramdd`: one entry for each, and a
/// number of bins (`Some`) is at least 1.
pub fn check_histogramdd_bins(d: usize, counts: &[Option<f64>]) -> Result<()> {
    if counts.len() != d {
        return Err(Error::value(
            "The dimension of bins must be equal to the dimension of the sample x.",
        ));
    }
    match counts.iter().position(|c| c.is_some_and(|c| c < 1.0)) {
        Some(i) => Err(Error::Value(format!(
            "`bins[{i}]` must be positive, when an integer"
        ))),
        None => Ok(()),
    }
}

/// Computes a multi-dimensional histogram `(hist, edges)` (`numpy.histogramdd`).
pub fn histogramdd(
    samples: &[Array],
    bins: &[Bins<'_>],
    range: Option<&[(f64, f64)]>,
    density: bool,
    weights: Option<&Array>,
) -> Result<(Array, Vec<Array>)> {
    let d = samples.len();
    if d == 0 || bins.len() != d || range.is_some_and(|r| r.len() != d) {
        return Err(Error::InvalidValue);
    }
    if samples.iter().any(|s| {
        s.ndim() != 1
            || s.dtype() == DType::Bool
            || s.dtype().is_complex()
            || !s.dtype().is_numeric()
    }) {
        return Err(Error::InvalidValue);
    }
    let n = samples[0].len();
    if samples.iter().any(|s| s.len() != n) {
        return Err(Error::ShapeMismatch);
    }
    if density && n == 0 {
        return Err(Error::InvalidValue);
    }
    let w_vals = match weights {
        Some(w) => {
            if w.ndim() != 1 || w.len() != n {
                return Err(Error::Value(format!(
                    "weights should have the same shape as the sample points, expected ({n},) but got {}.",
                    crate::layout::shape_text(w.shape())
                )));
            }
            Some(to_f64_vec(w)?)
        }
        None => None,
    };

    let mut edges_arrs = Vec::with_capacity(d);
    let mut edges_vecs = Vec::with_capacity(d);
    let mut nbins = Vec::with_capacity(d);
    for (dim, (s, &b)) in samples.iter().zip(bins).enumerate() {
        if !matches!(b, Bins::Count(_) | Bins::Edges(_) | Bins::Array(_)) {
            return Err(Error::InvalidValue);
        }
        let r = range.map(|rs| rs[dim]);
        let e = histogram_bin_edges(s, b, r)?;
        let ef = to_f64_vec(&e)?;
        let nb = ef.len().checked_sub(1).ok_or(Error::InvalidValue)?;
        if nb == 0 {
            return Err(Error::InvalidValue);
        }
        nbins.push(nb);
        edges_vecs.push(ef);
        edges_arrs.push(e);
    }

    let sample_vecs: Vec<Vec<f64>> = samples.iter().map(to_f64_vec).collect::<Result<_>>()?;
    let total_bins = crate::layout::checked_count(&nbins)
        .filter(|n| n.checked_mul(8).is_some_and(|b| isize::try_from(b).is_ok()))
        .ok_or_else(|| Error::value("histogramdd: too many bins"))?;
    let mut hist = vec![0.0f64; total_bins];
    let mut strides = vec![1usize; d];
    for i in (0..d - 1).rev() {
        strides[i] = strides[i + 1] * nbins[i + 1];
    }

    for row_idx in 0..n {
        let mut flat_bin = 0usize;
        let mut inside = true;
        for dim in 0..d {
            match find_bin(&edges_vecs[dim], sample_vecs[dim][row_idx]) {
                Some(b) => flat_bin += b * strides[dim],
                None => {
                    inside = false;
                    break;
                }
            }
        }
        if inside {
            hist[flat_bin] += w_vals.as_ref().map_or(1.0, |w| w[row_idx]);
        }
    }

    if density {
        let total: f64 = hist.iter().sum();
        if total == 0.0 || !total.is_finite() {
            return Err(Error::InvalidValue);
        }
        let dedges: Vec<Vec<f64>> = edges_vecs
            .iter()
            .map(|e| e.windows(2).map(|w| w[1] - w[0]).collect())
            .collect();
        for (idx, h) in hist.iter_mut().enumerate() {
            let mut vol = total;
            let mut rem = idx;
            for dim in 0..d {
                let b = rem / strides[dim];
                rem %= strides[dim];
                vol *= dedges[dim][b];
            }
            *h /= vol;
            if !h.is_finite() {
                return Err(Error::InvalidValue);
            }
        }
    }

    Ok((Array::from_vec(hist, &nbins)?, edges_arrs))
}

/// Computes a 2-D histogram `(hist, xedges, yedges)` (`numpy.histogram2d`).
pub fn histogram2d(
    x: &Array,
    y: &Array,
    bins: [Bins<'_>; 2],
    range: Option<[(f64, f64); 2]>,
    density: bool,
    weights: Option<&Array>,
) -> Result<(Array, Array, Array)> {
    let r = range.as_ref().map(|pair| pair.as_slice());
    let (h, mut edges) = histogramdd(&[x.clone(), y.clone()], &bins, r, density, weights)?;
    let yedges = edges.pop().unwrap();
    let xedges = edges.pop().unwrap();
    Ok((h, xedges, yedges))
}

// Total-order RankKey for lexsort, isin, set ops, and unique_*

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct FloatKey(u64);

impl FloatKey {
    fn from_f64(v: f64) -> Self {
        if v.is_nan() {
            return Self(u64::MAX);
        }
        let canon = if v == 0.0 { 0.0 } else { v };
        let bits = canon.to_bits();
        let ord = if (bits >> 63) != 0 {
            !bits
        } else {
            bits ^ (1u64 << 63)
        };
        Self(ord)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum RankKey {
    Bool(bool),
    Signed(i64),
    Unsigned(u64),
    Float(FloatKey),
    Complex(FloatKey, FloatKey),
}

impl RankKey {
    pub(crate) fn from_scalar(s: Scalar) -> (Self, bool) {
        match s {
            Scalar::Bool(v) => (Self::Bool(v), false),
            // Their callers refuse times, which `element::ranks` orders.
            Scalar::Datetime(v, _) | Scalar::Timedelta(v, _) => (Self::Signed(v), false),
            Scalar::I8(v) => (Self::Signed(i64::from(v)), false),
            Scalar::I16(v) => (Self::Signed(i64::from(v)), false),
            Scalar::I32(v) => (Self::Signed(i64::from(v)), false),
            Scalar::I64(v) => (Self::Signed(v), false),
            Scalar::U8(v) => (Self::Unsigned(u64::from(v)), false),
            Scalar::U16(v) => (Self::Unsigned(u64::from(v)), false),
            Scalar::U32(v) => (Self::Unsigned(u64::from(v)), false),
            Scalar::U64(v) => (Self::Unsigned(v), false),
            Scalar::F16(v) => (Self::Float(FloatKey::from_f64(v.to_f64())), v.is_nan()),
            Scalar::F32(v) => (Self::Float(FloatKey::from_f64(f64::from(v))), v.is_nan()),
            Scalar::F64(v) => (Self::Float(FloatKey::from_f64(v)), v.is_nan()),
            Scalar::C64(v) => {
                let nan = v.re.is_nan() || v.im.is_nan();
                if nan {
                    (Self::Complex(FloatKey(u64::MAX), FloatKey(u64::MAX)), true)
                } else {
                    (
                        Self::Complex(
                            FloatKey::from_f64(f64::from(v.re)),
                            FloatKey::from_f64(f64::from(v.im)),
                        ),
                        false,
                    )
                }
            }
            Scalar::C128(v) => {
                let nan = v.re.is_nan() || v.im.is_nan();
                if nan {
                    (Self::Complex(FloatKey(u64::MAX), FloatKey(u64::MAX)), true)
                } else {
                    (
                        Self::Complex(FloatKey::from_f64(v.re), FloatKey::from_f64(v.im)),
                        false,
                    )
                }
            }
        }
    }
}

fn array_rank_keys(a: &Array) -> Result<Vec<RankKey>> {
    a.dtype().numeric("set routines")?;
    let mut keys = crate::memory::room(a.len())?;
    a.for_each_scalar(|_, s| keys.push(RankKey::from_scalar(s).0))?;
    Ok(keys)
}

fn array_keys_and_scalars(a: &Array) -> Result<(Vec<RankKey>, Vec<Scalar>, bool)> {
    a.dtype().numeric("set routines")?;
    crate::memory::fits::<(RankKey, Scalar)>(a.len())?;
    let mut keys = Vec::with_capacity(a.len());
    let mut scalars = Vec::with_capacity(a.len());
    let mut has_nan = false;
    a.for_each_scalar(|_, s| {
        let (k, is_nan) = RankKey::from_scalar(s);
        has_nan |= is_nan;
        keys.push(k);
        scalars.push(s);
    })?;
    Ok((keys, scalars, has_nan))
}

fn scalars_to_1d(vals: Vec<Scalar>, dtype: DType) -> Result<Array> {
    let n = vals.len();
    if n == 0 {
        return Array::zeros(dtype, &[0], Order::C);
    }
    crate::create::vec_from_scalars(vals, dtype, &[n])
}

/// Indirect stable sort using a sequence of keys (last key is primary, `numpy.lexsort`).
pub fn lexsort(keys: &[Array], axis: isize) -> Result<Array> {
    let first = keys
        .first()
        .ok_or_else(|| Error::dtype("need sequence of keys with len > 0 in lexsort"))?;
    let shape = first.shape();
    if keys.iter().any(|k| !k.dtype().is_numeric()) {
        let ranked = keys
            .iter()
            .map(|k| match k.dtype().is_numeric() {
                true => Ok(k.clone()),
                false => Ok(crate::element::ranks(&[k])?.remove(0)),
            })
            .collect::<Result<Vec<_>>>()?;
        return lexsort(&ranked, axis);
    }
    if keys.iter().any(|k| k.shape() != shape) {
        return Err(Error::value("all keys need to be the same shape"));
    }
    if shape.is_empty() {
        // The order of one element, for the axis 0 that an array of numbers has not.
        return match axis {
            0 | -1 => Array::zeros(INTP, shape, Order::C),
            _ => resolve_axis(axis, 0).and_then(|_| Err(Error::InvalidValue)),
        };
    }
    let ax = resolve_axis(axis, shape.len())?;
    let n_keys = keys.len();
    if shape.contains(&0) {
        return Array::zeros(INTP, shape, Order::C);
    }
    let ax = ax as isize;
    let sorts = |k: &Array| crate::sort::argsort(k, Some(ax), crate::sort::SortKind::Stable);
    // The last key alone, which decides where no two of its elements are equal.
    let along = |a: &Array, order: &Array| match a.ndim() {
        1 => crate::index::take(a, order, Some(0)),
        _ => crate::manip::take_along_axis(a, order, Some(ax)),
    };
    let last = &keys[n_keys - 1];
    let order = sorts(last)?;
    if n_keys == 1 || !crate::sort::has_ties(&along(last, &order)?, ax)? {
        return Ok(order);
    }
    // By each key in turn, as NumPy: a stable sort keeps the order by the keys before.
    let mut order = sorts(first)?;
    for key in &keys[1..] {
        let by = sorts(&along(key, &order)?)?;
        order = along(&order, &by)?;
    }
    Ok(order)
}

/// Elementwise membership test `element in test_elements` (`numpy.isin`).
pub fn isin(
    element: &Array,
    test_elements: &Array,
    assume_unique: bool,
    invert: bool,
    table: bool,
) -> Result<Array> {
    let no_table = || {
        Err(Error::value(
            "The 'table' method is only supported for boolean or integer arrays. Please select \
             'sort' or None for kind.",
        ))
    };
    if !(element.dtype().is_numeric() && test_elements.dtype().is_numeric()) {
        if table {
            return no_table();
        }
        let r = crate::element::ranks(&[element, test_elements])?;
        let found = isin(&r[0], &r[1], assume_unique, invert, false)?;
        if element.dtype().is_time() {
            return crate::datetime::nat_not_in(found, element, invert);
        }
        return Ok(found);
    }
    let dt = promote_types(element.dtype(), test_elements.dtype())?;
    let whole = |a: &Array| a.dtype().is_integer();
    if dt.is_float() && whole(element) && whole(test_elements) {
        // Signed ones and uint64 have no integer dtype in common; no negative one is in the other.
        let signed = |a: &Array| -> Result<Vec<i64>> { a.astype(DType::I64)?.values() };
        if test_elements.dtype() != DType::U64 {
            let mut test = signed(test_elements)?;
            test.retain(|&v| v >= 0);
            let n = test.len();
            let test = Array::from_vec(test, &[n])?.astype(DType::U64)?;
            return isin(element, &test, assume_unique, invert, table);
        }
        let bits = element.astype(DType::U64)?;
        let found = isin(&bits, test_elements, assume_unique, false, table)?;
        let hits = found.values::<RawBool>()?.into_iter().zip(signed(element)?);
        let flags = hits.map(|(f, v)| RawBool::from((f.truthy() && v >= 0) ^ invert));
        return Array::from_vec(flags.collect(), element.shape());
    }
    if table && (dt.is_float() || dt.is_complex()) {
        return no_table();
    }
    let el = cast_checked_array(element, dt)?;
    let test = cast_checked_array(test_elements, dt)?;
    if let Some(out) = isin_typed(&el, &test, invert)? {
        return Ok(out);
    }
    let (mut test_keys, _, _) = array_keys_and_scalars(&test)?;
    // Drop NaNs from `test_keys` since NaN != NaN.
    test_keys.retain(|&k| {
        !matches!(
            k,
            RankKey::Float(FloatKey(u64::MAX))
                | RankKey::Complex(FloatKey(u64::MAX), FloatKey(u64::MAX))
        )
    });
    test_keys.sort_unstable();
    if !assume_unique {
        test_keys.dedup();
    }

    let mut flags = Vec::with_capacity(el.len());
    el.for_each_scalar(|_, s| {
        let (k, is_nan) = RankKey::from_scalar(s);
        let hit = !is_nan && test_keys.binary_search(&k).is_ok();
        flags.push(RawBool::from(hit ^ invert));
    })?;
    Array::from_vec(flags, element.shape())
}

/// [`isin`] for integers, booleans and floats already cast to one dtype, without going through
/// scalars: a bit table over the range of `test` when that range is small, as NumPy's
/// `kind='table'`, otherwise binary search in the sorted test values.
fn isin_typed(el: &Array, test: &Array, invert: bool) -> Result<Option<Array>> {
    macro_rules! int {
        ($t:ty) => {
            isin_int::<$t>(el, test, invert, |x| x as i128)
        };
    }
    let out = match el.dtype() {
        DType::Bool => isin_int::<RawBool>(el, test, invert, |x| i128::from(x.0 != 0))?,
        DType::I8 => int!(i8)?,
        DType::U8 => int!(u8)?,
        DType::I16 => int!(i16)?,
        DType::U16 => int!(u16)?,
        DType::I32 => int!(i32)?,
        DType::U32 => int!(u32)?,
        DType::I64 => int!(i64)?,
        DType::U64 => int!(u64)?,
        DType::F32 => isin_float::<f32>(el, test, invert)?,
        DType::F64 => isin_float::<f64>(el, test, invert)?,
        _ => return Ok(None),
    };
    Ok(Some(out))
}

/// `el` in C order, so that the result is laid out as NumPy's.
fn c_order(a: &Array) -> Result<std::borrow::Cow<'_, Array>> {
    Ok(if a.is_c_contiguous() {
        std::borrow::Cow::Borrowed(a)
    } else {
        std::borrow::Cow::Owned(a.try_copy(Order::C)?)
    })
}

fn isin_int<T: crate::dtype::Item + Copy + Send + Sync>(
    el: &Array,
    test: &Array,
    invert: bool,
    wide: impl Fn(T) -> i128 + Sync,
) -> Result<Array> {
    let values: Vec<i128> = match test.as_slice::<T>() {
        Some(s) => s.iter().map(|&x| wide(x)).collect(),
        None => test
            .to_vec::<T>()
            .unwrap_or_default()
            .into_iter()
            .map(&wide)
            .collect(),
    };
    let el = c_order(el)?;
    let (Some(&low), Some(&high)) = (values.iter().min(), values.iter().max()) else {
        return el.map_unary::<T, RawBool>(|_| RawBool::from(invert));
    };
    let span = high - low + 1;
    // NumPy picks its table when the range is at most six times both sizes together.
    let budget = (6 * (el.len() + values.len())).max(1 << 16) as i128;
    if span <= budget {
        let mut bits = vec![0u64; (span as usize).div_ceil(64)];
        for &v in &values {
            let i = (v - low) as usize;
            bits[i / 64] |= 1 << (i % 64);
        }
        return el.map_unary::<T, RawBool>(|x| {
            let v = wide(x);
            let hit = v >= low && v <= high && {
                let i = (v - low) as usize;
                bits[i / 64] >> (i % 64) & 1 != 0
            };
            RawBool::from(hit ^ invert)
        });
    }
    let mut sorted = values;
    sorted.sort_unstable();
    sorted.dedup();
    el.map_unary::<T, RawBool>(|x| RawBool::from(sorted.binary_search(&wide(x)).is_ok() ^ invert))
}

fn isin_float<T: crate::dtype::Item + Float + Send + Sync>(
    el: &Array,
    test: &Array,
    invert: bool,
) -> Result<Array> {
    let mut sorted: Vec<T> = test.to_vec::<T>().unwrap_or_default();
    sorted.retain(|x| !x.isnan());
    // No NaN is left, so the order is total and -0.0 finds 0.0.
    sorted.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
    let el = c_order(el)?;
    el.map_unary::<T, RawBool>(|x| {
        let hit = !x.isnan()
            && sorted
                .binary_search_by(|p| p.partial_cmp(&x).unwrap_or(Ordering::Equal))
                .is_ok();
        RawBool::from(hit ^ invert)
    })
}

fn sorted_unique_with_indices(a: &Array) -> Result<Vec<(RankKey, Scalar, usize)>> {
    let (keys, scalars, _) = array_keys_and_scalars(a)?;
    let mut pairs: Vec<(RankKey, usize)> =
        keys.into_iter().enumerate().map(|(i, k)| (k, i)).collect();
    pairs.sort_unstable();
    let mut out = Vec::new();
    let mut last: Option<RankKey> = None;
    for (k, i) in pairs {
        if last != Some(k) {
            last = Some(k);
            out.push((k, scalars[i], i));
        }
    }
    Ok(out)
}

/// Sorted unique elements common to `a` and `b`, optionally with first-occurrence indices
/// (`numpy.intersect1d`).
pub fn intersect1d(
    a: &Array,
    b: &Array,
    assume_unique: bool,
    return_indices: bool,
) -> Result<(Array, Option<(Array, Array)>)> {
    if !(a.dtype().is_numeric() && b.dtype().is_numeric()) {
        let r = ranks_of_two(a, b)?;
        let found = intersect1d(&r[0], &r[1], assume_unique, return_indices)?.1;
        let values = by_ranks(a, b, &r, |x, y| {
            Ok(intersect1d(x, y, assume_unique, false)?.0)
        })?;
        return Ok((values, found));
    }
    let mut dt = promote_types(a.dtype(), b.dtype())?;
    // Beside uint64 a signed integer stays exact: what both hold fits int64, and is not negative.
    let exact = dt == DType::F64 && a.dtype().is_integer() && b.dtype().is_integer();
    if exact {
        dt = DType::I64;
    }
    let ac = a.astype(dt)?;
    let bc = b.astype(dt)?;

    let ua = if assume_unique {
        let (keys, scalars, _) = array_keys_and_scalars(&ac)?;
        let mut p: Vec<(RankKey, Scalar, usize)> = keys
            .into_iter()
            .zip(scalars)
            .enumerate()
            .map(|(i, (k, s))| (k, s, i))
            .collect();
        p.sort_unstable_by(|x, y| x.0.cmp(&y.0).then_with(|| x.2.cmp(&y.2)));
        p
    } else {
        sorted_unique_with_indices(&ac)?
    };
    let ub = if assume_unique {
        let (keys, scalars, _) = array_keys_and_scalars(&bc)?;
        let mut p: Vec<(RankKey, Scalar, usize)> = keys
            .into_iter()
            .zip(scalars)
            .enumerate()
            .map(|(i, (k, s))| (k, s, i))
            .collect();
        p.sort_unstable_by(|x, y| x.0.cmp(&y.0).then_with(|| x.2.cmp(&y.2)));
        p
    } else {
        sorted_unique_with_indices(&bc)?
    };

    let (mut vals, mut ia, mut ib) = (Vec::new(), Vec::new(), Vec::new());
    let (mut i, mut j) = (0usize, 0usize);
    while i < ua.len() && j < ub.len() {
        match ua[i].0.cmp(&ub[j].0) {
            Ordering::Less => i += 1,
            Ordering::Greater => j += 1,
            Ordering::Equal if exact && ua[i].1.to_i64().is_some_and(|v| v < 0) => {
                i += 1;
                j += 1;
            }
            Ordering::Equal => {
                vals.push(ua[i].1);
                if return_indices {
                    ia.push(ua[i].2 as isize);
                    ib.push(ub[j].2 as isize);
                }
                i += 1;
                j += 1;
            }
        }
    }
    let val_arr = scalars_to_1d(vals, dt)?;
    let idx_pair = if return_indices {
        let n = ia.len();
        Some((intp_from_isize(ia, &[n])?, intp_from_isize(ib, &[n])?))
    } else {
        None
    };
    Ok((val_arr, idx_pair))
}

/// Sorted union of unique elements from `a` and `b` (`numpy.union1d`).
pub fn union1d(a: &Array, b: &Array) -> Result<Array> {
    if !(a.dtype().is_numeric() && b.dtype().is_numeric()) {
        return by_ranks(a, b, &crate::element::ranks(&[a, b])?, union1d);
    }
    let dt = promote_types(a.dtype(), b.dtype())?;
    let ac = cast_checked_array(a, dt)?;
    let bc = cast_checked_array(b, dt)?;
    let (ka, sa, _) = array_keys_and_scalars(&ac)?;
    let (kb, sb, _) = array_keys_and_scalars(&bc)?;
    let mut all: Vec<(RankKey, Scalar)> = ka
        .into_iter()
        .zip(sa)
        .chain(kb.into_iter().zip(sb))
        .collect();
    all.sort_unstable_by_key(|x| x.0);
    let mut out = Vec::new();
    let mut last: Option<RankKey> = None;
    for (k, s) in all {
        if last != Some(k) {
            last = Some(k);
            out.push(s);
        }
    }
    scalars_to_1d(out, dt)
}

/// Unique elements in `a` that are not in `b` (`numpy.setdiff1d`).
pub fn setdiff1d(a: &Array, b: &Array, assume_unique: bool) -> Result<Array> {
    // The elements are those of `a`, in its byte order.
    if !a.dtype().is_native() {
        return setdiff1d(&a.to_native()?, b, assume_unique)?.in_order_of(a.dtype());
    }
    if !(a.dtype().is_numeric() && b.dtype().is_numeric()) {
        // NumPy's order: `unique(a)`, in the dtype of `a`, without what is in `b`.
        let u = match assume_unique {
            true => a.try_flatten(Order::C)?,
            false => crate::sort::unique(a, false, false, false)?.values,
        };
        return crate::manip::extract(&isin(&u, b, assume_unique, true, false)?, &u);
    }
    let cmp_dt = promote_types(a.dtype(), b.dtype())?;
    let a_cmp = cast_checked_array(a, cmp_dt)?;
    let b_cmp = cast_checked_array(b, cmp_dt)?;
    let mut b_keys = array_rank_keys(&b_cmp)?;
    b_keys.sort_unstable();
    b_keys.dedup();

    if assume_unique {
        let a_cmp_keys = array_rank_keys(&a_cmp)?;
        let mut a_orig = Vec::with_capacity(a.len());
        a.for_each_scalar(|_, s| a_orig.push(s))?;
        let out: Vec<Scalar> = a_orig
            .into_iter()
            .zip(a_cmp_keys)
            .filter(|&(_, k)| b_keys.binary_search(&k).is_err())
            .map(|(s, _)| s)
            .collect();
        return scalars_to_1d(out, a.dtype());
    }

    let uniq = sorted_unique_with_indices(a)?;
    let a_cmp_keys = array_rank_keys(&a_cmp)?;
    let out: Vec<Scalar> = uniq
        .into_iter()
        .filter(|&(_, _, idx)| b_keys.binary_search(&a_cmp_keys[idx]).is_err())
        .map(|(_, s, _)| s)
        .collect();
    scalars_to_1d(out, a.dtype())
}

/// Sorted exclusive-or of unique elements in `a` and `b` (`numpy.setxor1d`).
pub fn setxor1d(a: &Array, b: &Array, assume_unique: bool) -> Result<Array> {
    if !(a.dtype().is_numeric() && b.dtype().is_numeric()) {
        return by_ranks(a, b, &ranks_of_two(a, b)?, |x, y| {
            setxor1d(x, y, assume_unique)
        });
    }
    let dt = promote_types(a.dtype(), b.dtype())?;
    let ac = cast_checked_array(a, dt)?;
    let bc = cast_checked_array(b, dt)?;
    let mut items: Vec<(RankKey, Scalar)> = if assume_unique {
        let (ka, sa, _) = array_keys_and_scalars(&ac)?;
        let (kb, sb, _) = array_keys_and_scalars(&bc)?;
        ka.into_iter()
            .zip(sa)
            .chain(kb.into_iter().zip(sb))
            .collect()
    } else {
        let ua = sorted_unique_with_indices(&ac)?;
        let ub = sorted_unique_with_indices(&bc)?;
        ua.into_iter().chain(ub).map(|(k, s, _)| (k, s)).collect()
    };
    items.sort_unstable_by_key(|x| x.0);
    let mut out = Vec::new();
    for run in items.chunk_by(|x, y| x.0 == y.0) {
        if run.len() == 1 {
            out.push(run[0].1);
        }
    }
    scalars_to_1d(out, dt)
}

/// Array API `unique_all(x)`: returns sorted unique values, first-occurrence indices, inverse
/// indices (preserving `x`'s shape), and counts. Supports `C64`/`C128` and 0D..64D.
pub fn unique_all(x: &Array) -> Result<UniqueResult> {
    let (keys, scalars, _) = array_keys_and_scalars(x)?;
    let n = keys.len();
    let mut pairs: Vec<(RankKey, usize)> =
        keys.into_iter().enumerate().map(|(i, k)| (k, i)).collect();
    pairs.sort_unstable();

    let mut values = Vec::new();
    let mut indices = Vec::new();
    let mut starts = Vec::new();
    let mut inverse = vec![0isize; n];
    let mut last: Option<RankKey> = None;
    for (at, &(k, orig_i)) in pairs.iter().enumerate() {
        if last != Some(k) {
            last = Some(k);
            values.push(scalars[orig_i]);
            indices.push(orig_i as isize);
            starts.push(at);
        }
        inverse[orig_i] = (values.len() - 1) as isize;
    }
    starts.push(n);
    let counts: Vec<isize> = starts.windows(2).map(|w| (w[1] - w[0]) as isize).collect();
    let u_len = values.len();

    Ok(UniqueResult {
        values: scalars_to_1d(values, x.dtype())?,
        indices: intp_from_isize(indices, &[u_len])?,
        inverse: intp_from_isize(inverse, x.shape())?,
        counts: intp_from_isize(counts, &[u_len])?,
    })
}

/// Array API `unique_values(x)`: returns sorted unique elements as a 1-D array.
pub fn unique_values(x: &Array) -> Result<Array> {
    Ok(unique_all(x)?.values)
}

/// Array API `unique_counts(x)`: returns `(values, counts)`.
pub fn unique_counts(x: &Array) -> Result<(Array, Array)> {
    let u = unique_all(x)?;
    Ok((u.values, u.counts))
}

/// Array API `unique_inverse(x)`: returns `(values, inverse_indices)`.
pub fn unique_inverse(x: &Array) -> Result<(Array, Array)> {
    let u = unique_all(x)?;
    Ok((u.values, u.inverse))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::MAX_NDIM;

    fn f64_arr(v: Vec<f64>, shape: &[usize]) -> Array {
        Array::from_vec(v, shape).unwrap()
    }

    #[test]
    fn round_inf_nan_to_num_and_complex() {
        let c = Array::from_vec(
            vec![
                Complex::new(1.24f64, 2.75),
                Complex::new(f64::NAN, f64::INFINITY),
            ],
            &[2],
        )
        .unwrap();
        let rc = round(&c.slice(0, 0, 1, 1).unwrap(), 1).unwrap();
        assert_eq!(
            rc.to_vec::<Complex<f64>>().unwrap(),
            vec![Complex::new(1.2, 2.8)]
        );

        let cleaned = nan_to_num(&c, -1.0, Some(99.0), None).unwrap();
        assert_eq!(
            cleaned.to_vec::<Complex<f64>>().unwrap(),
            vec![Complex::new(1.24, 2.75), Complex::new(-1.0, 99.0)]
        );

        let f = f64_arr(vec![f64::INFINITY, -f64::INFINITY, f64::NAN, 0.0], &[4]);
        let pos: Vec<bool> = isposinf(&f)
            .unwrap()
            .to_vec::<RawBool>()
            .unwrap()
            .into_iter()
            .map(bool::from)
            .collect();
        assert_eq!(pos, vec![true, false, false, false]);
        let neg: Vec<bool> = isneginf(&f)
            .unwrap()
            .to_vec::<RawBool>()
            .unwrap()
            .into_iter()
            .map(bool::from)
            .collect();
        assert_eq!(neg, vec![false, true, false, false]);
        assert!(isposinf(&c).is_err());

        let mut ro = f.clone();
        ro.set_read_only();
        assert_eq!(
            nan_to_num_in_place(ArrayMut::alias(&ro), 0.0, None, None).unwrap_err(),
            Error::ReadOnly
        );
    }

    #[test]
    fn close_and_equal_with_complex_and_64d() {
        let c1 = Array::from_vec(
            vec![Complex::new(1.0f64, 2.0), Complex::new(f64::NAN, 0.0)],
            &[2],
        )
        .unwrap();
        let c2 = Array::from_vec(
            vec![
                Complex::new(1.0 + 1e-9, 2.0 - 1e-9),
                Complex::new(0.0, f64::NAN),
            ],
            &[2],
        )
        .unwrap();
        assert!(!allclose(&c1, &c2, 1e-5, 1e-8, false).unwrap());
        assert!(allclose(&c1, &c2, 1e-5, 1e-8, true).unwrap());
        assert!(!array_equal(&c1, &c1, false).unwrap());
        assert!(array_equal(&c1, &c1, true).unwrap());

        let a = Array::from_vec(vec![1i64, 2], &[2]).unwrap();
        let b = Array::from_vec(vec![1i32, 2, 1, 2], &[2, 2]).unwrap();
        assert!(array_equiv(&a, &b).unwrap());

        let s64 = [1usize; MAX_NDIM];
        let a64 = Array::ones(DType::C64, &s64, Order::C).unwrap();
        let b64 = Array::ones(DType::F32, &s64, Order::C).unwrap();
        assert!(allclose(&a64, &b64, 1e-6, 1e-6, false).unwrap());
    }

    #[test]
    fn sinc_i0_unwrap_diff_gradient_trapezoid() {
        let z = f64_arr(vec![0.0, 1.0], &[2]);
        assert!((sinc(&z).unwrap().to_vec::<f64>().unwrap()[0] - 1.0).abs() < 1e-15);
        assert!((i0(&z).unwrap().to_vec::<f64>().unwrap()[0] - 1.0).abs() < 1e-15);

        let p = f64_arr(vec![0.0, 1.0, 2.0, -1.0, 0.0], &[5]);
        assert_eq!(
            unwrap(&p, None, 0, 4.0).unwrap().to_vec::<f64>().unwrap(),
            vec![0.0, 1.0, 2.0, 3.0, 4.0]
        );

        let a = Array::from_vec(vec![1i32, 2, 4, 7], &[4]).unwrap();
        let pre = Array::from_scalar(Scalar::I64(0)).unwrap();
        let app = Array::from_scalar(Scalar::F64(10.5)).unwrap();
        assert_eq!(
            diff(&a, 1, 0, Some(&pre), Some(&app))
                .unwrap()
                .to_vec::<f64>()
                .unwrap(),
            vec![1.0, 1.0, 2.0, 3.0, 3.5]
        );
        assert_eq!(
            ediff1d(&a, None, Some(&Array::from_vec(vec![-5i16], &[1]).unwrap()))
                .unwrap()
                .to_vec::<i32>()
                .unwrap(),
            vec![-5, 1, 2, 3]
        );

        let x = vec![0.0, 2.0, 3.0, 6.0, 8.0];
        let y = f64_arr(x.iter().map(|&v| v * v).collect(), &[5]);
        let g = gradient(&y, &[Spacing::Coords(x)], &[0], 2).unwrap();
        for (&got, &want) in g[0]
            .to_vec::<f64>()
            .unwrap()
            .iter()
            .zip(&[0.0, 4.0, 6.0, 12.0, 16.0])
        {
            assert!((got - want).abs() < 1e-12);
        }

        let ty = f64_arr(vec![1.0, 2.0, 3.0], &[3]);
        let tx = f64_arr(vec![4.0, 6.0, 8.0], &[3]);
        let trap = trapezoid(&ty, Some(&tx), 1.0, 0).unwrap();
        assert_eq!(trap.ndim(), 0);
        assert_eq!(trap.get_scalar(&[]).unwrap(), Scalar::F64(8.0));
    }

    #[test]
    fn convolve_correlate_complex_and_interp() {
        let a = Array::from_vec(
            vec![Complex::new(1.0f64, 1.0), Complex::new(2.0, 0.0)],
            &[2],
        )
        .unwrap();
        let v = Array::from_vec(
            vec![Complex::new(0.0f64, 1.0), Complex::new(3.0, 0.0)],
            &[2],
        )
        .unwrap();
        let corr = correlate(&a, &v, ConvolveMode::Valid).unwrap();
        assert_eq!(
            corr.to_vec::<Complex<f64>>().unwrap(),
            vec![Complex::new(7.0, -1.0)]
        );
        let conv = convolve(&a, &v, ConvolveMode::Full).unwrap();
        assert_eq!(
            conv.to_vec::<Complex<f64>>().unwrap(),
            vec![
                Complex::new(-1.0, 1.0),
                Complex::new(3.0, 5.0),
                Complex::new(6.0, 0.0),
            ]
        );

        let x = f64_arr(vec![1.5, 2.5], &[2]);
        let out = interp(&x, &[1.0, 2.0], &[10.0, 20.0], None, Some(-9.0), None).unwrap();
        assert_eq!(out.to_vec::<f64>().unwrap(), vec![15.0, -9.0]);
    }

    #[test]
    fn cov_corrcoef_digitize_and_histograms() {
        let m = f64_arr(vec![0.0, 1.0, 2.0, 2.0, 1.0, 0.0], &[2, 3]);
        let c = cov(&m, None, true, 1, None, None, None).unwrap();
        assert_eq!(c.to_vec::<f64>().unwrap(), vec![1.0, -1.0, -1.0, 1.0]);
        let r = corrcoef(&m, None, true, Some(DType::F32)).unwrap();
        assert_eq!(r.dtype(), DType::F32);
        assert_eq!(r.to_vec::<f32>().unwrap(), vec![1.0, -1.0, -1.0, 1.0]);

        let bins = f64_arr(vec![0.0, 1.0, 2.0], &[3]);
        let x = f64_arr(vec![-1.0, 0.5, 1.5, 3.0], &[4]);
        let d = digitize(&x, &bins, false).unwrap();
        assert_eq!(d.to_vec::<i64>().unwrap(), vec![0, 1, 2, 3]);

        let (h, e) = histogram(&x, Bins::Count(2), Some((0.0, 4.0)), false, None).unwrap();
        assert_eq!(h.to_vec::<i64>().unwrap(), vec![2, 1]);
        assert_eq!(e.to_vec::<f64>().unwrap(), vec![0.0, 2.0, 4.0]);

        let (h2, ex, ey) = histogram2d(
            &x,
            &x,
            [Bins::Count(2), Bins::Count(2)],
            Some([(0.0, 4.0), (0.0, 4.0)]),
            false,
            None,
        )
        .unwrap();
        assert_eq!(h2.shape(), &[2, 2]);
        assert_eq!(ex.len(), 3);
        assert_eq!(ey.len(), 3);

        let (hdd, edges) = histogramdd(
            &[x.clone(), x.clone()],
            &[Bins::Count(2), Bins::Count(2)],
            None,
            true,
            None,
        )
        .unwrap();
        assert_eq!(hdd.shape(), &[2, 2]);
        assert_eq!(edges.len(), 2);
    }

    #[test]
    fn lexsort_sets_and_unique_all() {
        let k1 = Array::from_vec(vec![1i64, 2, 1, 2], &[4]).unwrap();
        let k2 = Array::from_vec(vec![3.0f32, 1.0, 2.0, 1.0], &[4]).unwrap();
        let l = lexsort(&[k2, k1.clone()], 0).unwrap();
        assert_eq!(l.to_vec::<i64>().unwrap(), vec![2, 0, 1, 3]);

        let t = Array::from_vec(vec![2i64, 5], &[2]).unwrap();
        let in_flags: Vec<bool> = isin(&k1, &t, false, false, false)
            .unwrap()
            .to_vec::<RawBool>()
            .unwrap()
            .into_iter()
            .map(bool::from)
            .collect();
        assert_eq!(in_flags, vec![false, true, false, true]);

        let c = Array::from_vec(vec![2i32, 4], &[2]).unwrap();
        let (iv, idx) = intersect1d(&k1, &c, false, true).unwrap();
        assert_eq!(iv.to_vec::<i64>().unwrap(), vec![2]);
        let (ia, ib) = idx.unwrap();
        assert_eq!(ia.to_vec::<i64>().unwrap(), vec![1]);
        assert_eq!(ib.to_vec::<i64>().unwrap(), vec![0]);

        assert_eq!(
            union1d(&k1, &c).unwrap().to_vec::<i64>().unwrap(),
            vec![1, 2, 4]
        );
        assert_eq!(
            setxor1d(&k1, &c, false).unwrap().to_vec::<i64>().unwrap(),
            vec![1, 4]
        );
        assert_eq!(
            setdiff1d(
                &Array::from_vec(vec![3i32, 1, 2, 2], &[4]).unwrap(),
                &t,
                false
            )
            .unwrap()
            .to_vec::<i32>()
            .unwrap(),
            vec![1, 3]
        );

        let mat = Array::from_vec(vec![2i32, 1, 2, 3], &[2, 2]).unwrap();
        let u = unique_all(&mat).unwrap();
        assert_eq!(u.values.to_vec::<i32>().unwrap(), vec![1, 2, 3]);
        assert_eq!(u.indices.to_vec::<i64>().unwrap(), vec![1, 0, 3]);
        assert_eq!(u.inverse.shape(), &[2, 2]);
        assert_eq!(u.inverse.to_vec::<i64>().unwrap(), vec![1, 0, 1, 2]);
        assert_eq!(u.counts.to_vec::<i64>().unwrap(), vec![1, 2, 1]);

        let z = Array::from_scalar(Scalar::I64(5)).unwrap();
        assert_eq!(unique_inverse(&z).unwrap().1.ndim(), 0);
        assert_eq!(unique_values(&z).unwrap().to_vec::<i64>().unwrap(), vec![5]);
        assert_eq!(
            unique_counts(&z).unwrap().1.to_vec::<i64>().unwrap(),
            vec![1]
        );

        // Complex unique_all with NaN canonicalization & C64 correlate modes
        let cz = Array::from_vec(
            vec![
                Complex::new(1.0f32, f32::NAN),
                Complex::new(2.0, 0.0),
                Complex::new(f32::NAN, 5.0),
                Complex::new(2.0, -0.0),
            ],
            &[4],
        )
        .unwrap();
        let cu = unique_all(&cz).unwrap();
        assert_eq!(cu.values.len(), 2);
        assert_eq!(cu.counts.to_vec::<i64>().unwrap(), vec![2, 2]);
        assert_eq!(cu.inverse.to_vec::<i64>().unwrap(), vec![1, 0, 1, 0]);

        let ca = Array::from_vec(vec![Complex::new(1.0f32, 1.0)], &[1]).unwrap();
        let cb = Array::from_vec(
            vec![Complex::new(0.0f32, 1.0), Complex::new(2.0, 0.0)],
            &[2],
        )
        .unwrap();
        let cf = correlate(&ca, &cb, ConvolveMode::Full).unwrap();
        assert_eq!(
            cf.to_vec::<Complex<f32>>().unwrap(),
            vec![Complex::new(2.0, 2.0), Complex::new(1.0, -1.0)]
        );

        let mut s64 = [1usize; MAX_NDIM];
        s64[63] = 3;
        let k64 = Array::from_vec(vec![3i32, 1, 2], &s64).unwrap();
        let l64 = lexsort(&[k64], -1).unwrap();
        assert_eq!(l64.ndim(), 64);
        assert_eq!(l64.to_vec::<i64>().unwrap(), vec![1, 2, 0]);
    }
}
