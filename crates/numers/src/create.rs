#![forbid(unsafe_code)]
//! Array creation routines on [`Array`]: `*_like`, `arange`, `linspace`/`logspace`/`geomspace`,
//! `eye`/`identity`/`tri`/`tril`/`triu`/`diag`/`diagflat`/`vander`, grids & index builders,
//! window functions, and NEP 50 scalar helpers.

use crate::array::ArrayMut;
use crate::dtype::Casting;
use crate::dtype::{DType, INTP, Operand, promote_types, result_type};
use crate::error::{Error, Result};
use crate::kernels::complex::Complex;
use crate::kernels::create::{
    geomspace_f64, linspace_f64, logspace_f64, tri_indices_count, window_bartlett, window_blackman,
    window_hamming, window_hanning, window_kaiser,
};
use crate::kernels::element::RawBool;
use crate::kernels::manip::diagonal_layout;
use crate::kernels::shape::copy_into;
use crate::layout::{CopyOrder, MAX_NDIM, Order};
use crate::quad::f128;
use crate::scalar::Scalar;
use crate::ufunc::{Arg, Ufunc, call};
use crate::{Array, Item};

/// Axis ordering convention for [`meshgrid`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Indexing {
    /// Cartesian indexing: first two axes are swapped (`(N2, N1, N3, ...)`).
    Xy,
    /// Matrix indexing: axes keep input order (`(N1, N2, N3, ...)`).
    Ij,
}

/// Window types supported by [`window`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Window {
    Bartlett,
    Blackman,
    Hamming,
    Hanning,
    /// Kaiser window with shape parameter `beta`.
    Kaiser(f64),
}

/// A scalar or array operand following NEP 50 weak-scalar typing rules.
#[derive(Clone, Copy, Debug)]
pub enum UfuncArg<'a> {
    Array(&'a Array),
    Bool(bool),
    Int(i128),
    Float(f64),
    Complex(Complex<f64>),
    Scalar(Scalar),
}

impl<'a> From<&'a Array> for UfuncArg<'a> {
    fn from(a: &'a Array) -> Self {
        Self::Array(a)
    }
}

impl From<Scalar> for UfuncArg<'_> {
    fn from(s: Scalar) -> Self {
        Self::Scalar(s)
    }
}

impl<'a> From<Arg<'a>> for UfuncArg<'a> {
    fn from(arg: Arg<'a>) -> Self {
        match arg {
            Arg::Array(a) => Self::Array(a),
            Arg::Int(v) => Self::Int(i128::from(v)),
            Arg::Float(v) => Self::Float(v),
        }
    }
}

impl From<bool> for UfuncArg<'_> {
    fn from(v: bool) -> Self {
        Self::Bool(v)
    }
}

impl From<i64> for UfuncArg<'_> {
    fn from(v: i64) -> Self {
        Self::Int(i128::from(v))
    }
}

impl From<f64> for UfuncArg<'_> {
    fn from(v: f64) -> Self {
        Self::Float(v)
    }
}

impl From<Complex<f64>> for UfuncArg<'_> {
    fn from(v: Complex<f64>) -> Self {
        Self::Complex(v)
    }
}

impl UfuncArg<'_> {
    /// Converts this argument into a NEP 50 [`Operand`] descriptor for [`result_type`].
    pub fn to_operand(&self) -> Operand {
        match *self {
            Self::Array(a) => Operand::Array(a.dtype()),
            Self::Bool(_) => Operand::Bool,
            Self::Int(v) => Operand::Int(v),
            Self::Float(v) => Operand::Float(v),
            Self::Complex(_) => Operand::Complex,
            Self::Scalar(s) => Operand::Array(s.dtype()),
        }
    }

    /// Resolves this argument as a [`Scalar`] of `dtype` using checked NEP 50 rules.
    pub fn to_scalar(&self, dtype: DType) -> Result<Scalar> {
        dtype.numeric("converting a number")?;
        match *self {
            Self::Array(a) => {
                if a.ndim() != 0 {
                    return Err(Error::ShapeMismatch);
                }
                a.get_scalar(&[])?.cast_checked(dtype)
            }
            Self::Scalar(s) => s.cast_checked(dtype),
            Self::Bool(b) => Scalar::Bool(b).cast_checked(dtype),
            Self::Int(v) => match dtype {
                DType::I8 => i8::try_from(v)
                    .map(Scalar::I8)
                    .map_err(|_| Error::CastError {
                        from: DType::I64,
                        to: dtype,
                    }),
                DType::U8 => u8::try_from(v)
                    .map(Scalar::U8)
                    .map_err(|_| Error::CastError {
                        from: DType::I64,
                        to: dtype,
                    }),
                DType::I16 => i16::try_from(v)
                    .map(Scalar::I16)
                    .map_err(|_| Error::CastError {
                        from: DType::I64,
                        to: dtype,
                    }),
                DType::U16 => u16::try_from(v)
                    .map(Scalar::U16)
                    .map_err(|_| Error::CastError {
                        from: DType::I64,
                        to: dtype,
                    }),
                DType::I32 => i32::try_from(v)
                    .map(Scalar::I32)
                    .map_err(|_| Error::CastError {
                        from: DType::I64,
                        to: dtype,
                    }),
                DType::U32 => u32::try_from(v)
                    .map(Scalar::U32)
                    .map_err(|_| Error::CastError {
                        from: DType::I64,
                        to: dtype,
                    }),
                DType::I64 => i64::try_from(v)
                    .map(Scalar::I64)
                    .map_err(|_| Error::CastError {
                        from: DType::I64,
                        to: dtype,
                    }),
                DType::U64 => u64::try_from(v)
                    .map(Scalar::U64)
                    .map_err(|_| Error::CastError {
                        from: DType::I64,
                        to: dtype,
                    }),
                DType::F16 => Ok(Scalar::F16(crate::half::f16::from_f64(v as f64))),
                DType::F32 => Ok(Scalar::F32(v as f32)),
                DType::F64 => Ok(Scalar::F64(v as f64)),
                DType::C64 => Ok(Scalar::C64(Complex::new(v as f32, 0.0))),
                DType::C128 => Ok(Scalar::C128(Complex::new(v as f64, 0.0))),
                DType::Bool => Ok(Scalar::Bool(v != 0)),
                d @ crate::dtype::not_numeric!() => Err(Error::NotYet {
                    op: "converting a number",
                    dtype: d,
                }),
            },
            Self::Float(v) => {
                if dtype == DType::F32 && v.is_finite() && !(v as f32).is_finite() {
                    return Err(Error::CastError {
                        from: DType::F64,
                        to: DType::F32,
                    });
                }
                Scalar::F64(v).cast_checked(dtype)
            }
            Self::Complex(c) => {
                if dtype == DType::C64
                    && ((c.re.is_finite() && !(c.re as f32).is_finite())
                        || (c.im.is_finite() && !(c.im as f32).is_finite()))
                {
                    return Err(Error::CastError {
                        from: DType::C128,
                        to: DType::C64,
                    });
                }
                Scalar::C128(c).cast_checked(dtype)
            }
        }
    }

    /// Converts this argument into a 0-d [`Array`] of `dtype`, or returns an array view if
    /// already an array of `dtype`.
    pub fn to_array(&self, dtype: DType) -> Result<Array> {
        match *self {
            Self::Array(a) => cast_checked_array(a, dtype),
            _ => Array::from_scalar(self.to_scalar(dtype)?),
        }
    }
}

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
                    op: "converting a number",
                    dtype: d,
                })
            }
        }
    };
}

/// A row-major array of `shape` holding `value` everywhere, built in a `Vec`: the new memory is
/// written once, where zeroed storage would be written twice. `None` for opaque dtypes.
pub(crate) fn full_c(dtype: DType, shape: &[usize], value: Scalar) -> Option<Array> {
    let n = shape.iter().try_fold(1usize, |n, &d| n.checked_mul(d))?;
    if n.checked_mul(dtype.size())? > isize::MAX as usize {
        return None;
    }
    let full = || -> Result<Array> {
        with_item!(dtype, T => {
            let typed = scalar_to_item::<T>(value)?;
            Array::from_vec(vec![typed; n], shape)
        })
    };
    full().ok()
}

/// Safely fills every element of `dst` with `value` (cast checked to `dst.dtype()`).
pub(crate) fn fill_scalar_in_place(dst: &Array, value: Scalar) -> Result<()> {
    if !dst.is_writeable() {
        return Err(Error::ReadOnly);
    }
    if dst.has_internal_overlap() {
        return Err(Error::InvalidValue);
    }
    if dst.dtype() == DType::F128 {
        let value = crate::float128::scalar_array(value)?;
        return copy_same_dtype(dst, &value.broadcast_to(dst.shape())?);
    }
    let val = value.cast_checked(dst.dtype())?;
    if dst.is_empty() {
        return Ok(());
    }
    if dst.dtype().is_time() {
        return copy_same_dtype(dst, &Array::from_scalar(val)?);
    }
    with_item!(dst.dtype(), T => {
        let typed = scalar_to_item::<T>(val)?;
        if dst.is_c_contiguous() {
            let flat = dst.reshape(&[dst.len()]).expect("contiguous");
            return flat.update_rows::<T>(0, |_, d| {
                crate::kernels::par::chunks(d, 1, 1 << 16, true, |_, part| part.fill(typed))
            });
        }
        dst.update_each::<T>(|slot| *slot = typed)
    })
}

/// Safely copies `src` into `dst` (which must have the same dtype and broadcastable shape).
pub(crate) fn copy_same_dtype(dst: &Array, src: &Array) -> Result<()> {
    if dst.dtype().allocated() != src.dtype().allocated() {
        return Err(Error::IncompatibleDType {
            expected: dst.dtype(),
            got: src.dtype(),
        });
    }
    if !dst.dtype().is_numeric() {
        return copy_into(&src.broadcast_to(dst.shape())?, dst);
    }
    with_item!(dst.dtype(), T => src.map_unary_into::<T, T>(ArrayMut::alias(dst), |x| x))
}

/// Safely casts `src` to `dtype` with checked scalar conversion.
pub(crate) fn cast_checked_array(src: &Array, dtype: DType) -> Result<Array> {
    if src.dtype() == dtype {
        return Ok(src.clone());
    }
    if src.dtype().is_time() && dtype.is_numeric() && dtype != DType::Bool {
        // Only `astype` turns times into numbers; NumPy's functions take them as numbers safely.
        return Err(Error::Type(format!(
            "Cannot cast array data from dtype('{}') to dtype('{}') according to the rule 'safe'",
            src.dtype().typestr(),
            dtype.typestr()
        )));
    }
    if !src.dtype().is_numeric() || !dtype.is_numeric() {
        return crate::element::cast(src, dtype);
    }
    let out = Array::alloc_k_order(dtype, src.shape(), &[src])?;
    if out.is_empty() {
        return Ok(out);
    }
    cast_into_array(src, &out, false)?;
    Ok(out)
}

/// Safely casts `src` into pre-allocated `dst` (broadcasting `src` to `dst.shape()`).
pub(crate) fn cast_into_array(src: &Array, dst: &Array, unsafe_cast: bool) -> Result<()> {
    if src.dtype() == dst.dtype() {
        return copy_same_dtype(dst, src);
    }
    if !src.dtype().is_numeric() || !dst.dtype().is_numeric() {
        return copy_same_dtype(dst, &crate::element::cast(src, dst.dtype())?);
    }
    if !dst.is_writeable() {
        return Err(Error::ReadOnly);
    }
    if dst.has_internal_overlap() {
        return Err(Error::InvalidValue);
    }
    let b_src = src.broadcast_to(dst.shape())?;
    if dst.is_empty() {
        return Ok(());
    }
    if !unsafe_cast {
        let from = src.dtype();
        let to = dst.dtype();
        if from.is_complex() && !to.is_complex() && to != DType::Bool {
            return Err(Error::CastError { from, to });
        }
        let needs_check = (from.is_float() && to.is_integer())
            || (from.is_integer()
                && to.is_integer()
                && !crate::dtype::can_cast(from, to, crate::dtype::Casting::Safe));
        if needs_check {
            let mut err: Option<Error> = None;
            with_item!(from, I => {
                b_src.for_each_strided::<I>(|v| {
                    if err.is_some() {
                        return;
                    }
                    if let Err(e) = <I as ScalarConv>::to_scalar(v).cast_checked(to) {
                        err = Some(e);
                    }
                })?;
            });
            if let Some(e) = err {
                return Err(e);
            }
        }
    }
    let b_src = if dst.may_overlap(&b_src) {
        b_src.try_copy(Order::C)?
    } else {
        b_src
    };
    let from = b_src.dtype();
    let to = dst.dtype();
    // `assign` has the loops that find what a cast loses.
    if !from.is_complex() && !to.is_complex() || crate::signals::watched_cast(from, to).is_some() {
        return crate::ufunc::assign(ArrayMut::alias(dst), &b_src);
    }
    match (from, to) {
        (DType::C64, DType::C64) => {
            b_src.map_unary_into::<Complex<f32>, Complex<f32>>(ArrayMut::alias(dst), |z| z)
        }
        (DType::C128, DType::C128) => {
            b_src.map_unary_into::<Complex<f64>, Complex<f64>>(ArrayMut::alias(dst), |z| z)
        }
        (DType::C64, DType::C128) => b_src
            .map_unary_into::<Complex<f32>, Complex<f64>>(ArrayMut::alias(dst), |z| {
                Complex::new(f64::from(z.re), f64::from(z.im))
            }),
        (DType::C128, DType::C64) => b_src
            .map_unary_into::<Complex<f64>, Complex<f32>>(ArrayMut::alias(dst), |z| {
                Complex::new(z.re as f32, z.im as f32)
            }),
        (_, DType::C64) => {
            let f = Array::alloc_k_order(DType::F32, dst.shape(), &[&b_src, dst])?;
            crate::ufunc::assign(ArrayMut::alias(&f), &b_src)?;
            f.map_unary_into::<f32, Complex<f32>>(ArrayMut::alias(dst), |r| Complex::new(r, 0.0))
        }
        (_, DType::C128) => {
            let f = Array::alloc_k_order(DType::F64, dst.shape(), &[&b_src, dst])?;
            crate::ufunc::assign(ArrayMut::alias(&f), &b_src)?;
            f.map_unary_into::<f64, Complex<f64>>(ArrayMut::alias(dst), |r| Complex::new(r, 0.0))
        }
        (DType::C64, DType::Bool) => b_src
            .map_unary_into::<Complex<f32>, RawBool>(ArrayMut::alias(dst), |z| {
                RawBool::from(z.re != 0.0 || z.im != 0.0)
            }),
        (DType::C128, DType::Bool) => b_src
            .map_unary_into::<Complex<f64>, RawBool>(ArrayMut::alias(dst), |z| {
                RawBool::from(z.re != 0.0 || z.im != 0.0)
            }),
        (DType::C64, _) => {
            let re = b_src.map_unary::<Complex<f32>, f32>(|z| z.re)?;
            crate::ufunc::assign(ArrayMut::alias(dst), &re)
        }
        (DType::C128, _) => {
            let re = b_src.map_unary::<Complex<f64>, f64>(|z| z.re)?;
            crate::ufunc::assign(ArrayMut::alias(dst), &re)
        }
        _ => unreachable!(),
    }
}

pub(crate) trait ScalarConv: Item {
    fn to_scalar(self) -> Scalar;
    fn from_scalar(s: Scalar) -> Self;
}

impl ScalarConv for RawBool {
    #[inline(always)]
    fn to_scalar(self) -> Scalar {
        Scalar::Bool(bool::from(self))
    }
    #[inline(always)]
    fn from_scalar(s: Scalar) -> Self {
        match s {
            Scalar::Bool(v) => RawBool::from(v),
            _ => unreachable!(),
        }
    }
}

macro_rules! impl_scalar_conv {
    ($($t:ty => $var:ident),*) => {
        $(impl ScalarConv for $t {
            #[inline(always)]
            fn to_scalar(self) -> Scalar {
                Scalar::$var(self)
            }
            #[inline(always)]
            fn from_scalar(s: Scalar) -> Self {
                match s {
                    Scalar::$var(v) => v,
                    _ => unreachable!(),
                }
            }
        })*
    };
}

impl_scalar_conv!(
    i8 => I8,
    u8 => U8,
    i16 => I16,
    u16 => U16,
    i32 => I32,
    u32 => U32,
    i64 => I64,
    u64 => U64,
    crate::half::f16 => F16,
    f32 => F32,
    f64 => F64,
    Complex<f32> => C64,
    Complex<f64> => C128
);

pub(crate) fn scalar_to_item<T: ScalarConv>(s: Scalar) -> Result<T> {
    Ok(T::from_scalar(s.cast_checked(T::DTYPE)?))
}

pub(crate) fn vec_from_scalars(vals: Vec<Scalar>, dtype: DType, shape: &[usize]) -> Result<Array> {
    with_item!(dtype, T => {
        let mut typed = Vec::with_capacity(vals.len());
        for s in vals {
            typed.push(scalar_to_item::<T>(s)?);
        }
        Array::from_vec(typed, shape)
    })
}

pub(crate) fn intp_from_isize(vals: Vec<isize>, shape: &[usize]) -> Result<Array> {
    if INTP == DType::I64 {
        let v: Vec<i64> = vals.into_iter().map(|x| x as i64).collect();
        Array::from_vec(v, shape)
    } else {
        let v: Vec<i32> = vals
            .into_iter()
            .map(|x| i32::try_from(x).map_err(|_| Error::Overflow))
            .collect::<Result<_>>()?;
        Array::from_vec(v, shape)
    }
}

/// Converts a [`Scalar`] into a 0-d [`Array`] (`Array::from_scalar`).
pub fn scalar(value: Scalar) -> Result<Array> {
    Array::from_scalar(value)
}

/// Converts a [`Scalar`] into a 0-d [`Array`] of `dtype` using checked casting.
pub fn from_scalar_checked(value: Scalar, dtype: DType) -> Result<Array> {
    Array::from_scalar(value.cast_checked(dtype)?)
}

/// Allocates an array matching `a`'s shape, dtype and layout unless overridden (`dtype`, `order`,
/// `shape`), with whatever its memory held before (see [`Array::empty`]).
pub fn empty_like(
    a: &Array,
    dtype: Option<DType>,
    order: CopyOrder,
    shape: Option<&[usize]>,
) -> Result<Array> {
    let (make, k_order) = (Array::empty, Array::empty_k_order);
    made_like(a, dtype, order, shape, make, k_order)
}

/// Allocates a zero-filled array matching `a` unless overridden. Supports [`DType::Opaque`].
pub fn zeros_like(
    a: &Array,
    dtype: Option<DType>,
    order: CopyOrder,
    shape: Option<&[usize]>,
) -> Result<Array> {
    let (make, k_order) = (Array::zeros, Array::alloc_k_order);
    made_like(a, dtype, order, shape, make, k_order)
}

/// What `make`, or `k_order` for the memory order of `a`, gives for the dtype and shape of `a`
/// unless overridden.
fn made_like(
    a: &Array,
    dtype: Option<DType>,
    order: CopyOrder,
    shape: Option<&[usize]>,
    make: fn(DType, &[usize], Order) -> Result<Array>,
    k_order: fn(DType, &[usize], &[&Array]) -> Result<Array>,
) -> Result<Array> {
    let dtype = dtype.unwrap_or(a.dtype());
    let shape = shape.unwrap_or(a.shape());
    let same = shape.len() == a.ndim();
    match order {
        CopyOrder::K if same => k_order(dtype, shape, &[a]),
        CopyOrder::F => make(dtype, shape, Order::F),
        CopyOrder::A if same && a.is_f_contiguous() && !a.is_c_contiguous() => {
            make(dtype, shape, Order::F)
        }
        _ => make(dtype, shape, Order::C),
    }
}

/// Allocates a one-filled array matching `a` unless overridden.
pub fn ones_like(
    a: &Array,
    dtype: Option<DType>,
    order: CopyOrder,
    shape: Option<&[usize]>,
) -> Result<Array> {
    let out = zeros_like(a, dtype, order, shape)?;
    if !out.dtype().is_numeric() {
        copy_same_dtype(&out, &Array::ones(out.dtype(), &[], Order::C)?)?;
        return Ok(out);
    }
    let one = Scalar::one(out.dtype())?;
    fill_scalar_in_place(&out, one)?;
    Ok(out)
}

/// Allocates an array matching `a` filled with `fill_value` (checked cast to target dtype).
pub fn full_like(
    a: &Array,
    fill_value: Scalar,
    dtype: Option<DType>,
    order: CopyOrder,
    shape: Option<&[usize]>,
) -> Result<Array> {
    let out = empty_like(a, dtype, order, shape)?;
    if out.dtype() == DType::F128 {
        let one = Array::full(DType::F128, &[], fill_value, Order::C)?;
        crate::manip::copyto(ArrayMut::alias(&out), &one, Casting::Unsafe, None)?;
        return Ok(out);
    }
    let val = fill_value.cast_checked(out.dtype())?;
    fill_scalar_in_place(&out, val)?;
    Ok(out)
}

/// [`arange`] from 0 to `stop`; datetimes have no such range.
pub fn arange_to(stop: Scalar, step: Scalar, dtype: Option<DType>) -> Result<Array> {
    if dtype.is_some_and(DType::is_time) || [stop, step].iter().any(|s| s.dtype().is_time()) {
        return crate::datetime::arange(None, stop, step, dtype);
    }
    arange(Scalar::I64(0), stop, step, dtype)
}

/// Maximum number of elements allowed in [`arange`] to prevent accidental OOM.
const MAX_ARANGE_LEN: usize = 1 << 30;

/// [`arange`] between `float128`s.
pub fn arange_f128(start: f128, stop: f128, step: f128) -> Result<Array> {
    if step == f128::from(0u64) {
        return Err(Error::ZeroStep);
    }
    let n = ((stop - start) / step).ceil().to_f64();
    if n.is_nan() {
        return Err(Error::value("arange: cannot compute length"));
    }
    if n > MAX_ARANGE_LEN as f64 {
        return Err(Error::value("Maximum allowed size exceeded"));
    }
    let n = n.max(0.0) as usize;
    let values: Vec<_> = (0..n as u64)
        .map(|i| start + f128::from(i) * step)
        .collect();
    Array::from_vec(values, &[n])
}

/// Evenly spaced values within `[start, stop)` separated by `step` (`numpy.arange`).
///
/// As in NumPy, the first two elements are `start` and `start + step` cast to the dtype, and the
/// others continue with their difference: `arange(0, 3, 0.5)` of an integer dtype is all 0.
pub fn arange(start: Scalar, stop: Scalar, step: Scalar, dtype: Option<DType>) -> Result<Array> {
    if dtype == Some(DType::F128) {
        // As long doubles in NumPy, the values are computed in the type itself.
        let quad = |s| crate::float128::values(&crate::float128::scalar_array(s)?).map(|v| v[0]);
        return arange_f128(quad(start)?, quad(stop)?, quad(step)?);
    }
    if let Some(d) = dtype.filter(|d| !d.is_native()) {
        return arange(start, stop, step, Some(d.native()))?.in_order_of(d);
    }
    if dtype.is_some_and(DType::is_time) || [start, stop, step].iter().any(|s| s.dtype().is_time())
    {
        return crate::datetime::arange(Some(start), stop, step, dtype);
    }
    let target = match dtype {
        Some(dt) => dt,
        None => promote_types(promote_types(start.dtype(), stop.dtype())?, step.dtype())?,
    };
    if target.is_text() {
        return Err(Error::dtype(
            "arange() not supported for inputs with DType <class 'numers.dtype'>",
        ));
    }
    target.numeric("arange")?;
    for s in [start, stop, step] {
        s.dtype().numeric("arange")?;
    }
    if [start, stop, step].iter().any(|s| s.dtype().is_complex()) {
        return Err(Error::value(
            "arange: step must be specified when start or stop is complex; use numpy.linspace to generate evenly spaced \
             complex values.",
        ));
    }
    if target.is_complex() {
        return arange(start, stop, step, Some(DType::F64))?.astype(target);
    }
    if target.is_bool() {
        let ints = arange(start, stop, step, None)?;
        if ints.len() > 2 {
            return Err(Error::dtype(
                "arange() is only supported for booleans when the result has at most length 2.",
            ));
        }
        return ints.astype(target);
    }

    let any_float = start.dtype().is_float() || stop.dtype().is_float() || step.dtype().is_float();
    if target.is_float() || any_float {
        let s = start.to_f64().ok_or(Error::InvalidValue)?;
        let e = stop.to_f64().ok_or(Error::InvalidValue)?;
        let st = step.to_f64().ok_or(Error::InvalidValue)?;
        if st == 0.0 {
            return Err(Error::ZeroStep);
        }
        let raw = (e - s) / st;
        if raw.is_nan() {
            return Err(Error::value("arange: cannot compute length"));
        }
        let len = if raw == 0.0 && e != s && raw.is_sign_positive() {
            1.0 // an infinite step
        } else {
            raw.ceil().max(0.0)
        };
        if len >= isize::MAX as f64 {
            return Err(Error::value("Maximum allowed size exceeded"));
        }
        if len > MAX_ARANGE_LEN as f64 {
            let bytes = (len as usize).saturating_mul(target.size());
            return Err(crate::memory::out_of_memory(bytes));
        }
        let len = len as usize;
        // The first two elements as they are, then `$s + i * $delta`.
        macro_rules! fill {
            ($t:ty, $s:expr, $next:expr) => {{
                let (s, next): ($t, $t) = ($s, $next);
                let delta = next - s;
                let mut v: Vec<$t> = (0..len).map(|i| s + i as $t * delta).collect();
                v.iter_mut().zip([s, next]).for_each(|(v, x)| *v = x);
                v
            }};
        }
        return match target {
            DType::F64 => Array::from_vec(fill!(f64, s, s + st), &[len]),
            DType::F32 => Array::from_vec(fill!(f32, s as f32, (s + st) as f32), &[len]),
            DType::F16 => {
                let half = |x: f64| crate::half::f16::from_f64(x).to_f32();
                let vals = fill!(f32, half(s), half(s + st));
                Array::from_vec(
                    vals.into_iter().map(crate::half::f16::from_f32).collect(),
                    &[len],
                )
            }
            _ => {
                let vals = fill!(i128, s as i128, (s + st) as i128);
                let vals = vals.into_iter().map(|v| UfuncArg::Int(v).to_scalar(target));
                vec_from_scalars(vals.collect::<Result<_>>()?, target, &[len])
            }
        };
    }

    // Exact integer path (handles signed & unsigned including U64).
    let to_i128 = |sc: Scalar| -> Result<i128> {
        Ok(match sc {
            Scalar::U64(v) => i128::from(v),
            other => i128::from(other.to_i64().ok_or(Error::InvalidValue)?),
        })
    };
    let s = to_i128(start)?;
    let e = to_i128(stop)?;
    let st = to_i128(step)?;
    if st == 0 {
        return Err(Error::ZeroStep);
    }
    let len_u128 = if (st > 0 && s >= e) || (st < 0 && s <= e) {
        0u128
    } else {
        s.abs_diff(e).div_ceil(st.unsigned_abs())
    };
    let len = usize::try_from(len_u128).unwrap_or(usize::MAX);
    if len > MAX_ARANGE_LEN {
        let bytes = crate::memory::check(len, target.size())?;
        return Err(crate::memory::out_of_memory(bytes));
    }
    // NumPy casts the first two values to the dtype and adds their difference in the dtype from
    // there, so past its range the values wrap around.
    let second = if len > 1 { s + st } else { s };
    macro_rules! direct {
        ($($dt:ident $t:ty),*) => {
            match target {
                $(DType::$dt if <$t>::try_from(s).is_ok() && <$t>::try_from(second).is_ok() => {
                    let (s, st) = (s as $t, (second - s) as $t);
                    let v: Vec<$t> =
                        (0..len).map(|i| s.wrapping_add((i as $t).wrapping_mul(st))).collect();
                    return Array::from_vec(v, &[len]);
                })*
                _ => {}
            }
        };
    }
    direct!(I8 i8, I16 i16, I32 i32, I64 i64, U8 u8, U16 u16, U32 u32, U64 u64);
    let vals: Vec<Scalar> = (0..len)
        .map(|i| {
            let v = s + (i as i128) * st;
            UfuncArg::Int(v).to_scalar(target)
        })
        .collect::<Result<_>>()?;
    vec_from_scalars(vals, target, &[len])
}

/// `num` evenly spaced samples over `[start, stop]` (or `[start, stop)` if `!endpoint`).
///
/// Supports real, integer, and complex (`C64`/`C128`) dtypes.
pub fn linspace(
    start: Scalar,
    stop: Scalar,
    num: usize,
    endpoint: bool,
    dtype: Option<DType>,
) -> Result<Array> {
    linspace_with(start, stop, num, endpoint, dtype).map(|(arr, _)| arr)
}

/// Like [`linspace`], also returning the spacing `step` as a [`Scalar`].
pub fn linspace_with(
    start: Scalar,
    stop: Scalar,
    num: usize,
    endpoint: bool,
    dtype: Option<DType>,
) -> Result<(Array, Scalar)> {
    crate::memory::fits::<f64>(num)?;
    if let Some(d) = dtype.filter(|d| !d.is_native()) {
        let (a, step) = linspace_with(start, stop, num, endpoint, Some(d.native()))?;
        return Ok((a.in_order_of(d)?, step));
    }
    if !start.is_finite() || !stop.is_finite() {
        return Err(Error::InvalidValue);
    }
    let is_complex_in = start.dtype().is_complex() || stop.dtype().is_complex();
    let target = match dtype {
        Some(dt) => dt,
        None => {
            if is_complex_in {
                DType::C128
            } else {
                DType::F64
            }
        }
    };
    if target == DType::F128 {
        // NumPy computes in float64 what starts and stops there.
        let (a, step) = linspace_with(start, stop, num, endpoint, None)?;
        return Ok((a.astype(target)?, step));
    }
    target.numeric("linspace")?;
    for s in [start, stop] {
        s.dtype().numeric("linspace")?;
    }
    if target.is_complex() {
        let s = start.complex("linspace")?;
        let e = stop.complex("linspace")?;
        let mut re = vec![0.0; num];
        let mut im = vec![0.0; num];
        let step_re = linspace_f64(s.re, e.re, num, endpoint, &mut re);
        let step_im = linspace_f64(s.im, e.im, num, endpoint, &mut im);
        return if target == DType::C64 {
            let data: Vec<Complex<f32>> = re
                .into_iter()
                .zip(im)
                .map(|(r, i)| Complex::new(r as f32, i as f32))
                .collect();
            Ok((
                Array::from_vec(data, &[num])?,
                Scalar::C64(Complex::new(step_re as f32, step_im as f32)),
            ))
        } else {
            let data: Vec<Complex<f64>> = re
                .into_iter()
                .zip(im)
                .map(|(r, i)| Complex::new(r, i))
                .collect();
            Ok((
                Array::from_vec(data, &[num])?,
                Scalar::C128(Complex::new(step_re, step_im)),
            ))
        };
    }

    if is_complex_in {
        return Err(Error::CastError {
            from: if start.dtype().is_complex() {
                start.dtype()
            } else {
                stop.dtype()
            },
            to: target,
        });
    }
    let s = start.to_f64().ok_or(Error::InvalidValue)?;
    let e = stop.to_f64().ok_or(Error::InvalidValue)?;
    let mut buf = vec![0.0; num];
    let step = linspace_f64(s, e, num, endpoint, &mut buf);
    let arr = f64_vec_to_dtype(buf, target, true)?;
    Ok((arr, Scalar::F64(step)))
}

/// `num` numbers spaced evenly on a log scale from `base^start` to `base^stop`.
///
/// Supports real, integer, and complex (`C64`/`C128`) dtypes.
pub fn logspace(
    start: Scalar,
    stop: Scalar,
    num: usize,
    endpoint: bool,
    base: Scalar,
    dtype: Option<DType>,
) -> Result<Array> {
    crate::memory::fits::<f64>(num)?;
    if let Some(d) = dtype.filter(|d| !d.is_native()) {
        return logspace(start, stop, num, endpoint, base, Some(d.native()))?.in_order_of(d);
    }
    if !start.is_finite() || !stop.is_finite() || !base.is_finite() {
        return Err(Error::InvalidValue);
    }
    let is_complex_in =
        start.dtype().is_complex() || stop.dtype().is_complex() || base.dtype().is_complex();
    let target = match dtype {
        Some(dt) => dt,
        None => {
            if is_complex_in {
                DType::C128
            } else {
                DType::F64
            }
        }
    };
    if target == DType::F128 {
        return logspace(start, stop, num, endpoint, base, None)?.astype(target);
    }
    target.numeric("logspace")?;
    for s in [start, stop, base] {
        s.dtype().numeric("logspace")?;
    }
    if target.is_complex() {
        let s = start.complex("logspace")?;
        let e = stop.complex("logspace")?;
        let b = base.complex("logspace")?;
        let mut re = vec![0.0; num];
        let mut im = vec![0.0; num];
        linspace_f64(s.re, e.re, num, endpoint, &mut re);
        linspace_f64(s.im, e.im, num, endpoint, &mut im);
        let ln_base = complex_ln(b);
        let data: Vec<Complex<f64>> = re
            .into_iter()
            .zip(im)
            .map(|(yr, yi)| {
                if b.re == 0.0 && b.im == 0.0 {
                    if yr == 0.0 && yi == 0.0 {
                        Complex::new(1.0, 0.0)
                    } else if yr > 0.0 {
                        Complex::new(0.0, 0.0)
                    } else {
                        Complex::new(f64::NAN, f64::NAN)
                    }
                } else {
                    complex_exp(Complex::new(yr, yi) * ln_base)
                }
            })
            .collect();
        return complex_vec_to_dtype(data, target);
    }

    if is_complex_in {
        return Err(Error::CastError {
            from: DType::C128,
            to: target,
        });
    }
    let s = start.to_f64().ok_or(Error::InvalidValue)?;
    let e = stop.to_f64().ok_or(Error::InvalidValue)?;
    let b = base.to_f64().ok_or(Error::InvalidValue)?;
    let mut buf = vec![0.0; num];
    logspace_f64(s, e, num, endpoint, b, &mut buf);
    f64_vec_to_dtype(buf, target, false)
}

/// `num` numbers spaced evenly on a geometric scale from `start` to `stop`.
///
/// Supports real, integer, and complex (`C64`/`C128`) dtypes.
pub fn geomspace(
    start: Scalar,
    stop: Scalar,
    num: usize,
    endpoint: bool,
    dtype: Option<DType>,
) -> Result<Array> {
    crate::memory::fits::<f64>(num)?;
    if let Some(d) = dtype.filter(|d| !d.is_native()) {
        return geomspace(start, stop, num, endpoint, Some(d.native()))?.in_order_of(d);
    }
    if !start.is_finite() || !stop.is_finite() {
        return Err(Error::InvalidValue);
    }
    let is_complex_in = start.dtype().is_complex() || stop.dtype().is_complex();
    let target = match dtype {
        Some(dt) => dt,
        None => {
            if is_complex_in {
                DType::C128
            } else {
                DType::F64
            }
        }
    };
    if target == DType::F128 {
        let ends = [Array::from_scalar(start)?, Array::from_scalar(stop)?];
        let space = Space {
            num,
            endpoint,
            dtype,
            axis: 0,
        };
        return geomspace_arrays(&ends[0], &ends[1], space);
    }
    target.numeric("geomspace")?;
    for s in [start, stop] {
        s.dtype().numeric("geomspace")?;
    }
    if target.is_complex() {
        let s = start.complex("geomspace")?;
        let e = stop.complex("geomspace")?;
        if (s.re == 0.0 && s.im == 0.0) || (e.re == 0.0 && e.im == 0.0) {
            return Err(Error::InvalidValue);
        }
        if num == 0 {
            return Array::zeros(target, &[0], Order::C);
        }
        let mut t = vec![0.0; num];
        linspace_f64(0.0, 1.0, num, endpoint, &mut t);
        let log_ratio = complex_ln(e / s);
        let mut data: Vec<Complex<f64>> = t
            .into_iter()
            .map(|tk| s * complex_exp(Complex::new(tk * log_ratio.re, tk * log_ratio.im)))
            .collect();
        data[0] = s;
        if endpoint && num > 1 {
            data[num - 1] = e;
        }
        return complex_vec_to_dtype(data, target);
    }

    if is_complex_in {
        return Err(Error::CastError {
            from: DType::C128,
            to: target,
        });
    }
    let s = start.to_f64().ok_or(Error::InvalidValue)?;
    let e = stop.to_f64().ok_or(Error::InvalidValue)?;
    let mut buf = vec![0.0; num];
    geomspace_f64(s, e, num, endpoint, &mut buf)?;
    f64_vec_to_dtype(buf, target, false)
}

fn complex_ln(z: Complex<f64>) -> Complex<f64> {
    Complex::new(z.abs().ln(), z.arg())
}

fn complex_exp(z: Complex<f64>) -> Complex<f64> {
    Complex::from_polar(z.re.exp(), z.im)
}

fn complex_vec_to_dtype(data: Vec<Complex<f64>>, dtype: DType) -> Result<Array> {
    let n = data.len();
    if dtype == DType::C64 {
        let out: Vec<Complex<f32>> = data
            .into_iter()
            .map(|c| Complex::new(c.re as f32, c.im as f32))
            .collect();
        Array::from_vec(out, &[n])
    } else {
        Array::from_vec(data, &[n])
    }
}

fn f64_vec_to_dtype(values: Vec<f64>, dtype: DType, floor_ints: bool) -> Result<Array> {
    let n = values.len();
    // Into a narrower float, let `astype` report what does not fit.
    if crate::signals::watched_cast(DType::F64, dtype).is_some() && !dtype.is_integer() {
        return Array::from_vec(values, &[n])?.astype(dtype);
    }
    match dtype {
        DType::F64 => Array::from_vec(values, &[n]),
        DType::F32 => Array::from_vec(values.into_iter().map(|v| v as f32).collect(), &[n]),
        DType::Bool => Array::from_vec(
            values
                .into_iter()
                .map(|v| RawBool::from(v != 0.0))
                .collect(),
            &[n],
        ),
        _ => {
            let scalars: Vec<Scalar> = values
                .into_iter()
                .map(|v| {
                    Scalar::F64(if floor_ints && dtype.is_integer() {
                        v.floor()
                    } else {
                        v
                    })
                })
                .collect();
            vec_from_scalars(scalars, dtype, &[n])
        }
    }
}

/// How [`linspace_arrays`], [`logspace_arrays`] and [`geomspace_arrays`] space their samples.
#[derive(Clone, Copy, Debug)]
pub struct Space {
    /// The number of samples.
    pub num: usize,
    /// Whether the last sample is `stop`.
    pub endpoint: bool,
    /// The dtype of the result; by default the float or complex dtype of the endpoints.
    pub dtype: Option<DType>,
    /// The axis of the result that the samples are on.
    pub axis: isize,
}

fn binary(op: Ufunc, a: &Array, b: &Array) -> Result<Array> {
    Ok(call(op, &[Arg::Array(a), Arg::Array(b)], None)?.array)
}

fn unary(op: Ufunc, a: &Array) -> Result<Array> {
    Ok(call(op, &[Arg::Array(a)], None)?.array)
}

fn has_zero(a: &Array) -> Result<bool> {
    let mut zero = false;
    a.astype(DType::Bool)?
        .for_each_scalar(|_, s| zero |= !s.to_bool())?;
    Ok(zero)
}

/// `y`, with its samples on axis 0, as the result that `space` asks for.
fn finish_space(y: Array, space: Space, floor: bool) -> Result<Array> {
    let target = space.dtype.unwrap_or(y.dtype());
    let y = if target == y.dtype() {
        y
    } else if y.dtype().is_complex() && !target.is_complex() {
        return Err(Error::CastError {
            from: y.dtype(),
            to: target,
        });
    } else {
        let y = match floor && target.is_integer() {
            true => unary(Ufunc::Floor, &y)?,
            false => y,
        };
        let out = Array::zeros(target, y.shape(), Order::C)?;
        cast_into_array(&y, &out, true)?;
        out
    };
    y.moveaxis(&[0], &[space.axis])
}

/// `numpy.linspace` between the elements of two arrays that broadcast together, and the spacing of
/// each pair (`None` for less than two samples). The arithmetic is in the dtype of the endpoints.
///
/// ```
/// use numers::Array;
/// use numers::create::{Space, linspace_arrays};
///
/// let (start, stop) = (Array::from_vec(vec![0.0, 1.0], &[2])?, Array::from_vec(vec![2.0, 5.0], &[2])?);
/// let space = Space { num: 3, endpoint: true, dtype: None, axis: -1 };
/// let (y, step) = linspace_arrays(&start, &stop, space)?;
/// assert_eq!(y.copy(numers::Order::C).to_vec::<f64>(), Some(vec![0.0, 1.0, 2.0, 1.0, 3.0, 5.0]));
/// assert_eq!(step.unwrap().to_vec::<f64>(), Some(vec![1.0, 2.0]));
/// # Ok::<(), numers::Error>(())
/// ```
pub fn linspace_arrays(
    start: &Array,
    stop: &Array,
    space: Space,
) -> Result<(Array, Option<Array>)> {
    crate::memory::fits::<f64>(space.num)?;
    let num = space.num;
    let dt = result_type(&[
        Operand::Array(start.dtype()),
        Operand::Array(stop.dtype()),
        Operand::Float(num as f64),
    ])?;
    let (start, stop) = (start.astype(dt)?, stop.astype(dt)?);
    // Equal ends, infinities too, have the step 0.
    let equal = binary(Ufunc::Equal, &stop, &start)?;
    let zero = Array::zeros(dt, &[], Order::C)?;
    let to = equal.where_select(&zero, &stop)?;
    let from = equal.where_select(&zero, &start)?;
    let delta = binary(Ufunc::Subtract, &to, &from)?;
    let mut shape = vec![1; delta.ndim() + 1];
    shape[0] = num;
    let at = Array::from_vec((0..num as i64).collect(), &shape)?.astype(dt)?;
    let div = if space.endpoint {
        num.saturating_sub(1)
    } else {
        num
    };
    let (y, step) = if div > 0 {
        let by = Arg::Float(div as f64);
        let step = call(Ufunc::TrueDivide, &[Arg::Array(&delta), by], None)?.array;
        let y = if has_zero(&step)? {
            let part = call(Ufunc::TrueDivide, &[Arg::Array(&at), by], None)?.array;
            binary(Ufunc::Multiply, &part, &delta)?
        } else {
            binary(Ufunc::Multiply, &at, &step)?
        };
        (y, Some(step))
    } else {
        (binary(Ufunc::Multiply, &at, &delta)?, None)
    };
    let y = binary(Ufunc::Add, &y, &start)?;
    if space.endpoint && num > 1 {
        let last = y.slice(0, num - 1, 1, 1)?;
        copy_same_dtype(&last, &stop.broadcast_to(last.shape())?)?;
    }
    Ok((finish_space(y, space, true)?, step))
}

/// `numpy.logspace` between powers of `base`, all three arrays that broadcast together.
pub fn logspace_arrays(start: &Array, stop: &Array, base: &Array, space: Space) -> Result<Array> {
    let lead: Vec<isize> = (0..base.ndim().saturating_sub(start.ndim()) as isize).collect();
    let powers = Space {
        dtype: None,
        axis: 0,
        ..space
    };
    let y = linspace_arrays(&start.expand_dims(&lead)?, stop, powers)?.0;
    // A single real base does not widen the result.
    let base = match base.ndim() == 0 && !base.dtype().is_complex() {
        true => base.astype(y.dtype())?,
        false => base.clone(),
    };
    finish_space(binary(Ufunc::Power, &base, &y)?, space, false)
}

/// `numpy.geomspace` between the elements of two arrays that broadcast together.
pub fn geomspace_arrays(start: &Array, stop: &Array, space: Space) -> Result<Array> {
    if has_zero(start)? || has_zero(stop)? {
        return Err(Error::value("Geometric sequence cannot include zero"));
    }
    let dt = result_type(&[
        Operand::Array(start.dtype()),
        Operand::Array(stop.dtype()),
        Operand::Float(space.num as f64),
    ])?;
    let dt = promote_types(dt, space.dtype.unwrap_or(DType::F64))?;
    let (start, stop) = (start.astype(dt)?, stop.astype(dt)?);
    // Between positive numbers: real negative ones and the phase of complex ones come back last.
    let sign = binary(Ufunc::TrueDivide, &start, &unary(Ufunc::Absolute, &start)?)?;
    let start = binary(Ufunc::TrueDivide, &start, &sign)?;
    let stop = binary(Ufunc::TrueDivide, &stop, &sign)?;
    let logs = Space {
        dtype: Some(dt),
        axis: 0,
        ..space
    };
    let ten = Array::from_scalar(Scalar::F64(10.0))?;
    let (log_start, log_stop) = (unary(Ufunc::Log10, &start)?, unary(Ufunc::Log10, &stop)?);
    let y = logspace_arrays(&log_start, &log_stop, &ten, logs)?.try_copy(Order::C)?;
    if space.num > 0 {
        let first = y.slice(0, 0, 1, 1)?;
        copy_same_dtype(&first, &start.broadcast_to(first.shape())?)?;
        if space.num > 1 && space.endpoint {
            let last = y.slice(0, space.num - 1, 1, 1)?;
            copy_same_dtype(&last, &stop.broadcast_to(last.shape())?)?;
        }
    }
    finish_space(binary(Ufunc::Multiply, &y, &sign)?, space, false)
}

/// 2-D array with ones on the `k`-th diagonal and zeros elsewhere (`numpy.eye`).
pub fn eye(n: usize, m: Option<usize>, k: isize, dtype: DType, order: Order) -> Result<Array> {
    if !dtype.is_native() {
        return eye(n, m, k, dtype.native(), order)?.in_order_of(dtype);
    }
    let m = m.unwrap_or(n);
    // NumPy writes the integer 1 into the diagonal, which raw bytes take no more than records.
    if matches!(dtype, DType::Opaque { .. } | DType::Struct(_)) {
        return Err(Error::dtype("a bytes-like object is required, not 'int'"));
    }
    // Text and times: zeros, then the element that `ones` makes, along the diagonal.
    if !dtype.is_numeric() {
        let dtype = match dtype {
            DType::Str(0) => DType::Str(1),
            DType::Bytes(0) => DType::Bytes(1),
            sized => sized,
        };
        let out = Array::zeros(dtype, &[n, m], order)?;
        let diagonal = eye(n, Some(m), k, DType::Bool, order)?;
        let one = Array::ones(dtype, &[], Order::C)?;
        crate::manip::copyto(
            ArrayMut::alias(&out),
            &one,
            crate::dtype::Casting::Unsafe,
            Some(&diagonal),
        )?;
        return Ok(out);
    }
    let out = Array::zeros(dtype, &[n, m], order)?;
    let one = Scalar::one(dtype)?;
    if out.is_empty() {
        return Ok(out);
    }
    let (r0, c0, len) = diag_span(n, m, k);
    if len > 0 {
        let start = r0 as isize * out.strides()[0] + c0 as isize * out.strides()[1];
        let step = out.strides()[0] + out.strides()[1];
        let diag_view = out.view(start, &[len], &[step])?;
        fill_scalar_in_place(&diag_view, one)?;
    }
    Ok(out)
}

/// Square identity matrix of size `n x n` (`numpy.identity`).
pub fn identity(n: usize, dtype: DType) -> Result<Array> {
    eye(n, Some(n), 0, dtype, Order::C)
}

/// A number of rows or columns given as a float, counted as NumPy's `arange(n)` counts it.
pub fn float_size(n: f64) -> Result<usize> {
    if n.is_nan() {
        return Err(Error::value("arange: cannot compute length"));
    }
    if n.abs() >= 9_223_372_036_854_775_808.0 {
        return Err(Error::value("Maximum allowed size exceeded"));
    }
    Ok(n.ceil().max(0.0) as usize)
}

/// The columns and the diagonal of `tri(_, m, k)` when a float is among the two. NumPy compares
/// its row numbers with `arange(-k, m - k)` in integers, so a huge `k` leaves no column, and a
/// `k` between 0 and 1 (both ends of a step cut to 0) leaves every element.
pub fn float_tri(m: f64, k: f64) -> Result<(usize, isize)> {
    let columns = float_size((m - k) + k)?;
    let k = if k > 0.0 && k < 1.0 {
        columns as isize
    } else {
        k as isize
    };
    Ok((columns, k))
}

/// 2-D array with ones at and below the `k`-th diagonal and zeros above (`numpy.tri`).
pub fn tri(n: usize, m: Option<usize>, k: isize, dtype: DType) -> Result<Array> {
    if !dtype.is_native() {
        return tri(n, m, k, dtype.native())?.in_order_of(dtype);
    }
    if dtype == DType::F128 {
        return tri(n, m, k, DType::F64)?.astype(dtype);
    }
    dtype.numeric("tri")?;
    let m = m.unwrap_or(n);
    let out = Array::zeros(dtype, &[n, m], Order::C)?;
    let one = Scalar::one(dtype)?;
    if out.is_empty() {
        return Ok(out);
    }
    with_item!(dtype, T => {
        let one_t = scalar_to_item::<T>(one)?;
        out.update_rows::<T>(1, |idx, row| {
            let cut = (idx[0] as i128 + k as i128 + 1).clamp(0, m as i128) as usize;
            row[..cut].fill(one_t);
        })?;
    });
    Ok(out)
}

/// Lower triangle of an array: elements above the `k`-th diagonal are zeroed (`numpy.tril`).
///
/// Supports arbitrary rank `>= 1` up to `MAX_NDIM = 64` and all numeric/complex dtypes.
pub fn tril(a: &Array, k: isize) -> Result<Array> {
    tri_mask(a, k, false)
}

/// Upper triangle of an array: elements below the `k`-th diagonal are zeroed (`numpy.triu`).
///
/// Supports arbitrary rank `>= 1` up to `MAX_NDIM = 64` and all numeric/complex dtypes.
pub fn triu(a: &Array, k: isize) -> Result<Array> {
    tri_mask(a, k, true)
}

fn tri_mask(a: &Array, k: isize, upper: bool) -> Result<Array> {
    let shape = a.shape();
    if shape.is_empty() {
        return Err(Error::ShapeMismatch);
    }
    let out = if shape.len() == 1 {
        let n = shape[0];
        a.broadcast_to(&[n, n])?.try_copy(Order::C)?
    } else {
        a.try_copy(Order::C)?
    };
    if out.is_empty() {
        return Ok(out);
    }
    let cols = out.shape()[out.ndim() - 1];
    let row_ax = out.ndim() - 2;
    if !out.dtype().is_numeric() {
        // Strings, times, records and float128 come from an array of their zeros.
        let lower = tri(
            out.shape()[row_ax],
            Some(cols),
            k - isize::from(upper),
            DType::Bool,
        )?;
        let zeros = Array::zeros(out.dtype(), out.shape(), Order::C)?;
        let (to, from) = if upper { (out, zeros) } else { (zeros, out) };
        crate::manip::copyto(ArrayMut::alias(&to), &from, Casting::No, Some(&lower))?;
        return Ok(to);
    }
    let zero = Scalar::zero(out.dtype())?;
    with_item!(out.dtype(), T => {
        let zero_t = scalar_to_item::<T>(zero)?;
        out.update_rows::<T>(-1, |idx, row| {
            let r = idx[row_ax] as i128;
            let cut = (r + k as i128 + if upper { 0 } else { 1 }).clamp(0, cols as i128) as usize;
            if upper {
                row[..cut].fill(zero_t);
            } else {
                row[cut..].fill(zero_t);
            }
        })?;
    });
    Ok(out)
}

fn diag_span(rows: usize, cols: usize, k: isize) -> (usize, usize, usize) {
    if k >= 0 {
        let c = k.unsigned_abs();
        if c >= cols {
            (0, cols, 0)
        } else {
            (0, c, rows.min(cols - c))
        }
    } else {
        let r = k.unsigned_abs();
        if r >= rows {
            (rows, 0, 0)
        } else {
            (r, 0, (rows - r).min(cols))
        }
    }
}

/// Extracts the `k`-th diagonal of a 2-D array as a read-only view, or builds a 2-D diagonal
/// array from a 1-D array (`numpy.diag`).
///
/// Supports `C64`/`C128` (and [`DType::Opaque`] for 2-D view extraction).
pub fn diag(v: &Array, k: isize) -> Result<Array> {
    match *v.shape() {
        [len] => {
            let n = len
                .checked_add(k.unsigned_abs())
                .ok_or(Error::InvalidValue)?;
            let out = Array::zeros(v.dtype(), &[n, n], Order::C)?;
            if len == 0 {
                return Ok(out);
            }
            let (r0, c0) = if k >= 0 {
                (0, k.unsigned_abs())
            } else {
                (k.unsigned_abs(), 0)
            };
            let start = r0 as isize * out.strides()[0] + c0 as isize * out.strides()[1];
            let step = out.strides()[0] + out.strides()[1];
            let diag_view = out.view(start, &[len], &[step])?;
            copy_same_dtype(&diag_view, v)?;
            Ok(out)
        }
        [_, _] => {
            let (nshape, nstrides, byte_off) =
                diagonal_layout(v.shape(), v.strides(), k, 0, 1).ok_or(Error::ShapeMismatch)?;
            let mut view = v.view(byte_off, &nshape, &nstrides)?;
            view.set_read_only();
            Ok(view)
        }
        _ => Err(Error::value("Input must be 1- or 2-d.")),
    }
}

/// Builds a 2-D array with flattened `v` on its `k`-th diagonal (`numpy.diagflat`).
///
/// Supports `C64`/`C128` and arbitrary rank up to `MAX_NDIM = 64`.
pub fn diagflat(v: &Array, k: isize) -> Result<Array> {
    let total = v.len();
    let n = total
        .checked_add(k.unsigned_abs())
        .ok_or(Error::InvalidValue)?;
    let out = Array::zeros(v.dtype(), &[n, n], Order::C)?;
    if total == 0 {
        return Ok(out);
    }
    let (r0, c0) = if k >= 0 {
        (0, k.unsigned_abs())
    } else {
        (k.unsigned_abs(), 0)
    };
    let start = r0 as isize * out.strides()[0] + c0 as isize * out.strides()[1];
    let step = out.strides()[0] + out.strides()[1];
    let diag_view = out.view(start, &[total], &[step])?;
    let flat = if v.is_c_contiguous() {
        v.reshape(&[total]).ok_or(Error::InvalidValue)?
    } else {
        v.try_copy(Order::C)?
            .reshape(&[total])
            .ok_or(Error::InvalidValue)?
    };
    copy_same_dtype(&diag_view, &flat)?;
    Ok(out)
}

/// Vandermonde matrix of 1-D `x` (`numpy.vander`), supporting real, integer, and complex dtypes.
pub fn vander(x: &Array, n: Option<usize>, increasing: bool) -> Result<Array> {
    let &[len] = x.shape() else {
        return Err(Error::value(
            "x must be a one-dimensional array or sequence.",
        ));
    };
    let cols = n.unwrap_or(len);
    let dtype = match x.dtype() {
        d if d == DType::F128 => d,
        DType::C64 | DType::C128 => DType::C128,
        DType::F32 | DType::F64 => DType::F64,
        d @ crate::dtype::not_numeric!() => {
            return Err(Error::NotYet {
                op: "vander",
                dtype: d,
            });
        }
        _ => INTP,
    };
    crate::memory::check(len, cols.saturating_mul(dtype.size()))?;
    let x_cast = match dtype {
        DType::F128 => x.clone(),
        _ => cast_checked_array(x, dtype)?,
    };
    let out = Array::zeros(dtype, &[len, cols], Order::C)?;
    if len == 0 || cols == 0 {
        return Ok(out);
    }

    macro_rules! fill_vander {
        ($t:ty, $one:expr, $mul:expr) => {{
            let xs = x_cast.values::<$t>()?;
            out.update_rows::<$t>(1, |idx, row| {
                let xi = xs[idx[0]];
                let mut acc = $one;
                if increasing {
                    row[0] = acc;
                    for slot in row.iter_mut().skip(1) {
                        acc = $mul(acc, xi);
                        *slot = acc;
                    }
                } else {
                    row[cols - 1] = acc;
                    for slot in row[..cols - 1].iter_mut().rev() {
                        acc = $mul(acc, xi);
                        *slot = acc;
                    }
                }
            })?;
        }};
    }

    match dtype {
        DType::C128 => fill_vander!(Complex<f64>, Complex::new(1.0, 0.0), |a, b| a * b),
        DType::F64 => fill_vander!(f64, 1.0, |a, b| a * b),
        DType::F128 => fill_vander!(f128, f128::from(1i64), |a, b| a * b),
        DType::I32 => fill_vander!(i32, 1i32, i32::wrapping_mul),
        _ => fill_vander!(i64, 1i64, i64::wrapping_mul),
    }
    Ok(out)
}

/// Coordinate matrices from coordinate vectors (`numpy.meshgrid`), up to `MAX_NDIM = 64`.
pub fn meshgrid(xs: &[&Array], indexing: Indexing, sparse: bool) -> Result<Vec<Array>> {
    let ndim = xs.len();
    if ndim == 0 {
        return Ok(Vec::new());
    }
    if ndim > MAX_NDIM {
        return Err(Error::TooManyDims(ndim));
    }
    let flat: Vec<Array> = xs
        .iter()
        .map(|x| {
            let n = x.len();
            if x.ndim() == 1 {
                Ok((*x).clone())
            } else if x.is_c_contiguous() {
                x.reshape(&[n]).ok_or(Error::InvalidValue)
            } else {
                x.try_copy(Order::C)?
                    .reshape(&[n])
                    .ok_or(Error::InvalidValue)
            }
        })
        .collect::<Result<_>>()?;

    let mut full_shape: Vec<usize> = flat.iter().map(Array::len).collect();
    if indexing == Indexing::Xy && ndim > 1 {
        full_shape.swap(0, 1);
    }

    flat.iter()
        .enumerate()
        .map(|(i, x)| {
            let axis = if indexing == Indexing::Xy && ndim > 1 && i < 2 {
                1 - i
            } else {
                i
            };
            if sparse {
                let mut sp_shape = vec![1usize; ndim];
                sp_shape[axis] = x.len();
                let mut sp_strides = vec![0isize; ndim];
                sp_strides[axis] = x.strides()[0];
                Ok(x.view(0, &sp_shape, &sp_strides)?.try_copy(Order::C)?)
            } else {
                let mut strides = vec![0isize; ndim];
                strides[axis] = x.strides()[0];
                Ok(x.view(0, &full_shape, &strides)?.try_copy(Order::C)?)
            }
        })
        .collect()
}

/// Dense coordinate grid of shape `[dims.len(), dims...]` (`numpy.indices(..., sparse=False)`).
pub fn indices(dims: &[usize], dtype: DType) -> Result<Array> {
    if !dtype.is_native() {
        return indices(dims, dtype.native())?.in_order_of(dtype);
    }
    let ndim = dims.len();
    if ndim + 1 > MAX_NDIM {
        return Err(Error::TooManyDims(ndim + 1));
    }
    if dtype != DType::F128 {
        dtype.numeric("indices")?;
    }
    let mut shape = Vec::with_capacity(ndim + 1);
    shape.push(ndim);
    shape.extend_from_slice(dims);
    let out = Array::zeros(dtype, &shape, Order::C)?;
    if ndim == 0 || dims.contains(&0) {
        return Ok(out);
    }
    for (axis, &dim) in dims.iter().enumerate() {
        let ramp = arange(
            Scalar::I64(0),
            Scalar::I64(dim as i64),
            Scalar::I64(1),
            Some(dtype),
        )?;
        let mut ramp_strides = vec![0isize; ndim];
        ramp_strides[axis] = ramp.strides()[0];
        let bcast = ramp.view(0, dims, &ramp_strides)?;
        let plane = out.slice(0, axis, 1, 1)?;
        let plane_view = plane.view(0, dims, &plane.strides()[1..])?;
        copy_same_dtype(&plane_view, &bcast)?;
    }
    Ok(out)
}

/// Sparse coordinate grid (`numpy.indices(..., sparse=True)`), up to `MAX_NDIM = 64`.
pub fn indices_sparse(dims: &[usize], dtype: DType) -> Result<Vec<Array>> {
    if !dtype.is_native() {
        let native = indices_sparse(dims, dtype.native())?;
        return native.into_iter().map(|a| a.in_order_of(dtype)).collect();
    }
    let ndim = dims.len();
    if ndim > MAX_NDIM {
        return Err(Error::TooManyDims(ndim));
    }
    if dtype != DType::F128 {
        dtype.numeric("indices")?;
    }
    (0..ndim)
        .map(|axis| {
            let mut shape = vec![1usize; ndim];
            shape[axis] = dims[axis];
            let ramp = arange(
                Scalar::I64(0),
                Scalar::I64(dims[axis] as i64),
                Scalar::I64(1),
                Some(dtype),
            )?;
            ramp.reshape(&shape).ok_or(Error::InvalidValue)
        })
        .collect()
}

fn tri_indices_impl(n: usize, m: usize, k: isize, upper: bool) -> Result<(Array, Array)> {
    // NumPy makes an `(n, m)` mask first; its limits also keep `count` from wrapping.
    crate::memory::elements::<u8>(&[n, m])?;
    // No rows to count where they are all empty.
    let n = if m == 0 { 0 } else { n };
    let count = tri_indices_count(n, m, k, upper);
    crate::memory::fits::<[isize; 2]>(count)?;
    let mut rows = Vec::with_capacity(count);
    let mut cols = Vec::with_capacity(count);
    for r in 0..n {
        let (c_start, c_end) = if upper {
            ((r as i128 + k as i128).clamp(0, m as i128) as usize, m)
        } else {
            (0, (r as i128 + k as i128 + 1).clamp(0, m as i128) as usize)
        };
        for c in c_start..c_end {
            rows.push(r as isize);
            cols.push(c as isize);
        }
    }
    Ok((
        intp_from_isize(rows, &[count])?,
        intp_from_isize(cols, &[count])?,
    ))
}

/// Row and column indices for the lower triangle of an `(n, m)` array (`numpy.tril_indices`).
pub fn tril_indices(n: usize, k: isize, m: Option<usize>) -> Result<(Array, Array)> {
    tri_indices_impl(n, m.unwrap_or(n), k, false)
}

/// Row and column indices for the lower triangle of a 2-D array (`numpy.tril_indices_from`).
pub fn tril_indices_from(arr: &Array, k: isize) -> Result<(Array, Array)> {
    let &[n, m] = arr.shape() else {
        return Err(Error::value("input array must be 2-d"));
    };
    tril_indices(n, k, Some(m))
}

/// Row and column indices for the upper triangle of an `(n, m)` array (`numpy.triu_indices`).
pub fn triu_indices(n: usize, k: isize, m: Option<usize>) -> Result<(Array, Array)> {
    tri_indices_impl(n, m.unwrap_or(n), k, true)
}

/// Row and column indices for the upper triangle of a 2-D array (`numpy.triu_indices_from`).
pub fn triu_indices_from(arr: &Array, k: isize) -> Result<(Array, Array)> {
    let &[n, m] = arr.shape() else {
        return Err(Error::value("input array must be 2-d"));
    };
    triu_indices(n, k, Some(m))
}

/// Indices to access the main diagonal of an `n`-sided array of rank `ndim` (`numpy.diag_indices`).
pub fn diag_indices(n: usize, ndim: usize) -> Result<Vec<Array>> {
    crate::memory::fits::<isize>(n)?;
    if ndim == 0 {
        return Err(Error::InvalidValue);
    }
    let idx = intp_from_isize((0..n as isize).collect(), &[n])?;
    let mut out = crate::memory::room(ndim)?;
    out.resize(ndim, idx);
    Ok(out)
}

/// Indices to access the main diagonal of an equal-sided array (`ndim >= 2`, `numpy.diag_indices_from`).
pub fn diag_indices_from(arr: &Array) -> Result<Vec<Array>> {
    let shape = arr.shape();
    if shape.len() < 2 {
        return Err(Error::value("input array must be at least 2-d"));
    }
    if shape.windows(2).any(|w| w[0] != w[1]) {
        return Err(Error::value(
            "All dimensions of input must be of equal length",
        ));
    }
    diag_indices(shape[0], shape.len())
}

/// Indices to access elements selected by `mask_func(ones((n, n)), k)` (`numpy.mask_indices`).
pub fn mask_indices(
    n: usize,
    mask_func: impl FnOnce(&Array, isize) -> Result<Array>,
    k: isize,
) -> Result<(Array, Array)> {
    let m = Array::ones(INTP, &[n, n], Order::C)?;
    let mask = mask_func(&m, k)?;
    if mask.shape() != [n, n] {
        return Err(Error::ShapeMismatch);
    }
    let mut rows = Vec::new();
    let mut cols = Vec::new();
    mask.for_each_scalar(|coord, s| {
        if s.to_bool() {
            rows.push(coord[0] as isize);
            cols.push(coord[1] as isize);
        }
    })?;
    let count = rows.len();
    Ok((
        intp_from_isize(rows, &[count])?,
        intp_from_isize(cols, &[count])?,
    ))
}

/// Evaluates a window function of length `m` (`f64` 1-D array).
pub fn window(w: Window, m: usize) -> Result<Array> {
    crate::memory::fits::<f64>(m)?;
    let mut out = vec![0.0; m];
    match w {
        Window::Bartlett => window_bartlett(m, &mut out),
        Window::Blackman => window_blackman(m, &mut out),
        Window::Hamming => window_hamming(m, &mut out),
        Window::Hanning => window_hanning(m, &mut out),
        Window::Kaiser(beta) => window_kaiser(m, beta, &mut out),
    }
    Array::from_vec(out, &[m])
}

/// [`window`] in `float128`.
///
/// ```
/// use numers::create::{Window, window_f128};
///
/// let w = window_f128(Window::Bartlett, 5)?.astype(numers::DType::F64)?;
/// assert_eq!(w.to_vec::<f64>(), Some(vec![0.0, 0.5, 1.0, 0.5, 0.0]));
/// # Ok::<(), numers::Error>(())
/// ```
pub fn window_f128(w: Window, m: usize) -> Result<Array> {
    crate::float128_fn::window(w, m)
}

/// Bartlett window of length `m`.
pub fn bartlett(m: usize) -> Result<Array> {
    window(Window::Bartlett, m)
}

/// Blackman window of length `m`.
pub fn blackman(m: usize) -> Result<Array> {
    window(Window::Blackman, m)
}

/// Hamming window of length `m`.
pub fn hamming(m: usize) -> Result<Array> {
    window(Window::Hamming, m)
}

/// Hanning (Hann) window of length `m`.
pub fn hanning(m: usize) -> Result<Array> {
    window(Window::Hanning, m)
}

/// Kaiser window of length `m` with shape parameter `beta`.
pub fn kaiser(m: usize, beta: f64) -> Result<Array> {
    window(Window::Kaiser(beta), m)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn times_are_not_taken_for_zero() {
        let unit = crate::TimeUnit::parse("s").unwrap();
        let t = Scalar::Timedelta(5, unit);
        let one = Scalar::F64(1.0);
        for d in [DType::F64, DType::C128, DType::I64] {
            let refused = [
                linspace(t, one, 3, true, Some(d)),
                logspace(one, one, 3, true, t, Some(d)),
                geomspace(one, t, 3, true, Some(d)),
                arange(one, t, one, Some(d)),
            ];
            assert!(refused.iter().all(Result::is_err));
        }
    }
    use crate::dtype::result_type;

    #[test]
    fn likes_and_opaque_support() {
        let f = Array::zeros(DType::I32, &[2, 3], Order::F).unwrap();
        let z = zeros_like(&f, Some(DType::F64), CopyOrder::K, None).unwrap();
        assert!(z.is_f_contiguous() && !z.is_c_contiguous());
        assert_eq!(z.dtype(), DType::F64);

        let o = ones_like(&f, Some(DType::C64), CopyOrder::C, None).unwrap();
        assert_eq!(
            o.to_vec::<Complex<f32>>().unwrap(),
            vec![Complex::new(1.0, 0.0); 6]
        );

        let fl = full_like(&f, Scalar::I64(7), Some(DType::C128), CopyOrder::A, None).unwrap();
        assert!(fl.is_f_contiguous());
        assert_eq!(
            fl.to_vec::<Complex<f64>>().unwrap(),
            vec![Complex::new(7.0, 0.0); 6]
        );

        let op_dt = DType::opaque(16, 8).unwrap();
        let op = Array::zeros(op_dt, &[2, 2], Order::F).unwrap();
        let op_empty = empty_like(&op, None, CopyOrder::K, None).unwrap();
        assert_eq!(op_empty.dtype(), op_dt);
        assert!(op_empty.is_f_contiguous());
        let op_zero = zeros_like(&op, None, CopyOrder::C, Some(&[4])).unwrap();
        assert_eq!(op_zero.dtype(), op_dt);
        assert_eq!(op_zero.shape(), &[4]);
        // Ones of raw bytes are the bytes of the integer one.
        assert_eq!(
            ones_like(&op, None, CopyOrder::C, None).unwrap().dtype(),
            op_dt
        );

        let shape64 = [1usize; MAX_NDIM];
        let a64 = Array::zeros(DType::F32, &shape64, Order::C).unwrap();
        let z64 = ones_like(&a64, None, CopyOrder::K, None).unwrap();
        assert_eq!(z64.ndim(), 64);
        assert_eq!(z64.get_scalar(&[0; 64]).unwrap(), Scalar::F32(1.0));
    }

    #[test]
    fn scalar_and_nep50_helpers() {
        let s = scalar(Scalar::I16(-5)).unwrap();
        assert_eq!(s.ndim(), 0);
        assert_eq!(s.get_scalar(&[]).unwrap(), Scalar::I16(-5));

        let c = from_scalar_checked(Scalar::I64(42), DType::C64).unwrap();
        assert_eq!(c.dtype(), DType::C64);
        assert!(from_scalar_checked(Scalar::I64(300), DType::I8).is_err());

        let a = Array::zeros(DType::U8, &[2], Order::C).unwrap();
        let dt = result_type(&[
            UfuncArg::Array(&a).to_operand(),
            UfuncArg::Int(200).to_operand(),
        ])
        .unwrap();
        assert_eq!(dt, DType::U8);
        assert!(UfuncArg::Int(300).to_scalar(DType::U8).is_err());
        assert_eq!(
            UfuncArg::Float(2.5).to_scalar(DType::C128).unwrap(),
            Scalar::C128(Complex::new(2.5, 0.0))
        );
    }

    #[test]
    fn arange_and_spaces_with_complex() {
        let r = arange(Scalar::I64(5), Scalar::I64(0), Scalar::I64(-2), None).unwrap();
        assert_eq!(r.to_vec::<i64>().unwrap(), vec![5, 3, 1]);
        assert_eq!(
            arange(Scalar::I64(0), Scalar::I64(3), Scalar::I64(0), None).unwrap_err(),
            Error::ZeroStep
        );

        let (lin, step) = linspace_with(
            Scalar::C128(Complex::new(0.0, 0.0)),
            Scalar::C128(Complex::new(2.0, 4.0)),
            3,
            true,
            Some(DType::C128),
        )
        .unwrap();
        assert_eq!(step, Scalar::C128(Complex::new(1.0, 2.0)));
        assert_eq!(
            lin.to_vec::<Complex<f64>>().unwrap(),
            vec![
                Complex::new(0.0, 0.0),
                Complex::new(1.0, 2.0),
                Complex::new(2.0, 4.0)
            ]
        );

        let log_c = logspace(
            Scalar::F64(0.0),
            Scalar::C128(Complex::new(0.0, std::f64::consts::PI / 10.0_f64.ln())),
            2,
            true,
            Scalar::F64(10.0),
            Some(DType::C128),
        )
        .unwrap();
        let lc = log_c.to_vec::<Complex<f64>>().unwrap();
        assert!((lc[0].re - 1.0).abs() < 1e-12 && lc[0].im.abs() < 1e-12);
        assert!((lc[1].re + 1.0).abs() < 1e-12 && lc[1].im.abs() < 1e-12);

        let geom_c = geomspace(
            Scalar::F64(1.0),
            Scalar::F64(-1.0),
            3,
            true,
            Some(DType::C128),
        )
        .unwrap();
        let gc = geom_c.to_vec::<Complex<f64>>().unwrap();
        assert!((gc[0].re - 1.0).abs() < 1e-12);
        assert!(gc[1].re.abs() < 1e-12 && (gc[1].im - 1.0).abs() < 1e-12);
        assert!((gc[2].re + 1.0).abs() < 1e-12 && gc[2].im.abs() < 1e-12);
    }

    #[test]
    fn matrices_complex_and_64d() {
        let e = eye(2, Some(3), 1, DType::C64, Order::F).unwrap();
        assert!(e.is_f_contiguous());
        assert_eq!(
            e.to_vec::<Complex<f32>>().unwrap(),
            vec![
                Complex::new(0.0, 0.0),
                Complex::new(1.0, 0.0),
                Complex::new(0.0, 0.0),
                Complex::new(0.0, 0.0),
                Complex::new(0.0, 0.0),
                Complex::new(1.0, 0.0),
            ]
        );

        let t = tri(2, Some(2), 0, DType::C64).unwrap();
        assert_eq!(
            t.to_vec::<Complex<f32>>().unwrap()[1],
            Complex::new(0.0, 0.0)
        );
        assert_eq!(
            t.to_vec::<Complex<f32>>().unwrap()[2],
            Complex::new(1.0, 0.0)
        );

        let c_vec = Array::from_vec(
            vec![Complex::new(1.0f64, 2.0), Complex::new(3.0, 4.0)],
            &[2],
        )
        .unwrap();
        let d2 = diag(&c_vec, 1).unwrap();
        assert_eq!(d2.shape(), &[3, 3]);
        let extracted = diag(&d2, 1).unwrap();
        assert!(!extracted.is_writeable());
        assert_eq!(
            extracted.to_vec::<Complex<f64>>().unwrap(),
            vec![Complex::new(1.0, 2.0), Complex::new(3.0, 4.0)]
        );
        let tu = triu(&d2, 0).unwrap();
        assert_eq!(
            tu.get_scalar(&[0, 1]).unwrap(),
            Scalar::C128(Complex::new(1.0, 2.0))
        );
        assert_eq!(
            tril(&d2, 0).unwrap().get_scalar(&[0, 1]).unwrap(),
            Scalar::C128(Complex::new(0.0, 0.0))
        );

        let df = diagflat(&d2, 0).unwrap();
        assert_eq!(df.shape(), &[9, 9]);

        let vw = vander(&c_vec, Some(3), true).unwrap();
        assert_eq!(vw.shape(), &[2, 3]);
        assert_eq!(
            vw.get_scalar(&[0, 2]).unwrap(),
            Scalar::C128(Complex::new(-3.0, 4.0))
        );

        let mut s64 = [1usize; MAX_NDIM];
        s64[62] = 2;
        s64[63] = 2;
        let a64 = Array::ones(DType::I32, &s64, Order::C).unwrap();
        let l64 = tril(&a64, 0).unwrap();
        assert_eq!(l64.ndim(), 64);
        assert_eq!(l64.to_vec::<i32>().unwrap(), vec![1, 0, 1, 1]);
    }

    #[test]
    fn grids_indices_and_windows() {
        let x = Array::from_vec(vec![1i32, 2], &[2]).unwrap();
        let y = Array::from_vec(vec![10.0f64, 20.0, 30.0], &[3]).unwrap();
        let g = meshgrid(&[&x, &y], Indexing::Xy, false).unwrap();
        assert_eq!(g[0].shape(), &[3, 2]);
        assert_eq!(g[0].dtype(), DType::I32);
        assert_eq!(g[1].dtype(), DType::F64);

        let ind = indices(&[2, 2], DType::I32).unwrap();
        assert_eq!(ind.to_vec::<i32>().unwrap(), vec![0, 0, 1, 1, 0, 1, 0, 1]);
        assert_eq!(
            indices_sparse(&[2, 3], DType::I64).unwrap()[1].shape(),
            &[1, 3]
        );

        let (mr, mc) = mask_indices(3, tril, -1).unwrap();
        let (tr, tc) = tril_indices(3, -1, None).unwrap();
        assert_eq!(mr.to_vec::<i64>().unwrap(), tr.to_vec::<i64>().unwrap());
        assert_eq!(mc.to_vec::<i64>().unwrap(), tc.to_vec::<i64>().unwrap());

        let (ur, uc) =
            triu_indices_from(&Array::zeros(DType::F64, &[2, 3], Order::C).unwrap(), 1).unwrap();
        assert_eq!(ur.to_vec::<i64>().unwrap(), vec![0, 0, 1]);
        assert_eq!(uc.to_vec::<i64>().unwrap(), vec![1, 2, 2]);

        let sq = Array::zeros(DType::F64, &[3, 3, 3], Order::C).unwrap();
        assert_eq!(diag_indices_from(&sq).unwrap().len(), 3);

        assert_eq!(
            bartlett(3).unwrap().to_vec::<f64>().unwrap(),
            vec![0.0, 1.0, 0.0]
        );
        assert!((hamming(3).unwrap().to_vec::<f64>().unwrap()[0] - 0.08).abs() < 1e-15);
        assert!((hanning(3).unwrap().to_vec::<f64>().unwrap()[1] - 1.0).abs() < 1e-15);
        assert!((blackman(3).unwrap().to_vec::<f64>().unwrap()[1] - 1.0).abs() < 1e-15);
        assert_eq!(
            kaiser(3, 0.0).unwrap().to_vec::<f64>().unwrap(),
            vec![1.0, 1.0, 1.0]
        );

        // 2-D diag negative/out-of-range k & 64D meshgrid
        let rect = Array::from_vec(vec![1i32, 2, 3, 4, 5, 6], &[2, 3]).unwrap();
        assert_eq!(diag(&rect, -1).unwrap().to_vec::<i32>().unwrap(), vec![4]);
        assert_eq!(diag(&rect, 5).unwrap().len(), 0);
        assert_eq!(diag(&rect, -5).unwrap().len(), 0);

        let one_el = Array::from_vec(vec![7i32], &[1]).unwrap();
        let grid_refs: Vec<&Array> = vec![&one_el; MAX_NDIM];
        let g64 = meshgrid(&grid_refs, Indexing::Ij, false).unwrap();
        assert_eq!(g64.len(), 64);
        assert_eq!(g64[0].ndim(), 64);
    }
}
