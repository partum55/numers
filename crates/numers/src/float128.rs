//! Arrays of `float128`: the family of [`DType::F128`] (see [`crate::element`]). The numeric
//! kernels do not know the type; [`crate::f128`] does the arithmetic, one element at a time.
//!
//! `float128` is binary128 on every machine, so it is not NumPy's `longdouble` (80 bits on x86),
//! which numers keeps as `float64`.
//!
//! ```
//! use numers::reduce::ReduceOptions;
//! use numers::ufunc::Ufunc;
//! use numers::{Array, DType};
//!
//! let a = Array::from_strs(&["0.1", "0.2"], &[2])?.astype(DType::F128)?;
//! let text = |a: &Array| a.astype(DType::Str(48))?.to_strings();
//! assert_eq!(text(&a)?, ["0.1", "0.2"]);
//! let sum = Ufunc::Add.reduce(&a, None, ReduceOptions::default())?;
//! // 34 digits where float64 gives 0.30000000000000004.
//! assert_eq!(text(&sum)?, ["0.30000000000000000000000000000000004"]);
//! # Ok::<(), numers::Error>(())
//! ```

#![forbid(unsafe_code)]

use crate::array::ArrayMut;
use crate::dtype::{Casting, DType};
use crate::element::Element;
use crate::err_state::{FpFlags, report};
use crate::error::{Error, Result};
use crate::layout::{Order, broadcast_many, resolve_axis};
use crate::print::PrintOptions;
use crate::quad::f128;
use crate::reduce::{ReduceOptions, Reduction};
use crate::ufunc::{Input, Ufunc};
use crate::{Array, RawBool, Scalar};

/// The elements of `a`, which is `float128`, in row-major order.
pub(crate) fn values(a: &Array) -> Result<Vec<f128>> {
    a.to_vec::<f128>().ok_or(Error::InvalidValue)
}

/// The text of each element of the string array `a`.
fn strings_of(a: &Array) -> Result<Vec<String>> {
    let flat = a.ravel(Order::C)?;
    (0..flat.len())
        .map(|i| match flat.element(&[i])? {
            Element::Str(s) => Ok(s),
            Element::Bytes(b) => Ok(String::from_utf8_lossy(&b).into_owned()),
            _ => Err(Error::InvalidValue),
        })
        .collect()
}

fn parse(s: &str) -> Result<f128> {
    s.trim()
        .parse()
        .map_err(|_| Error::Value(format!("could not convert string to float: '{s}'")))
}

/// NumPy's `str()` of a long double: positional with a point from 1e-4 to 1e16, scientific with a
/// signed exponent of two digits or more outside.
pub(crate) fn text(x: f128) -> String {
    if x.is_nan() {
        return "nan".into();
    }
    let small = f128::from_f64(1e-4);
    let large = f128::from_f64(1e16);
    if x.is_finite() && !x.is_zero() && (x.abs() < small || x.abs() >= large) {
        let s = format!("{x:e}");
        let (digits, exp) = s.split_once('e').unwrap_or((&s, "0"));
        let exp: i32 = exp.parse().unwrap_or(0);
        let sign = if exp < 0 { '-' } else { '+' };
        return format!("{digits}e{sign}{:02}", exp.abs());
    }
    let s = x.to_string();
    if x.is_finite() && !s.contains('.') {
        s + ".0"
    } else {
        s
    }
}

/// `src` cast to `to`, where one of the two is `float128`.
pub(crate) fn cast(src: &Array, to: DType) -> Result<Array> {
    let from = src.dtype();
    if from == to {
        return Ok(src.clone());
    }
    let shape = src.shape();
    if from != DType::F128 {
        let v: Vec<f128> = match from {
            DType::Bool | DType::I8 | DType::I16 | DType::I32 | DType::I64 => src
                .astype(DType::I64)?
                .to_vec::<i64>()
                .ok_or(Error::InvalidValue)?
                .into_iter()
                .map(f128::from)
                .collect(),
            DType::U8 | DType::U16 | DType::U32 | DType::U64 => src
                .astype(DType::U64)?
                .to_vec::<u64>()
                .ok_or(Error::InvalidValue)?
                .into_iter()
                .map(f128::from)
                .collect(),
            DType::F16 | DType::F32 | DType::F64 | DType::C64 | DType::C128 => src
                .astype(DType::F64)?
                .to_vec::<f64>()
                .ok_or(Error::InvalidValue)?
                .into_iter()
                .map(f128::from_f64)
                .collect(),
            DType::Str(_) | DType::Bytes(_) => strings_of(src)?
                .iter()
                .map(|s| parse(s))
                .collect::<Result<_>>()?,
            DType::Datetime(_) | DType::Timedelta(_) => src
                .view_as(DType::I64)?
                .to_vec::<i64>()
                .ok_or(Error::InvalidValue)?
                .into_iter()
                .map(|v| match v {
                    i64::MIN => f128::NAN,
                    v => f128::from(v),
                })
                .collect(),
            DType::Swapped(_) => return cast(&src.to_native()?, to),
            _ => {
                return Err(Error::Type(format!("cannot cast {from} to float128")));
            }
        };
        return Array::from_vec(v, shape);
    }
    let v = values(src)?;
    match to {
        DType::Bool => Array::from_vec(
            v.iter().map(|x| RawBool::from(!x.is_zero())).collect(),
            shape,
        ),
        DType::I8 | DType::I16 | DType::I32 | DType::I64 => {
            whole(&v, shape, |n| i64::try_from(n).ok())?.astype(to)
        }
        DType::U8 | DType::U16 | DType::U32 | DType::U64 => whole(&v, shape, |n| {
            // A negative number wraps around, as NumPy's cast of it does on x86.
            u64::try_from(n)
                .ok()
                .or_else(|| i64::try_from(n).ok().map(|n| n as u64))
        })?
        .astype(to),
        // ponytail: through f64, so float32 and float16 round twice; a direct rounding in
        // `crate::quad` if the last bit matters.
        DType::F16 | DType::F32 | DType::F64 | DType::C64 | DType::C128 => {
            Array::from_vec(v.iter().map(|x| x.to_f64()).collect(), shape)?.astype(to)
        }
        DType::Str(_) | DType::Bytes(_) => {
            let words: Vec<String> = v.iter().map(|&x| text(x)).collect();
            Array::from_strs(&words, shape)?.astype(to)
        }
        DType::Datetime(_) | DType::Timedelta(_) => {
            whole(&v, shape, |n| i64::try_from(n).ok())?.view_as(to)
        }
        DType::Swapped(_) => cast(src, to.native())?.in_order_of(to),
        _ => Err(Error::Type(format!("cannot cast float128 to {to}"))),
    }
}

/// The whole parts of `v` as integers of type `T`. A value without one (NaN, infinity, out of
/// range) is the least of `T`'s signed twin, and reported.
fn whole<T>(v: &[f128], shape: &[usize], fit: impl Fn(i128) -> Option<T>) -> Result<Array>
where
    T: crate::dtype::Item + Default,
{
    let mut invalid = false;
    let out: Vec<T> = v
        .iter()
        .map(|x| {
            x.to_i128().and_then(&fit).unwrap_or_else(|| {
                invalid = true;
                T::default()
            })
        })
        .collect();
    if invalid {
        report(FpFlags::INVALID, "cast")?;
    }
    Array::from_vec(out, shape)
}

/// `promote_types` where one of the two is `float128`; `None` if they have no common type.
pub(crate) fn promote(a: DType, b: DType) -> Result<Option<DType>> {
    let other = if a == DType::F128 { b } else { a };
    Ok(match other.native() {
        DType::F128 => Some(DType::F128),
        d if d.is_complex() => Some(DType::C128),
        d if d.is_numeric() => Some(DType::F128),
        // The longest text of a float128 is 48 characters, as of NumPy's long double.
        DType::Str(n) => Some(DType::Str(n.max(48))),
        DType::Bytes(n) => Some(DType::Bytes(n.max(48))),
        _ => None,
    })
}

/// The least strict rule under which `from` casts to `to`, where one of the two is `float128`.
pub(crate) fn cast_safety(from: DType, to: DType) -> Casting {
    let (from, to) = (from.native(), to.native());
    match (from, to) {
        _ if from == to => Casting::No,
        (f, DType::F128) if f.is_numeric() && !f.is_complex() => Casting::Safe,
        (DType::F128, t) if t.is_float() || t.is_complex() => Casting::SameKind,
        (DType::F128, DType::Str(n) | DType::Bytes(n)) if n >= 48 => Casting::Safe,
        _ => Casting::Unsafe,
    }
}

/// The bytes of one element with the value `value`.
pub(crate) fn write(value: &Element, out: &mut Vec<u8>) -> Result<()> {
    let x = match value {
        Element::Float128(x) => *x,
        Element::Str(s) => parse(s)?,
        Element::Bytes(b) => parse(&String::from_utf8_lossy(b))?,
        Element::Scalar(s) => values(&cast(&Array::from_scalar(*s)?, DType::F128)?)?[0],
        Element::Missing(spec) => parse(&spec.na_text())?,
        Element::Record(_) => return Err(Error::InvalidValue),
    };
    out.extend_from_slice(&x.to_bits().to_ne_bytes());
    Ok(())
}

/// What a ufunc computes from float128s.
enum Loop {
    Unary(fn(f128) -> f128),
    Binary(fn(f128, f128) -> f128),
    Test(fn(f128) -> bool),
    Compare(fn(f128, f128) -> bool),
}

/// `maximum` and `minimum` keep a NaN; `fmax` and `fmin` drop one.
fn larger(a: f128, b: f128) -> f128 {
    if a.is_nan() || a >= b { a } else { b }
}

fn smaller(a: f128, b: f128) -> f128 {
    if a.is_nan() || a <= b { a } else { b }
}

fn larger_number(a: f128, b: f128) -> f128 {
    if b.is_nan() || a >= b { a } else { b }
}

fn smaller_number(a: f128, b: f128) -> f128 {
    if b.is_nan() || a <= b { a } else { b }
}

fn sign(x: f128) -> f128 {
    if x.is_nan() {
        x
    } else if x.is_zero() {
        f128::from_bits(0)
    } else {
        let one = f128::from(1u64);
        if x.is_sign_negative() { -one } else { one }
    }
}

fn loop_of(op: Ufunc) -> Option<Loop> {
    use Loop::{Binary, Compare, Test, Unary};
    Some(match op {
        Ufunc::Add => Binary(|a, b| a + b),
        Ufunc::Subtract => Binary(|a, b| a - b),
        Ufunc::Multiply => Binary(|a, b| a * b),
        Ufunc::Divide | Ufunc::TrueDivide => Binary(|a, b| a / b),
        Ufunc::Maximum => Binary(larger),
        Ufunc::Minimum => Binary(smaller),
        Ufunc::Fmax => Binary(larger_number),
        Ufunc::Fmin => Binary(smaller_number),
        Ufunc::Negative => Unary(|x| -x),
        Ufunc::Positive | Ufunc::Conjugate => Unary(|x| x),
        Ufunc::Absolute | Ufunc::Fabs => Unary(f128::abs),
        Ufunc::Sign => Unary(sign),
        Ufunc::Square => Unary(|x| x * x),
        Ufunc::Reciprocal => Unary(|x| f128::from(1u64) / x),
        Ufunc::Sqrt => Unary(f128::sqrt),
        Ufunc::Floor => Unary(f128::floor),
        Ufunc::Ceil => Unary(f128::ceil),
        Ufunc::Trunc => Unary(f128::trunc),
        Ufunc::Rint => Unary(f128::rint),
        Ufunc::Isnan => Test(f128::is_nan),
        Ufunc::Isinf => Test(f128::is_infinite),
        Ufunc::Isfinite => Test(f128::is_finite),
        Ufunc::Signbit => Test(f128::is_sign_negative),
        Ufunc::Equal => Compare(|a, b| a == b),
        Ufunc::NotEqual => Compare(|a, b| a != b),
        Ufunc::Less => Compare(|a, b| a < b),
        Ufunc::LessEqual => Compare(|a, b| a <= b),
        Ufunc::Greater => Compare(|a, b| a > b),
        Ufunc::GreaterEqual => Compare(|a, b| a >= b),
        _ => return None,
    })
}

/// The errors a result shows: NaN from numbers, infinity from finite numbers.
fn errors(r: f128, a: f128, b: f128, divides: bool) -> FpFlags {
    if r.is_nan() && !a.is_nan() && !b.is_nan() {
        FpFlags::INVALID
    } else if r.is_infinite() && a.is_finite() && b.is_finite() {
        if divides && b.is_zero() {
            FpFlags::DIVIDE
        } else {
            FpFlags::OVER
        }
    } else {
        FpFlags::NONE
    }
}

/// `op` on operands of which one is `float128`.
pub(crate) fn ufunc(op: Ufunc, args: &[Input], dtype: Option<DType>) -> Result<Array> {
    let run = loop_of(op).filter(|_| dtype.is_none_or(|d| d == DType::F128));
    let Some(run) = run else {
        return crate::element::no_ufunc(op, args);
    };
    let arrays = args
        .iter()
        .map(|a| match *a {
            Input::Array(a) if !a.dtype().is_complex() => cast(a, DType::F128),
            Input::Scalar(s) if !s.dtype().is_complex() => {
                cast(&Array::from_scalar(s)?, DType::F128)
            }
            Input::Float(x) => Array::from_vec(vec![f128::from_f64(x)], &[]),
            Input::Int(i) => Array::from_vec(vec![f128::from(i)], &[]),
            _ => crate::element::no_ufunc(op, args),
        })
        .collect::<Result<Vec<_>>>()?;
    let shapes: Vec<&[usize]> = arrays.iter().map(Array::shape).collect();
    let shape = broadcast_many(&shapes)?.to_vec();
    let v = arrays
        .iter()
        .map(|a| values(&a.broadcast_to(&shape)?))
        .collect::<Result<Vec<_>>>()?;
    let name = op.name().to_str().unwrap_or("float128");
    let divides = matches!(op, Ufunc::Divide | Ufunc::TrueDivide | Ufunc::Reciprocal);
    let mut flags = FpFlags::NONE;
    let out = match run {
        Loop::Unary(f) => {
            let r = v[0].iter().map(|&x| {
                let r = f(x);
                // The divisor of `reciprocal` is its operand.
                let other = if divides { x } else { f128::from(1u64) };
                flags.insert(errors(r, x, other, divides));
                r
            });
            Array::from_vec(r.collect(), &shape)
        }
        Loop::Binary(f) => {
            let r = v[0].iter().zip(&v[1]).map(|(&a, &b)| {
                let r = f(a, b);
                flags.insert(errors(r, a, b, divides));
                r
            });
            Array::from_vec(r.collect(), &shape)
        }
        Loop::Test(f) => {
            Array::from_vec(v[0].iter().map(|&x| RawBool::from(f(x))).collect(), &shape)
        }
        Loop::Compare(f) => Array::from_vec(
            v[0].iter()
                .zip(&v[1])
                .map(|(&a, &b)| RawBool::from(f(a, b)))
                .collect(),
            &shape,
        ),
    }?;
    report(flags, name)?;
    Ok(out)
}

/// `what` over `axes` of a float128 array.
pub(crate) fn reduce(
    a: &Array,
    what: Reduction,
    axes: Option<&[isize]>,
    opts: ReduceOptions<'_>,
) -> Result<Array> {
    use Reduction::*;
    if let Some(d) = opts.dtype.filter(|&d| d != DType::F128) {
        return crate::reduce::reduce_with(&cast(a, d)?, what, axes, opts);
    }
    let shape = a.shape();
    let mut reduced = vec![axes.is_none(); shape.len()];
    for &axis in axes.unwrap_or_default() {
        let axis = resolve_axis(axis, shape.len())?;
        if std::mem::replace(&mut reduced[axis], true) {
            return Err(Error::Value("duplicate value in 'axis'".into()));
        }
    }
    let size = |keep: bool| -> usize {
        shape
            .iter()
            .zip(&reduced)
            .filter(|&(_, &r)| r != keep)
            .map(|(&n, _)| n)
            .product()
    };
    let mask = match opts.where_ {
        Some(m) => Some(
            m.broadcast_to(shape)?
                .to_vec::<RawBool>()
                .ok_or(Error::InvalidValue)?,
        ),
        None => None,
    };
    // The elements of each result, in order.
    let mut lanes: Vec<Vec<f128>> = vec![Vec::with_capacity(size(false)); size(true)];
    let mut at = vec![0; shape.len()];
    for (i, x) in values(a)?.into_iter().enumerate() {
        if mask.as_ref().is_none_or(|m| bool::from(m[i])) {
            let lane = (0..shape.len())
                .filter(|&d| !reduced[d])
                .fold(0, |lane, d| lane * shape[d] + at[d]);
            lanes[lane].push(x);
        }
        for d in (0..shape.len()).rev() {
            at[d] += 1;
            if at[d] < shape[d] {
                break;
            }
            at[d] = 0;
        }
    }
    let out_shape: Vec<usize> = shape
        .iter()
        .zip(&reduced)
        .filter(|&(_, &r)| !r || opts.keepdims)
        .map(|(&n, &r)| if r { 1 } else { n })
        .collect();
    let initial = match opts.initial {
        Some(s) => Some(values(&cast(&Array::from_scalar(s)?, DType::F128)?)?[0]),
        None => None,
    };
    let zero = f128::from_bits(0);
    let fold = |lane: &[f128], start: Option<f128>, f: fn(f128, f128) -> f128| {
        lane.iter().copied().fold(start, |acc, x| {
            Some(match acc {
                Some(acc) => f(acc, x),
                None => x,
            })
        })
    };
    let sum = |lane: &[f128]| lane.iter().fold(initial.unwrap_or(zero), |s, &x| s + x);
    let result = match what {
        Any | All => {
            let test = |lane: &Vec<f128>| {
                let true_ = |x: &f128| !x.is_zero();
                RawBool::from(if what == Any {
                    lane.iter().any(true_)
                } else {
                    lane.iter().all(true_)
                })
            };
            Array::from_vec(lanes.iter().map(test).collect(), &out_shape)?
        }
        Argmax | Argmin => {
            let better = if what == Argmax {
                |x: f128, best: f128| x > best
            } else {
                |x: f128, best: f128| x < best
            };
            let find = |lane: &Vec<f128>| -> Result<i64> {
                if lane.is_empty() {
                    return Err(Error::Value(
                        "attempt to get argmax of an empty sequence".into(),
                    ));
                }
                let mut best = 0;
                for (i, &x) in lane.iter().enumerate() {
                    // The first NaN wins and stays.
                    if !lane[best].is_nan() && (x.is_nan() || better(x, lane[best])) {
                        best = i;
                    }
                }
                Ok(best as i64)
            };
            let found = lanes.iter().map(find).collect::<Result<Vec<_>>>()?;
            Array::from_vec(found, &out_shape)?
        }
        _ => {
            let each = |lane: &Vec<f128>| -> Result<f128> {
                let count = f128::from(lane.len() as u64);
                let extremum = |f| {
                    fold(lane, initial, f).ok_or_else(|| {
                        Error::Value(
                            "zero-size array to reduction operation which has no identity".into(),
                        )
                    })
                };
                Ok(match what {
                    Sum => sum(lane),
                    Prod => lane
                        .iter()
                        .fold(initial.unwrap_or(f128::from(1u64)), |p, &x| p * x),
                    Max => extremum(larger)?,
                    Min => extremum(smaller)?,
                    Fmax => extremum(larger_number)?,
                    Fmin => extremum(smaller_number)?,
                    Mean => sum(lane) / count,
                    Var | Std => {
                        let mean = sum(lane) / count;
                        let squares = lane.iter().fold(zero, |s, &x| s + (x - mean) * (x - mean));
                        let free = f128::from_f64(lane.len() as f64 - opts.ddof);
                        let var = squares / if free > zero { free } else { zero };
                        if what == Std { var.sqrt() } else { var }
                    }
                    _ => return Err(crate::element::no_reduction(a, what).unwrap_err()),
                })
            };
            let found = lanes.iter().map(each).collect::<Result<Vec<_>>>()?;
            Array::from_vec(found, &out_shape)?
        }
    };
    match opts.out() {
        Some(out) => {
            if out.shape() != result.shape() {
                return Err(Error::Value(format!(
                    "output parameter has the wrong shape: {:?}, expected {:?}",
                    out.shape(),
                    result.shape()
                )));
            }
            crate::manip::copyto(ArrayMut::alias(out), &result, Casting::Unsafe, None)?;
            Ok(out.clone())
        }
        None => Ok(result),
    }
}

/// `numpy.cumsum` of a float128 array.
pub(crate) fn cumulate(a: &Array, axis: Option<isize>, opts: ReduceOptions<'_>) -> Result<Array> {
    if let Some(d) = opts.dtype.filter(|&d| d != DType::F128) {
        return crate::reduce::cumsum(&cast(a, d)?, axis, Some(d), opts.out().map(ArrayMut::alias));
    }
    let flat;
    let (a, axis) = match axis {
        Some(axis) => (a, resolve_axis(axis, a.ndim())?),
        None => {
            flat = a.ravel(Order::C)?;
            (&flat, 0)
        }
    };
    let shape = a.shape();
    let stride: usize = shape[axis + 1..].iter().product();
    let mut v = values(a)?;
    for i in stride..v.len() {
        if !(i / stride).is_multiple_of(shape[axis]) {
            v[i] = v[i - stride] + v[i];
        }
    }
    let result = Array::from_vec(v, shape)?;
    match opts.out() {
        Some(out) => {
            crate::manip::copyto(ArrayMut::alias(out), &result, Casting::Unsafe, None)?;
            Ok(out.clone())
        }
        None => Ok(result),
    }
}

/// A number that orders as the element does: `-0` with `0`, and every NaN together at the end.
fn key(x: f128) -> u128 {
    let (bits, sign) = (x.to_bits(), 1 << 127);
    if x.is_nan() {
        u128::MAX
    } else if x.is_zero() {
        sign
    } else if x.is_sign_negative() {
        !bits
    } else {
        bits | sign
    }
}

/// For each of `arrays`, all float128, the places of its elements among the distinct values of
/// all of them.
// ponytail: `unique(equal_nan=False)` merges NaNs like the default does.
pub(crate) fn ranks(arrays: &[&Array]) -> Result<Vec<Array>> {
    let keys = arrays
        .iter()
        .map(|a| Ok(values(a)?.into_iter().map(key).collect::<Vec<u128>>()))
        .collect::<Result<Vec<_>>>()?;
    let mut all: Vec<u128> = keys.concat();
    all.sort_unstable();
    all.dedup();
    keys.iter()
        .zip(arrays)
        .map(|(k, a)| {
            let rank = k.iter().map(|x| all.partition_point(|y| y < x) as u64);
            Array::from_vec(rank.collect(), a.shape())
        })
        .collect()
}

/// The elements as `array2string` writes them, padded to one width.
// ponytail: no `precision=` and no alignment of the points; NumPy's float options later.
pub(crate) fn words(a: &Array, _o: &PrintOptions) -> Result<Vec<String>> {
    let v: Vec<String> = values(a)?.into_iter().map(text).collect();
    let width = v.iter().map(String::len).max().unwrap_or(0);
    Ok(v.into_iter().map(|w| format!("{w:>width$}")).collect())
}

/// `s` as a 0-d float128 array.
pub(crate) fn scalar_array(s: Scalar) -> Result<Array> {
    cast(&Array::from_scalar(s)?, DType::F128)
}
