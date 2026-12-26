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
                .map(f128::from)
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
            let near: Vec<f64> = v.iter().map(|x| x.to_f64()).collect();
            let infinite = |x: f64| match to {
                DType::F16 => crate::half::f16::from_f64(x).to_f64().is_infinite(),
                DType::F32 | DType::C64 => (x as f32).is_infinite(),
                _ => x.is_infinite(),
            };
            if v.iter()
                .zip(&near)
                .any(|(x, &y)| x.is_finite() && infinite(y))
            {
                report(FpFlags::OVER, "cast")?;
            }
            Array::from_vec(near, shape)?.astype(to)
        }
        DType::Str(_) | DType::Bytes(_) => {
            let words: Vec<String> = v.iter().map(|&x| text(x)).collect();
            Array::from_strs(&words, shape)?.astype(to)
        }
        // What no count of units is becomes NaT, without a report.
        DType::Datetime(_) | DType::Timedelta(_) => {
            let count = |x: &f128| x.to_i128().and_then(|n| i64::try_from(n).ok());
            let counts = v.iter().map(|x| count(x).unwrap_or(i64::MIN));
            Array::from_vec(counts.collect(), shape)?.view_as(to)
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
        // A width of 0 is one still to be found.
        (DType::F128, DType::Str(n) | DType::Bytes(n)) if n == 0 || n >= 48 => Casting::Safe,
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

fn heaviside(x: f128, at_zero: f128) -> f128 {
    if x.is_nan() {
        x
    } else if x.is_zero() {
        at_zero
    } else {
        f128::from(u64::from(!x.is_sign_negative()))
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
        Ufunc::Exp => Unary(f128::exp),
        Ufunc::Exp2 => Unary(f128::exp2),
        Ufunc::Expm1 => Unary(f128::exp_m1),
        Ufunc::Log => Unary(f128::ln),
        Ufunc::Log2 => Unary(f128::log2),
        Ufunc::Log10 => Unary(f128::log10),
        Ufunc::Log1p => Unary(f128::ln_1p),
        Ufunc::Sin => Unary(f128::sin),
        Ufunc::Cos => Unary(f128::cos),
        Ufunc::Tan => Unary(f128::tan),
        Ufunc::Arcsin => Unary(f128::asin),
        Ufunc::Arccos => Unary(f128::acos),
        Ufunc::Arctan => Unary(f128::atan),
        Ufunc::Sinh => Unary(f128::sinh),
        Ufunc::Cosh => Unary(f128::cosh),
        Ufunc::Tanh => Unary(f128::tanh),
        Ufunc::Arcsinh => Unary(f128::asinh),
        Ufunc::Arccosh => Unary(f128::acosh),
        Ufunc::Arctanh => Unary(f128::atanh),
        Ufunc::Cbrt => Unary(f128::cbrt),
        Ufunc::Spacing => Unary(f128::spacing),
        Ufunc::Deg2rad | Ufunc::Radians => Unary(f128::to_radians),
        Ufunc::Rad2deg | Ufunc::Degrees => Unary(f128::to_degrees),
        Ufunc::Power | Ufunc::FloatPower => Binary(f128::powf),
        Ufunc::FloorDivide => Binary(|a, b| a.div_mod(b).0),
        Ufunc::Remainder => Binary(|a, b| a.div_mod(b).1),
        Ufunc::Fmod => Binary(f128::fmod),
        Ufunc::Copysign => Binary(f128::copysign),
        Ufunc::Nextafter => Binary(f128::nextafter),
        Ufunc::Heaviside => Binary(heaviside),
        Ufunc::Hypot => Binary(f128::hypot),
        Ufunc::Arctan2 => Binary(f128::atan2),
        Ufunc::Logaddexp => Binary(f128::logaddexp),
        Ufunc::Logaddexp2 => Binary(f128::logaddexp2),
        Ufunc::LogicalNot => Test(f128::is_zero),
        Ufunc::LogicalAnd => Compare(|a, b| !a.is_zero() && !b.is_zero()),
        Ufunc::LogicalOr => Compare(|a, b| !a.is_zero() || !b.is_zero()),
        Ufunc::LogicalXor => Compare(|a, b| a.is_zero() != b.is_zero()),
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

/// Whether an exact result of `op` other than zero rounds to it.
// ponytail: subnormal results that lost bits are not reported; `quad::round` knows them.
fn vanishes(op: Ufunc, r: f128, a: f128, b: f128) -> bool {
    use Ufunc::{Divide, Exp, Exp2, FloatPower, Multiply, Power, Reciprocal, Square, TrueDivide};
    let there = |x: f128| x.is_finite() && !x.is_zero();
    r.is_zero()
        && match op {
            Multiply | Divide | TrueDivide | Power | FloatPower => there(a) && there(b),
            Exp | Exp2 | Reciprocal | Square => a.is_finite(),
            _ => false,
        }
}

/// Reports what the sums `out` of products or numbers of `from` show: infinity from finite
/// numbers, NaN from others.
pub(crate) fn report_sums(out: &[f128], from: [&[f128]; 2], name: &'static str) -> Result<()> {
    let mut flags = FpFlags::NONE;
    let every = |f: fn(f128) -> bool| from.iter().all(|v| v.iter().all(|&x| f(x)));
    if out.iter().any(|x| x.is_infinite()) && every(f128::is_finite) {
        flags.insert(FpFlags::OVER);
    }
    if out.iter().any(|x| x.is_nan()) && every(|x| !x.is_nan()) {
        flags.insert(FpFlags::INVALID);
    }
    report(flags, name)
}

/// Whether `op` has a loop of float128s that gives float128.
pub(crate) fn has_loop(op: Ufunc) -> bool {
    matches!(loop_of(op), Some(Loop::Unary(_) | Loop::Binary(_)))
}

fn is_complex(a: &Input) -> bool {
    matches!(a, Input::Complex(_))
        || crate::element::dtype_of(Some(*a)).is_some_and(DType::is_complex)
}

/// `op` on operands of which one is `float128`.
pub(crate) fn ufunc(op: Ufunc, args: &[Input], dtype: Option<DType>) -> Result<Array> {
    if dtype == Some(DType::F128) && args.iter().any(is_complex) {
        return Err(Error::Type(format!(
            "Cannot cast ufunc '{}' input from a complex dtype to dtype('float128') with casting \
             rule 'same_kind'",
            op.name().to_str().unwrap_or("ufunc")
        )));
    }
    // A narrower loop, or a complex one, that `dtype=` asks for.
    let other = dtype.filter(|d| *d != DType::F128 && (d.is_float() || d.is_complex()));
    if args.iter().any(is_complex) || other.is_some() {
        // Next to complex numbers a float128 is a complex128.
        let to = other.unwrap_or(DType::C128);
        let held = args
            .iter()
            .map(|a| match a {
                Input::Array(a) if a.dtype() == DType::F128 => cast(a, to).map(Some),
                _ => Ok(None),
            })
            .collect::<Result<Vec<_>>>()?;
        let args: Vec<Input> = args
            .iter()
            .zip(&held)
            .map(|(a, h)| h.as_ref().map_or(*a, Input::Array))
            .collect();
        let done = match dtype.filter(|&d| d != DType::F128) {
            Some(d) => crate::ufunc::call_dtype(op, &args, d, None, None, Casting::SameKind),
            None => crate::ufunc::call_inputs(op, &args, None, None, Casting::SameKind),
        };
        return match done {
            Err(Error::InvalidValue) => Err(Error::Type(format!(
                "ufunc '{}' not supported for the input types, and the inputs could not be safely \
                 coerced to any supported types according to the casting rule ''safe''",
                op.name().to_str().unwrap_or("ufunc")
            ))),
            done => Ok(done?.array),
        };
    }
    if let Some(d) = dtype.filter(|d| d.is_integer()) {
        return Err(Error::Type(format!(
            "Cannot cast ufunc '{}' input 0 from dtype('float128') to dtype('{d}') with casting \
             rule 'same_kind'",
            op.name().to_str().unwrap_or("ufunc")
        )));
    }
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
    let divides = matches!(
        op,
        Ufunc::Divide | Ufunc::TrueDivide | Ufunc::Reciprocal | Ufunc::FloorDivide
    );
    // Those that go to infinity at a point, which counts as a division by zero.
    let pole = matches!(
        op,
        Ufunc::Log | Ufunc::Log2 | Ufunc::Log10 | Ufunc::Log1p | Ufunc::Arctanh
    );
    let zero = f128::from_bits(0);
    let mut flags = FpFlags::NONE;
    let out = match run {
        Loop::Unary(f) => {
            let r = v[0].iter().map(|&x| {
                let r = f(x);
                // The divisor of `reciprocal` is its operand.
                let other = match (divides, pole) {
                    (true, _) => x,
                    (_, true) => zero,
                    _ => f128::from(1u64),
                };
                flags.insert(errors(r, x, other, divides || pole));
                if vanishes(op, r, x, x) {
                    flags.insert(FpFlags::UNDER);
                }
                r
            });
            Array::from_vec(r.collect(), &shape)
        }
        Loop::Binary(f) => {
            let r = v[0].iter().zip(&v[1]).map(|(&a, &b)| {
                let r = f(a, b);
                if vanishes(op, r, a, b) {
                    flags.insert(FpFlags::UNDER);
                }
                let raised = matches!(op, Ufunc::Power | Ufunc::FloatPower) && a.is_zero();
                let b = if raised { zero } else { b };
                flags.insert(errors(r, a, b, divides || raised));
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

fn binary(op: Ufunc, what: &'static str) -> Result<fn(f128, f128) -> f128> {
    match loop_of(op) {
        Some(Loop::Binary(f)) => Ok(f),
        // Its results are no operands of the next step.
        Some(Loop::Compare(_)) => Err(Error::UnsupportedDType {
            op: what,
            dtype: DType::F128,
        }),
        _ => Err(Error::NotYet {
            op: what,
            dtype: DType::F128,
        }),
    }
}

/// The results of `f(first element, element)` along `axis`, where `first` says whether the
/// element at a place along it starts anew.
fn scan(
    a: &Array,
    axis: usize,
    f: fn(f128, f128) -> f128,
    first: impl Fn(usize) -> bool,
) -> Result<Vec<f128>> {
    let shape = a.shape();
    let stride: usize = shape[axis + 1..].iter().product();
    let mut v = values(a)?;
    for i in stride..v.len() {
        if !first(i / stride % shape[axis]) {
            v[i] = f(v[i - stride], v[i]);
        }
    }
    Ok(v)
}

/// `op.accumulate(a, axis)`.
pub(crate) fn accumulate(op: Ufunc, a: &Array, axis: usize) -> Result<Array> {
    let f = binary(op, "accumulate")?;
    let a = cast(a, DType::F128)?;
    Array::from_vec(scan(&a, axis, f, |i| i == 0)?, a.shape())
}

/// `op.reduceat(a, at, axis)`, where `at` is within the axis.
pub(crate) fn reduceat(op: Ufunc, a: &Array, at: &[usize], axis: usize) -> Result<Array> {
    let f = binary(op, "reduceat")?;
    let a = cast(a, DType::F128)?;
    let len = a.shape()[axis];
    let mut shape = a.shape().to_vec();
    shape[axis] = at.len();
    let stride: usize = shape[axis + 1..].iter().product();
    let v = values(&a)?;
    let size: usize = shape.iter().product();
    let one = |i: usize| {
        let (lane, k, rest) = (i / (stride * at.len()), i / stride % at.len(), i % stride);
        let from = at[k];
        let to = at.get(k + 1).copied().unwrap_or(len).max(from + 1);
        let x = |j: usize| v[(lane * len + j) * stride + rest];
        (from + 1..to).fold(x(from), |r, j| f(r, x(j)))
    };
    Array::from_vec((0..size).map(one).collect(), &shape)
}

/// `op.at(a, ...)`: `b`, of as many elements as `slots`, into the places `slots` of the float128
/// array `a`, one after the other.
pub(crate) fn at(op: Ufunc, a: ArrayMut<'_>, slots: &[usize], b: Option<&Array>) -> Result<()> {
    let a = a.get();
    let mut v = values(a)?;
    match (loop_of(op), b) {
        (Some(Loop::Unary(f)), None) => slots.iter().for_each(|&i| v[i] = f(v[i])),
        (Some(Loop::Binary(f)), Some(b)) => {
            let divides = matches!(op, Ufunc::Divide | Ufunc::TrueDivide | Ufunc::FloorDivide);
            let mut flags = FpFlags::NONE;
            for (&i, y) in slots.iter().zip(values(&cast(b, DType::F128)?)?) {
                let r = f(v[i], y);
                flags.insert(errors(r, v[i], y, divides));
                v[i] = r;
            }
            report(flags, op.name().to_str().unwrap_or("float128"))?;
        }
        _ => {
            return Err(Error::NotYet {
                op: "ufunc.at",
                dtype: DType::F128,
            });
        }
    }
    let r = Array::from_vec(v, a.shape())?;
    crate::manip::copyto(ArrayMut::alias(a), &r, Casting::Unsafe, None)
}

/// `(f(x)[0], f(x)[1])` of the elements of a float128 array.
fn pairs<T: crate::dtype::Item>(
    a: &Array,
    f: impl Fn(f128) -> (f128, T),
) -> Result<(Array, Array)> {
    let (x, y) = values(a)?.into_iter().map(f).unzip();
    Ok((
        Array::from_vec(x, a.shape())?,
        Array::from_vec(y, a.shape())?,
    ))
}

/// `numpy.modf`.
pub(crate) fn modf(a: &Array) -> Result<(Array, Array)> {
    pairs(a, |x| {
        let whole = x.trunc();
        let rest = if x.is_infinite() {
            f128::from_bits(0)
        } else {
            x - whole
        };
        (rest.copysign(x), whole)
    })
}

/// `numpy.frexp`.
pub(crate) fn frexp(a: &Array) -> Result<(Array, Array)> {
    pairs(a, f128::frexp)
}

/// Two operands as float128 arrays of one shape.
fn both(args: [&Array; 2]) -> Result<[Array; 2]> {
    let shape = broadcast_many(&args.map(Array::shape))?.to_vec();
    let one = |a: &Array| cast(a, DType::F128)?.broadcast_to(&shape);
    Ok([one(args[0])?, one(args[1])?])
}

/// `numpy.divmod`.
pub(crate) fn divmod(a: &Array, b: &Array) -> Result<(Array, Array)> {
    let [a, b] = both([a, b])?;
    let mut flags = FpFlags::NONE;
    let (q, r): (Vec<_>, Vec<_>) = (values(&a)?.into_iter().zip(values(&b)?))
        .map(|(x, y)| {
            let (q, r) = x.div_mod(y);
            flags.insert(errors(q, x, y, true));
            flags.insert(errors(r, x, y, true));
            (q, r)
        })
        .unzip();
    report(flags, "divmod")?;
    let shape = a.shape();
    Ok((Array::from_vec(q, shape)?, Array::from_vec(r, shape)?))
}

/// `numpy.ldexp` of a float128 array and one of integers.
pub(crate) fn ldexp(a: &Array, n: &Array) -> Result<Array> {
    let shape = broadcast_many(&[a.shape(), n.shape()])?.to_vec();
    let n = n.astype(DType::I64)?.broadcast_to(&shape)?;
    let n = n.to_vec::<i64>().ok_or(Error::InvalidValue)?;
    let mut flags = FpFlags::NONE;
    let one = f128::from(1u64);
    let r = values(&a.broadcast_to(&shape)?)?.into_iter().zip(n);
    let r = r.map(|(x, n)| {
        let r = x.ldexp(n);
        flags.insert(errors(r, x, one, false));
        r
    });
    let out = Array::from_vec(r.collect(), &shape)?;
    report(flags, "ldexp")?;
    Ok(out)
}

/// `what` over `axes` of a float128 array.
pub(crate) fn reduce(
    a: &Array,
    what: Reduction,
    axes: Option<&[isize]>,
    opts: ReduceOptions<'_>,
) -> Result<Array> {
    let initial = match opts.initial {
        Some(s) => Some(values(&scalar_array(s)?)?[0]),
        None => None,
    };
    reduce_from(a, what, axes, opts, initial)
}

/// [`reduce`] with an `initial` that no [`Scalar`] is.
pub(crate) fn reduce_from(
    a: &Array,
    what: Reduction,
    axes: Option<&[isize]>,
    opts: ReduceOptions<'_>,
    initial: Option<f128>,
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
                    let name = if what == Argmax { "argmax" } else { "argmin" };
                    return Err(Error::Value(format!(
                        "attempt to get {name} of an empty sequence"
                    )));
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
                let extremum = |f| fold(lane, initial, f).ok_or(Error::Empty);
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
            if matches!(what, Sum | Prod | Mean) {
                for (lane, r) in lanes
                    .iter()
                    .zip(&found)
                    .filter(|(lane, _)| !lane.is_empty())
                {
                    report_sums(&[*r], [lane, &[]], "reduce")?;
                }
            }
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
    let v = scan(a, axis, |a, b| a + b, |i| i == 0)?;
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
