//! Formatting and classification helpers: `numpy.base_repr`, `binary_repr`, `format_float_positional`,
//! `format_float_scientific`, `fix`, `isfortran`, `isdtype`, `issubdtype`, and the Rust
//! building blocks behind `fromiter` and `apply_along_axis`.
#![forbid(unsafe_code)]

use crate::array::Array;
use crate::array::ArrayMut;
use crate::dtype::{Casting, DType, Item};
use crate::error::{Error, Result};
use crate::f128;
use crate::layout::{Order, contiguous_strides, resolve_axis};
use crate::manip::copyto;
use crate::print::{self, Digits, MAX_FLOAT_TEXT, Real, exact_fixed, too_long};
use crate::scalar::Scalar;
use crate::ufunc::{Arg, Ufunc, call};

const DIGITS: &[u8; 36] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ";

/// `numpy.base_repr`: `number` in `base` (2 to 36), with `padding` zeros in front.
pub fn base_repr(number: i64, base: u32, padding: usize) -> Result<String> {
    if !(2..=36).contains(&base) {
        return Err(Error::InvalidValue);
    }
    crate::memory::fits::<u8>(padding)?;
    let mut n = number.unsigned_abs();
    let mut digits = Vec::new();
    while n > 0 {
        digits.push(DIGITS[(n % u64::from(base)) as usize]);
        n /= u64::from(base);
    }
    digits.reverse();
    let mut out = String::from(if number < 0 { "-" } else { "" });
    out += &"0".repeat(padding);
    out += std::str::from_utf8(&digits).expect("ASCII digits");
    if out.is_empty() {
        out.push('0');
    }
    Ok(out)
}

/// `numpy.binary_repr`: `num` in binary; with a `width`, zero-padded, and negative numbers in
/// two's complement. A width too small for the number is an error.
pub fn binary_repr(num: i64, width: Option<usize>) -> Result<String> {
    crate::memory::fits::<u8>(width.unwrap_or(0))?;
    let fits = |len: usize| width.is_none_or(|w| w >= len);
    let out = |bits: String| {
        let w = width.unwrap_or(0).max(bits.len());
        "0".repeat(w - bits.len()) + &bits
    };
    if num >= 0 {
        let bits = format!("{num:b}");
        return if fits(bits.len()) {
            Ok(out(bits))
        } else {
            Err(Error::InvalidValue)
        };
    }
    let Some(width) = width else {
        return Ok(format!("-{:b}", num.unsigned_abs()));
    };
    let mag = i128::from(num).unsigned_abs();
    let mut poswidth = 128 - mag.leading_zeros();
    if mag == 1 << (poswidth - 1) {
        poswidth -= 1;
    }
    let bits = format!("{:b}", (1u128 << (poswidth + 1)) - mag);
    if bits.len() > width {
        return Err(Error::InvalidValue);
    }
    Ok("1".repeat(width - bits.len()) + &bits)
}

/// How trailing zeros are trimmed, NumPy's `trim` argument.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Trim {
    /// `'k'`: keep them.
    #[default]
    Keep,
    /// `'.'`: drop them, keep the point.
    Dot,
    /// `'0'`: drop them but one after the point.
    Zero,
    /// `'-'`: drop them and the point.
    Minus,
}

impl From<Trim> for print::Trim {
    fn from(t: Trim) -> Self {
        match t {
            Trim::Keep => print::Trim::Keep,
            Trim::Dot => print::Trim::Dot,
            Trim::Zero => print::Trim::Zero,
            Trim::Minus => print::Trim::DotZeros,
        }
    }
}

/// Options of [`format_float_positional`], with NumPy's defaults.
#[derive(Clone, Copy, Debug)]
pub struct FloatPos {
    pub precision: Option<usize>,
    pub unique: bool,
    /// Count `precision` in digits after the point; otherwise in significant digits.
    pub fractional: bool,
    pub trim: Trim,
    pub sign: bool,
    pub pad_left: Option<usize>,
    pub pad_right: Option<usize>,
    pub min_digits: Option<usize>,
}

impl Default for FloatPos {
    fn default() -> Self {
        FloatPos {
            precision: None,
            unique: true,
            fractional: true,
            trim: Trim::Keep,
            sign: false,
            pad_left: None,
            pad_right: None,
            min_digits: None,
        }
    }
}

/// Options of [`format_float_scientific`], with NumPy's defaults.
#[derive(Clone, Copy, Debug)]
pub struct FloatSci {
    pub precision: Option<usize>,
    pub unique: bool,
    pub trim: Trim,
    pub sign: bool,
    pub pad_left: Option<usize>,
    pub exp_digits: Option<usize>,
    pub min_digits: Option<usize>,
}

impl Default for FloatSci {
    fn default() -> Self {
        FloatSci {
            precision: None,
            unique: true,
            trim: Trim::Keep,
            sign: false,
            pad_left: None,
            exp_digits: None,
            min_digits: None,
        }
    }
}

/// `nan`, `inf`, `-inf` as NumPy's Dragon4 writes them: only infinities take a `+`, and
/// neither is padded. `None` if finite.
fn special(v: f64, sign: bool) -> Option<String> {
    match () {
        _ if v.is_finite() => None,
        _ if v.is_nan() => Some("nan".into()),
        _ if v < 0.0 => Some("-inf".into()),
        _ => Some(if sign { "+inf" } else { "inf" }.into()),
    }
}

fn positional<F: Real>(x: F, o: &FloatPos) -> Result<String> {
    let (left, right) = (o.pad_left.unwrap_or(0), o.pad_right.unwrap_or(0));
    if let Some(s) = special(x.into(), o.sign) {
        return Ok(s);
    }
    // NumPy's buffer holds no more.
    let asked = o.precision.filter(|_| !o.unique).unwrap_or(0);
    if asked.max(left).max(right) >= MAX_FLOAT_TEXT {
        return Err(too_long());
    }
    let min = o.min_digits.unwrap_or(0);
    let v: f64 = x.into();
    // A non-zero value that rounds to zero keeps all its zero digits, as in NumPy.
    let to_zero = o
        .precision
        .is_some_and(|p| v != 0.0 && exact_fixed(v, p).parse::<f64>() == Ok(0.0));
    let digits = if o.fractional {
        Digits::new(x, false, o.precision, min, o.unique && !to_zero)
    } else {
        let sig = |p: usize| p.saturating_sub(1);
        Digits::new(x, true, o.precision.map(sig), sig(min), o.unique).positional()
    };
    let mut text = digits.render(o.trim.into(), o.sign, left, right, 0);
    text.truncate(MAX_FLOAT_TEXT + 1);
    Ok(text)
}

fn scientific<F: Real>(x: F, o: &FloatSci) -> Result<String> {
    let left = o.pad_left.unwrap_or(0);
    if let Some(s) = special(x.into(), o.sign) {
        return Ok(s);
    }
    let digits = Digits::new(x, true, o.precision, o.min_digits.unwrap_or(0), o.unique);
    let mut text = digits.render(o.trim.into(), o.sign, left, 0, o.exp_digits.unwrap_or(0));
    text.truncate(MAX_FLOAT_TEXT + 1);
    Ok(text)
}

/// Checks NumPy's argument rules and dispatches on the float type of `x`.
fn float_arg(
    x: Scalar,
    unique: bool,
    precision: Option<usize>,
    min_digits: Option<usize>,
) -> Result<()> {
    if !unique && precision.is_none() {
        return Err(Error::InvalidValue);
    }
    if min_digits.zip(precision).is_some_and(|(m, p)| m > p) {
        return Err(Error::InvalidValue);
    }
    match x {
        Scalar::F16(_) | Scalar::F32(_) | Scalar::F64(_) => Ok(()),
        other => Err(Error::IncompatibleDType {
            expected: DType::F64,
            got: other.dtype(),
        }),
    }
}

/// `numpy.format_float_positional` of a `float16`, `float32` or `float64` scalar, by Dragon4.
pub fn format_float_positional(x: Scalar, o: &FloatPos) -> Result<String> {
    float_arg(x, o.unique, o.precision, o.min_digits)?;
    match x {
        Scalar::F16(v) => positional(v, o),
        Scalar::F32(v) => positional(v, o),
        Scalar::F64(v) => positional(v, o),
        _ => unreachable!("checked"),
    }
}

/// `numpy.format_float_positional` (or, with `scientific`, `format_float_scientific`) of a
/// `float128`: its shortest digits.
// ponytail: no rounding to fewer digits; needs the exact digits of an f128, `Digits::new` has the rule.
pub fn format_float128(
    x: f128,
    scientific: bool,
    o: &FloatPos,
    exp_digits: usize,
) -> Result<String> {
    if let Some(s) = special(x.to_f64(), o.sign).filter(|_| !x.is_finite()) {
        return Ok(s);
    }
    let digits = Digits::parse(&match (scientific, x.is_zero()) {
        (true, false) => format!("{x:e}"),
        (true, true) => format!("{x}e0"),
        (false, _) => x.to_string(),
    });
    let longest = o.precision.unwrap_or(usize::MAX);
    if !o.unique || digits.frac_len() > longest || o.min_digits.unwrap_or(0) > digits.frac_len() {
        return Err(Error::NotYet {
            op: "rounding text",
            dtype: DType::F128,
        });
    }
    let (left, right) = (o.pad_left.unwrap_or(0), o.pad_right.unwrap_or(0));
    let mut text = digits.render(o.trim.into(), o.sign, left, right, exp_digits);
    text.truncate(MAX_FLOAT_TEXT + 1);
    Ok(text)
}

/// `numpy.format_float_scientific` of a `float16`, `float32` or `float64` scalar, by Dragon4.
pub fn format_float_scientific(x: Scalar, o: &FloatSci) -> Result<String> {
    float_arg(x, o.unique, o.precision, o.min_digits)?;
    match x {
        Scalar::F16(v) => scientific(v, o),
        Scalar::F32(v) => scientific(v, o),
        Scalar::F64(v) => scientific(v, o),
        _ => unreachable!("checked"),
    }
}

/// `numpy.fix`: rounds toward zero, into `out` if given.
pub fn fix(x: &Array, out: Option<ArrayMut<'_>>) -> Result<Array> {
    let out = out.map(ArrayMut::get);
    Ok(call(Ufunc::Trunc, &[Arg::Array(x)], out.map(ArrayMut::alias))?.array)
}

/// `numpy.isfortran`: Fortran-contiguous and not also C-contiguous.
pub fn isfortran(a: &Array) -> bool {
    a.is_f_contiguous() && !a.is_c_contiguous()
}

/// A kind of dtype, for [`isdtype`] and [`issubdtype`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Bool,
    SignedInteger,
    UnsignedInteger,
    /// Signed or unsigned integers.
    Integral,
    RealFloating,
    ComplexFloating,
    /// Integers, floats and complex numbers; not booleans.
    Numeric,
    Exact(DType),
}

fn is(dtype: DType, kind: Kind) -> bool {
    let k = dtype.kind_char();
    match kind {
        Kind::Bool => k == 'b',
        Kind::SignedInteger => k == 'i',
        Kind::UnsignedInteger => k == 'u',
        Kind::Integral => matches!(k, 'i' | 'u'),
        Kind::RealFloating => k == 'f',
        Kind::ComplexFloating => k == 'c',
        Kind::Numeric => matches!(k, 'i' | 'u' | 'f' | 'c'),
        // Every `StringDType` is one kind, whatever its `na_object`.
        Kind::Exact(d) => d == dtype || (d.is_vstring() && dtype.is_vstring()),
    }
}

/// `numpy.isdtype`: whether `dtype` is of any of the `kinds`.
pub fn isdtype(dtype: DType, kinds: &[Kind]) -> bool {
    kinds.iter().any(|&k| is(dtype, k))
}

/// `numpy.issubdtype`: whether `dtype` falls under `kind` in NumPy's type hierarchy.
pub fn issubdtype(dtype: DType, kind: Kind) -> bool {
    is(dtype, kind)
}

/// The collector behind `numpy.fromiter`: a 1-d array of the items, exactly `count` of them if
/// given (fewer is an error).
pub fn from_iter<T: Item>(
    items: impl IntoIterator<Item = T>,
    count: Option<usize>,
) -> Result<Array> {
    let v: Vec<T> = match count {
        Some(n) => {
            let v: Vec<T> = items.into_iter().take(n).collect();
            if v.len() < n {
                return Err(Error::LengthMismatch {
                    data: v.len(),
                    shape: n,
                });
            }
            v
        }
        None => items.into_iter().collect(),
    };
    let n = v.len();
    Array::from_vec(v, &[n])
}

/// The loop behind `numpy.apply_along_axis`: `f` on every 1-d lane of `a` along `axis`, the
/// results (all of one shape) put where the lane was. The first result fixes the dtype.
pub fn apply_along_axis(
    a: &Array,
    axis: isize,
    mut f: impl FnMut(&Array) -> Result<Array>,
) -> Result<Array> {
    let nd = a.ndim();
    let axis = resolve_axis(axis, nd)?;
    let mut perm: Vec<usize> = (0..nd).filter(|&k| k != axis).collect();
    perm.push(axis);
    let moved = a.permute(&perm)?;
    let outer = &moved.shape()[..nd - 1];
    let (lane_len, lane_stride) = (moved.shape()[nd - 1], moved.strides()[nd - 1]);
    let count: usize = outer.iter().product();
    if count == 0 {
        return Err(Error::Empty);
    }
    let mut index = vec![0usize; outer.len()];
    let mut out: Option<Array> = None;
    for i in 0..count {
        let delta: isize = index
            .iter()
            .zip(moved.strides())
            .map(|(&k, &s)| k as isize * s)
            .sum();
        let lane = moved.view(delta, &[lane_len], &[lane_stride])?;
        let r = f(&lane)?;
        if out.is_none() {
            let shape: Vec<usize> = outer.iter().chain(r.shape()).copied().collect();
            out = Some(Array::zeros(r.dtype(), &shape, Order::C)?);
        }
        let out = out.as_ref().expect("allocated above");
        let r_shape = &out.shape()[outer.len()..];
        if r.shape() != r_shape {
            return Err(Error::ShapeMismatch);
        }
        let size = out.itemsize();
        let strides = contiguous_strides(r_shape, size, Order::C)?;
        let dst = out.view((i * r.len() * size) as isize, r_shape, &strides)?;
        copyto(ArrayMut::alias(&dst), &r, Casting::Unsafe, None)?;
        for k in (0..index.len()).rev() {
            index[k] += 1;
            if index[k] < outer[k] {
                break;
            }
            index[k] = 0;
        }
    }
    let out = out.expect("at least one lane");
    let r_nd = out.ndim() - outer.len();
    let back: Vec<usize> = (0..axis)
        .chain(outer.len()..outer.len() + r_nd)
        .chain(axis..outer.len())
        .collect();
    out.permute(&back)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classification() {
        assert!(isdtype(DType::U8, &[Kind::Integral]));
        assert!(!issubdtype(DType::Bool, Kind::Numeric));
        assert!(isdtype(DType::C64, &[Kind::Bool, Kind::ComplexFloating]));
        let f = Array::zeros(DType::F64, &[2, 3], Order::F).unwrap();
        assert!(isfortran(&f) && !isfortran(&f.t()));
    }

    #[test]
    fn fix_rounds_toward_zero() {
        let a = Array::from_vec(vec![-2.5f64, 2.5, -0.1], &[3]).unwrap();
        assert_eq!(
            fix(&a, None).unwrap().to_vec::<f64>().unwrap(),
            vec![-2.0, 2.0, -0.0]
        );
    }

    #[test]
    fn iterators_and_lanes() {
        assert_eq!(
            from_iter(0..5i64, Some(3))
                .unwrap()
                .to_vec::<i64>()
                .unwrap(),
            vec![0, 1, 2]
        );
        assert!(from_iter(0..2i64, Some(3)).is_err());
        let a = Array::from_vec((0..6).map(f64::from).collect(), &[2, 3]).unwrap();
        // Each column, reversed and doubled into a pair: (3,) lanes of length 2 → (2, 3).
        let r = apply_along_axis(&a, 0, |lane| {
            let v = lane.to_vec::<f64>().unwrap();
            Array::from_vec(vec![v[1] * 2.0, v[0] * 2.0], &[2])
        })
        .unwrap();
        assert_eq!(r.shape(), &[2, 3]);
        assert_eq!(
            r.copy(Order::C).to_vec::<f64>().unwrap(),
            vec![6.0, 8.0, 10.0, 0.0, 2.0, 4.0]
        );
        let sums = apply_along_axis(&a, 1, |lane| {
            let s: f64 = lane.to_vec::<f64>().unwrap().iter().sum();
            Array::from_vec(vec![s], &[])
        })
        .unwrap();
        assert_eq!(sums.to_vec::<f64>().unwrap(), vec![3.0, 12.0]);
    }
}
