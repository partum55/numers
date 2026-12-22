//! What NumPy warns about beyond the ufunc loops: casts that lose a value, `casting="same_value"`
//! and integer scalar arithmetic that wraps around.

use crate::array::Array;
use crate::dtype::DType;
use crate::err_state::{FpFlags, report};
use crate::error::{Error, Result};
use crate::half::f16;
use crate::kernels::complex::Complex;
use crate::scalar::Scalar;
use crate::ufunc::Ufunc;

/// Whether a cast from `from` to `to` drops imaginary parts (NumPy's `ComplexWarning`).
pub fn discards_imaginary(from: DType, to: DType) -> bool {
    from.is_complex() && to.is_numeric() && !to.is_complex() && to != DType::Bool
}

/// Bits of the float parts of `d`, 0 for other dtypes.
fn float_bits(d: DType) -> u32 {
    match d {
        DType::F16 => 16,
        DType::F32 | DType::C64 => 32,
        DType::F64 | DType::C128 => 64,
        _ => 0,
    }
}

/// What casting a value can lose, by the dtypes alone.
#[derive(Clone, Copy)]
enum Narrowing {
    /// A float into an integer: valid only inside `[low, high)` or `(low, high)`.
    ToInt(f64, f64),
    /// Into a float that overflows from `over` and is subnormal below `tiny`.
    ToFloat { over: f64, tiny: f64, bits: u32 },
}

fn narrowing(from: DType, to: DType) -> Option<Narrowing> {
    let (from_bits, to_bits) = (float_bits(from), float_bits(to));
    // NumPy on x86 converts through `int32` or `int64`, so that is where "invalid" starts.
    const I32: f64 = 2_147_483_648.0;
    const I64: f64 = 9_223_372_036_854_775_808.0;
    if from_bits != 0 {
        match to {
            DType::I8 | DType::U8 | DType::I16 | DType::U16 | DType::I32 => {
                return Some(Narrowing::ToInt(-I32 - 1.0, I32));
            }
            DType::U32 | DType::I64 => return Some(Narrowing::ToInt(-I64 * 1.000_000_1, I64)),
            DType::U64 => return Some(Narrowing::ToInt(-I64 * 1.000_000_1, 2.0 * I64)),
            _ => {}
        }
    }
    let wider = from_bits > to_bits || (from.is_integer() && to_bits == 16);
    match to_bits {
        // Halfway between the largest value and the next power of two.
        16 if wider => Some(Narrowing::ToFloat {
            over: 65_520.0,
            tiny: 6.103_515_625e-5,
            bits: 16,
        }),
        32 if wider => Some(Narrowing::ToFloat {
            over: f64::from(f32::MAX) + 2f64.powi(103),
            tiny: f64::from(f32::MIN_POSITIVE),
            bits: 32,
        }),
        _ => None,
    }
}

impl Narrowing {
    /// The flags of one real part, as bits; without branches, so that a scan vectorizes.
    #[inline(always)]
    fn flags(self, x: f64) -> u8 {
        match self {
            Narrowing::ToInt(low, high) => {
                u8::from(!((x > low) & (x < high))) * FpFlags::INVALID.bits()
            }
            Narrowing::ToFloat { over, tiny, bits } => {
                let m = x.abs();
                let mut f = u8::from((m >= over) & (m < f64::INFINITY)) * FpFlags::OVER.bits();
                if (m < tiny) & (x != 0.0) {
                    let back = match bits {
                        16 => f16::from_f64(x).to_f64(),
                        _ => f64::from(x as f32),
                    };
                    f |= u8::from(back != x) * FpFlags::UNDER.bits();
                }
                f
            }
        }
    }
}

macro_rules! scan {
    ($a:expr, $t:ty, $f:expr) => {{
        let f = $f;
        let mut bits = 0u8;
        match $a.as_slice::<$t>() {
            Some(s) => bits = s.iter().fold(0, |b, &x| b | f(x)),
            None => $a.for_each_strided::<$t>(|x| bits |= f(x))?,
        }
        bits
    }};
}

/// The floating-point errors that casting the elements of `src` to `to` raises: overflow and
/// underflow into a narrower float, "invalid" from NaN, infinity or a value too large into an
/// integer. Without reading `src` when the dtypes lose nothing.
pub fn cast_flags(src: &Array, to: DType) -> Result<FpFlags> {
    let Some(n) = narrowing(src.dtype(), to) else {
        return Ok(FpFlags::NONE);
    };
    // Only a complex target takes the imaginary part along.
    let both = to.is_complex();
    let bits = match src.dtype() {
        DType::F64 => scan!(src, f64, |x| n.flags(x)),
        DType::F32 => scan!(src, f32, |x| n.flags(f64::from(x))),
        DType::F16 => scan!(src, f16, |x: f16| n.flags(x.to_f64())),
        DType::C128 => scan!(src, Complex<f64>, |z: Complex<f64>| {
            n.flags(z.re) | if both { n.flags(z.im) } else { 0 }
        }),
        DType::C64 => scan!(src, Complex<f32>, |z: Complex<f32>| {
            n.flags(f64::from(z.re)) | if both { n.flags(f64::from(z.im)) } else { 0 }
        }),
        DType::U16 => scan!(src, u16, |x| n.flags(f64::from(x))),
        DType::I32 => scan!(src, i32, |x| n.flags(f64::from(x))),
        DType::U32 => scan!(src, u32, |x| n.flags(f64::from(x))),
        DType::I64 => scan!(src, i64, |x| n.flags(x as f64)),
        DType::U64 => scan!(src, u64, |x| n.flags(x as f64)),
        _ => 0,
    };
    Ok(FpFlags::from_bits(bits))
}

/// [`cast_flags`] of one value.
pub fn cast_scalar_flags(s: Scalar, to: DType) -> FpFlags {
    let Some(n) = narrowing(s.dtype(), to) else {
        return FpFlags::NONE;
    };
    let (re, im) = match s.to_c128() {
        Some(z) => (z.re, z.im),
        None => (s.to_i64().map_or(0.0, |v| v as f64), 0.0),
    };
    let mut bits = n.flags(re);
    if to.is_complex() {
        bits |= n.flags(im);
    }
    FpFlags::from_bits(bits)
}

/// A number without rounding, to compare the values on the two sides of a cast.
#[derive(Clone, Copy)]
enum Exact {
    Int(i128),
    Float(f64),
}

impl Exact {
    fn parts(s: Scalar) -> (Exact, f64) {
        if let Scalar::U64(v) = s {
            return (Exact::Int(v.into()), 0.0);
        }
        match s.to_i64() {
            Some(v) if !s.dtype().is_float() && !s.dtype().is_complex() => {
                (Exact::Int(v.into()), 0.0)
            }
            _ => {
                let z = s.to_c128().expect("a number");
                (Exact::Float(z.re), z.im)
            }
        }
    }

    fn same(self, other: Exact) -> bool {
        match (self, other) {
            (Exact::Int(a), Exact::Int(b)) => a == b,
            (Exact::Float(a), Exact::Float(b)) => a == b || a.is_nan() && b.is_nan(),
            (Exact::Int(i), Exact::Float(f)) | (Exact::Float(f), Exact::Int(i)) => {
                f.fract() == 0.0 && f.abs() < 1e38 && f as i128 == i
            }
        }
    }
}

/// The C name of a number's dtype, as NumPy's `same_value` errors have it.
fn c_name(d: DType) -> &'static str {
    match d {
        DType::Bool => "bool",
        DType::I8 => "byte",
        DType::U8 => "ubyte",
        DType::I16 => "short",
        DType::U16 => "ushort",
        DType::I32 => "int",
        DType::U32 => "uint",
        DType::I64 => "long",
        DType::U64 => "ulong",
        DType::F16 => "half",
        DType::F32 => "float",
        DType::F64 => "double",
        DType::C64 => "cfloat",
        _ => "cdouble",
    }
}

/// `casting="same_value"`: an error unless every element of `cast`, `src` after its cast, is the
/// number it was. Anything is allowed into `bool`, as in NumPy.
pub fn check_same_value(src: &Array, cast: &Array) -> Result<()> {
    let (from, to) = (src.dtype(), cast.dtype());
    if from == to || to == DType::Bool {
        return Ok(());
    }
    let error = |why: &str| {
        Error::Value(format!(
            "could not cast 'same_value' {} to {}{why}",
            c_name(from),
            c_name(to)
        ))
    };
    // ponytail: all values of `src` are held at once; walk the two arrays together if it matters.
    let mut values = Vec::with_capacity(src.len());
    src.for_each_scalar(|_, s| values.push(Exact::parts(s)))?;
    let mut values = values.into_iter();
    let (mut changed, mut imaginary) = (false, false);
    cast.for_each_scalar(|_, s| {
        let (re, im) = Exact::parts(s);
        let (was, was_im) = values.next().expect("arrays of one shape");
        changed |= !was.same(re);
        if to.is_complex() {
            changed |= !Exact::Float(was_im).same(Exact::Float(im));
        } else {
            imaginary |= was_im != 0.0;
        }
    })?;
    match (imaginary, changed) {
        (true, _) => Err(error(": imag is not 0")),
        (_, true) => Err(error("")),
        _ => Ok(()),
    }
}

/// Reports overflow and invalid values of a matrix product of `a` and `b` with the result `out`.
/// Its loops show them only in what they gave, so the operands are read if `out` is not finite.
pub(crate) fn report_product(out: &Array, a: &Array, b: &Array, name: &str) -> Result<()> {
    // Bit 0 for a value that is not finite, bit 1 for a NaN.
    let of = |x: f64| u8::from(!x.is_finite()) | u8::from(x.is_nan()) << 1;
    let both = |z: (f64, f64)| of(z.0) | of(z.1);
    let odd = |x: &Array| -> Result<u8> {
        Ok(match x.dtype() {
            DType::F64 => scan!(x, f64, of),
            DType::F32 => scan!(x, f32, |v| of(f64::from(v))),
            DType::F16 => scan!(x, f16, |v: f16| of(v.to_f64())),
            DType::C128 => scan!(x, Complex<f64>, |z: Complex<f64>| both((z.re, z.im))),
            DType::C64 => scan!(x, Complex<f32>, |z: Complex<f32>| {
                both((f64::from(z.re), f64::from(z.im)))
            }),
            _ => 0,
        })
    };
    let got = odd(out)?;
    if got == 0 {
        return Ok(());
    }
    let given = odd(a)? | odd(b)?;
    if got & 2 != 0 && given & 2 == 0 {
        report(FpFlags::INVALID, name)
    } else if given == 0 {
        report(FpFlags::OVER, name)
    } else {
        Ok(())
    }
}

/// NumPy's `DeprecationWarning` for a timedelta without a unit.
pub const GENERIC_TIMEDELTA: &str = "The 'generic' unit for NumPy timedelta is deprecated, and \
    will raise an error in the future. This includes implicit conversion of bare integers (e.g. \
    `+ 1`). Please use a specific unit instead.";

/// Whether `op` of a time and a bare integer takes the integer as a timedelta without a unit,
/// which NumPy deprecates.
pub fn takes_integer_as_time(op: Ufunc) -> bool {
    matches!(op, Ufunc::Add | Ufunc::Subtract) || op.compares()
}

/// Whether the integer operator `op` of the scalars `a` and `b` (`a` alone for `negative` and
/// `absolute`) wraps around in `dtype`. NumPy warns about this for scalars only.
pub fn scalar_overflows(op: Ufunc, a: i128, b: i128, dtype: DType) -> bool {
    let exact = match op {
        Ufunc::Add => a.checked_add(b),
        Ufunc::Subtract => a.checked_sub(b),
        Ufunc::Multiply => a.checked_mul(b),
        Ufunc::Negative => a.checked_neg(),
        Ufunc::Absolute => a.checked_abs(),
        _ => return false,
    };
    !exact.is_some_and(|v| dtype.holds_int(v))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn casts_that_lose_a_value() {
        let a = Array::from_vec(vec![1.0_f64, 1e300, f64::INFINITY], &[3]).unwrap();
        assert_eq!(cast_flags(&a, DType::F32).unwrap(), FpFlags::OVER);
        assert_eq!(cast_flags(&a, DType::I8).unwrap(), FpFlags::INVALID);
        assert_eq!(cast_flags(&a, DType::F64).unwrap(), FpFlags::NONE);
        assert_eq!(
            cast_scalar_flags(Scalar::I64(70_000), DType::F16),
            FpFlags::OVER
        );
    }

    #[test]
    fn same_value_is_exact() {
        let big = Array::from_vec(vec![(1_i64 << 53) + 1], &[1]).unwrap();
        assert!(check_same_value(&big, &big.astype(DType::F64).unwrap()).is_err());
        let one = Array::from_vec(vec![1.0_f64], &[1]).unwrap();
        assert!(check_same_value(&one, &one.astype(DType::I8).unwrap()).is_ok());
    }
}
