//! What NumPy warns about beyond the ufunc loops: casts that lose a value, `casting="same_value"`
//! and integer scalar arithmetic that wraps around.

use std::cell::Cell;

use crate::array::Array;
use crate::dtype::DType;
use crate::err_state::{ErrAction, ErrState, FpFlags, get_err, report, with_errstate};
use crate::error::{Error, Result};
use crate::half::f16;
use crate::index::{IndexItem, IndexOutput};
use crate::kernels::complex::Complex;
use crate::scalar::Scalar;
use crate::ufunc::Ufunc;

/// Whether a cast from `from` to `to` drops imaginary parts (NumPy's `ComplexWarning`).
pub fn discards_imaginary(from: DType, to: DType) -> bool {
    let real = to.is_numeric() && !to.is_complex() && to != DType::Bool;
    from.is_complex() && (real || to.native() == DType::F128)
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
pub(crate) enum Narrowing {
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
    /// The flags of one real part, as bits; without branches, so that a loop vectorizes.
    #[inline(always)]
    pub(crate) fn flags(self, x: f64) -> u8 {
        match self {
            Narrowing::ToInt(low, high) => {
                u8::from(!((x > low) & (x < high))) * FpFlags::INVALID.bits()
            }
            Narrowing::ToFloat { over, tiny, bits } => {
                let m = x.abs();
                let small = (m < tiny) & (x != 0.0);
                // float16 has no hardware conversion: only tiny values pay for it.
                let under = match bits {
                    16 => small && f16::from_f64(x).to_f64() != x,
                    _ => small & (f64::from(x as f32) != x),
                };
                (u8::from((m >= over) & (m < f64::INFINITY)) * FpFlags::OVER.bits())
                    | (u8::from(under) * FpFlags::UNDER.bits())
            }
        }
    }
}

thread_local! {
    /// The name under which the casts made now report what they lose; `None`: they do not.
    static CASTS: Cell<Option<&'static str>> = const { Cell::new(None) };
}

fn with_casts<T>(name: Option<&'static str>, f: impl FnOnce() -> T) -> T {
    struct Guard(Option<&'static str>);
    impl Drop for Guard {
        fn drop(&mut self) {
            CASTS.set(self.0);
        }
    }
    let _guard = Guard(CASTS.replace(name));
    f()
}

/// Runs `f` so that every cast of numbers it makes reports the values that do not fit as errors
/// of `name` (`"cast"` for a cast of its own, as NumPy words it). Casts report nothing otherwise.
pub fn reporting_casts<T>(name: &'static str, f: impl FnOnce() -> T) -> T {
    with_casts(Some(name), f)
}

/// Whether some floating-point error is not ignored.
fn tracking() -> bool {
    get_err() != ErrState::all(ErrAction::Ignore)
}

/// What a cast from `from` to `to` made now has to check, and under which name: `None` if it can
/// lose nothing or nobody asks.
pub(crate) fn watched_cast(from: DType, to: DType) -> Option<(Narrowing, &'static str)> {
    let name = CASTS.get()?;
    let narrowing = narrowing(from, to)?;
    tracking().then_some((narrowing, name))
}

/// For a cast of `src` of which only the elements where `mask` is true are used: reports what
/// those lose, and returns what `cast` makes without reporting.
pub(crate) fn masked_cast<T>(
    src: &Array,
    mask: &Array,
    to: DType,
    cast: impl FnOnce() -> Result<T>,
) -> Result<T> {
    let Some((_, name)) = watched_cast(src.dtype(), to) else {
        return cast();
    };
    let out = with_casts(None, cast)?;
    // The scan of everything is cheaper than the gather, and most often finds nothing.
    if !cast_flags(src, to)?.is_empty() {
        let (src, mask) = (src.broadcast_to(mask.shape())?, mask.clone());
        if let IndexOutput::Array(used) = src.get(&[IndexItem::BoolMask(mask)])? {
            report(cast_flags(&used, to)?, name)?;
        }
    }
    Ok(out)
}

/// Runs `f`, a float computation, and reports as `name` the overflow and invalid values it met,
/// which the processor keeps. Its comparisons with NaN must be quiet ones.
pub(crate) fn reporting_arithmetic<T>(name: &str, f: impl FnOnce() -> Result<T>) -> Result<T> {
    if !tracking() {
        return f();
    }
    let (out, flags) = crate::kernels::par::errors_of(f);
    let out = out?;
    report(flags, name)?;
    Ok(out)
}

/// Runs `f` without floating-point errors, for the functions of NumPy that never report any.
pub(crate) fn silently<T>(f: impl FnOnce() -> T) -> T {
    with_errstate(ErrState::all(ErrAction::Ignore), f)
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
        DType::F128 => "longdouble",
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
    if from == DType::F128 || to == DType::F128 {
        // Every other number is a float128, but for the imaginary part of a complex one.
        let as_quad = |a: &Array| crate::float128::values(&a.astype(DType::F128)?);
        let (was, is) = (as_quad(src)?, as_quad(cast)?);
        let same = |(x, y): (&crate::f128, &crate::f128)| x == y || x.is_nan() && y.is_nan();
        if from.is_complex() {
            let mut imaginary = false;
            src.for_each_scalar(|_, s| imaginary |= s.to_c128().is_some_and(|z| z.im != 0.0))?;
            if imaginary {
                return Err(error(": imag is not 0"));
            }
        }
        return match was.iter().zip(&is).all(same) {
            true => Ok(()),
            false => Err(error("")),
        };
    }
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

/// NumPy's `DeprecationWarning` for a timedelta without a unit.
pub const GENERIC_TIMEDELTA: &str = "The 'generic' unit for NumPy timedelta is deprecated, and \
    will raise an error in the future. This includes implicit conversion of bare integers (e.g. \
    `+ 1`). Please use a specific unit instead.";

/// The same warning for an array or a scalar of integers with a dtype.
pub const GENERIC_INTEGERS: &str = "The 'generic' unit for NumPy timedelta is deprecated, and will \
    raise an error in the future. Please convert the integer with an explicit unit.";

/// Whether `op` of a time and a bare integer takes the integer as a timedelta without a unit,
/// which NumPy deprecates.
pub fn takes_integer_as_time(op: Ufunc) -> bool {
    use Ufunc::*;
    matches!(op, Add | Subtract | Maximum | Minimum | Fmax | Fmin) || op.compares()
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
