//! `numpy.emath`: functions that give complex results outside their real domain.

#![forbid(unsafe_code)]

use crate::ufunc::{Arg, Ufunc, call as ufunc};
use crate::{Array, Complex, DType, Error, Result};

/// Whether any real element of `a` is one that `f` holds for; NaN never is.
fn any(a: &Array, f: impl Fn(f64) -> bool) -> Result<bool> {
    let mut found = false;
    macro_rules! scan {
        ($($d:ident $t:ty),*) => {
            match a.dtype() {
                $(DType::$d => a.for_each_strided::<$t>(|v| found |= f(v as f64))?,)*
                DType::F16 => a.for_each_strided::<crate::f16>(|v| found |= f(f64::from(v)))?,
                DType::C64 => a.for_each_strided::<Complex<f32>>(|v| {
                    found |= v.im == 0.0 && f(v.re.into());
                })?,
                DType::C128 => a.for_each_strided::<Complex<f64>>(|v| {
                    found |= v.im == 0.0 && f(v.re);
                })?,
                DType::Bool | DType::U8 | DType::U16 | DType::U32 | DType::U64 => {
                    a.for_each_scalar(|_, v| found |= v.to_f64().is_some_and(&f))?;
                }
                DType::F128 => {
                    a.for_each_strided::<crate::f128>(|v| found |= f(v.to_f64()))?;
                }
                dtype => return Err(Error::UnsupportedDType { op: "emath", dtype }),
            }
        };
    }
    scan!(I8 i8, I16 i16, I32 i32, I64 i64, F32 f32, F64 f64);
    Ok(found)
}

/// `a`, as complex numbers if any element is outside the domain: of 32 bits a part if that holds
/// the dtype's values.
fn widen(a: &Array, outside: impl Fn(f64) -> bool) -> Result<Array> {
    use DType::{C64, C128, F32, I8, I16, U8, U16};
    // The result has an element for each of `a`: do not scan what cannot be made.
    crate::memory::fits::<f64>(a.len())?;
    if !any(a, outside)? {
        return Ok(a.clone());
    }
    a.astype(match a.dtype() {
        F32 | I8 | I16 | U8 | U16 | C64 => C64,
        _ => C128,
    })
}

/// `numpy.emath.sqrt`, `log`, `log2`, `log10`, `arccos`, `arcsin`, `arctanh` of `op`: complex if an
/// element is negative, or for the last three beyond [-1, 1].
///
/// ```
/// use numers::scimath::unary;
/// use numers::ufunc::Ufunc;
/// use numers::{Array, Complex, DType};
///
/// let a = Array::from_vec(vec![-4.0, 9.0], &[2])?;
/// let r = unary(Ufunc::Sqrt, &a)?;
/// assert_eq!(r.to_vec::<Complex<f64>>().unwrap(), [Complex::new(0.0, 2.0), Complex::new(3.0, 0.0)]);
/// let a = Array::from_vec(vec![4.0, 9.0], &[2])?;
/// assert_eq!(unary(Ufunc::Sqrt, &a)?.dtype(), DType::F64);
/// # Ok::<(), numers::Error>(())
/// ```
pub fn unary(op: Ufunc, a: &Array) -> Result<Array> {
    let a = match op {
        Ufunc::Sqrt | Ufunc::Log | Ufunc::Log2 | Ufunc::Log10 => widen(a, |v| v < 0.0)?,
        Ufunc::Arccos | Ufunc::Arcsin | Ufunc::Arctanh => widen(a, |v| v.abs() > 1.0)?,
        _ => return Err(Error::InvalidValue),
    };
    Ok(ufunc(op, &[Arg::Array(&a)], None)?.array)
}

/// `numpy.emath.logn`: the logarithm of `x` to base `n`.
pub fn logn(n: &Array, x: &Array) -> Result<Array> {
    let (x, n) = (unary(Ufunc::Log, x)?, unary(Ufunc::Log, n)?);
    let args = [Arg::Array(&x), Arg::Array(&n)];
    Ok(ufunc(Ufunc::TrueDivide, &args, None)?.array)
}

/// `numpy.emath.power`: complex if an element of `x` is negative; negative integer exponents make
/// the exponents floats.
pub fn power(x: &Array, p: &Array) -> Result<Array> {
    let x = widen(x, |v| v < 0.0)?;
    let float = p.dtype().is_signed() && any(p, |v| v < 0.0)?;
    let p = if float {
        ufunc(Ufunc::Multiply, &[Arg::Array(p), Arg::Float(1.0)], None)?.array
    } else {
        p.clone()
    };
    Ok(ufunc(Ufunc::Power, &[Arg::Array(&x), Arg::Array(&p)], None)?.array)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Scalar;

    fn of<T: crate::Item>(v: Vec<T>) -> Array {
        let n = v.len();
        Array::from_vec(v, &[n]).unwrap()
    }

    #[test]
    fn dtypes_follow_the_domain() {
        for (a, inside) in [
            (of(vec![-1i8]), DType::C64),
            (of(vec![-1i32]), DType::C128),
            (of(vec![-1f32]), DType::C64),
            (of(vec![f64::NAN]), DType::F64),
            (of(vec![1u8]), DType::F16),
            (of(vec![Complex::new(-1f32, 0.0)]), DType::C64),
        ] {
            assert_eq!(
                unary(Ufunc::Sqrt, &a).unwrap().dtype(),
                inside,
                "{:?}",
                a.dtype()
            );
        }
        assert_eq!(
            unary(Ufunc::Arccos, &of(vec![2.0])).unwrap().dtype(),
            DType::C128
        );
        assert_eq!(
            unary(Ufunc::Arccos, &of(vec![-1.0])).unwrap().dtype(),
            DType::F64
        );
        assert!(unary(Ufunc::Sin, &of(vec![2.0])).is_err());
    }

    #[test]
    fn powers_and_logs() {
        let r = power(&of(vec![2i64, 4]), &of(vec![-2i64, 2])).unwrap();
        assert_eq!(r.to_vec::<f64>().unwrap(), [0.25, 16.0]);
        let r = power(&of(vec![2i64, 4]), &of(vec![2i64, 2])).unwrap();
        assert_eq!(r.to_vec::<i64>().unwrap(), [4, 16]);
        let r = logn(&of(vec![2.0]), &of(vec![-4.0])).unwrap();
        let Scalar::C128(z) = r.get_scalar(&[0]).unwrap() else {
            panic!("a complex number")
        };
        assert!((z.re - 2.0).abs() < 1e-12 && (z.im - 4.532360141827194).abs() < 1e-12);
    }
}
