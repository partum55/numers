//! Limits of the numeric types: `numpy.finfo` and `numpy.iinfo`.
//!
//! ```
//! use numers::{DType, Scalar};
//!
//! let f = DType::F32.finfo()?;
//! assert_eq!(f.eps, Scalar::F32(f32::EPSILON));
//! assert_eq!((f.precision, f.maxexp), (6, 128));
//! assert_eq!(DType::C128.finfo()?.dtype, DType::F64); // complex: its real part
//!
//! let i = DType::I16.iinfo()?;
//! assert_eq!((i.min, i.max), (-32768, 32767));
//! assert!(DType::I16.finfo().is_err() && DType::F32.iinfo().is_err());
//! # Ok::<(), numers::Error>(())
//! ```
#![forbid(unsafe_code)]

use std::fmt;

use crate::array::Array;
use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::print::{PrintOptions, array_str};
use crate::scalar::Scalar;

const RULE: &str = "---------------------------------------------------------------";

/// Limits of a floating point type, from [`DType::finfo`]. The [`Scalar`]s are of type
/// `dtype`; `Display` is `str(numpy.finfo(dtype))`.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct FloatInfo {
    /// The type described: for a complex dtype, that of its real part.
    pub dtype: DType,
    pub bits: i32,
    /// Gap between 1 and the next larger value, `2^machep`.
    pub eps: Scalar,
    /// Gap between 1 and the next smaller value, `2^negep`.
    pub epsneg: Scalar,
    pub max: Scalar,
    pub min: Scalar,
    /// Smallest positive value with a full mantissa (NumPy's `tiny` too), `2^minexp`.
    pub smallest_normal: Scalar,
    pub smallest_subnormal: Scalar,
    /// `10^-precision`.
    pub resolution: Scalar,
    /// Decimal digits that always survive.
    pub precision: i32,
    /// Stored mantissa bits.
    pub nmant: i32,
    pub machep: i32,
    pub negep: i32,
    pub minexp: i32,
    /// Smallest power of two that overflows.
    pub maxexp: i32,
    /// Exponent bits.
    pub nexp: i32,
    /// Exponent bits again: NumPy derives it from the exponent range, with the same result.
    pub iexp: i32,
}

/// Limits of an integer type, from [`DType::iinfo`]. `Display` is `str(numpy.iinfo(dtype))`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct IntInfo {
    pub dtype: DType,
    pub bits: i32,
    pub min: i128,
    pub max: i128,
}

impl DType {
    /// Limits of a float type, or of the real part of a complex one (`numpy.finfo`).
    ///
    /// # Errors
    /// [`Error::UnsupportedDType`] for other dtypes.
    pub fn finfo(self) -> Result<FloatInfo> {
        if let DType::Swapped(&d) = self {
            return d.finfo();
        }
        let (dtype, nmant, maxexp, resolution, precision) = match self {
            DType::F16 => (DType::F16, 10, 16, 1e-3, 3),
            DType::F32 | DType::C64 => (DType::F32, 23, 128, 1e-6, 6),
            DType::F64 | DType::C128 => (DType::F64, 52, 1024, 1e-15, 15),
            dtype => return Err(Error::UnsupportedDType { op: "finfo", dtype }),
        };
        let pow2 = |e: i32| 2f64.powi(e);
        let value = |x: f64| Scalar::F64(x).cast_unsafe(dtype);
        let (bits, minexp, eps) = (dtype.size() as i32 * 8, 2 - maxexp, pow2(-nmant));
        let max = (2.0 - eps) * pow2(maxexp - 1);
        let nexp = bits - 1 - nmant;
        Ok(FloatInfo {
            dtype,
            bits,
            eps: value(eps)?,
            epsneg: value(eps / 2.0)?,
            max: value(max)?,
            min: value(-max)?,
            smallest_normal: value(pow2(minexp))?,
            smallest_subnormal: value(pow2(minexp) * eps)?,
            resolution: value(resolution)?,
            precision,
            nmant,
            machep: -nmant,
            negep: -nmant - 1,
            minexp,
            maxexp,
            nexp,
            iexp: nexp,
        })
    }

    /// Limits of an integer type (`numpy.iinfo`).
    ///
    /// # Errors
    /// [`Error::UnsupportedDType`] for other dtypes, `Bool` included.
    pub fn iinfo(self) -> Result<IntInfo> {
        if let DType::Swapped(&d) = self {
            return d.iinfo();
        }
        let bits = self.size() as i32 * 8;
        let (min, max) = if self.is_signed() {
            (-(1 << (bits - 1)), (1 << (bits - 1)) - 1)
        } else if self.is_unsigned() {
            (0, (1 << bits) - 1)
        } else {
            return Err(Error::UnsupportedDType {
                op: "iinfo",
                dtype: self,
            });
        };
        Ok(IntInfo {
            dtype: self,
            bits,
            min,
            max,
        })
    }
}

impl fmt::Display for FloatInfo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = |x: Scalar| {
            Array::from_scalar(x)
                .map(|a| array_str(&a, &PrintOptions::default()))
                .map_err(|_| fmt::Error)
        };
        let tiny = s(self.smallest_normal)?;
        writeln!(f, "Machine parameters for {}\n{RULE}", self.dtype.name())?;
        writeln!(
            f,
            "precision = {}   resolution = {}",
            self.precision,
            s(self.resolution)?
        )?;
        writeln!(
            f,
            "machep = {}   eps =        {}",
            self.machep,
            s(self.eps)?
        )?;
        writeln!(
            f,
            "negep =  {}   epsneg =     {}",
            self.negep,
            s(self.epsneg)?
        )?;
        writeln!(f, "minexp = {}   tiny =       {tiny}", self.minexp)?;
        writeln!(
            f,
            "maxexp = {}   max =        {}",
            self.maxexp,
            s(self.max)?
        )?;
        writeln!(f, "nexp =   {}   min =        -max", self.nexp)?;
        writeln!(
            f,
            "smallest_normal = {tiny}   smallest_subnormal = {}\n{RULE}",
            s(self.smallest_subnormal)?
        )
    }
}

impl fmt::Display for IntInfo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "Machine parameters for {}\n{RULE}", self.dtype.name())?;
        writeln!(f, "min = {}\nmax = {}\n{RULE}", self.min, self.max)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::half::f16;

    #[test]
    fn floats_match_the_rust_constants() {
        let d = DType::F64.finfo().unwrap();
        assert_eq!(d.eps, Scalar::F64(f64::EPSILON));
        assert_eq!(d.max, Scalar::F64(f64::MAX));
        assert_eq!(d.min, Scalar::F64(f64::MIN));
        assert_eq!(d.smallest_normal, Scalar::F64(f64::MIN_POSITIVE));
        assert_eq!(d.smallest_subnormal, Scalar::F64(f64::from_bits(1)));
        assert_eq!(d.precision, f64::DIGITS as i32);
        assert_eq!((d.minexp, d.maxexp), (f64::MIN_EXP - 1, f64::MAX_EXP));
        assert_eq!((d.nmant, d.nexp, d.negep), (52, 11, -53));

        let s = DType::F32.finfo().unwrap();
        assert_eq!(s.eps, Scalar::F32(f32::EPSILON));
        assert_eq!(s.max, Scalar::F32(f32::MAX));
        assert_eq!(s.smallest_normal, Scalar::F32(f32::MIN_POSITIVE));
        assert_eq!(s.smallest_subnormal, Scalar::F32(f32::from_bits(1)));
        assert_eq!(s.resolution, Scalar::F32(1e-6));

        let h = DType::F16.finfo().unwrap();
        assert_eq!(h.max, Scalar::F16(f16::MAX));
        assert_eq!(h.smallest_normal, Scalar::F16(f16::from_bits(0x0400)));
        assert_eq!(h.smallest_subnormal, Scalar::F16(f16::from_bits(1)));
        assert_eq!((h.bits, h.nexp, h.minexp), (16, 5, -14));

        assert_eq!(DType::C64.finfo(), Ok(s));
        assert_eq!(DType::C128.finfo(), Ok(d));
        assert!(DType::I64.finfo().is_err() && DType::Bool.finfo().is_err());
    }

    #[test]
    fn integers() {
        let lim = |d: DType| d.iinfo().map(|i| (i.min, i.max));
        assert_eq!(lim(DType::I8), Ok((-128, 127)));
        assert_eq!(lim(DType::U8), Ok((0, 255)));
        assert_eq!(lim(DType::I64), Ok((i64::MIN.into(), i64::MAX.into())));
        assert_eq!(lim(DType::U64), Ok((0, u64::MAX.into())));
        assert!(lim(DType::Bool).is_err() && lim(DType::F16).is_err());
        assert!(lim(DType::Opaque { size: 4, align: 4 }).is_err());
    }

    #[test]
    fn display_is_numpys_table() {
        assert_eq!(
            DType::F16.finfo().unwrap().to_string(),
            format!(
                "Machine parameters for float16\n{RULE}\n\
                 precision = 3   resolution = 0.001\n\
                 machep = -10   eps =        0.000977\n\
                 negep =  -11   epsneg =     0.0004883\n\
                 minexp = -14   tiny =       6.104e-05\n\
                 maxexp = 16   max =        6.55e+04\n\
                 nexp =   5   min =        -max\n\
                 smallest_normal = 6.104e-05   smallest_subnormal = 6e-08\n{RULE}\n"
            )
        );
        assert_eq!(
            DType::I16.iinfo().unwrap().to_string(),
            format!("Machine parameters for int16\n{RULE}\nmin = -32768\nmax = 32767\n{RULE}\n")
        );
    }
}
