//! IEEE 754 half precision: NumPy's `float16` element type.
//!
//! A storage type only: arithmetic widens to `f32` and rounds back, as NumPy's float16 loops do.
//! Kept in-crate (about 100 lines) because the `half` crate pulls in `zerocopy` and its derive
//! macros.
//!
//! ```
//! use numers::f16;
//!
//! let x = f16::from_f64(0.1);
//! assert_eq!(x.to_f64(), 0.0999755859375); // nearest float16
//! assert_eq!(x.to_string(), "0.1"); // shortest digits that read back as `x`
//! assert_eq!(f16::from_f64(65520.0).to_f32(), f32::INFINITY);
//! ```

#![forbid(unsafe_code)]

use std::cmp::Ordering;
use std::fmt;
use std::ops::Div;
use std::str::FromStr;

/// A 16-bit float (`numpy.float16`): 1 sign bit, 5 exponent bits, 10 mantissa bits.
#[allow(non_camel_case_types)]
#[derive(Clone, Copy, Default)]
#[repr(transparent)]
pub struct f16(u16);

impl f16 {
    /// Positive infinity.
    pub const INFINITY: f16 = f16(0x7c00);
    /// A quiet NaN.
    pub const NAN: f16 = f16(0x7e00);
    /// Largest finite value, 65504.
    pub const MAX: f16 = f16(0x7bff);

    /// The number with these IEEE 754 binary16 bits.
    pub const fn from_bits(bits: u16) -> Self {
        f16(bits)
    }

    /// The IEEE 754 binary16 bits.
    pub const fn to_bits(self) -> u16 {
        self.0
    }

    /// Rounds to the nearest float16, ties to even (no double rounding through `f32`).
    pub fn from_f64(x: f64) -> Self {
        let b = x.to_bits();
        let sign = ((b >> 48) & 0x8000) as u16;
        let exp = ((b >> 52) & 0x7ff) as i64;
        let man = b & ((1 << 52) - 1);
        if exp == 0x7ff {
            // Keep the top payload bits of a NaN and make it quiet.
            return f16(if man == 0 {
                sign | 0x7c00
            } else {
                sign | 0x7e00 | (man >> 42) as u16
            });
        }
        // Biased float16 exponent.
        let e = exp - 1023 + 15;
        if e >= 0x1f {
            return f16(sign | 0x7c00);
        }
        let (m, shift) = if e > 0 {
            ((e as u64) << 52 | man, 42)
        } else if exp == 0 || 43 - e > 54 {
            return f16(sign);
        } else {
            (man | 1 << 52, (43 - e) as u32)
        };
        let q = m >> shift;
        let rem = m & ((1 << shift) - 1);
        let half = 1 << (shift - 1);
        let q = q + u64::from(rem > half || (rem == half && q & 1 == 1));
        f16(sign | q.min(0x7c00) as u16)
    }

    /// Exact, as every `f32` is an `f64`.
    pub fn from_f32(x: f32) -> Self {
        f16::from_f64(f64::from(x))
    }

    /// Exact.
    pub fn to_f32(self) -> f32 {
        let sign = u32::from(self.0 & 0x8000) << 16;
        let exp = u32::from(self.0 >> 10 & 0x1f);
        let man = u32::from(self.0 & 0x3ff);
        match exp {
            // man * 2^-24, exact.
            0 => f32::from_bits(sign | (man as f32 * f32::from_bits(0x3380_0000)).to_bits()),
            0x1f => f32::from_bits(sign | 0x7f80_0000 | man << 13),
            _ => f32::from_bits(sign | (exp + 112) << 23 | man << 13),
        }
    }

    /// Exact.
    pub fn to_f64(self) -> f64 {
        f64::from(self.to_f32())
    }

    /// Whether this is NaN.
    pub fn is_nan(self) -> bool {
        self.0 & 0x7fff > 0x7c00
    }

    /// Whether this is neither infinite nor NaN.
    pub fn is_finite(self) -> bool {
        self.0 & 0x7c00 != 0x7c00
    }

    /// The next float16 after `self` towards `y` (`numpy.nextafter`).
    pub fn next_after(self, y: f16) -> f16 {
        if self.is_nan() || y.is_nan() {
            return f16::NAN;
        }
        if self == y {
            return y;
        }
        if self.0 & 0x7fff == 0 {
            return f16(y.0 & 0x8000 | 1);
        }
        // Bits count up away from zero on either side.
        f16(if (self < y) == (self.0 & 0x8000 == 0) {
            self.0 + 1
        } else {
            self.0 - 1
        })
    }

    /// `numpy.spacing`: a port of `npy_half_spacing`, which is always positive and, at a
    /// negative power of two, gives the gap towards zero.
    pub fn spacing(self) -> f16 {
        let h = self.0;
        let (exp, sig) = (h & 0x7c00, h & 0x03ff);
        f16(if self.is_nan() {
            h
        } else if exp == 0x7c00 {
            0x7e00
        } else if h == 0x7bff {
            0x7c00
        } else if h & 0x8000 != 0 && sig == 0 {
            match exp {
                0x2c01.. => exp - 0x2c00,
                0x0401.. => 1 << ((exp >> 10) - 2),
                _ => 1,
            }
        } else {
            match exp {
                0x2801.. => exp - 0x2800,
                0x0401.. => 1 << ((exp >> 10) - 1),
                _ => 1,
            }
        })
    }
}

impl From<f16> for f32 {
    fn from(x: f16) -> f32 {
        x.to_f32()
    }
}

impl From<f16> for f64 {
    fn from(x: f16) -> f64 {
        x.to_f64()
    }
}

impl PartialEq for f16 {
    fn eq(&self, other: &Self) -> bool {
        self.to_f32() == other.to_f32()
    }
}

impl PartialOrd for f16 {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        self.to_f32().partial_cmp(&other.to_f32())
    }
}

impl Div for f16 {
    type Output = f16;
    fn div(self, rhs: f16) -> f16 {
        f16::from_f32(self.to_f32() / rhs.to_f32())
    }
}

impl FromStr for f16 {
    type Err = std::num::ParseFloatError;
    // ponytail: parses through f64, so a decimal within 2^-53 of a float16 tie can round the
    // wrong way; exact parsing needs a big-decimal comparison.
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        s.parse::<f64>().map(f16::from_f64)
    }
}

impl f16 {
    /// The shortest scientific digits that read back as `self` (at most 5 for a float16).
    fn shortest(self) -> String {
        let x = self.to_f64();
        (0..5)
            .map(|p| format!("{x:.p$e}"))
            .find(|s| s.parse::<f16>().is_ok_and(|y| y.0 == self.0))
            .unwrap_or_else(|| format!("{x:e}"))
    }
}

/// Without a precision: the shortest digits that read back as the value; with one: exact.
impl fmt::Display for f16 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if !self.is_finite() {
            return fmt::Display::fmt(&self.to_f32(), f);
        }
        match f.precision() {
            Some(_) => fmt::Display::fmt(&self.to_f64(), f),
            // The shortest float16 digits are also the shortest f64 digits of that decimal.
            None => fmt::Display::fmt(&self.shortest().parse::<f64>().unwrap(), f),
        }
    }
}

impl fmt::LowerExp for f16 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if !self.is_finite() {
            return fmt::LowerExp::fmt(&self.to_f32(), f);
        }
        match f.precision() {
            Some(_) => fmt::LowerExp::fmt(&self.to_f64(), f),
            None => fmt::LowerExp::fmt(&self.shortest().parse::<f64>().unwrap(), f),
        }
    }
}

impl fmt::Debug for f16 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

/// `a` as float32, exactly: how NumPy's float16 loops read their inputs.
pub(crate) fn widen(a: &crate::Array) -> crate::Result<crate::Array> {
    a.astype(crate::DType::F32)
}

/// A float32 result rounded back to float16; other results unchanged.
pub(crate) fn narrow(r: crate::Array) -> crate::Result<crate::Array> {
    if r.dtype() == crate::DType::F32 {
        r.astype(crate::DType::F16)
    } else {
        Ok(r)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conversions_round_to_nearest_even() {
        // Every float16 survives f16 -> f32 -> f16.
        for bits in 0..=u16::MAX {
            let h = f16::from_bits(bits);
            let back = f16::from_f32(h.to_f32());
            assert!(back.0 == bits || (h.is_nan() && back.is_nan()), "{bits:#x}");
        }
        // NumPy: np.float16(x).view(np.uint16) for these x.
        for (x, bits) in [
            (0.1, 0x2e66),
            (65504.0, 0x7bff),
            (65519.99, 0x7bff),
            (65520.0, 0x7c00),
            (6e-8, 0x0001),
            (2f64.powi(-25), 0x0000), // half the smallest subnormal: tie to even 0
            (2f64.powi(-25) * 3.0, 0x0002),
            (-0.0, 0x8000),
            (1.00048828125, 0x3c00), // tie, even below: down
            (1.00146484375, 0x3c02), // tie, odd below: up
            (1e-10, 0x0000),
        ] {
            assert_eq!(f16::from_f64(x).to_bits(), bits, "{x}");
        }
        // Direct f64 rounding, no double rounding through f32 (NumPy rounds f64 directly).
        let x = 1.0 + 2f64.powi(-11) + 2f64.powi(-40);
        assert_eq!(f16::from_f64(x).to_bits(), 0x3c01);
        assert_eq!(f16::from_bits(0x0001).to_f64(), 2f64.powi(-24));
    }

    #[test]
    fn next_after_and_spacing() {
        let f = f16::from_f64;
        // NumPy: np.nextafter(np.float16(x), np.float16(y)).view(np.uint16)
        let next: Vec<u16> = [
            (1.0, 2.0),
            (1.0, 0.0),
            (0.0, 1.0),
            (0.0, -1.0),
            (-1.0, -2.0),
            (-1.0, 0.0),
            (65504.0, f64::INFINITY),
            (-0.0, 1.0),
        ]
        .iter()
        .map(|&(x, y)| f(x).next_after(f(y)).to_bits())
        .collect();
        assert_eq!(next, [15361, 15359, 1, 32769, 48129, 48127, 31744, 1]);
        // NumPy: np.spacing(np.float16(x)).view(np.uint16)
        let spacing: Vec<u16> = [1.0, -1.0, 0.0, -0.0, 65504.0, 6e-8, 2048.0]
            .iter()
            .map(|&x| f(x).spacing().to_bits())
            .collect();
        assert_eq!(spacing, [5120, 4096, 1, 1, 31744, 1, 16384]);
    }

    #[test]
    fn formatting() {
        // NumPy: str(np.float16(x)).
        assert_eq!(f16::from_f64(0.1).to_string(), "0.1");
        assert_eq!(f16::from_f64(1.0 / 3.0).to_string(), "0.3333");
        assert_eq!(format!("{:e}", f16::from_f64(65504.0)), "6.55e4");
        assert_eq!(format!("{:.3e}", f16::from_f64(0.1)), "9.998e-2");
    }
}
