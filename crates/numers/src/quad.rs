//! IEEE 754 quadruple precision (binary128): `float128` with the same 113 bits on every machine.
//!
//! In software and in safe Rust: no processor numers runs on has the format, and Rust's own `f128`
//! is not stable. `+ - * /`, `sqrt`, conversions and text are all correctly rounded, ties to even.
//! Every NaN that arithmetic makes is [`f128::NAN`].
//!
//! ```
//! use numers::f128;
//!
//! let third = f128::from(1u64) / f128::from(3u64);
//! assert_eq!(third.to_string(), "0.3333333333333333333333333333333333"); // 34 digits
//! assert_eq!("0.1".parse::<f128>().unwrap().to_f64(), 0.1);
//! ```

#![forbid(unsafe_code)]

use std::cmp::Ordering;
use std::fmt;
use std::ops::{Add, Div, Mul, Neg, Sub};
use std::str::FromStr;

const SIGN: u128 = 1 << 127;
/// The stored mantissa bits.
const MAN: u128 = (1 << 112) - 1;
const INF: u128 = 0x7fff << 112;
/// The power of two of the lowest bit of a subnormal.
const MIN_EXP: i32 = -16494;

/// A 128-bit float: 1 sign bit, 15 exponent bits, 112 stored mantissa bits.
#[allow(non_camel_case_types)]
#[derive(Clone, Copy, Default)]
#[repr(transparent)]
pub struct f128(u128);

/// The number nearest to `(sig + something below one) * 2^exp`, where `sticky` says the something
/// is not zero. `sig` is below `2^126`, and holds at least 115 bits when `sticky` is set.
pub(crate) fn round(neg: bool, sig: u128, exp: i32, sticky: bool) -> f128 {
    let sign = if neg { SIGN } else { 0 };
    if sig == 0 {
        return f128(sign);
    }
    let msb = 127 - sig.leading_zeros() as i32;
    let lsb = (exp + msb - 112).max(MIN_EXP);
    let shift = lsb - exp;
    let kept = if shift <= 0 {
        sig << -shift
    } else if shift > msb + 1 {
        0
    } else {
        let (q, rest) = (sig >> shift, sig & ((1 << shift) - 1));
        let half = 1 << (shift - 1);
        q + u128::from(rest > half || (rest == half && (sticky || q & 1 == 1)))
    };
    if lsb - MIN_EXP >= 0x7fff {
        return f128(sign | INF);
    }
    // The leading bit of `kept` adds one to the exponent field, and a carry out of the rounding
    // adds one more; a subnormal has neither.
    f128(
        sign | (((lsb - MIN_EXP) as u128) << 112)
            .wrapping_add(kept)
            .min(INF),
    )
}

/// `x >> n`, with the lowest bit set if any bit was lost.
fn shift_jam(x: u128, n: u32) -> u128 {
    match n {
        0 => x,
        1..128 => (x >> n) | u128::from(x << (128 - n) != 0),
        _ => u128::from(x != 0),
    }
}

/// `a * b` as `(high, low)`, for `a` and `b` below `2^113`.
fn widening_mul(a: u128, b: u128) -> (u128, u128) {
    let low64 = u128::from(u64::MAX);
    let (a1, a0, b1, b0) = (a >> 64, a & low64, b >> 64, b & low64);
    let mid = a0 * b1 + a1 * b0;
    let (lo, carry) = (a0 * b0).overflowing_add(mid << 64);
    (a1 * b1 + (mid >> 64) + u128::from(carry), lo)
}

impl f128 {
    /// Positive infinity.
    pub const INFINITY: f128 = f128(INF);
    /// The quiet NaN.
    pub const NAN: f128 = f128(INF | 1 << 111);
    /// Largest finite value, about 1.19e4932.
    pub const MAX: f128 = f128(INF - 1);

    /// The number with these IEEE 754 binary128 bits.
    pub const fn from_bits(bits: u128) -> Self {
        f128(bits)
    }

    /// The IEEE 754 binary128 bits.
    pub const fn to_bits(self) -> u128 {
        self.0
    }

    /// Whether this is NaN.
    pub const fn is_nan(self) -> bool {
        self.0 & !SIGN > INF
    }

    /// Whether this is infinite.
    pub const fn is_infinite(self) -> bool {
        self.0 & !SIGN == INF
    }

    /// Whether this is neither infinite nor NaN.
    pub const fn is_finite(self) -> bool {
        self.0 & INF != INF
    }

    /// Whether this is zero of either sign.
    pub const fn is_zero(self) -> bool {
        self.0 & !SIGN == 0
    }

    /// Whether the sign bit is set.
    pub const fn is_sign_negative(self) -> bool {
        self.0 & SIGN != 0
    }

    /// Without the sign.
    pub const fn abs(self) -> Self {
        f128(self.0 & !SIGN)
    }

    /// `(sig, exp)` with a magnitude of `sig * 2^exp`, for a finite number.
    pub(crate) fn parts(self) -> (u128, i32) {
        let field = (self.0 >> 112 & 0x7fff) as i32;
        match field {
            0 => (self.0 & MAN, MIN_EXP),
            _ => (self.0 & MAN | 1 << 112, MIN_EXP + field - 1),
        }
    }

    /// `parts` with the leading bit of `sig` at bit 112, for a finite number that is not zero.
    fn normal_parts(self) -> (u128, i32) {
        let (sig, exp) = self.parts();
        let up = sig.leading_zeros() as i32 - 15;
        (sig << up, exp - up)
    }

    /// Exact, as every `f64` is a float128.
    pub fn from_f64(x: f64) -> Self {
        let b = x.to_bits();
        let neg = b >> 63 != 0;
        let field = (b >> 52 & 0x7ff) as i32;
        let man = u128::from(b & ((1 << 52) - 1));
        match field {
            0x7ff if man != 0 => f128::NAN,
            0x7ff => f128(u128::from(b >> 63) << 127 | INF),
            0 => round(neg, man, -1074, false),
            _ => round(neg, man | 1 << 52, field - 1075, false),
        }
    }

    /// The nearest `f64`.
    pub fn to_f64(self) -> f64 {
        let sign = ((self.0 >> 127) as u64) << 63;
        if self.is_nan() {
            return f64::NAN;
        }
        let inf = f64::INFINITY.to_bits();
        if self.is_infinite() {
            return f64::from_bits(sign | inf);
        }
        let (sig, exp) = self.parts();
        if sig == 0 {
            return f64::from_bits(sign);
        }
        let msb = 127 - sig.leading_zeros() as i32;
        let lsb = (exp + msb - 52).max(-1074);
        // `sig` has 113 bits and a double 53, so only subnormal float128s shift up, and those are
        // far below the smallest double.
        let shift = lsb - exp;
        let kept = if shift <= 0 {
            (sig << -shift) as u64
        } else if shift > msb + 1 {
            0
        } else {
            let (q, rest) = (sig >> shift, sig & ((1 << shift) - 1));
            let half = 1 << (shift - 1);
            q as u64 + u64::from(rest > half || (rest == half && q & 1 == 1))
        };
        if lsb + 1074 >= 0x7ff {
            return f64::from_bits(sign | inf);
        }
        f64::from_bits(sign | (((lsb + 1074) as u64) << 52).wrapping_add(kept).min(inf))
    }

    /// Rounded towards zero to a whole number.
    pub const fn trunc(self) -> Self {
        let power = (self.0 >> 112 & 0x7fff) as i32 - 16383;
        if power < 0 {
            f128(self.0 & SIGN)
        } else if power >= 112 {
            self // whole already, infinite or NaN
        } else {
            f128(self.0 & !((1 << (112 - power)) - 1))
        }
    }

    /// Rounded down to a whole number.
    pub fn floor(self) -> Self {
        let t = self.trunc();
        if self < t { t - f128::from(1u64) } else { t }
    }

    /// Rounded up to a whole number.
    pub fn ceil(self) -> Self {
        let t = self.trunc();
        if self > t { t + f128::from(1u64) } else { t }
    }

    /// The nearest whole number, halves to the even one.
    pub fn rint(self) -> Self {
        // From 2^112 on there is no bit left below one.
        let big = f128((16383 + 112) << 112 | self.0 & SIGN);
        if !self.is_finite() || self.abs() >= big.abs() {
            return self;
        }
        let r = self + big - big;
        f128(r.0 & !SIGN | self.0 & SIGN)
    }

    /// The whole part, if it is finite and fits.
    pub fn to_i128(self) -> Option<i128> {
        if !self.is_finite() {
            return None;
        }
        let (sig, exp) = self.trunc().parts();
        let magnitude = match exp {
            _ if sig == 0 => 0,
            0.. if exp >= sig.leading_zeros() as i32 => return None,
            0.. => sig << exp,
            _ => sig >> -exp,
        } as i128;
        Some(if self.is_sign_negative() {
            -magnitude
        } else {
            magnitude
        })
    }

    /// The square root, correctly rounded; NaN below zero.
    pub fn sqrt(self) -> Self {
        if self.is_zero() || self.0 == INF {
            return self;
        }
        if self.is_nan() || self.is_sign_negative() {
            return f128::NAN;
        }
        let (mut sig, mut exp) = self.normal_parts();
        if exp & 1 != 0 {
            sig <<= 1;
            exp -= 1;
        }
        // The root of `sig << 120`, a bit for each pair of bits from the top.
        let (mut root, mut rest) = (0u128, 0u128);
        for i in (0..117).rev() {
            let pair = if i >= 60 { sig >> (2 * i - 120) & 3 } else { 0 };
            rest = rest << 2 | pair;
            let trial = root << 2 | 1;
            root <<= 1;
            if rest >= trial {
                rest -= trial;
                root |= 1;
            }
        }
        round(false, root, (exp - 120) / 2, rest != 0)
    }
}

impl Neg for f128 {
    type Output = f128;
    fn neg(self) -> f128 {
        f128(self.0 ^ SIGN)
    }
}

impl Add for f128 {
    type Output = f128;
    fn add(self, rhs: f128) -> f128 {
        if self.is_nan() || rhs.is_nan() {
            return f128::NAN;
        }
        if self.is_infinite() {
            let cancels = rhs.is_infinite() && self.0 != rhs.0;
            return if cancels { f128::NAN } else { self };
        }
        if rhs.is_infinite() {
            return rhs;
        }
        let ((mut a, mut ea), (mut b, mut eb)) = (self.parts(), rhs.parts());
        let (mut na, mut nb) = (self.is_sign_negative(), rhs.is_sign_negative());
        if ea < eb {
            (a, ea, na, b, eb, nb) = (b, eb, nb, a, ea, na);
        }
        // Three more bits keep the rounding right after the smaller number is shifted down.
        let a = a << 3;
        let b = shift_jam(b << 3, (ea - eb) as u32);
        let (neg, sum) = if na == nb {
            (na, a + b)
        } else if a > b {
            (na, a - b)
        } else if b > a {
            (nb, b - a)
        } else {
            (false, 0)
        };
        round(neg, sum, ea - 3, false)
    }
}

impl Sub for f128 {
    type Output = f128;
    fn sub(self, rhs: f128) -> f128 {
        self + -rhs
    }
}

impl Mul for f128 {
    type Output = f128;
    fn mul(self, rhs: f128) -> f128 {
        let neg = self.is_sign_negative() != rhs.is_sign_negative();
        let sign = if neg { SIGN } else { 0 };
        if self.is_nan() || rhs.is_nan() {
            return f128::NAN;
        }
        if self.is_infinite() || rhs.is_infinite() {
            let undefined = self.is_zero() || rhs.is_zero();
            return if undefined {
                f128::NAN
            } else {
                f128(sign | INF)
            };
        }
        let ((a, ea), (b, eb)) = (self.parts(), rhs.parts());
        let (hi, lo) = widening_mul(a, b);
        let bits = match hi {
            0 => 128 - lo.leading_zeros(),
            _ => 256 - hi.leading_zeros(),
        };
        // Keep 120 bits of the product.
        match bits.checked_sub(120) {
            None | Some(0) => round(neg, lo, ea + eb, false),
            Some(drop) => {
                let kept = lo >> drop | hi << (128 - drop);
                let sticky = lo & ((1 << drop) - 1) != 0;
                round(neg, kept, ea + eb + drop as i32, sticky)
            }
        }
    }
}

impl Div for f128 {
    type Output = f128;
    fn div(self, rhs: f128) -> f128 {
        let neg = self.is_sign_negative() != rhs.is_sign_negative();
        let sign = if neg { SIGN } else { 0 };
        if self.is_nan()
            || rhs.is_nan()
            || (self.is_infinite() && rhs.is_infinite())
            || (self.is_zero() && rhs.is_zero())
        {
            return f128::NAN;
        }
        if self.is_infinite() || rhs.is_zero() {
            return f128(sign | INF);
        }
        if self.is_zero() || rhs.is_infinite() {
            return f128(sign);
        }
        let ((mut a, mut ea), (b, eb)) = (self.normal_parts(), rhs.normal_parts());
        if a < b {
            a <<= 1;
            ea -= 1;
        }
        // Long division, 15 bits a step: `rest` is below `b`, and so below 2^113.
        let (mut quot, mut rest) = (1u128, a - b);
        let top = (b >> 64) as u64 + 1;
        for bits in [15, 15, 15, 15, 15, 15, 15, 10] {
            rest <<= bits;
            // From the leading bits, and never too much; short by two at most.
            let mut digit = u128::from((rest >> 64) as u64 / top);
            rest -= digit * b;
            while rest >= b {
                rest -= b;
                digit += 1;
            }
            quot = quot << bits | digit;
        }
        round(neg, quot, ea - eb - 115, rest != 0)
    }
}

impl PartialEq for f128 {
    fn eq(&self, other: &Self) -> bool {
        self.partial_cmp(other) == Some(Ordering::Equal)
    }
}

impl PartialOrd for f128 {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        if self.is_nan() || other.is_nan() {
            return None;
        }
        // Sign and magnitude as a two's complement number, where both zeros are 0.
        let key = |x: f128| {
            let magnitude = x.abs().0 as i128;
            if x.is_sign_negative() {
                -magnitude
            } else {
                magnitude
            }
        };
        Some(key(*self).cmp(&key(*other)))
    }
}

impl From<i64> for f128 {
    fn from(x: i64) -> f128 {
        round(x < 0, u128::from(x.unsigned_abs()), 0, false)
    }
}

impl From<u64> for f128 {
    fn from(x: u64) -> f128 {
        round(false, u128::from(x), 0, false)
    }
}

/// An unsigned integer of any size, as little as reading and writing decimals needs.
#[derive(Clone)]
struct Big(Vec<u64>);

impl Big {
    fn new(x: u128) -> Big {
        let mut b = Big(vec![x as u64, (x >> 64) as u64]);
        b.trim();
        b
    }

    fn trim(&mut self) {
        while self.0.last() == Some(&0) {
            self.0.pop();
        }
    }

    fn bits(&self) -> i32 {
        match self.0.last() {
            Some(top) => self.0.len() as i32 * 64 - top.leading_zeros() as i32,
            None => 0,
        }
    }

    /// `self * m + a`.
    fn mul_add(&mut self, m: u64, a: u64) {
        let mut carry = u128::from(a);
        for limb in &mut self.0 {
            let x = u128::from(*limb) * u128::from(m) + carry;
            *limb = x as u64;
            carry = x >> 64;
        }
        if carry != 0 {
            self.0.push(carry as u64);
        }
    }

    fn mul_pow10(&mut self, mut n: u32) {
        while n >= 19 {
            self.mul_add(10u64.pow(19), 0);
            n -= 19;
        }
        self.mul_add(10u64.pow(n), 0);
    }

    fn shl(&self, n: u32) -> Big {
        let mut out = vec![0; (n / 64) as usize];
        let n = n % 64;
        let mut carry = 0;
        for &limb in &self.0 {
            out.push(limb << n | carry);
            carry = if n == 0 { 0 } else { limb >> (64 - n) };
        }
        out.push(carry);
        let mut b = Big(out);
        b.trim();
        b
    }

    fn plus(&self, other: &Big) -> Big {
        let mut out = Vec::with_capacity(self.0.len().max(other.0.len()) + 1);
        let mut carry = 0;
        for i in 0..self.0.len().max(other.0.len()) {
            let limb = |b: &Big| u128::from(b.0.get(i).copied().unwrap_or(0));
            let x = limb(self) + limb(other) + carry;
            out.push(x as u64);
            carry = x >> 64;
        }
        if carry != 0 {
            out.push(carry as u64);
        }
        Big(out)
    }

    /// `self -= other`, where `other <= self`.
    fn minus_assign(&mut self, other: &Big) {
        let mut borrow = false;
        for (i, limb) in self.0.iter_mut().enumerate() {
            let (x, b1) = limb.overflowing_sub(other.0.get(i).copied().unwrap_or(0));
            let (x, b2) = x.overflowing_sub(u64::from(borrow));
            *limb = x;
            borrow = b1 || b2;
        }
        self.trim();
    }

    fn cmp(&self, other: &Big) -> Ordering {
        let len = self.0.len().cmp(&other.0.len());
        len.then_with(|| self.0.iter().rev().cmp(other.0.iter().rev()))
    }
}

/// Text that is not a float128.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParseF128Error;

impl fmt::Display for ParseF128Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("invalid float128 literal")
    }
}

impl std::error::Error for ParseF128Error {}

/// A point halfway between two float128s has fewer significant digits than this, so the digits
/// after it only say whether the number is above the ones before.
const MAX_DIGITS: usize = 12_000;

impl FromStr for f128 {
    type Err = ParseF128Error;

    /// `[+-] digits [. digits] [e [+-] digits]`, `inf`, `infinity` or `nan`, in any case.
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let (neg, s) = match s.as_bytes().first() {
            Some(b'-') => (true, &s[1..]),
            Some(b'+') => (false, &s[1..]),
            _ => (false, s),
        };
        let sign = if neg { SIGN } else { 0 };
        if s.eq_ignore_ascii_case("inf") || s.eq_ignore_ascii_case("infinity") {
            return Ok(f128(sign | INF));
        }
        if s.eq_ignore_ascii_case("nan") {
            return Ok(f128(sign | f128::NAN.0));
        }
        let (mantissa, exp) = match s.split_once(['e', 'E']) {
            Some((m, e)) => (m, Some(e)),
            None => (s, None),
        };
        let exp: i64 = match exp {
            None => 0,
            Some(e) => {
                let digits = e.strip_prefix(['+', '-']).unwrap_or(e);
                if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
                    return Err(ParseF128Error);
                }
                // Far out of range either way, so any huge exponent does.
                let size = digits.parse().unwrap_or(i64::MAX).min(1 << 40);
                if e.starts_with('-') { -size } else { size }
            }
        };
        let (whole, frac) = mantissa.split_once('.').unwrap_or((mantissa, ""));
        let digits = whole.bytes().chain(frac.bytes());
        if whole.len() + frac.len() == 0 || !digits.clone().all(|b| b.is_ascii_digit()) {
            return Err(ParseF128Error);
        }
        // The number is `num * 10^tens`.
        let mut num = Big::new(0);
        let mut tens = exp - frac.len() as i64;
        let (mut used, mut beyond) = (0, false);
        for b in digits {
            if used == MAX_DIGITS {
                beyond |= b != b'0';
                tens += 1;
            } else if used > 0 || b != b'0' {
                num.mul_add(10, u64::from(b - b'0'));
                used += 1;
            }
        }
        if beyond {
            num.mul_add(10, 1);
            used += 1;
            tens -= 1;
        }
        let magnitude = used as i64 + tens;
        if used == 0 || magnitude < -5000 {
            return Ok(f128(sign));
        }
        if magnitude > 5000 {
            return Ok(f128(sign | INF));
        }
        let mut den = Big::new(1);
        if tens >= 0 {
            num.mul_pow10(tens as u32);
        } else {
            den.mul_pow10((-tens) as u32);
        }
        // Scale by a power of two so the quotient has 116 or 117 bits, then divide bit by bit.
        let k = 116 - (num.bits() - den.bits());
        if k >= 0 {
            num = num.shl(k as u32);
        } else {
            den = den.shl((-k) as u32);
        }
        let mut quot = 0u128;
        for i in (0..=116).rev() {
            let step = den.shl(i);
            if num.cmp(&step) != Ordering::Less {
                num.minus_assign(&step);
                quot |= 1 << i;
            }
        }
        Ok(round(neg, quot, -k, !num.0.is_empty()))
    }
}

impl f128 {
    /// The fewest decimal digits that read back as `|self|` and the power of ten of the first one,
    /// for a finite number that is not zero (Burger and Dybvig's free-format algorithm).
    fn shortest(self) -> (Vec<u8>, i32) {
        let (sig, exp) = self.parts();
        // At a power of two the number below is half as far as the number above.
        let narrow = u32::from(sig == 1 << 112 && exp > MIN_EXP);
        // The value is `r / s`, and half the gaps to its neighbours are `up / s` and `down / s`.
        let mut r = Big::new(sig).shl(exp.max(0) as u32 + 1 + narrow);
        let mut s = Big::new(1).shl((-exp).max(0) as u32 + 1 + narrow);
        let mut down = Big::new(1).shl(exp.max(0) as u32);
        let mut up = down.shl(narrow);
        let msb = 127 - sig.leading_zeros() as i32;
        let mut tens = (f64::from(msb + exp) * std::f64::consts::LOG10_2).floor() as i32;
        if tens >= 0 {
            s.mul_pow10(tens as u32);
        } else {
            for x in [&mut r, &mut up, &mut down] {
                x.mul_pow10((-tens) as u32);
            }
        }
        // An even number owns the ends of its interval.
        let even = sig & 1 == 0;
        let over = |x: &Big, s: &Big| match x.cmp(s) {
            Ordering::Greater => true,
            Ordering::Equal => even,
            Ordering::Less => false,
        };
        // Put the upper end below 1 and at least 0.1, so that the digits start at the point.
        while over(&r.plus(&up), &s) {
            s.mul_add(10, 0);
            tens += 1;
        }
        loop {
            let mut high = r.plus(&up);
            high.mul_add(10, 0);
            if over(&high, &s) {
                break;
            }
            for x in [&mut r, &mut up, &mut down] {
                x.mul_add(10, 0);
            }
            tens -= 1;
        }
        let mut digits = Vec::with_capacity(36);
        loop {
            for x in [&mut r, &mut up, &mut down] {
                x.mul_add(10, 0);
            }
            let mut d = 0;
            while r.cmp(&s) != Ordering::Less {
                r.minus_assign(&s);
                d += 1;
            }
            let low = over(&down, &r);
            let high = over(&r.plus(&up), &s);
            if !low && !high {
                digits.push(d);
                continue;
            }
            // Both digits read back: the closer one. The value is never exactly between them.
            let bump = !low || (high && r.plus(&r).cmp(&s) == Ordering::Greater);
            digits.push(d + u8::from(bump));
            return (digits, tens - 1);
        }
    }

    /// `inf`, `-inf`, `NaN` or zero, which have no digits to choose.
    fn special(self) -> Option<&'static str> {
        let neg = self.is_sign_negative();
        if self.is_nan() {
            Some("NaN")
        } else if self.is_infinite() {
            Some(if neg { "-inf" } else { "inf" })
        } else if self.is_zero() {
            Some(if neg { "-0" } else { "0" })
        } else {
            None
        }
    }
}

/// The shortest digits that read back as the value, written out.
// ponytail: no precision or width; NumPy's print options come with the array dtype.
impl fmt::Display for f128 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(s) = self.special() {
            return f.write_str(s);
        }
        let (digits, exp) = self.shortest();
        let text: String = digits.iter().map(|d| char::from(b'0' + d)).collect();
        let sign = if self.is_sign_negative() { "-" } else { "" };
        match usize::try_from(exp) {
            Err(_) => write!(f, "{sign}0.{}{text}", "0".repeat((-exp - 1) as usize)),
            Ok(e) if e + 1 >= text.len() => {
                write!(f, "{sign}{text}{}", "0".repeat(e + 1 - text.len()))
            }
            Ok(e) => write!(f, "{sign}{}.{}", &text[..=e], &text[e + 1..]),
        }
    }
}

/// The same digits as `d.ddde±x`.
impl fmt::LowerExp for f128 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(s) = self.special() {
            f.write_str(s)?;
            return if self.is_zero() {
                f.write_str("e0")
            } else {
                Ok(())
            };
        }
        let (digits, exp) = self.shortest();
        let text: String = digits.iter().map(|d| char::from(b'0' + d)).collect();
        let sign = if self.is_sign_negative() { "-" } else { "" };
        let point = if text.len() > 1 { "." } else { "" };
        write!(f, "{sign}{}{point}{}e{exp}", &text[..1], &text[1..])
    }
}

impl fmt::Debug for f128 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}
