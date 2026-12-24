//! Functions of floats without branches, so that the compiler runs them on whole vectors.
//!
//! Special inputs (NaN, infinities, out of range) are swapped for harmless ones before the
//! computation and their results put back after it. Otherwise one lane's overflow or underflow
//! would raise a floating point error for the whole vector.

/// The functions here in the type of `x`.
pub trait Vector {
    fn exp_vector(self) -> Self;
    fn log_vector(self) -> Self;
    fn tanh_vector(self) -> Self;
    fn exp2_vector(self) -> Self;
    fn log2_vector(self) -> Self;
    fn log10_vector(self) -> Self;
    fn expm1_vector(self) -> Self;
    fn log1p_vector(self) -> Self;
    fn sinh_vector(self) -> Self;
    fn cosh_vector(self) -> Self;
    fn arctanh_vector(self) -> Self;
    fn arcsinh_vector(self) -> Self;
    fn arccosh_vector(self) -> Self;
    fn cbrt_vector(self) -> Self;
    fn arctan_vector(self) -> Self;
    fn arcsin_vector(self) -> Self;
    fn arccos_vector(self) -> Self;
    fn arctan2_vector(self, x: Self) -> Self;
    fn sin_vector(self) -> Self;
    fn cos_vector(self) -> Self;
    fn tan_vector(self) -> Self;
    /// sin, cos and tan for blocks where [`Vector::trig_needs_full`] is false for every element.
    fn sin_medium(self) -> Self;
    fn cos_medium(self) -> Self;
    fn tan_medium(self) -> Self;
    fn trig_needs_full(self) -> bool;
}

impl Vector for f64 {
    #[inline(always)]
    fn exp_vector(self) -> f64 {
        exp(self)
    }
    #[inline(always)]
    fn log_vector(self) -> f64 {
        log(self)
    }
    #[inline(always)]
    fn tanh_vector(self) -> f64 {
        tanh(self)
    }
    #[inline(always)]
    fn exp2_vector(self) -> f64 {
        exp2(self)
    }
    #[inline(always)]
    fn log2_vector(self) -> f64 {
        log2(self)
    }
    #[inline(always)]
    fn log10_vector(self) -> f64 {
        log10(self)
    }
    #[inline(always)]
    fn expm1_vector(self) -> f64 {
        expm1(self)
    }
    #[inline(always)]
    fn log1p_vector(self) -> f64 {
        log1p(self)
    }
    #[inline(always)]
    fn sinh_vector(self) -> f64 {
        sinh(self)
    }
    #[inline(always)]
    fn cosh_vector(self) -> f64 {
        cosh(self)
    }
    #[inline(always)]
    fn arctanh_vector(self) -> f64 {
        arctanh(self)
    }
    #[inline(always)]
    fn arcsinh_vector(self) -> f64 {
        arcsinh(self)
    }
    #[inline(always)]
    fn arccosh_vector(self) -> f64 {
        arccosh(self)
    }
    #[inline(always)]
    fn cbrt_vector(self) -> f64 {
        cbrt(self)
    }
    #[inline(always)]
    fn arctan_vector(self) -> f64 {
        arctan(self)
    }
    #[inline(always)]
    fn arcsin_vector(self) -> f64 {
        arcsin(self)
    }
    #[inline(always)]
    fn arccos_vector(self) -> f64 {
        arccos(self)
    }
    #[inline(always)]
    fn arctan2_vector(self, x: f64) -> f64 {
        arctan2(self, x)
    }
    #[inline(always)]
    fn sin_vector(self) -> f64 {
        sin(self)
    }
    #[inline(always)]
    fn cos_vector(self) -> f64 {
        cos(self)
    }
    #[inline(always)]
    fn tan_vector(self) -> f64 {
        tan(self)
    }
    #[inline(always)]
    fn sin_medium(self) -> f64 {
        sin_reduced::<false>(self)
    }
    #[inline(always)]
    fn cos_medium(self) -> f64 {
        cos_reduced::<false>(self)
    }
    #[inline(always)]
    fn tan_medium(self) -> f64 {
        tan_reduced::<false>(self)
    }
    #[inline(always)]
    fn trig_needs_full(self) -> bool {
        trig_needs_full(self)
    }
}

impl Vector for f32 {
    #[inline(always)]
    fn exp_vector(self) -> f32 {
        exp_f32(self)
    }
    #[inline(always)]
    fn log_vector(self) -> f32 {
        log_f32(self)
    }
    #[inline(always)]
    fn tanh_vector(self) -> f32 {
        tanh_f32(self)
    }
    #[inline(always)]
    fn exp2_vector(self) -> f32 {
        exp2_f32(self)
    }
    #[inline(always)]
    fn log2_vector(self) -> f32 {
        log2_f32(self)
    }
    #[inline(always)]
    fn log10_vector(self) -> f32 {
        log10_f32(self)
    }
    #[inline(always)]
    fn expm1_vector(self) -> f32 {
        expm1_f32(self)
    }
    #[inline(always)]
    fn log1p_vector(self) -> f32 {
        log1p_f32(self)
    }
    #[inline(always)]
    fn sinh_vector(self) -> f32 {
        sinh_f32(self)
    }
    #[inline(always)]
    fn cosh_vector(self) -> f32 {
        cosh_f32(self)
    }
    #[inline(always)]
    fn arctanh_vector(self) -> f32 {
        arctanh_f32(self)
    }
    #[inline(always)]
    fn arcsinh_vector(self) -> f32 {
        arcsinh_f32(self)
    }
    #[inline(always)]
    fn arccosh_vector(self) -> f32 {
        arccosh_f32(self)
    }
    #[inline(always)]
    fn cbrt_vector(self) -> f32 {
        cbrt_f32(self)
    }
    #[inline(always)]
    fn arctan_vector(self) -> f32 {
        arctan_f32(self)
    }
    #[inline(always)]
    fn arcsin_vector(self) -> f32 {
        arcsin_f32(self)
    }
    #[inline(always)]
    fn arccos_vector(self) -> f32 {
        arccos_f32(self)
    }
    #[inline(always)]
    fn arctan2_vector(self, x: f32) -> f32 {
        arctan2_f32(self, x)
    }
    #[inline(always)]
    fn sin_vector(self) -> f32 {
        sin_f32(self)
    }
    #[inline(always)]
    fn cos_vector(self) -> f32 {
        cos_f32(self)
    }
    #[inline(always)]
    fn tan_vector(self) -> f32 {
        tan_f32(self)
    }
    #[inline(always)]
    fn sin_medium(self) -> f32 {
        sin_reduced_f32::<false>(self)
    }
    #[inline(always)]
    fn cos_medium(self) -> f32 {
        cos_reduced_f32::<false>(self)
    }
    #[inline(always)]
    fn tan_medium(self) -> f32 {
        tan_reduced_f32::<false>(self)
    }
    #[inline(always)]
    fn trig_needs_full(self) -> bool {
        trig_needs_full(self as f64)
    }
}

/// Rounds to an integer when added and subtracted again: `1.5 * 2^52`.
const SHIFT: f64 = 6755399441055744.0;

/// Whether `x` is neither infinite nor NaN. On the bits: float comparisons with NaN raise the
/// invalid error in vector code.
#[inline(always)]
fn finite(x: f64) -> bool {
    const EXPONENT: u64 = 0x7ff0_0000_0000_0000;
    x.to_bits() & EXPONENT != EXPONENT
}

/// `2^k` for an integer `k` in `-1022..=1023` held as a float.
#[inline(always)]
fn pow2(k: f64) -> f64 {
    // The low bits of `k + SHIFT` are `k`; add the exponent bias and move them into place.
    f64::from_bits(((k + SHIFT).to_bits().wrapping_add(1023)) << 52)
}

/// `e^x`, within 1 ULP, with the floating point errors of the C library: overflow above
/// 709.78, underflow below -708.4, none for infinities and NaN.
#[inline(always)]
pub fn exp(x: f64) -> f64 {
    exp_scaled(x, false)
}

/// `e^x / 2`, within 1 ULP, finite up to 710.47 where `e^x` itself is not: for `sinh` and `cosh`.
#[inline(always)]
fn exp_half(x: f64) -> f64 {
    exp_scaled(x, true)
}

/// [`exp`], or `e^x / 2` when `halved`.
#[inline(always)]
fn exp_scaled(x: f64, halved: bool) -> f64 {
    const LOG2E: f64 = std::f64::consts::LOG2_E;
    // ln 2 in two parts; `k * LN2_HI` is exact for the `k` that occur.
    const LN2_HI: f64 = 0.6931471803691238;
    const LN2_LO: f64 = 1.9082149292705877e-10;
    let special = !finite(x);
    // Beyond these the result is 0 or infinity anyway, with the same errors.
    // Clamped after the select: max and min raise the invalid flag even for a quiet NaN.
    // e^x rounds to 1 for |x| < 2^-54; 0 there keeps r^2 from underflowing for subnormal x.
    let tiny = x.to_bits() << 1 < 2f64.powi(-60).to_bits() << 1;
    let y =
        (if special || tiny { 0.0 } else { x }).clamp(-746.0, if halved { 711.0 } else { 710.0 });
    let k = (y * LOG2E + SHIFT) - SHIFT;
    let r_hi = y - k * LN2_HI; // exact
    let r_lo = -k * LN2_LO;
    let r = r_hi + r_lo;
    // e^r = 1 + r + r^2 q(r) for |r| <= ln(2) / 2, where q is the Taylor series up to r^13,
    // exact to well under 1 ULP. Estrin's scheme: short chains that run side by side.
    const Q: [f64; 12] = [
        1.0 / 2.0,
        1.0 / 6.0,
        1.0 / 24.0,
        1.0 / 120.0,
        1.0 / 720.0,
        1.0 / 5040.0,
        1.0 / 40320.0,
        1.0 / 362880.0,
        1.0 / 3628800.0,
        1.0 / 39916800.0,
        1.0 / 479001600.0,
        1.0 / 6227020800.0,
    ];
    let r2 = r * r;
    let r4 = r2 * r2;
    // `mul_add` is one instruction with FMA, which the vector loops have.
    // A macro, not a closure: a closure can end up a function of its own, compiled without FMA.
    macro_rules! pair {
        ($i:expr) => {
            Q[$i + 1].mul_add(r, Q[$i])
        };
    }
    let (a, b, c) = (pair!(0), pair!(2), pair!(4));
    let (d, e, f) = (pair!(6), pair!(8), pair!(10));
    let q = r4.mul_add(d.mul_add(r2, c), b.mul_add(r2, a));
    let q = (r4 * r4).mul_add(f.mul_add(r2, e), q);
    // 1 + r_hi exactly as h + l (|r_hi| < 1), then the small terms, so that only the last
    // addition rounds: nearly always the correctly rounded result, like the C library.
    let h = 1.0 + r_hi;
    let l = (1.0 - h) + r_hi;
    let p = h + (l + r2.mul_add(q, r_lo));
    // 2^k in two steps, each a normal number, so that only the last step rounds.
    let k = if halved { k - 1.0 } else { k };
    let half = (k * 0.5 + SHIFT) - SHIFT;
    let e = p * pow2(half) * pow2(k - half);
    // e^inf = inf, e^-inf = 0, e^NaN = NaN.
    let edge = if x.to_bits() == f64::NEG_INFINITY.to_bits() {
        0.0
    } else {
        x
    };
    if special { edge } else { e }
}

/// [`exp`] for `f32`, in `f32` arithmetic, so that twice as many fit in a vector. Within 1 ULP.
#[inline(always)]
pub fn exp_f32(x: f32) -> f32 {
    const SHIFT: f32 = 12582912.0; // 1.5 * 2^23
    const EXPONENT: u32 = 0x7f80_0000;
    const LN2_HI: f32 = 355.0 / 512.0; // exact, so k * LN2_HI is too
    const LN2_LO: f32 = -2.121_944_4e-4;
    let pow2 = |k: f32| f32::from_bits(((k + SHIFT).to_bits().wrapping_add(127)) << 23);
    let special = x.to_bits() & EXPONENT == EXPONENT;
    // Unlike for f64, NumPy warns about underflow for subnormal x, as this does.
    let y = (if special { 0.0 } else { x }).clamp(-104.0, 89.0);
    let k = (y * std::f32::consts::LOG2_E + SHIFT) - SHIFT;
    let r = k.mul_add(-LN2_LO, k.mul_add(-LN2_HI, y));
    // The Taylor series up to r^7 for |r| <= ln(2) / 2.
    let q = r.mul_add(1.0 / 5040.0, 1.0 / 720.0);
    let q = q.mul_add(r, 1.0 / 120.0).mul_add(r, 1.0 / 24.0);
    let q = q.mul_add(r, 1.0 / 6.0).mul_add(r, 0.5);
    let p = 1.0 + (r * r).mul_add(q, r);
    let half = (k * 0.5 + SHIFT) - SHIFT;
    let e = p * pow2(half) * pow2(k - half);
    let edge = if x.to_bits() == f32::NEG_INFINITY.to_bits() {
        0.0
    } else {
        x
    };
    if special { edge } else { e }
}

/// `ln x`, within 1 ULP: fdlibm's method, `x = 2^k (1 + f)` and a polynomial in `f / (2 + f)`.
/// Zero gives -inf and the divide error, negative numbers NaN and the invalid error.
#[inline(always)]
pub fn log(x: f64) -> f64 {
    const LN2_HI: f64 = f64::from_bits(0x3fe6_2e42_fee0_0000);
    const LN2_LO: f64 = f64::from_bits(0x3dea_39ef_3579_3c76);
    const LG: [u64; 7] = [
        0x3fe5_5555_5555_5593,
        0x3fd9_9999_9997_fa04,
        0x3fd2_4924_9422_9359,
        0x3fcc_71c5_1d8e_78af,
        0x3fc7_4664_96cb_03de,
        0x3fc3_9a09_d078_c69f,
        0x3fc2_f112_df3e_5244,
    ];
    let lg = |i: usize| f64::from_bits(LG[i]);
    let bits = x.to_bits();
    // Zero, negative, infinite or NaN; on the bits, since comparisons raise errors for NaN.
    let special = bits.wrapping_sub(1) >= f64::MAX.to_bits();
    let zero = bits << 1 == 0;
    // A subnormal x is its mantissa times 2^-1074. The mantissa is converted from an integer, which
    // raises no errors on any lane: float arithmetic on it would, as the compiler runs it on
    // every lane, also on huge numbers.
    let subnormal = bits < f64::MIN_POSITIVE.to_bits();
    const MANTISSA: u64 = 0x000f_ffff_ffff_ffff;
    let whole = (bits & MANTISSA) as f64;
    let y = if subnormal { whole.to_bits() } else { bits };
    // y = 2^k m with m in [sqrt(2)/2, sqrt(2)), whatever the bits of x.
    let hi = y.wrapping_add((0x3ff0_0000 - 0x3fe6_a09e) << 32);
    let m = f64::from_bits((hi & MANTISSA) + (0x3fe6_a09e << 32));
    // The exponent field as a float, without an integer conversion, which AVX2 lacks.
    const TWO52: u64 = 0x4330_0000_0000_0000;
    let field = f64::from_bits((hi >> 52) | TWO52) - f64::from_bits(TWO52);
    let k = field - if subnormal { 1023.0 + 1074.0 } else { 1023.0 };
    let f = m - 1.0;
    let hfsq = 0.5 * f * f;
    let s = f / (2.0 + f);
    let z = s * s;
    let w = z * z;
    let t1 = w * lg(5).mul_add(w, lg(3)).mul_add(w, lg(1));
    let t2 = z * lg(6).mul_add(w, lg(4)).mul_add(w, lg(2)).mul_add(w, lg(0));
    let r = t2 + t1;
    let v = s * (hfsq + r) + k * LN2_LO - hfsq + f + k * LN2_HI;
    // ln(±0) = -inf with the divide error, ln of a negative NaN with the invalid error,
    // ln(inf) = inf, ln(NaN) = NaN. Every lane computes it; the others on m, which is harmless
    // and, unlike a constant, keeps the compiler from computing it on x.
    let edge = -1.0 / (if zero { x.abs() } else { m }) + (if special { x } else { m }).sqrt();
    if special { edge } else { v }
}

/// [`log`] for `f32`, in `f32` arithmetic. Within 1 ULP.
#[inline(always)]
pub fn log_f32(x: f32) -> f32 {
    const LN2_HI: f32 = f32::from_bits(0x3f31_7180);
    const LN2_LO: f32 = f32::from_bits(0x3717_f7d1);
    const LG: [f32; 4] = [
        0xaaaaaa as f32 / (1 << 24) as f32,
        0xccce13 as f32 / (1 << 25) as f32,
        0x91e9ee as f32 / (1 << 25) as f32,
        0xf89e26 as f32 / (1 << 26) as f32,
    ];
    let bits = x.to_bits();
    let special = bits.wrapping_sub(1) >= f32::MAX.to_bits();
    let zero = bits << 1 == 0;
    let subnormal = bits < f32::MIN_POSITIVE.to_bits();
    const MANTISSA: u32 = 0x007f_ffff;
    let whole = (bits & MANTISSA) as f32;
    let y = if subnormal { whole.to_bits() } else { bits };
    let hi = y.wrapping_add(0x3f80_0000 - 0x3f35_04f3);
    let m = f32::from_bits((hi & MANTISSA) + 0x3f35_04f3);
    const TWO23: u32 = 0x4b00_0000;
    let field = f32::from_bits((hi >> 23) | TWO23) - f32::from_bits(TWO23);
    let k = field - if subnormal { 127.0 + 149.0 } else { 127.0 };
    let f = m - 1.0;
    let s = f / (2.0 + f);
    let z = s * s;
    let w = z * z;
    let t1 = w * LG[3].mul_add(w, LG[1]);
    let t2 = z * LG[2].mul_add(w, LG[0]);
    let r = t2 + t1;
    let hfsq = 0.5 * f * f;
    let v = s * (hfsq + r) + k * LN2_LO - hfsq + f + k * LN2_HI;
    let edge = -1.0 / (if zero { x.abs() } else { m }) + (if special { x } else { m }).sqrt();
    if special { edge } else { v }
}

/// `2^x`, within 1 ULP, with the floating point errors of the C library: overflow from 1024,
/// underflow below -1022, none for infinities and NaN. [`exp`]'s method, with `x = k + r` exact
/// and `r ln 2` carried in two parts.
#[inline(always)]
pub fn exp2(x: f64) -> f64 {
    const LN2: f64 = std::f64::consts::LN_2;
    // ln 2 - LN2.
    const LN2_TAIL: f64 = 2.3190468138462996e-17;
    let special = !finite(x);
    // 2^x rounds to 1 for |x| < 2^-54; 0 there keeps r ln 2 from underflowing for subnormal x.
    let tiny = x.to_bits() << 1 < 2f64.powi(-60).to_bits() << 1;
    let y = (if special || tiny { 0.0 } else { x }).clamp(-1080.0, 1030.0);
    let k = (y + SHIFT) - SHIFT;
    let r = y - k; // exact, |r| <= 1/2
    let r_hi = r * LN2;
    let r_lo = r.mul_add(LN2, -r_hi) + r * LN2_TAIL;
    let t = r_hi + r_lo;
    const Q: [f64; 12] = [
        1.0 / 2.0,
        1.0 / 6.0,
        1.0 / 24.0,
        1.0 / 120.0,
        1.0 / 720.0,
        1.0 / 5040.0,
        1.0 / 40320.0,
        1.0 / 362880.0,
        1.0 / 3628800.0,
        1.0 / 39916800.0,
        1.0 / 479001600.0,
        1.0 / 6227020800.0,
    ];
    let t2 = t * t;
    let t4 = t2 * t2;
    // A macro, not a closure: a closure can end up a function of its own, compiled without FMA.
    macro_rules! pair {
        ($i:expr) => {
            Q[$i + 1].mul_add(t, Q[$i])
        };
    }
    let (a, b, c) = (pair!(0), pair!(2), pair!(4));
    let (d, e, f) = (pair!(6), pair!(8), pair!(10));
    let q = t4.mul_add(d.mul_add(t2, c), b.mul_add(t2, a));
    let q = (t4 * t4).mul_add(f.mul_add(t2, e), q);
    let h = 1.0 + r_hi;
    let l = (1.0 - h) + r_hi;
    let p = h + (l + t2.mul_add(q, r_lo));
    let half = (k * 0.5 + SHIFT) - SHIFT;
    let e = p * pow2(half) * pow2(k - half);
    let edge = if x.to_bits() == f64::NEG_INFINITY.to_bits() {
        0.0
    } else {
        x
    };
    if special { edge } else { e }
}

/// `x = 2^k (1 + f)` with `1 + f` in `[sqrt(2)/2, sqrt(2))`, for [`log2`], [`log10`] and
/// [`log1p`]; and the result for zero, negative, infinite and NaN `x`, with the C library's
/// errors (divide for zero, invalid for negative numbers), which is the answer when `special`.
/// Returns `(k, f, edge, special)`.
#[inline(always)]
fn log_reduce(x: f64) -> (f64, f64, f64, bool) {
    let bits = x.to_bits();
    let special = bits.wrapping_sub(1) >= f64::MAX.to_bits();
    let zero = bits << 1 == 0;
    let subnormal = bits < f64::MIN_POSITIVE.to_bits();
    const MANTISSA: u64 = 0x000f_ffff_ffff_ffff;
    let whole = (bits & MANTISSA) as f64;
    let y = if subnormal { whole.to_bits() } else { bits };
    let hi = y.wrapping_add((0x3ff0_0000 - 0x3fe6_a09e) << 32);
    let m = f64::from_bits((hi & MANTISSA) + (0x3fe6_a09e << 32));
    const TWO52: u64 = 0x4330_0000_0000_0000;
    let field = f64::from_bits((hi >> 52) | TWO52) - f64::from_bits(TWO52);
    let k = field - if subnormal { 1023.0 + 1074.0 } else { 1023.0 };
    let edge = -1.0 / (if zero { x.abs() } else { m }) + (if special { x } else { m }).sqrt();
    (k, m - 1.0, edge, special)
}

/// `hfsq = f^2 / 2` and `s (hfsq + R)`, the rest of `ln(1 + f) = f - hfsq + s (hfsq + R)` for
/// `1 + f` in `[sqrt(2)/2, sqrt(2))`: fdlibm's polynomial in `s = f / (2 + f)`.
#[inline(always)]
fn log_tail(f: f64) -> (f64, f64) {
    const LG: [u64; 7] = [
        0x3fe5_5555_5555_5593,
        0x3fd9_9999_9997_fa04,
        0x3fd2_4924_9422_9359,
        0x3fcc_71c5_1d8e_78af,
        0x3fc7_4664_96cb_03de,
        0x3fc3_9a09_d078_c69f,
        0x3fc2_f112_df3e_5244,
    ];
    let lg = |i: usize| f64::from_bits(LG[i]);
    let hfsq = 0.5 * f * f;
    let s = f / (2.0 + f);
    let z = s * s;
    let w = z * z;
    let t1 = w * lg(5).mul_add(w, lg(3)).mul_add(w, lg(1));
    let t2 = z * lg(6).mul_add(w, lg(4)).mul_add(w, lg(2)).mul_add(w, lg(0));
    (hfsq, s * (hfsq + (t2 + t1)))
}

/// `log2 x`, within 1 ULP: fdlibm's `log2`, `ln(1 + f)` split into a high part of 32 bits and the
/// rest, each multiplied by `1 / ln 2` in two parts. Exact for powers of 2. Errors as [`log`].
#[inline(always)]
pub fn log2(x: f64) -> f64 {
    const IVLN2_HI: f64 = f64::from_bits(0x3ff7_1547_6520_0000);
    const IVLN2_LO: f64 = f64::from_bits(0x3de7_05fc_2eef_a200);
    let (k, f, edge, special) = log_reduce(x);
    let (hfsq, tail) = log_tail(f);
    let hi = f64::from_bits((f - hfsq).to_bits() & 0xffff_ffff_0000_0000);
    let lo = (f - hi) - hfsq + tail;
    let val_hi = hi * IVLN2_HI;
    let val_lo = (lo + hi) * IVLN2_LO + lo * IVLN2_HI;
    let w = k + val_hi;
    let val_lo = val_lo + ((k - w) + val_hi);
    let v = val_lo + w;
    if special { edge } else { v }
}

/// `log10 x`, within 1 ULP: fdlibm's `log10`, as [`log2`] with `log10(2) k` in two parts too.
#[inline(always)]
pub fn log10(x: f64) -> f64 {
    const IVLN10_HI: f64 = f64::from_bits(0x3fdb_cb7b_1520_0000);
    const IVLN10_LO: f64 = f64::from_bits(0x3dbb_9438_ca9a_add5);
    const LOG10_2_HI: f64 = f64::from_bits(0x3fd3_4413_509f_6000);
    const LOG10_2_LO: f64 = f64::from_bits(0x3d59_fef3_11f1_2b36);
    let (k, f, edge, special) = log_reduce(x);
    let (hfsq, tail) = log_tail(f);
    let hi = f64::from_bits((f - hfsq).to_bits() & 0xffff_ffff_0000_0000);
    let lo = (f - hi) - hfsq + tail;
    let val_hi = hi * IVLN10_HI;
    let y = k * LOG10_2_HI;
    let val_lo = k * LOG10_2_LO + (lo + hi) * IVLN10_LO + lo * IVLN10_HI;
    let w = y + val_hi;
    let val_lo = val_lo + ((y - w) + val_hi);
    let v = val_lo + w;
    if special { edge } else { v }
}

/// `q(r)` with `e^r = 1 + r + r^2 q(r)` for `|r| <= ln(2) / 2`: the Taylor series up to `r^13`,
/// as in [`exp`].
#[inline(always)]
fn exp_q(r: f64) -> f64 {
    const Q: [f64; 12] = [
        1.0 / 2.0,
        1.0 / 6.0,
        1.0 / 24.0,
        1.0 / 120.0,
        1.0 / 720.0,
        1.0 / 5040.0,
        1.0 / 40320.0,
        1.0 / 362880.0,
        1.0 / 3628800.0,
        1.0 / 39916800.0,
        1.0 / 479001600.0,
        1.0 / 6227020800.0,
    ];
    let r2 = r * r;
    let r4 = r2 * r2;
    // A macro, not a closure: a closure can end up a function of its own, compiled without FMA.
    macro_rules! pair {
        ($i:expr) => {
            Q[$i + 1].mul_add(r, Q[$i])
        };
    }
    let (a, b, c) = (pair!(0), pair!(2), pair!(4));
    let (d, e, f) = (pair!(6), pair!(8), pair!(10));
    let q = r4.mul_add(d.mul_add(r2, c), b.mul_add(r2, a));
    (r4 * r4).mul_add(f.mul_add(r2, e), q)
}

/// Whether `|x| < 2^-54`, on the bits: there `expm1`, `log1p`, `sinh` and the like are `x` itself,
/// without the underflow error that NumPy does not report either.
#[inline(always)]
fn below_2_54(x: f64) -> bool {
    x.to_bits() << 1 < 0x3c90_0000_0000_0000 << 1
}

/// `e^x - 1`, within 1 ULP: `x = k ln 2 + r` and `2^k (e^r - 1) + (2^k - 1)` added in two parts
/// from -40 to 36; `e^x - 1` from [`exp`] above, where the 1 is below half an ULP of the
/// result, and -1 below. Overflow from 709.79, as the C library; no errors otherwise.
#[inline(always)]
pub fn expm1(x: f64) -> f64 {
    const LOG2E: f64 = std::f64::consts::LOG2_E;
    const LN2_HI: f64 = 0.6931471803691238;
    const LN2_LO: f64 = 1.9082149292705877e-10;
    let special = !finite(x);
    let tiny = below_2_54(x);
    let safe = if special || tiny { 0.0 } else { x };
    let y = safe.clamp(-40.0, 36.0);
    let k = (y * LOG2E + SHIFT) - SHIFT;
    let r_hi = y - k * LN2_HI; // exact
    let r_lo = -k * LN2_LO;
    let r = r_hi + r_lo;
    // e^r - 1 = r_hi + (r_lo + r^2 q).
    let p_lo = r_lo + (r * r) * exp_q(r);
    // 2^k - 1 is exact for k >= -53, and off by less than a quarter ULP of the result below.
    let s = pow2(k);
    let (a, b) = (s - 1.0, s * r_hi);
    let sum = a + b;
    let bb = sum - a;
    let err = (a - (sum - bb)) + (b - bb);
    let mid = sum + (err + s * p_lo);
    let big = exp(safe.max(36.0)) - 1.0;
    let edge = if x.to_bits() == f64::NEG_INFINITY.to_bits() {
        -1.0
    } else {
        x
    };
    let v = if safe > 36.0 {
        big
    } else if safe < -40.0 {
        -1.0
    } else {
        mid
    };
    if special || tiny { edge } else { v }
}

/// `ln(1 + x)`, within 1 ULP: fdlibm's `log1p`, `1 + x = 2^k (1 + f)` with the rounding of `1 + x`
/// carried as a correction `c`. -1 gives -inf and the divide error, below -1 NaN and the invalid
/// error, as in the C library.
#[inline(always)]
pub fn log1p(x: f64) -> f64 {
    const LN2_HI: f64 = f64::from_bits(0x3fe6_2e42_fee0_0000);
    const LN2_LO: f64 = f64::from_bits(0x3dea_39ef_3579_3c76);
    let tiny = below_2_54(x);
    // NaN, infinities and x <= -1 go to `log_reduce`'s edge through u.
    let u = 1.0 + if tiny { 0.0 } else { x };
    let (k, f_u, edge, special) = log_reduce(u);
    let plain = k == 0.0;
    // With k = 0, 1 + f is 1 + x itself, exactly; else f of u and the rounding of u as c.
    let f = if plain { x } else { f_u };
    // The exact one of the two differences: `u - 1` up to k = 1, `u - x` from k = 2 on.
    let up = k >= 2.0;
    // On numbers that raise no errors where c is not used: at the edges, and from k = 54 on,
    // where 1 / u could be subnormal and raise the underflow error.
    let (us, xs) = if special || k >= 54.0 {
        (2.0, 1.0)
    } else {
        (u, x)
    };
    let c = (if up { 1.0 - (us - xs) } else { xs - (us - 1.0) }) / us;
    // From k = 54 on, x is u.
    let c = if plain || special || k >= 54.0 {
        0.0
    } else {
        c
    };
    let f = if special || tiny { 0.0 } else { f };
    let (hfsq, tail) = log_tail(f);
    let v = k * LN2_HI + (f - (hfsq - (tail + (k * LN2_LO + c))));
    if tiny {
        x
    } else if special {
        edge
    } else {
        v
    }
}

/// `sinh x`: its Taylor series below 1, fdlibm's `(t + t / (t + 1)) / 2` on `t = expm1(|x|)`
/// below 22 and `e^|x| / 2` above, which overflows where `sinh` does.
#[inline(always)]
pub fn sinh(x: f64) -> f64 {
    let special = !finite(x);
    let tiny = below_2_54(x);
    let a = if special || tiny { 1.0 } else { x.abs() };
    // Below 1, the Taylor series up to x^21: x + x^3 P(x^2), rounded once.
    let s = a.min(1.0);
    let z = s * s;
    const P: [f64; 10] = [
        1.0 / 6.0,
        1.0 / 120.0,
        1.0 / 5040.0,
        1.0 / 362880.0,
        1.0 / 39916800.0,
        1.0 / 6227020800.0,
        1.0 / 1307674368000.0,
        1.0 / 355687428096000.0,
        1.0 / 121645100408832000.0,
        1.0 / 51090942171709440000.0,
    ];
    let z2 = z * z;
    // A macro, not a closure: a closure can end up a function of its own, compiled without FMA.
    macro_rules! pair {
        ($i:expr) => {
            P[$i + 1].mul_add(z, P[$i])
        };
    }
    let (p0, p1, p2, p3, p4) = (pair!(0), pair!(2), pair!(4), pair!(6), pair!(8));
    let z4 = z2 * z2;
    let p = z4.mul_add(z4.mul_add(p4, p3.mul_add(z2, p2)), p1.mul_add(z2, p0));
    let small = (s * z).mul_add(p, s);
    let t = expm1(a.clamp(1.0, 22.0));
    let mid = 0.5 * (t + t / (t + 1.0));
    let large = exp_half(a.max(22.0));
    let v = if a < 1.0 {
        small
    } else if a < 22.0 {
        mid
    } else {
        large
    };
    if special || tiny { x } else { v.copysign(x) }
}

/// `cosh x`: fdlibm's formulas, `1 + t^2 / (2 (1 + t))` with `t = expm1(|x|)` below ln(2)/2,
/// `(e^|x| + 1/e^|x|) / 2` below 22 and `e^|x| / 2` above.
#[inline(always)]
pub fn cosh(x: f64) -> f64 {
    let special = !finite(x);
    let a = if special { 1.0 } else { x.abs() };
    // Below 2^-27 the result is 1, which 2^-27 gives too, without underflow in t^2.
    let t = expm1(a.clamp(7.450580596923828e-9, 0.35));
    let small = 1.0 + t * t / (2.0 * (1.0 + t));
    let e = exp(a.min(22.0));
    let mid = 0.5 * e + 0.5 / e;
    let large = exp_half(a.max(22.0));
    let v = if a < 0.3465735902799726 {
        small
    } else if a < 22.0 {
        mid
    } else {
        large
    };
    // cosh(±inf) = inf, cosh(NaN) = NaN.
    if special { x.abs() } else { v }
}

/// `artanh x`: fdlibm's `0.5 log1p(2x + 2x^2 / (1 - x))` below 0.5 and `0.5 log1p(2x / (1 - x))`
/// above. ±1 give ±inf and the divide error, beyond ±1 NaN and the invalid error.
#[inline(always)]
pub fn arctanh(x: f64) -> f64 {
    let tiny = below_2_54(x);
    let a = f64::from_bits(x.to_bits() & !(1 << 63));
    let b = if tiny { 0.25 } else { a };
    // On the bits: comparisons with NaN raise the invalid error. At 1, 2b / (1 - b) is inf with
    // the divide error, beyond 1 a negative number or NaN that log1p meets with the invalid error.
    let small = b.to_bits() < 0.5f64.to_bits();
    // One division for both: `2b^2 / (1 - b)`, plus 2b, below 0.5 and `2b / (1 - b)` above.
    let d = (if small { 2.0 * b * b } else { 2.0 * b }) / (1.0 - b);
    let arg = if small { 2.0 * b + d } else { d };
    let v = 0.5 * log1p(arg);
    if tiny { x } else { v.copysign(x) }
}

/// `arsinh x`: fdlibm's `log1p(|x| + x^2 / (1 + sqrt(1 + x^2)))` up to 2,
/// `log(2|x| + 1 / (sqrt(x^2 + 1) + |x|))` up to 2^28 and `log(|x|) + ln 2` above.
#[inline(always)]
pub fn arcsinh(x: f64) -> f64 {
    let special = !finite(x);
    let tiny = below_2_54(x);
    let a = if special || tiny { 1.0 } else { x.abs() };
    // One log1p for all three: of `|x| + x^2 / (1 + sqrt(1 + x^2))` up to 2, of
    // `2|x| + 1 / (sqrt(x^2 + 1) + |x|) - 1` (at least 3.2, so the 1 costs nothing) up to 2^28,
    // and of `|x| - 1`, plus ln 2, above.
    // One square root and one division for the first two: `sqrt(1 + u^2)` of u = |x| up to 2
    // and of |x| up to 2^28 above, then `u^2 / (1 + sqrt)` or `1 / (sqrt + u)`.
    let near = a <= 2.0;
    let u = if near { a } else { a.min(268435456.0) };
    let r = (u * u + 1.0).sqrt();
    let d = if near { u * u } else { 1.0 } / if near { 1.0 + r } else { r + u };
    let arg = if near {
        u + d
    } else if a < 268435456.0 {
        (2.0 * u + d) - 1.0
    } else {
        a - 1.0
    };
    let v = log1p(arg)
        + if a < 268435456.0 {
            0.0
        } else {
            std::f64::consts::LN_2
        };
    if special || tiny { x } else { v.copysign(x) }
}

/// `arcosh x`: fdlibm's `log1p(t + sqrt(2t + t^2))` with `t = x - 1` up to 2,
/// `log(2x - 1 / (x + sqrt(x^2 - 1)))` up to 2^28 and `log(x) + ln 2` above. NaN and the invalid
/// error below 1.
#[inline(always)]
pub fn arccosh(x: f64) -> f64 {
    let bits = x.to_bits();
    // NaN, -inf, negative numbers and below 1 through sqrt, which raises invalid; +inf is itself.
    let below = bits.wrapping_sub(1) >= f64::MAX.to_bits() || x.to_bits() < 1f64.to_bits();
    let a = if below { 1.0 } else { x }.min(f64::MAX);
    // One log1p for all three: of `t + sqrt(2t + t^2)` with `t = x - 1` up to 2, with the sum
    // and the square root in two parts each, which the steep start of arcosh would otherwise
    // magnify; of `2x - 1 / (x + sqrt(x^2 - 1)) - 1` up to 2^28; of `x - 1`, plus ln 2, above.
    // One square root and one division for the first two: of q = 2t + t^2 up to 2, with
    // `(q - r^2) / 2r` the low part of the root, and of `x^2 - 1` up to 2^28, with `1 / (x + r)`.
    let near = a <= 2.0;
    let t = a.min(2.0) - 1.0;
    let q = t.mul_add(t, 2.0 * t);
    let m = a.clamp(2.0, 268435456.0);
    let r = (if near { q } else { m * m - 1.0 }).sqrt();
    let quot = if near { (-r).mul_add(r, q) } else { 1.0 }
        / if near {
            (2.0 * r).max(f64::MIN_POSITIVE)
        } else {
            m + r
        };
    let hi = t + r;
    let lo = (r - (hi - t)) + quot;
    let mid = (2.0 * m - quot) - 1.0;
    let large = a - 1.0;
    let arg = if near {
        hi
    } else if a < 268435456.0 {
        mid
    } else {
        large
    };
    let v = log1p(arg)
        + if near {
            lo / (1.0 + hi)
        } else if a < 268435456.0 {
            0.0
        } else {
            std::f64::consts::LN_2
        };
    let edge = if bits == f64::INFINITY.to_bits() {
        x
    } else {
        (x - 1.0).sqrt() + x
    };
    if below || bits == f64::INFINITY.to_bits() {
        edge
    } else {
        v
    }
}

/// [`expm1`] for `f32`, through `f64`: within 1 ULP, and the errors of an `f32` result.
#[inline(always)]
pub fn expm1_f32(x: f32) -> f32 {
    expm1(x as f64) as f32
}

/// [`log1p`] for `f32`, through `f64`.
#[inline(always)]
pub fn log1p_f32(x: f32) -> f32 {
    log1p(x as f64) as f32
}

/// [`sinh`] for `f32`, through `f64`.
#[inline(always)]
pub fn sinh_f32(x: f32) -> f32 {
    sinh(x as f64) as f32
}

/// [`cosh`] for `f32`, through `f64`.
#[inline(always)]
pub fn cosh_f32(x: f32) -> f32 {
    cosh(x as f64) as f32
}

/// [`arctanh`] for `f32`, through `f64`.
#[inline(always)]
pub fn arctanh_f32(x: f32) -> f32 {
    arctanh(x as f64) as f32
}

/// [`arcsinh`] for `f32`, through `f64`.
#[inline(always)]
pub fn arcsinh_f32(x: f32) -> f32 {
    arcsinh(x as f64) as f32
}

/// [`arccosh`] for `f32`, through `f64`.
#[inline(always)]
pub fn arccosh_f32(x: f32) -> f32 {
    arccosh(x as f64) as f32
}

/// `x^(1/3)`, within 0.67 ULP: musl's `cbrt`, a first guess from dividing the exponent by 3, a
/// polynomial to 23 bits and one Newton step. Subnormal numbers are taken as their mantissa
/// times 2^-1074, whose cube root is exact to scale. No errors, as in the C library.
#[inline(always)]
pub fn cbrt(x: f64) -> f64 {
    const B1: u32 = 715_094_163; // (1023 - 1023/3 - 0.03306235651) * 2^20
    const P0: f64 = 1.87595182427177;
    const P1: f64 = -1.8849797954337717;
    const P2: f64 = 1.6214297201053545;
    const P3: f64 = -0.758397934778766;
    const P4: f64 = 0.14599619288661245;
    const SIGN: u64 = 1 << 63;
    let bits = x.to_bits();
    let abs = bits & !SIGN;
    // 0, infinities and NaN are themselves.
    let special = abs == 0 || abs >= f64::INFINITY.to_bits();
    let subnormal = abs < f64::MIN_POSITIVE.to_bits();
    // The mantissa of a subnormal number through an integer conversion, which raises no errors.
    let whole = (abs & 0x000f_ffff_ffff_ffff) as f64;
    let a = f64::from_bits(if special {
        1f64.to_bits()
    } else if subnormal {
        whole.to_bits()
    } else {
        abs
    });
    let hx = (a.to_bits() >> 32) as u32;
    let t = f64::from_bits(((hx / 3 + B1) as u64) << 32);
    let r = (t * t) * (t / a);
    let t = t * ((P0 + r * (P1 + r * P2)) + ((r * r) * r) * (P3 + r * P4));
    // Rounded away from 0 to 23 bits, so that t^3 is exact and the step below rounds once.
    let t = f64::from_bits((t.to_bits() + 0x8000_0000) & 0xffff_ffff_c000_0000);
    let s = t * t;
    let r = a / s;
    let w = t + t;
    let r = (r - t) / (w + r);
    let t = t + t * r;
    // 2^-1074 = (2^-358)^3.
    let t = if subnormal {
        t * f64::from_bits(0x2990_0000_0000_0000)
    } else {
        t
    };
    if special {
        x
    } else {
        f64::from_bits(t.to_bits() | (bits & SIGN))
    }
}

/// `atan x`, within 1 ULP: fdlibm's, `|x|` reduced to below 7/16 with one of four reference
/// points (`atan` of 1/2, 1, 3/2 and infinity in two parts each) and a polynomial of degree 22.
/// No errors: `x` itself below 2^-27.
#[inline(always)]
pub fn arctan(x: f64) -> f64 {
    arctan_plus(x, 0.0)
}

/// [`arctan`] of `x`, plus `c`, a small correction to the result for `x > 0` that is added before
/// the last rounding: `atan(x + d) = atan(x) + d / (1 + x^2)` for the low part `d` of a ratio.
#[inline(always)]
fn arctan_plus(x: f64, c: f64) -> f64 {
    const ATANHI: [f64; 4] = [
        0.4636476090008061,
        std::f64::consts::FRAC_PI_4,
        0.982793723247329,
        std::f64::consts::FRAC_PI_2,
    ];
    const ATANLO: [f64; 4] = [
        2.2698777452961687e-17,
        3.061616997868383e-17,
        1.3903311031230998e-17,
        6.123233995736766e-17,
    ];
    const AT: [f64; 11] = [
        0.3333333333333293,
        -0.19999999999876483,
        0.14285714272503466,
        -0.11111110405462356,
        0.09090887133436507,
        -0.0769187620504483,
        0.06661073137387531,
        -0.058335701337905735,
        0.049768779946159324,
        -0.036531572744216916,
        0.016285820115365782,
    ];
    let abs = x.to_bits() & !(1 << 63);
    let tiny = abs < 0x3e40_0000_0000_0000; // 2^-27
    // The thresholds on the bits, which order positive numbers and NaN as their values do, and
    // compare without errors for NaN, which takes the last branch and stays NaN. Tiny lanes
    // compute with 2^-27 and huge ones with 2^66 (pi/2 to the last bit, as infinity), whose
    // powers don't underflow.
    let a = f64::from_bits(if abs > f64::INFINITY.to_bits() {
        abs
    } else {
        abs.clamp(0x3e40_0000_0000_0000, 0x4410_0000_0000_0000)
    });
    let (id0, id1, id2) = (
        abs >= 0x3fdc_0000_0000_0000, // 7/16
        abs >= 0x3fe6_0000_0000_0000, // 11/16
        abs >= 0x3ff3_0000_0000_0000, // 19/16
    );
    let id3 = abs >= 0x4003_8000_0000_0000; // 39/16
    // One division for every lane, of the reduction it takes.
    let (num, den) = if id3 {
        (-1.0, a)
    } else if id2 {
        (a - 1.5, 1.0 + 1.5 * a)
    } else if id1 {
        (a - 1.0, a + 1.0)
    } else if id0 {
        (2.0 * a - 1.0, 2.0 + a)
    } else {
        (a, 1.0)
    };
    let y = num / den;
    let z = y * y;
    let w = z * z;
    let s1 = z * (AT[0] + w * (AT[2] + w * (AT[4] + w * (AT[6] + w * (AT[8] + w * AT[10])))));
    let s2 = w * (AT[1] + w * (AT[3] + w * (AT[5] + w * (AT[7] + w * AT[9]))));
    let (hi, lo) = if id3 {
        (ATANHI[3], ATANLO[3])
    } else if id2 {
        (ATANHI[2], ATANLO[2])
    } else if id1 {
        (ATANHI[1], ATANLO[1])
    } else {
        (ATANHI[0], ATANLO[0])
    };
    let near = y - (y * (s1 + s2) - c);
    let far = hi - (((y * (s1 + s2) - lo) - c) - y);
    let v = if id0 { far } else { near };
    // Tiny lanes become x itself, with a product and a sum that are exact. (A select of x here
    // lets the compiler compute them with x itself, whose square underflows.)
    let (keep, add) = if tiny {
        (0.0, f64::from_bits(abs))
    } else {
        (1.0, 0.0)
    };
    let v = v * keep + add;
    f64::from_bits(v.to_bits() | (x.to_bits() & (1 << 63)))
}

/// `atan2(y, x)`, the angle of the point (x, y), within 1 ULP: [`arctan`] of `|y| / |x|`, with the
/// rounding error of the division added back, then moved to the quadrant. The C library's results
/// for zeros, infinities and NaN, and no errors but underflow when the result is that small: a ratio
/// that would overflow or divide by 0 is not computed.
#[inline(always)]
pub fn arctan2(y: f64, x: f64) -> f64 {
    const SIGN: u64 = 1 << 63;
    const INF: u64 = 0x7ff0_0000_0000_0000;
    const PI_HI: f64 = std::f64::consts::PI;
    const PI_LO: f64 = 1.2246467991473532e-16;
    let (yb, xb) = (y.to_bits(), x.to_bits());
    let (ay, ax) = (yb & !SIGN, xb & !SIGN);
    let nan = ay > INF || ax > INF;
    // pi/2: x is 0 (and y isn't), y is infinite (and x isn't), or |y/x| above 2^60. pi/4: both
    // infinite. Exponents compared on the bits, which also order subnormal numbers well enough.
    let both_inf = ay == INF && ax == INF;
    let steep =
        !nan && !both_inf && ay != 0 && (ax == 0 || ay == INF || (ay >> 52) > (ax >> 52) + 60);
    // 0: both 0, or x negative and |y/x| below 2^-60, where the ratio could underflow but pi
    // minus it can't.
    let negative = xb >> 63 == 1;
    let flat =
        !nan && (ay == 0 && ax == 0 || negative && ax != INF && (ax >> 52) > (ay >> 52) + 60);
    let special = nan || both_inf || steep || flat;
    // Both below 2^-400: scaled up by 2^600, exactly, so that the rounding error below stays normal.
    let scale = if ay < 0x26f0_0000_0000_0000 && ax < 0x26f0_0000_0000_0000 {
        2f64.powi(600)
    } else {
        1.0
    };
    let (fy, fx) = if special {
        (1.0, 1.0)
    } else {
        (f64::from_bits(ay) * scale, f64::from_bits(ax) * scale)
    };
    let q = fy / fx;
    // The rounding error of q, exact by FMA, unless q is so small that it doesn't matter.
    let r = if q < 1e-290 {
        0.0
    } else {
        (-q).mul_add(fx, fy)
    };
    let c = (r / fx) / q.mul_add(q, 1.0);
    let v = arctan_plus(q, c);
    let fixed = if nan {
        y + x
    } else if both_inf {
        std::f64::consts::FRAC_PI_4
    } else if steep {
        PIO2_HI
    } else {
        0.0
    };
    // The value of a special lane through a product and a sum; a select lets the compiler divide
    // with the real inputs.
    let (keep, add) = if special { (0.0, fixed) } else { (1.0, 0.0) };
    let v = v * keep + add;
    // x negative or -0 (and y not NaN): pi minus the angle; both infinite: 3pi/4. Not where the
    // angle is pi/2 already: pi minus it would be an ULP above.
    let left = negative && !nan && !steep;
    let w = if both_inf {
        3.0 * std::f64::consts::FRAC_PI_4
    } else {
        PI_HI - (v - PI_LO)
    };
    let v = if left { w } else { v };
    if nan {
        v
    } else {
        f64::from_bits(v.to_bits() | (yb & SIGN))
    }
}

/// The bits of 2/pi, 32 to a word from the most significant, after two words of zeros for the bits
/// before the point, and padded with zeros to 64 words so that an index masked to 6 bits is in
/// range.
const TWO_OVER_PI: [u32; 64] = [
    0, 0, 0xA2F9836E, 0x4E441529, 0xFC2757D1, 0xF534DDC0, 0xDB629599, 0x3C439041, 0xFE5163AB,
    0xDEBBC561, 0xB7246E3A, 0x424DD2E0, 0x06492EEA, 0x09D1921C, 0xFE1DEB1C, 0xB129A73E, 0xE88235F5,
    0x2EBB4484, 0xE99C7026, 0xB45F7E41, 0x3991D639, 0x835339F4, 0x9C845F8B, 0xBDF9283B, 0x1FF897FF,
    0xDE05980F, 0xEF2F118B, 0x5A0A6D1F, 0x6D367ECF, 0x27CB09B7, 0x4F463F66, 0x9E5FEA2D, 0x7527BAC7,
    0xEBE5F17B, 0x3D0739F7, 0x8A5292EA, 0x6BFB5FB1, 0x1F8D5D08, 0x56033046, 0xFC7B6BAB, 0xF0CFBC20,
    0x9AF4361D, 0xA9E39161, 0x5EE61B08, 0x6599855F, 0x14A06840, 0x8DFFD880, 0x4D732731, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
];

/// The bits of 2^20 pi/2 (rounded up to a whole high word): below, the fast reduction of
/// [`rem_pio2`] is exact enough.
pub const TRIG_MEDIUM: u64 = 0x4139_21fc_0000_0000;

/// Whether `x` needs the full reduction of [`rem_pio2`]: finite and at least [`TRIG_MEDIUM`].
#[inline(always)]
pub fn trig_needs_full(x: f64) -> bool {
    let abs = x.to_bits() & !(1 << 63);
    (TRIG_MEDIUM..f64::INFINITY.to_bits()).contains(&abs)
}

/// `x` reduced modulo pi/2: `x = n pi/2 + y` with `y` in two parts, `|y| <= pi/4` about, and
/// `n` mod 4. Below 2^20 pi/2, fdlibm's three-step Cody-Waite reduction; above, Payne and Hanek's:
/// the 53-bit integer mantissa times a 192-bit window of 2/pi, in 32-bit pieces so that it stays
/// vector code, which leaves at least 64 bits of `y` even for the doubles closest to a multiple of
/// pi/2. Both are computed for every lane, on stand-ins where they don't apply, so neither raises
/// errors there. Infinities and NaN give garbage, for the caller to replace.
#[inline(always)]
fn rem_pio2<const FULL: bool>(x: f64) -> (f64, f64, u64) {
    const INVPIO2: f64 = std::f64::consts::FRAC_2_PI;
    const PIO2_1: f64 = 1.5707963267341256;
    const PIO2_2: f64 = 6.077100506303966e-11;
    const PIO2_3: f64 = 2.0222662487111665e-21;
    const PIO2_3T: f64 = 8.4784276603689e-32;
    const TOINT: f64 = 6755399441055744.0; // 1.5 * 2^52
    let bits = x.to_bits();
    let abs = bits & !(1 << 63);
    let medium = abs < TRIG_MEDIUM; // below 2^20 pi/2, where n has 20 bits
    // Medium: n from the rounding of x 2/pi, read from the bits so that no conversion can fail.
    let k = x * INVPIO2 + TOINT;
    let n_medium = k.to_bits();
    let f = k - TOINT;
    // x - n pi/2 with pi/2 in four parts (the first three of 33 bits, so their products with n
    // are exact), keeping the rounding errors of the subtractions. The first is exact: Sterbenz.
    let r = x - f * PIO2_1;
    let (t, w) = (r, f * PIO2_2);
    let r = t - w;
    let e2 = (t - r) - w;
    let (t, w) = (r, f * PIO2_3);
    let r = t - w;
    let e3 = (t - r) - w;
    let w = f * PIO2_3T - e3 - e2;
    let y0 = r - w;
    let y1 = (r - y0) - w;
    if !FULL {
        return (y0, y1, n_medium & 3);
    }
    // Large: x = m 2^e with a 53-bit integer m and e >= -32; stand-ins for the other lanes.
    let eb = ((abs >> 52) as i64).clamp(0x413, 0x7fe);
    let m = (abs & 0x000f_ffff_ffff_ffff) | 1 << 52;
    // The window starts at bit e - 1 of 2/pi (counted from 1 after the point), whose bits before
    // contribute multiples of 4 to x 2/pi; the table's two words of zeros make that index
    // positive.
    let start = (eb - 1075 - 1 - 1 + 64) as u64;
    let (word, shift) = (start >> 5, start & 31);
    let piece = |j: u64| -> u64 {
        let a = TWO_OVER_PI[((word + j) & 63) as usize] as u64;
        let b = TWO_OVER_PI[((word + j + 1) & 63) as usize] as u64;
        ((a << 32 | b) >> (32 - shift)) & 0xffff_ffff
    };
    // Little-endian 32-bit pieces of the window and of m.
    let v = [piece(5), piece(4), piece(3), piece(2), piece(1), piece(0)];
    let (m0, m1) = (m & 0xffff_ffff, m >> 32);
    let lo = |p: u64| p & 0xffff_ffff;
    let hi = |p: u64| p >> 32;
    let p0: [u64; 6] = [
        m0 * v[0],
        m0 * v[1],
        m0 * v[2],
        m0 * v[3],
        m0 * v[4],
        m0 * v[5],
    ];
    let p1: [u64; 5] = [m1 * v[0], m1 * v[1], m1 * v[2], m1 * v[3], m1 * v[4]];
    // The product modulo 2^192, column by column with carries.
    let c0 = lo(p0[0]);
    let c1 = hi(p0[0]) + lo(p0[1]) + lo(p1[0]);
    let c2 = hi(p0[1]) + hi(p1[0]) + lo(p0[2]) + lo(p1[1]) + (c1 >> 32);
    let c3 = hi(p0[2]) + hi(p1[1]) + lo(p0[3]) + lo(p1[2]) + (c2 >> 32);
    let c4 = hi(p0[3]) + hi(p1[2]) + lo(p0[4]) + lo(p1[3]) + (c3 >> 32);
    let c5 = hi(p0[4]) + hi(p1[3]) + lo(p0[5]) + lo(p1[4]) + (c4 >> 32);
    let _ = c0;
    let (r1, r2, r3, r4, r5) = (lo(c1), lo(c2), lo(c3), lo(c4), lo(c5));
    // The top two bits are n, rounded by the next one; the 190 bits below are the fraction of a
    // quarter turn, taken signed in [-1/2, 1/2): 64 + 64 bits of it.
    let n_large = (r5 >> 30) + ((r5 >> 29) & 1);
    let s_hi = (r5 << 34 | r4 << 2 | r3 >> 30) as i64;
    let s_mid = r3 << 34 | r2 << 2 | r1 >> 30;
    let a = ((s_hi >> 32) as i32 as f64) * 4294967296.0;
    let b = (s_hi as u64 & 0xffff_ffff) as f64;
    let c = s_mid as f64 * 5.421010862427522e-20; // 2^-64
    let sum = a + b;
    let bb = sum - a;
    let err = (a - (sum - bb)) + (b - bb);
    let (fh, fl) = (
        sum * 5.421010862427522e-20,
        (err + c) * 5.421010862427522e-20,
    );
    // Times pi/2, in two parts.
    let yh = fh * PIO2_HI;
    let yl = fh.mul_add(PIO2_HI, -yh) + (fh * PIO2_LO + fl * PIO2_HI);
    let z0 = yh + yl;
    let z1 = yl - (z0 - yh);
    let negative = bits >> 63 == 1;
    let (z0, z1) = if negative { (-z0, -z1) } else { (z0, z1) };
    let n_large = if negative {
        n_large.wrapping_neg()
    } else {
        n_large
    };
    if medium {
        (y0, y1, n_medium & 3)
    } else {
        (z0, z1, n_large & 3)
    }
}

/// fdlibm's `__kernel_sin` of `x + y`, `|x| <= pi/4` about.
#[inline(always)]
fn sin_kernel(x: f64, y: f64) -> f64 {
    const S1: f64 = -0.16666666666666632;
    const S2: f64 = 0.00833333333332249;
    const S3: f64 = -0.0001984126982985795;
    const S4: f64 = 2.7557313707070068e-6;
    const S5: f64 = -2.5050760253406863e-8;
    const S6: f64 = 1.58969099521155e-10;
    let z = x * x;
    let w = z * z;
    let r = S2 + z * (S3 + z * S4) + z * w * (S5 + z * S6);
    let v = z * x;
    x - ((z * (0.5 * y - v * r) - y) - v * S1)
}

/// fdlibm's `__kernel_cos` of `x + y`, `|x| <= pi/4` about.
#[inline(always)]
fn cos_kernel(x: f64, y: f64) -> f64 {
    const C1: f64 = 0.0416666666666666;
    const C2: f64 = -0.001388888888887411;
    const C3: f64 = 2.480158728947673e-5;
    const C4: f64 = -2.7557314351390663e-7;
    const C5: f64 = 2.087572321298175e-9;
    const C6: f64 = -1.1359647557788195e-11;
    let z = x * x;
    let w = z * z;
    let r = z * (C1 + z * (C2 + z * C3)) + w * w * (C4 + z * (C5 + z * C6));
    let hz = 0.5 * z;
    let w = 1.0 - hz;
    w + (((1.0 - w) - hz) + (z * r - x * y))
}

/// fdlibm's `__kernel_tan` of `x + y`, `|x| <= pi/4` about: `tan`, or `-1 / tan` when `odd`.
/// Above 0.6744, `tan(pi/4 - x)` and the identity for `tan(pi/4 - t)`.
/// The result is times `keep`, plus `add`: for [`tan`] to put `x` itself in tiny lanes in the
/// same sum that picks the near or far result (a second product and sum there make the loop half
/// as fast).
#[inline(always)]
fn tan_kernel(x: f64, y: f64, odd: bool, keep: f64, add: f64) -> f64 {
    const T: [f64; 13] = [
        0.3333333333333341,
        0.13333333333320124,
        0.05396825397622605,
        0.021869488294859542,
        0.0088632398235993,
        0.0035920791075913124,
        0.0014562094543252903,
        0.0005880412408202641,
        0.0002464631348184699,
        7.817944429395571e-5,
        7.140724913826082e-5,
        -1.8558637485527546e-5,
        2.590730518636337e-5,
    ];
    const PIO4: f64 = std::f64::consts::FRAC_PI_4;
    const PIO4LO: f64 = 3.061616997868383e-17;
    let negative = x.to_bits() >> 63 == 1;
    let big = x.to_bits() & !(1 << 63) >= 0x3fe5_9428_0000_0000;
    let (xa, ya) = if negative { (-x, -y) } else { (x, y) };
    let (x, y) = if big {
        ((PIO4 - xa) + (PIO4LO - ya), 0.0)
    } else {
        (x, y)
    };
    let z = x * x;
    let w = z * z;
    let r = T[1] + w * (T[3] + w * (T[5] + w * (T[7] + w * (T[9] + w * T[11]))));
    let v = z * (T[2] + w * (T[4] + w * (T[6] + w * (T[8] + w * (T[10] + w * T[12])))));
    let s = z * x;
    let r = y + z * (s * (r + v) + y);
    let r = r + T[0] * s;
    let w = x + r;
    let iy = if odd { -1.0 } else { 1.0 };
    let sign = if negative { -1.0 } else { 1.0 };
    // One division per lane: w^2 / (w + iy) for far lanes, -1 / w for the others.
    let (num, den) = if big { (w * w, w + iy) } else { (-1.0, w) };
    let q = num / den;
    let far = sign * (iy - 2.0 * (x - (q - r)));
    // -1 / (x + r), with the error of the division corrected.
    let zh = f64::from_bits(if big { 1f64.to_bits() } else { w.to_bits() } & 0xffff_ffff_0000_0000);
    let v = r - (zh - x);
    let a = q;
    let t = f64::from_bits(a.to_bits() & 0xffff_ffff_0000_0000);
    let s = 1.0 + t * zh;
    let inverse = t + a * (s + t * v);
    let near = if odd { inverse } else { w };
    // Both are finite in every lane; a product and a sum pick one, where a select would let the
    // compiler compute the division above with the w of the other kind of lane, which can be 0.
    let (kn, kf) = if big { (0.0, keep) } else { (keep, 0.0) };
    near * kn + far * kf + add
}

/// `x` for the reduction, with tiny lanes (below `tiny`, in bits) on 2^-27 of their sign, whose
/// powers don't underflow; and the sum that makes such lanes `x` itself after `v * keep + add`.
#[inline(always)]
fn trig_input(x: f64, tiny: u64) -> (f64, bool) {
    let abs = x.to_bits() & !(1 << 63);
    let small = abs < tiny;
    let stand_in = 0x3e40_0000_0000_0000 | (x.to_bits() & (1 << 63));
    (
        f64::from_bits(if small { stand_in } else { x.to_bits() }),
        small,
    )
}

/// `v`, or `x` itself in tiny lanes, through a product and a sum that are exact; a select lets
/// the compiler compute those lanes with `x`, whose square underflows.
#[inline(always)]
fn or_itself(v: f64, x: f64, tiny: bool) -> f64 {
    let abs = x.to_bits() & !(1 << 63);
    let (keep, add) = if tiny {
        (0.0, f64::from_bits(abs))
    } else {
        (1.0, 0.0)
    };
    let v = v * keep + add;
    let sign = if tiny { x.to_bits() & (1 << 63) } else { 0 };
    f64::from_bits(v.to_bits() | sign)
}

/// `sin x`, within 1 ULP: [`rem_pio2`], then the sine or cosine kernel by the quadrant. `x`
/// itself below 2^-26; NaN with the invalid error for infinities.
#[inline(always)]
pub fn sin(x: f64) -> f64 {
    sin_reduced::<true>(x)
}

/// [`sin`], with the reduction for huge inputs when `FULL`; without, for inputs below
/// [`TRIG_MEDIUM`] (and infinities and NaN) only.
#[inline(always)]
pub fn sin_reduced<const FULL: bool>(x: f64) -> f64 {
    let (xs, tiny) = trig_input(x, 0x3e50_0000_0000_0000);
    let (y0, y1, n) = rem_pio2::<FULL>(xs);
    let (s, c) = (sin_kernel(y0, y1), cos_kernel(y0, y1));
    let v = if n & 1 == 1 { c } else { s };
    let v = if n & 2 == 2 { -v } else { v };
    let v = or_itself(v, x, tiny);
    // Infinities: NaN with the invalid error, as inf * 0; NaN stays NaN.
    if x.to_bits() & !(1 << 63) >= f64::INFINITY.to_bits() {
        x * 0.0
    } else {
        v
    }
}

/// `cos x`, within 1 ULP, as [`sin`]. 1 below 2^-27 (computed with 2^-27); NaN with the invalid
/// error for infinities.
#[inline(always)]
pub fn cos(x: f64) -> f64 {
    cos_reduced::<true>(x)
}

/// [`cos`], with the reduction for huge inputs when `FULL`; without, for inputs below
/// [`TRIG_MEDIUM`] (and infinities and NaN) only.
#[inline(always)]
pub fn cos_reduced<const FULL: bool>(x: f64) -> f64 {
    let (xs, _) = trig_input(x, 0x3e40_0000_0000_0000);
    let (y0, y1, n) = rem_pio2::<FULL>(xs);
    let (s, c) = (sin_kernel(y0, y1), cos_kernel(y0, y1));
    let v = if n & 1 == 1 { s } else { c };
    let v = if (n + 1) & 2 == 2 { -v } else { v };
    // Infinities: NaN with the invalid error, as inf * 0; NaN stays NaN.
    if x.to_bits() & !(1 << 63) >= f64::INFINITY.to_bits() {
        x * 0.0
    } else {
        v
    }
}

/// `tan x`, within 1 ULP: [`rem_pio2`], then the kernel, inverted for odd quadrants. `x` itself
/// below 2^-27; NaN with the invalid error for infinities.
#[inline(always)]
pub fn tan(x: f64) -> f64 {
    tan_reduced::<true>(x)
}

/// [`tan`], with the reduction for huge inputs when `FULL`; without, for inputs below
/// [`TRIG_MEDIUM`] (and infinities and NaN) only.
#[inline(always)]
pub fn tan_reduced<const FULL: bool>(x: f64) -> f64 {
    let (xs, tiny) = trig_input(x, 0x3e40_0000_0000_0000);
    let (y0, y1, n) = rem_pio2::<FULL>(xs);
    let abs = x.to_bits() & !(1 << 63);
    let (keep, add) = if tiny {
        (0.0, f64::from_bits(abs))
    } else {
        (1.0, 0.0)
    };
    let v = tan_kernel(y0, y1, n & 1 == 1, keep, add);
    let v = f64::from_bits(v.to_bits() | if tiny { x.to_bits() & (1 << 63) } else { 0 });
    // Infinities: NaN with the invalid error, as inf * 0; NaN stays NaN.
    if x.to_bits() & !(1 << 63) >= f64::INFINITY.to_bits() {
        x * 0.0
    } else {
        v
    }
}

/// [`sin`] for `f32`, through `f64`.
#[inline(always)]
pub fn sin_f32(x: f32) -> f32 {
    sin(x as f64) as f32
}

/// [`sin_reduced`] for `f32`: through `f64` when `FULL`; without, below [`TRIG_MEDIUM`] (and
/// infinities and NaN), with musl's `sinf`, in `f64` arithmetic.
#[inline(always)]
pub fn sin_reduced_f32<const FULL: bool>(x: f32) -> f32 {
    if FULL {
        return sin_reduced::<FULL>(x as f64) as f32;
    }
    let (y, n, keep, add) = trig_input_f32(x);
    let (s, c) = (sin_f32_kernel(y), cos_f32_kernel(y));
    let v = if n & 1 == 0 { s } else { c };
    let v = if n & 2 == 0 { v } else { -v };
    keep_sign(v.mul_add(keep, add), x, keep) as f32
}

/// [`cos`] for `f32`, through `f64`.
#[inline(always)]
pub fn cos_f32(x: f32) -> f32 {
    cos(x as f64) as f32
}

/// [`cos_reduced`] for `f32`, as [`sin_reduced_f32`].
#[inline(always)]
pub fn cos_reduced_f32<const FULL: bool>(x: f32) -> f32 {
    if FULL {
        return cos_reduced::<FULL>(x as f64) as f32;
    }
    let (y, n, _, _) = trig_input_f32(x);
    let (s, c) = (sin_f32_kernel(y), cos_f32_kernel(y));
    let v = if n & 1 == 0 { c } else { s };
    (if (n + 1) & 2 == 0 { v } else { -v }) as f32
}

/// [`tan`] for `f32`, through `f64`.
#[inline(always)]
pub fn tan_f32(x: f32) -> f32 {
    tan(x as f64) as f32
}

/// [`tan_reduced`] for `f32`, as [`sin_reduced_f32`].
#[inline(always)]
pub fn tan_reduced_f32<const FULL: bool>(x: f32) -> f32 {
    if FULL {
        return tan_reduced::<FULL>(x as f64) as f32;
    }
    let (y, n, keep, add) = trig_input_f32(x);
    // sin / cos, each well within `f32`'s precision (musl's tangent polynomial is not, and
    // rounds one result in ten the other way); tan(y + pi/2) = -cos(y) / sin(y).
    let (s, c) = (sin_f32_kernel(y), cos_f32_kernel(y));
    let (num, den) = if n & 1 == 0 { (s, c) } else { (-c, s) };
    keep_sign((num / den).mul_add(keep, add), x, keep) as f32
}

/// `v` with the sign of `x` where `keep` is 0: `0 * v + x` is +0 for `x = -0`.
#[inline(always)]
fn keep_sign(v: f64, x: f32, keep: f64) -> f64 {
    let sign = if keep == 0.0 {
        u64::from(x.to_bits() >> 31) << 63
    } else {
        0
    };
    f64::from_bits(v.to_bits() | sign)
}

/// `x` less the nearest multiple `n pi/2`, in `f64` (exact enough below 2^28 pi/2, as musl's
/// `__rem_pio2f`), `n`, and the product and sum that keep the result or give `x` itself, for
/// `|x|` below 2^-12, where sin and tan round to `x` and the polynomial would make it inexact.
#[inline(always)]
fn trig_input_f32(x: f32) -> (f64, u64, f64, f64) {
    const INV_PIO2: f64 = f64::from_bits(0x3fe4_5f30_6dc9_c883);
    const PIO2_1: f64 = f64::from_bits(0x3ff9_21fb_5000_0000); // the first 25 bits of pi/2
    const PIO2_1T: f64 = f64::from_bits(0x3e51_10b4_611a_6263); // pi/2 - PIO2_1
    let xd = x as f64;
    let f = xd.mul_add(INV_PIO2, SHIFT);
    let n = f.to_bits();
    let f = f - SHIFT;
    let y = xd - f * PIO2_1 - f * PIO2_1T;
    let tiny = x.to_bits() & !(1 << 31) < 0x3980_0000;
    let (keep, add) = if tiny { (0.0, xd) } else { (1.0, 0.0) };
    // 0 for tiny `x`, whose powers would reach the subnormal numbers of `f64` and raise the
    // underflow error; cos(0) = 1 is right for them too.
    (if tiny { 0.0 } else { y }, n, keep, add)
}

/// musl's `__sindf`: sin on `[-pi/4, pi/4]`, within 0.5 ULP of `f32` once rounded.
#[inline(always)]
fn sin_f32_kernel(x: f64) -> f64 {
    const S1: f64 = f64::from_bits(0xbfc5_5555_54cb_ac77);
    const S2: f64 = f64::from_bits(0x3f81_1110_896e_fbb2);
    const S3: f64 = f64::from_bits(0xbf2a_00f9_e2ca_e774);
    const S4: f64 = f64::from_bits(0x3ec6_cd87_8c3b_46a7);
    let z = x * x;
    let w = z * z;
    let r = z.mul_add(S4, S3);
    let s = z * x;
    s.mul_add(z.mul_add(S2, S1), x) + s * w * r
}

/// musl's `__cosdf`: cos on `[-pi/4, pi/4]`.
#[inline(always)]
fn cos_f32_kernel(x: f64) -> f64 {
    const C0: f64 = f64::from_bits(0xbfdf_ffff_fd0c_5e81);
    const C1: f64 = f64::from_bits(0x3fa5_5553_e105_3a42);
    const C2: f64 = f64::from_bits(0xbf56_c087_e80f_1e27);
    const C3: f64 = f64::from_bits(0x3ef9_9342_e0ee_5069);
    let z = x * x;
    let w = z * z;
    let r = z.mul_add(C3, C2);
    w.mul_add(C1, z.mul_add(C0, 1.0)) + (w * z) * r
}

/// [`arctan2`] for `f32`, through `f64`.
#[inline(always)]
pub fn arctan2_f32(y: f32, x: f32) -> f32 {
    arctan2(y as f64, x as f64) as f32
}

const PIO2_HI: f64 = std::f64::consts::FRAC_PI_2;
const PIO2_LO: f64 = 6.123233995736766e-17;

/// fdlibm's rational `R(z)` for `asin` and `acos`: `asin(x) = x + x R(x^2)` below 1/2.
#[inline(always)]
fn asin_r(z: f64) -> f64 {
    const PS: [f64; 6] = [
        0.16666666666666666,
        -0.3255658186224009,
        0.20121253213486293,
        -0.04005553450067941,
        0.0007915349942898145,
        3.479331075960212e-05,
    ];
    const QS: [f64; 4] = [
        -2.403394911734414,
        2.0209457602335057,
        -0.6882839716054533,
        0.07703815055590194,
    ];
    let p = z * (PS[0] + z * (PS[1] + z * (PS[2] + z * (PS[3] + z * (PS[4] + z * PS[5])))));
    let q = 1.0 + z * (QS[0] + z * (QS[1] + z * (QS[2] + z * QS[3])));
    p / q
}

/// `asin x`, within 1 ULP: fdlibm's `x + x R(x^2)` below 1/2 and `pi/2 - 2 asin(sqrt((1 - |x|) / 2))`
/// above, in two parts. `x` itself below 2^-26; beyond ±1 NaN and the invalid error.
#[inline(always)]
pub fn arcsin(x: f64) -> f64 {
    let abs = x.to_bits() & !(1 << 63);
    let tiny = abs < 0x3e50_0000_0000_0000; // 2^-26
    let small = abs < 0x3fe0_0000_0000_0000; // 1/2
    let inside = abs < 1f64.to_bits();
    let one = abs == 1f64.to_bits();
    let a = f64::from_bits(if inside { abs } else { 0x3fe8_0000_0000_0000 }); // 3/4 outside
    // Tiny lanes compute with 0, whose square doesn't underflow, and add x exactly below.
    let s_ = if tiny {
        0.0
    } else if small {
        a
    } else {
        0.25
    };
    // One `asin_r`, one square root and one division for both forms: each lane picks its
    // argument first, so that the values are those of computing every form.
    let b = if small { 0.75 } else { a };
    let z_far = (1.0 - b) * 0.5;
    let z = if small { s_ * s_ } else { z_far };
    let r = asin_r(z);
    // Beyond ±1 the root of 1 - |x|, NaN with the invalid error of sqrt.
    let root = (if inside { z } else { 1.0 - f64::from_bits(abs) }).sqrt();
    let near = s_ + s_ * r;
    let s = root;
    let steep = PIO2_HI - (2.0 * (s + s * r) - PIO2_LO);
    let f = f64::from_bits(s.to_bits() & 0xffff_ffff_0000_0000);
    // Small lanes and ±1, where s may be 0, divide by 1 instead: no error from a value not used.
    let c = (z - f * f) / if small || !inside { 1.0 } else { s + f };
    let mid = 0.5 * PIO2_HI - (2.0 * s * r - (PIO2_LO - 2.0 * c) - (0.5 * PIO2_HI - 2.0 * f));
    let far = if b >= 0.975 { steep } else { mid };
    let v = if small { near } else { far };
    // ±1 give ±pi/2.
    let edge = if one { PIO2_HI } else { root };
    let v = if inside { v } else { edge };
    let v = v + if tiny { f64::from_bits(abs) } else { 0.0 };
    f64::from_bits(v.to_bits() | (x.to_bits() & (1 << 63)))
}

/// `acos x`, within 1 ULP: fdlibm's `pi/2 - (x + x R(x^2))` below 1/2 in magnitude and
/// `2 asin(sqrt((1 ∓ x) / 2))` forms above, in two parts. Beyond ±1 NaN and the invalid error.
#[inline(always)]
pub fn arccos(x: f64) -> f64 {
    let bits = x.to_bits();
    let abs = bits & !(1 << 63);
    let negative = bits >> 63 == 1;
    let small = abs < 0x3fe0_0000_0000_0000;
    let inside = abs < 1f64.to_bits();
    let one = abs == 1f64.to_bits();
    let a = f64::from_bits(if inside { abs } else { 0x3fe8_0000_0000_0000 });
    // Below 2^-57, pi/2 itself; with 0, whose square doesn't underflow.
    let s_ = if abs < 0x3c60_0000_0000_0000 {
        0.0
    } else if small {
        x
    } else {
        0.25
    };
    // One `asin_r`, one square root and one division for both forms, as in [`arcsin`].
    let b = if small { 0.75 } else { a };
    let z_far = (1.0 - b) * 0.5;
    let z = if small { s_ * s_ } else { z_far };
    let r = asin_r(z);
    // Beyond ±1 the root of 1 - |x|, NaN with the invalid error of sqrt.
    let s = (if inside { z } else { 1.0 - f64::from_bits(abs) }).sqrt();
    let near = PIO2_HI - (s_ - (PIO2_LO - s_ * r));
    // x below -1/2: pi - 2 asin(s).
    let w = r * s - PIO2_LO;
    let below = 2.0 * (PIO2_HI - (s + w));
    // x above 1/2: 2 asin(s), with s in two parts; small lanes and ±1 divide by 1 instead.
    let df = f64::from_bits(s.to_bits() & 0xffff_ffff_0000_0000);
    let c = (z - df * df) / if small || !inside { 1.0 } else { s + df };
    let w = r * s + c;
    let above = 2.0 * (df + w);
    let far = if negative { below } else { above };
    let v = if small { near } else { far };
    // 1 gives 0, -1 gives pi.
    let edge = if one {
        if negative { 2.0 * PIO2_HI } else { 0.0 }
    } else {
        s
    };
    if inside { v } else { edge }
}

/// [`cbrt`] for `f32`, through `f64`.
#[inline(always)]
pub fn cbrt_f32(x: f32) -> f32 {
    cbrt(x as f64) as f32
}

/// [`arctan`] for `f32`, through `f64`.
#[inline(always)]
pub fn arctan_f32(x: f32) -> f32 {
    arctan(x as f64) as f32
}

/// [`arcsin`] for `f32`, through `f64`.
#[inline(always)]
pub fn arcsin_f32(x: f32) -> f32 {
    arcsin(x as f64) as f32
}

/// [`arccos`] for `f32`, through `f64`.
#[inline(always)]
pub fn arccos_f32(x: f32) -> f32 {
    arccos(x as f64) as f32
}

/// [`exp2`] for `f32`, through `f64`: within 1 ULP, and the errors of an `f32` result.
#[inline(always)]
pub fn exp2_f32(x: f32) -> f32 {
    exp2(x as f64) as f32
}

/// [`log2`] for `f32`, through `f64`.
#[inline(always)]
pub fn log2_f32(x: f32) -> f32 {
    log2(x as f64) as f32
}

/// [`log10`] for `f32`, through `f64`.
#[inline(always)]
pub fn log10_f32(x: f32) -> f32 {
    log10(x as f64) as f32
}

/// `tanh`: `x + x^3 P(x^2)` below 0.625, with `P` fitted at Chebyshev nodes (within 0.75 ULP),
/// `1 - 2 / (e^2|x| + 1)` above, as in Cephes, and `x` itself below 2^-28.
///
/// Every lane computes both formulas, on an input that raises no errors, as NumPy raises none:
/// `|x|` clamped on the bits, which NaN passes quietly. A float select would not do: LLVM
/// drops it where only one of its arms is used later, and computes on `x` itself.
#[inline(always)]
pub fn tanh(x: f64) -> f64 {
    const TINY: i32 = 0x3e30_0000; // 2^-28, in the high word
    const SMALL: i32 = 0x3fe4_0000; // 0.625
    let bits = x.to_bits() & !(1 << 63);
    let (hi, lo) = ((bits >> 32) as i32, bits & 0xffff_ffff);
    let clamped = |from: i32, to: i32| f64::from_bits((hi.clamp(from, to) as u64) << 32 | lo);

    // Both formulas run without errors from 2^-200 to 300, where the second gives exactly 1.
    let s = clamped(0x3370_0000, 0x4072_c000);
    let z = s * s;
    const P: [f64; 12] = [
        -0.3333333333333333,
        0.1333333333333305,
        -0.05396825396790577,
        0.02186948851935735,
        -0.00886323511036136,
        0.003592121835933438,
        -0.0014557760415549023,
        0.000589663660532036,
        -0.00023759985285443604,
        9.258867998788127e-05,
        -3.121994989253582e-05,
        6.493921966644326e-06,
    ];
    // Written out: `fold` would be a function of its own, compiled without FMA.
    let p = P[11]
        .mul_add(z, P[10])
        .mul_add(z, P[9])
        .mul_add(z, P[8])
        .mul_add(z, P[7])
        .mul_add(z, P[6])
        .mul_add(z, P[5])
        .mul_add(z, P[4])
        .mul_add(z, P[3])
        .mul_add(z, P[2])
        .mul_add(z, P[1])
        .mul_add(z, P[0]);
    let near = (s * z).mul_add(p, s);
    let far = 1.0 - 2.0 / (exp(s + s) + 1.0);

    let t = if hi < SMALL { near } else { far };
    let r = t.copysign(x);
    if hi < TINY || bits > f64::INFINITY.to_bits() {
        x
    } else {
        r
    }
}

/// `tanh` for `f32`, with Cephes' polynomial for `tanhf`; see [`tanh`].
#[inline(always)]
pub fn tanh_f32(x: f32) -> f32 {
    const TINY: i32 = 0x3980_0000; // 2^-12
    const SMALL: i32 = 0x3f20_0000; // 0.625
    let bits = (x.to_bits() & !(1 << 31)) as i32;
    let clamped = |from: i32, to: i32| f32::from_bits(bits.clamp(from, to) as u32);

    // From 2^-40 to 40: no errors, and exactly 1 from 9 on.
    let s = clamped(0x2b80_0000, 0x4220_0000);
    let z = s * s;
    let p = (-5.704_988_7e-3f32)
        .mul_add(z, 2.063_909e-2)
        .mul_add(z, -5.373_971_6e-2)
        .mul_add(z, 1.333_144_2e-1)
        .mul_add(z, -3.333_328e-1);
    let near = (p * z).mul_add(s, s);
    let far = 1.0 - 2.0 / (exp_f32(s + s) + 1.0);

    let t = if bits < SMALL { near } else { far };
    let r = t.copysign(x);
    if bits < TINY || bits > f32::INFINITY.to_bits() as i32 {
        x
    } else {
        r
    }
}

#[cfg(test)]
mod tests {
    /// The floating point error flags, read with glibc's x86 values.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    mod flags {
        unsafe extern "C" {
            fn feclearexcept(e: i32) -> i32;
            fn fetestexcept(e: i32) -> i32;
        }

        /// The floating point errors, as `FE_*` bits without inexact, that `f` raises for `x` in
        /// the middle of a long array and at its end: the first is in the vector part of the loop,
        /// which even 64 elements may not reach, the second in the scalar code after it.
        fn errors<T: Copy + From<i8>>(f: impl Fn(T) -> T + Copy + Sync, x: T) -> i32 {
            errors_among(f, x, T::from(2))
        }

        /// [`errors`] among elements that are `fill`.
        fn errors_among<T: Copy>(f: impl Fn(T) -> T + Copy + Sync, x: T, fill: T) -> i32 {
            let mut a = [fill; 1000];
            a[500] = x;
            a[999] = x;
            let mut o = a;
            unsafe {
                feclearexcept(0x3d);
                crate::kernels::walk::unary(&[1000], (a.as_ptr(), &[1]), (o.as_mut_ptr(), &[1]), f);
                fetestexcept(0x1d)
            }
        }

        /// Only zero (divide) and negative numbers (invalid) raise errors, as in the C library.
        #[test]
        fn log_errors() {
            const INVALID: i32 = 1;
            const DIVIDE: i32 = 4;
            for x in [
                1e308,
                1.7e308,
                f64::MAX,
                5e-324,
                1e-310,
                f64::MIN_POSITIVE,
                3.0,
                f64::INFINITY,
                f64::NAN,
                -f64::NAN,
            ] {
                assert_eq!(errors(crate::kernels::math::log, x), 0, "{x:e}");
            }
            for x in [
                3e38,
                f32::MAX,
                1e-45,
                1e-40,
                f32::MIN_POSITIVE,
                3.0,
                f32::INFINITY,
                f32::NAN,
            ] {
                assert_eq!(errors(crate::kernels::math::log_f32, x), 0, "{x:e}");
            }
            assert_eq!(errors(crate::kernels::math::log, 0.0), DIVIDE);
            assert_eq!(errors(crate::kernels::math::log, -0.0), DIVIDE);
            assert_eq!(errors(crate::kernels::math::log, -1.0), INVALID);
            assert_eq!(
                errors(crate::kernels::math::log, f64::NEG_INFINITY),
                INVALID
            );
            assert_eq!(errors(crate::kernels::math::log_f32, 0.0), DIVIDE);
            assert_eq!(errors(crate::kernels::math::log_f32, -1e-45), INVALID);
        }

        /// No errors at all, as in NumPy.
        #[test]
        fn tanh_errors() {
            for x in [
                5e-324,
                -5e-324,
                1e-310,
                f64::MIN_POSITIVE,
                1e-20,
                0.0,
                0.5,
                0.7,
                30.0,
                1e308,
            ] {
                for x in [x, -x] {
                    assert_eq!(errors(crate::kernels::math::tanh, x), 0, "{x:e}");
                    assert_eq!(errors(crate::kernels::math::tanh_f32, x as f32), 0, "{x:e}");
                }
            }
            for x in [f64::MAX, f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
                assert_eq!(errors(crate::kernels::math::tanh, x), 0, "{x:e}");
                assert_eq!(errors(crate::kernels::math::tanh_f32, x as f32), 0, "{x:e}");
            }
            assert_eq!(errors(crate::kernels::math::tanh_f32, 1e-45), 0);
        }

        /// Errors as the C library's, which NumPy reports.
        #[test]
        fn exp2_log2_log10_errors() {
            const INVALID: i32 = 1;
            const DIVIDE: i32 = 4;
            const OVERFLOW: i32 = 8;
            const UNDERFLOW: i32 = 16;
            use crate::kernels::math::{exp2, log2, log10};
            for x in [
                5e-324,
                -5e-324,
                1e-310,
                1e-20,
                0.0,
                -0.0,
                3.0,
                -1022.0,
                1023.0,
                f64::NAN,
            ] {
                assert_eq!(errors(exp2, x), 0, "{x:e}");
            }
            assert_eq!(errors(exp2, f64::INFINITY), 0);
            assert_eq!(errors(exp2, f64::NEG_INFINITY), 0);
            assert_eq!(errors(exp2, 1024.0), OVERFLOW);
            assert_eq!(errors(exp2, 1e300), OVERFLOW);
            assert_eq!(errors(exp2, -1050.3) & UNDERFLOW, UNDERFLOW);
            assert_eq!(errors(exp2, -1e300) & UNDERFLOW, UNDERFLOW);
            for f in [log2, log10] {
                for x in [
                    1e308,
                    f64::MAX,
                    5e-324,
                    1e-310,
                    3.0,
                    1.0,
                    f64::INFINITY,
                    f64::NAN,
                ] {
                    assert_eq!(errors(f, x), 0, "{x:e}");
                }
                assert_eq!(errors(f, 0.0), DIVIDE);
                assert_eq!(errors(f, -0.0), DIVIDE);
                assert_eq!(errors(f, -1.0), INVALID);
                assert_eq!(errors(f, f64::NEG_INFINITY), INVALID);
            }
        }

        /// Errors as the C library's, and none for tiny inputs, where NumPy reports none either.
        #[test]
        fn hyperbolic_and_near_one_errors() {
            const INVALID: i32 = 1;
            const DIVIDE: i32 = 4;
            const OVERFLOW: i32 = 8;
            use crate::kernels::math::{arccosh, arcsinh, arctanh, cosh, expm1, log1p, sinh};
            let quiet = [
                0.0,
                -0.0,
                5e-324,
                -5e-324,
                1e-310,
                1e-20,
                0.3,
                -0.3,
                0.7,
                3.0,
                -3.0,
                f64::NAN,
            ];
            for x in quiet {
                for (i, f) in [expm1, sinh, cosh, arcsinh].into_iter().enumerate() {
                    assert_eq!(errors(f, x), 0, "function {i} at {x:e}");
                }
                if x.is_nan() || x > -1.0 {
                    assert_eq!(errors(log1p, x), 0, "log1p at {x:e}");
                }
                let x = x.clamp(-0.9, 0.9);
                assert_eq!(errors_among(arctanh, x, 0.5), 0, "arctanh at {x:e}");
            }
            for x in [1.0, 1.5, 3.0, 1e300, f64::MAX, f64::INFINITY, f64::NAN] {
                assert_eq!(errors(arccosh, x), 0, "arccosh {x:e}");
            }
            for f in [expm1, sinh, cosh, arcsinh] {
                assert_eq!(errors(f, f64::INFINITY), 0);
                assert_eq!(errors(f, f64::NEG_INFINITY), 0);
            }
            for x in [-40.0, -1000.0, 700.0, 709.7] {
                assert_eq!(errors(expm1, x), 0, "{x}");
            }
            assert_eq!(errors(expm1, 709.8), OVERFLOW);
            for x in [709.0, 710.4, -710.4] {
                assert_eq!(errors(sinh, x), 0, "{x}");
                assert_eq!(errors(cosh, x), 0, "{x}");
            }
            assert_eq!(errors(sinh, 710.6), OVERFLOW);
            assert_eq!(errors(cosh, -710.6), OVERFLOW);
            assert_eq!(errors(sinh, 1e300), OVERFLOW);
            assert_eq!(errors(log1p, f64::INFINITY), 0);
            assert_eq!(errors(log1p, 1e308), 0);
            assert_eq!(errors(log1p, -1.0), DIVIDE);
            assert_eq!(errors(log1p, -1.5), INVALID);
            assert_eq!(errors(log1p, f64::NEG_INFINITY), INVALID);
            assert_eq!(errors_among(arctanh, 1.0, 0.5), DIVIDE);
            assert_eq!(errors_among(arctanh, -1.0, 0.5), DIVIDE);
            assert_eq!(errors_among(arctanh, 1.5, 0.5), INVALID);
            assert_eq!(errors_among(arctanh, f64::INFINITY, 0.5), INVALID);
            assert_eq!(errors(arccosh, 0.5), INVALID);
            assert_eq!(errors(arccosh, -2.0), INVALID);
            assert_eq!(errors(arccosh, f64::NEG_INFINITY), INVALID);
        }

        /// arctan2 raises no errors for zeros, infinities, NaN or huge ratios, and underflow only
        /// when the result itself is that small.
        #[test]
        fn arctan2_errors() {
            let edges = [
                0.0,
                -0.0,
                5e-324,
                1e-310,
                1.0,
                -3.0,
                1e300,
                -f64::MAX,
                f64::INFINITY,
                f64::NEG_INFINITY,
                f64::NAN,
            ];
            for y in edges {
                for x in edges {
                    let mut a = [1.5f64; 1000];
                    let mut b = [0.5f64; 1000];
                    a[500] = y;
                    b[500] = x;
                    a[999] = y;
                    b[999] = x;
                    let mut o = a;
                    let flags = unsafe {
                        feclearexcept(0x3d);
                        crate::kernels::walk::binary(
                            &[1000],
                            (a.as_ptr(), &[1]),
                            (b.as_ptr(), &[1]),
                            (o.as_mut_ptr(), &[1]),
                            crate::kernels::math::arctan2,
                        );
                        fetestexcept(0x1d)
                    };
                    // The C library's, which raises underflow only for a tiny result that is inexact.
                    let expected = unsafe {
                        feclearexcept(0x3d);
                        std::hint::black_box(
                            std::hint::black_box(y).atan2(std::hint::black_box(x)),
                        );
                        fetestexcept(0x1d)
                    };
                    // Underflow can differ only for a result below the normal range, where the C
                    // library raises it even when the result is exact.
                    let small = o[500].abs() < f64::MIN_POSITIVE;
                    assert!(
                        flags == expected || small && (flags ^ expected) == 16,
                        "({y:e}, {x:e}): {flags}"
                    );
                }
            }
        }

        /// sin, cos and tan raise no errors but invalid for infinities.
        #[test]
        fn trigonometric_errors() {
            const INVALID: i32 = 1;
            use crate::kernels::math::{cos, sin, tan};
            let finite = [
                0.0,
                -0.0,
                5e-324,
                -5e-324,
                1e-310,
                1e-200,
                1e-20,
                3e-8,
                0.5,
                0.6744,
                0.8,
                std::f64::consts::FRAC_PI_2,
                3.0,
                -7.0,
                1e6,
                1647099.5,
                1e7,
                1e22,
                1e300,
                f64::MAX,
                f64::MIN,
                6381956970095103.0 * 2f64.powi(797),
            ];
            for f in [sin, cos, tan] {
                for x in finite.into_iter().chain([f64::NAN]) {
                    assert_eq!(errors_among(f, x, 0.5), 0, "{x:e}");
                }
                for x in [f64::INFINITY, f64::NEG_INFINITY] {
                    assert_eq!(errors_among(f, x, 0.5), INVALID, "{x:e}");
                }
            }
        }

        /// No errors but invalid beyond ±1 for arcsin and arccos.
        #[test]
        fn cbrt_and_inverse_trigonometric_errors() {
            const INVALID: i32 = 1;
            use crate::kernels::math::{arccos, arcsin, arctan, cbrt};
            for x in [
                0.0,
                -0.0,
                5e-324,
                -5e-324,
                1e-310,
                1e-20,
                0.3,
                -0.7,
                3.0,
                1e300,
                -f64::MAX,
            ] {
                assert_eq!(errors(cbrt, x), 0, "cbrt {x:e}");
                assert_eq!(errors(arctan, x), 0, "arctan {x:e}");
            }
            for x in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
                assert_eq!(errors(cbrt, x), 0, "cbrt {x:e}");
                assert_eq!(errors(arctan, x), 0, "arctan {x:e}");
            }
            for f in [arcsin, arccos] {
                for x in [
                    0.0,
                    -0.0,
                    5e-324,
                    1e-310,
                    1e-20,
                    0.3,
                    -0.7,
                    0.98,
                    -0.99,
                    1.0,
                    -1.0,
                    f64::NAN,
                ] {
                    assert_eq!(errors_among(f, x, 0.5), 0, "{x:e}");
                }
                for x in [
                    1.5,
                    -1.0000000000000002,
                    3.0,
                    f64::INFINITY,
                    f64::NEG_INFINITY,
                ] {
                    assert_eq!(errors_among(f, x, 0.5), INVALID, "{x:e}");
                }
            }
        }

        /// No errors for tiny f64 inputs, where e^x is 1.
        #[test]
        fn exp_errors() {
            for x in [
                5e-324,
                -5e-324,
                1e-310,
                f64::MIN_POSITIVE,
                1e-20,
                0.0,
                f64::NAN,
            ] {
                assert_eq!(errors(crate::kernels::math::exp, x), 0, "{x:e}");
            }
        }
    }

    #[test]
    fn log_is_within_one_ulp() {
        let mut seed = 0x9E3779B97F4A7C15u64;
        let mut worst = 0;
        for i in 0..2_000_000 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            // Positive numbers of any size, and numbers near 1.
            let x = match i % 2 {
                0 => f64::from_bits(seed >> 1),
                _ => 0.5 + (seed >> 11) as f64 / (1u64 << 53) as f64,
            };
            worst = worst.max(ulp(super::log(x), x.ln()));
        }
        for x in [
            1.0,
            2.0,
            0.0,
            -0.0,
            -1.0,
            5e-324,
            f64::MIN_POSITIVE,
            f64::MAX,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
            -f64::NAN,
        ] {
            assert!(
                ulp(super::log(x), x.ln()) <= 1,
                "{x}: {} != {}",
                super::log(x),
                x.ln()
            );
        }
        assert!(worst <= 1, "{worst} ULP");
    }

    #[test]
    fn log_f32_is_within_one_ulp() {
        let mut worst = 0;
        // Every positive float, and the special ones.
        for bits in (0..f32::INFINITY.to_bits()).chain([
            0x8000_0000,
            0xbf80_0000,
            0x7f80_0000,
            0xff80_0000,
            0x7fc0_0000,
            0xffc0_0000,
        ]) {
            let x = f32::from_bits(bits);
            worst = worst.max(ulp32(super::log_f32(x), (x as f64).ln() as f32));
        }
        assert!(worst <= 1, "{worst} ULP");
    }

    #[test]
    fn exp_f32_is_within_one_ulp() {
        // Every float from -105 to 90, and the special ones.
        let (mut x, mut worst) = (-105.0f32, 0);
        while x < 90.0 {
            worst = worst.max(ulp32(super::exp_f32(x), (x as f64).exp() as f32));
            x = f32::from_bits(if x < 0.0 {
                x.to_bits() - 1
            } else {
                x.to_bits() + 1
            });
            if x == 0.0 {
                x = 0.0; // from -0.0 on to the positive ones
            }
        }
        for x in [
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            1e30,
            -1e30,
            f32::MIN_POSITIVE,
        ] {
            assert!(
                ulp32(super::exp_f32(x), (x as f64).exp() as f32) <= 1,
                "{x}"
            );
        }
        assert!(worst <= 1, "{worst} ULP");
    }
    fn ulp32(a: f32, b: f32) -> u32 {
        let key = |x: f32| {
            let bits = x.to_bits() as i32;
            if bits < 0 { i32::MIN - bits } else { bits }
        };
        if a == b || (a.is_nan() && b.is_nan()) {
            0
        } else {
            key(a).abs_diff(key(b))
        }
    }

    /// Distance in units in the last place.
    fn ulp(a: f64, b: f64) -> u64 {
        if a == b || (a.is_nan() && b.is_nan()) {
            return 0;
        }
        let key = |x: f64| {
            let bits = x.to_bits() as i64;
            if bits < 0 { i64::MIN - bits } else { bits }
        };
        key(a).abs_diff(key(b))
    }

    #[test]
    fn tanh_is_within_two_ulp() {
        let mut seed = 0x2545F4914F6CDD1Du64;
        let (mut worst, mut at) = (0, 0.0);
        for i in 0..2_000_000 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let x = match i % 2 {
                0 => f64::from_bits(seed),
                _ => (seed >> 11) as f64 / (1u64 << 53) as f64 * 50.0 - 25.0,
            };
            let d = ulp(super::tanh(x), x.tanh());
            if d > worst {
                (worst, at) = (d, x);
            }
        }
        assert!(worst <= 2, "{worst} ULP at {at:e}");
        // f32: every float from -10 to 10, and the special ones.
        let mut worst = 0;
        for bits in (0..10f32.to_bits()).step_by(3) {
            for x in [f32::from_bits(bits), -f32::from_bits(bits)] {
                worst = worst.max(ulp32(super::tanh_f32(x), (x as f64).tanh() as f32));
            }
        }
        for x in [
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            30.0,
            -1e30,
            1e-45,
            0.0,
            -0.0,
        ] {
            worst = worst.max(ulp32(super::tanh_f32(x), (x as f64).tanh() as f32));
        }
        assert!(worst <= 2, "{worst} ULP for f32");
        assert!(super::tanh(-0.0).is_sign_negative() && super::tanh(f64::NAN).is_nan());
    }

    /// Random bits, numbers in the range where the result is finite and not 0, and special values.
    fn samples(seed: u64, low: f64, high: f64) -> impl Iterator<Item = f64> {
        let mut seed = seed;
        (0..2_000_000)
            .map(move |i| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                match i % 2 {
                    0 => f64::from_bits(seed),
                    _ => low + (seed >> 11) as f64 / (1u64 << 53) as f64 * (high - low),
                }
            })
            .chain([
                0.0,
                -0.0,
                1.0,
                -1.0,
                2.0,
                0.5,
                5e-324,
                -5e-324,
                f64::MIN_POSITIVE,
                f64::MAX,
                -f64::MAX,
                f64::INFINITY,
                f64::NEG_INFINITY,
                f64::NAN,
                -f64::NAN,
            ])
    }

    fn worst(
        f: impl Fn(f64) -> f64,
        libm: impl Fn(f64) -> f64,
        xs: impl Iterator<Item = f64>,
    ) -> (u64, f64) {
        let (mut worst, mut at) = (0, 0.0);
        for x in xs {
            let d = ulp(f(x), libm(x));
            if d > worst {
                (worst, at) = (d, x);
            }
        }
        (worst, at)
    }

    /// Every f32 in `[low, high)`, by its bits, and the special values: worst ULP against the
    /// f64 C library rounded to f32.
    fn worst32(f: impl Fn(f32) -> f32, libm: impl Fn(f64) -> f64, step: usize) -> (u32, f32) {
        let (mut worst, mut at) = (0, 0.0);
        let all = (0..f32::INFINITY.to_bits())
            .step_by(step)
            .flat_map(|b| [b, b | 0x8000_0000]);
        for bits in all.chain([0x7f80_0000, 0xff80_0000, 0x7fc0_0000]) {
            let x = f32::from_bits(bits);
            let d = ulp32(f(x), libm(x as f64) as f32);
            if d > worst {
                (worst, at) = (d, x);
            }
        }
        (worst, at)
    }

    // Our kernels are plain Rust and give the same bits everywhere; the reference is the C library,
    // and only glibc's is this exact (MSVC's expm1 and Apple's tan are 3 ULP off in places).
    #[cfg_attr(
        not(all(target_os = "linux", target_env = "gnu")),
        ignore = "compares with glibc's libm"
    )]
    #[test]
    fn exp2_log2_log10_are_within_one_ulp() {
        let (w, at) = worst(super::exp2, f64::exp2, samples(7, -1080.0, 1030.0));
        assert!(w <= 1, "exp2: {w} ULP at {at:e}");
        let near_one = samples(8, 0.5, 2.0);
        let (w, at) = worst(
            super::log2,
            f64::log2,
            near_one.chain(samples(9, 0.0, 1e300)),
        );
        assert!(w <= 1, "log2: {w} ULP at {at:e}");
        // glibc's log10 is up to 2 ULP off near 1, where this is within 1 of the exact value.
        let near_one = samples(10, 0.5, 2.0);
        let (w, at) = worst(
            super::log10,
            f64::log10,
            near_one.chain(samples(11, 0.0, 1e300)),
        );
        assert!(w <= 2, "log10: {w} ULP at {at:e}");
        // log10(0.9989024272610445), exactly to 200 bits by mpmath, rounded.
        assert!(ulp(super::log10(0.9989024272610445), -0.00047693156546300486) <= 1);
        for k in -1074..1024i64 {
            let p = f64::from_bits(if k < -1022 {
                1 << (k + 1074)
            } else {
                ((k + 1023) as u64) << 52
            });
            assert_eq!(super::log2(p), k as f64);
            assert_eq!(super::exp2(k as f64), p);
        }
        for k in 0..23 {
            assert_eq!(super::log10(10f64.powi(k)), k as f64, "10^{k}");
        }
        let (w, at) = worst32(super::exp2_f32, f64::exp2, 7);
        assert!(w <= 1, "exp2_f32: {w} ULP at {at:e}");
        let (w, at) = worst32(super::log2_f32, f64::log2, 7);
        assert!(w <= 1, "log2_f32: {w} ULP at {at:e}");
        let (w, at) = worst32(super::log10_f32, f64::log10, 7);
        assert!(w <= 1, "log10_f32: {w} ULP at {at:e}");
    }

    unsafe extern "C" {
        fn asinh(x: f64) -> f64;
        fn acosh(x: f64) -> f64;
        fn atanh(x: f64) -> f64;
    }

    // Our kernels are plain Rust and give the same bits everywhere; the reference is the C library,
    // and only glibc's is this exact (MSVC's expm1 and Apple's tan are 3 ULP off in places).
    #[cfg_attr(
        not(all(target_os = "linux", target_env = "gnu")),
        ignore = "compares with glibc's libm"
    )]
    #[test]
    fn hyperbolic_and_near_one_functions_are_within_one_ulp() {
        let c_asinh = |x| unsafe { asinh(x) };
        let c_acosh = |x| unsafe { acosh(x) };
        let c_atanh = |x| unsafe { atanh(x) };
        type Libm<'a> = &'a dyn Fn(f64) -> f64;
        type Case<'a> = (&'a str, fn(f64) -> f64, Libm<'a>, f64, f64);
        let cases: [Case; 7] = [
            ("expm1", super::expm1, &f64::exp_m1, -40.0, 710.0),
            ("log1p", super::log1p, &f64::ln_1p, -1.0, 4.0),
            ("sinh", super::sinh, &f64::sinh, -711.0, 711.0),
            ("cosh", super::cosh, &f64::cosh, -711.0, 711.0),
            ("arcsinh", super::arcsinh, &c_asinh, -5.0, 5.0),
            ("arccosh", super::arccosh, &c_acosh, 1.0, 5.0),
            ("arctanh", super::arctanh, &c_atanh, -1.0, 1.0),
        ];
        for (i, (name, f, libm, low, high)) in cases.into_iter().enumerate() {
            let small = samples(20 + i as u64, -1.0, 1.0).take(400_000);
            // glibc's are within 1 ULP of the exact values, as these are (checked with mpmath),
            // sometimes on the other side.
            let (w, at) = worst(f, libm, samples(30 + i as u64, low, high).chain(small));
            assert!(w <= 2, "{name}: {w} ULP at {at:e}");
        }
        // Exact to 200 bits by mpmath, rounded: 1 ULP from each.
        assert!(ulp(super::sinh(-1.9173445890992298), -3.3279366336748617) <= 1);
        type Case32<'a> = (&'a str, fn(f32) -> f32, Libm<'a>);
        let cases32: [Case32; 7] = [
            ("expm1", super::expm1_f32, &f64::exp_m1),
            ("log1p", super::log1p_f32, &f64::ln_1p),
            ("sinh", super::sinh_f32, &f64::sinh),
            ("cosh", super::cosh_f32, &f64::cosh),
            ("arcsinh", super::arcsinh_f32, &c_asinh),
            ("arccosh", super::arccosh_f32, &c_acosh),
            ("arctanh", super::arctanh_f32, &c_atanh),
        ];
        for (name, f, libm) in cases32 {
            let (w, at) = worst32(f, libm, 13);
            assert!(w <= 1, "{name} f32: {w} ULP at {at:e}");
        }
        for x in [0.0, -0.0, 5e-324, -1e-300, 1e-17] {
            for f in [
                super::expm1,
                super::log1p,
                super::sinh,
                super::arcsinh,
                super::arctanh,
            ] {
                assert_eq!(f(x).to_bits(), x.to_bits(), "{x:e}");
            }
            assert_eq!(super::cosh(x), 1.0);
        }
    }

    // Our kernels are plain Rust and give the same bits everywhere; the reference is the C library,
    // and only glibc's is this exact (MSVC's expm1 and Apple's tan are 3 ULP off in places).
    #[cfg_attr(
        not(all(target_os = "linux", target_env = "gnu")),
        ignore = "compares with glibc's libm"
    )]
    #[test]
    fn cbrt_and_inverse_trigonometric_functions_are_within_one_ulp() {
        type Case<'a> = (&'a str, fn(f64) -> f64, fn(f64) -> f64, f64, f64);
        let cases: [Case; 4] = [
            ("cbrt", super::cbrt, f64::cbrt, -1e6, 1e6),
            ("arctan", super::arctan, f64::atan, -5.0, 5.0),
            ("arcsin", super::arcsin, f64::asin, -1.0, 1.0),
            ("arccos", super::arccos, f64::acos, -1.0, 1.0),
        ];
        for (i, (name, f, libm, low, high)) in cases.into_iter().enumerate() {
            let small = samples(40 + i as u64, -1.0, 1.0).take(400_000);
            // Both within 1 ULP of the exact values (checked with mpmath), sometimes on the other side.
            let (w, at) = worst(f, libm, samples(50 + i as u64, low, high).chain(small));
            assert!(w <= 2, "{name}: {w} ULP at {at:e}");
        }
        type Case32<'a> = (&'a str, fn(f32) -> f32, fn(f64) -> f64);
        let cases32: [Case32; 4] = [
            ("cbrt", super::cbrt_f32, f64::cbrt),
            ("arctan", super::arctan_f32, f64::atan),
            ("arcsin", super::arcsin_f32, f64::asin),
            ("arccos", super::arccos_f32, f64::acos),
        ];
        for (name, f, libm) in cases32 {
            let (w, at) = worst32(f, libm, 13);
            assert!(w <= 1, "{name} f32: {w} ULP at {at:e}");
        }
        for k in -358..341 {
            let c = 2f64.powi(k);
            assert_eq!(super::cbrt(c * c * c), c, "2^{k}");
        }
        assert_eq!(super::cbrt(27.0), 3.0);
        assert_eq!(super::cbrt(-8.0), -2.0);
        assert_eq!(super::arcsin(1.0), std::f64::consts::FRAC_PI_2);
        assert_eq!(super::arccos(-1.0), std::f64::consts::PI);
        assert_eq!(super::arccos(1.0), 0.0);
        for x in [0.0, -0.0, 5e-324, -1e-300] {
            for f in [super::arctan, super::arcsin] {
                assert_eq!(f(x).to_bits(), x.to_bits(), "{x:e}");
            }
        }
        assert_eq!(super::cbrt(-0.0).to_bits(), (-0.0f64).to_bits());
        assert_eq!(super::cbrt(-1e-300), -1e-100);
        assert_eq!(super::arctan(f64::INFINITY), std::f64::consts::FRAC_PI_2);
        assert_eq!(super::arctan(-1e300), -std::f64::consts::FRAC_PI_2);
        assert!(super::arctan(f64::NAN).is_nan());
    }

    // Our kernels are plain Rust and give the same bits everywhere; the reference is the C library,
    // and only glibc's is this exact (MSVC's expm1 and Apple's tan are 3 ULP off in places).
    #[cfg_attr(
        not(all(target_os = "linux", target_env = "gnu")),
        ignore = "compares with glibc's libm"
    )]
    #[test]
    fn arctan2_is_within_one_ulp_and_has_the_c_special_values() {
        let mut seed = 77u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f64 / (1u64 << 52) as f64 - 1.0
        };
        let mut worst = (0, 0.0, 0.0);
        for _ in 0..2_000_000 {
            let (u, v) = (next(), next());
            // Ratios across the whole range, and points near the axes.
            let y = u * 2f64.powi((v * 80.0) as i32);
            let x = v * 2f64.powi((u * 80.0) as i32);
            let (ours, libm) = (super::arctan2(y, x), y.atan2(x));
            let d = ulp(ours, libm);
            if d > worst.0 {
                worst = (d, y, x);
            }
        }
        // Both within 1 ULP of the exact values (checked with mpmath), sometimes on the other side.
        assert!(
            worst.0 <= 2,
            "{} ULP at ({:e}, {:e})",
            worst.0,
            worst.1,
            worst.2
        );
        let edges = [
            0.0,
            -0.0,
            5e-324,
            -5e-324,
            1e-310,
            1.0,
            -1.0,
            3.0,
            -7.5,
            1e300,
            -1e300,
            f64::MAX,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ];
        for y in edges {
            for x in edges {
                let (ours, libm) = (super::arctan2(y, x), y.atan2(x));
                assert!(
                    ours.to_bits() == libm.to_bits()
                        || ours.is_nan() && libm.is_nan()
                        || ulp(ours, libm) <= 1,
                    "({y:e}, {x:e}): {ours:e} against {libm:e}"
                );
            }
        }
        for (y, x) in [
            (1.0f32, 3.0f32),
            (-0.5, -2.0),
            (1e-30, 1e30),
            (3e38, 1e-38),
            (0.0, -0.0),
        ] {
            assert_eq!(
                super::arctan2_f32(y, x),
                (y as f64).atan2(x as f64) as f32,
                "({y:e}, {x:e})"
            );
        }
    }

    // Our kernels are plain Rust and give the same bits everywhere; the reference is the C library,
    // and only glibc's is this exact (MSVC's expm1 and Apple's tan are 3 ULP off in places).
    #[cfg_attr(
        not(all(target_os = "linux", target_env = "gnu")),
        ignore = "compares with glibc's libm"
    )]
    #[test]
    fn sin_cos_and_tan_are_within_one_ulp() {
        type Case<'a> = (&'a str, fn(f64) -> f64, fn(f64) -> f64);
        let cases: [Case; 3] = [
            ("sin", super::sin, f64::sin),
            ("cos", super::cos, f64::cos),
            ("tan", super::tan, f64::tan),
        ];
        let mut seed = 99u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        // Every magnitude, from 2^-30 to the largest finite number; then the usual range densely;
        // then doubles known to be closest to multiples of pi/2, and the special values.
        let mut xs: Vec<f64> = (0..600_000)
            .map(|_| {
                let r = next();
                let e = (r % 1054) as i32 - 30;
                let m = 1.0 + (r >> 11) as f64 / (1u64 << 53) as f64;
                let x = m * 2f64.powi(e.min(1023));
                if r & (1 << 10) == 0 { x } else { -x }
            })
            .collect();
        xs.extend((0..600_000).map(|_| (next() >> 11) as f64 / (1u64 << 53) as f64 * 20.0 - 10.0));
        xs.extend([
            5261692873635770.0 * 2f64.powi(499),
            8.0 * 2f64.powi(52),
            std::f64::consts::FRAC_PI_2,
            -std::f64::consts::FRAC_PI_2,
            std::f64::consts::PI,
            1e22,
            1647099.3291652855,
            1647099.0,
            1048576.0,
            0.6744,
            std::f64::consts::FRAC_PI_4,
            1e-9,
            -1e-300,
            5e-324,
            0.0,
            -0.0,
            f64::MAX,
            f64::MIN,
        ]);
        // The double closest to a multiple of pi/2 (Kahan and McDonald): the C library's cos is
        // 8 ULP off there; ours are the correctly rounded values, from mpmath at 4000 bits.
        let hardest = 6381956970095103.0 * 2f64.powi(797);
        assert_eq!(super::sin(hardest), 1.0);
        assert_eq!(super::cos(hardest), -f64::from_bits(0x3c21_4ae7_2e6b_a22f));
        assert_eq!(super::tan(hardest), -f64::from_bits(0x43bd_9ba9_a797_5636));
        for (name, f, libm) in cases {
            let (w, at) = worst(f, libm, xs.iter().copied().filter(|&x| x != hardest));
            assert!(w <= 1, "{name}: {w} ULP at {at:e}");
            for x in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
                assert!(f(x).is_nan(), "{name}({x})");
            }
        }
        assert_eq!(super::sin(-0.0).to_bits(), (-0.0f64).to_bits());
        assert_eq!(super::tan(-0.0).to_bits(), (-0.0f64).to_bits());
        assert_eq!(super::tan(-1e-300), -1e-300);
        assert_eq!(super::cos(1e-300), 1.0);
        type Case32<'a> = (&'a str, fn(f32) -> f32, fn(f64) -> f64);
        let cases32: [Case32; 3] = [
            ("sin", super::sin_f32, f64::sin),
            ("cos", super::cos_f32, f64::cos),
            ("tan", super::tan_f32, f64::tan),
        ];
        for (name, f, libm) in cases32 {
            let (w, at) = worst32(f, libm, 11);
            assert!(w <= 1, "{name} f32: {w} ULP at {at:e}");
        }
    }

    #[test]
    fn exp_is_within_one_ulp() {
        let mut seed = 0x2545F4914F6CDD1Du64;
        let (mut worst, mut off) = (0, 0);
        for i in 0..2_000_000 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            // Half anywhere, half in the range where the result is neither 0 nor infinity.
            let x = match i % 2 {
                0 => f64::from_bits(seed),
                _ => (seed >> 11) as f64 / (1u64 << 53) as f64 * 1460.0 - 750.0,
            };
            let d = ulp(super::exp(x), x.exp());
            worst = worst.max(d);
            off += (d > 0) as u32;
        }
        // Nearly always the same as the C library, which is nearly always correctly rounded.
        assert!(off < 20_000, "{off} differ");
        assert_eq!(super::exp(1.0), std::f64::consts::E);
        for x in [
            0.0,
            -0.0,
            1.0,
            -1.0,
            709.78,
            709.79,
            -708.4,
            -745.13,
            -745.2,
            1e-300,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
            f64::MIN_POSITIVE,
            5e-324,
        ] {
            assert!(
                ulp(super::exp(x), x.exp()) <= 1,
                "{x}: {} != {}",
                super::exp(x),
                x.exp()
            );
        }
        assert!(worst <= 1, "{worst} ULP");
    }
}
