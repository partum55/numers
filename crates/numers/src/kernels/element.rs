//! What one element can do. Everything follows NumPy where Rust and NumPy differ.

use std::cmp::Ordering;

mod sealed {
    pub trait Sealed {}
}

/// A type that arrays can hold: `bool`, the integers up to 64 bits, `f32` and `f64`.
pub trait Element:
    sealed::Sealed + Copy + Default + PartialEq + PartialOrd + Send + Sync + 'static
{
    /// Integers wrap around, `bool` is a logical or.
    fn add(self, other: Self) -> Self;
    /// Integers wrap around, `bool` is a logical and.
    fn multiply(self, other: Self) -> Self;
    /// Whether it differs from zero. NaN does.
    fn truthy(self) -> bool;

    /// The larger one, or NaN if either is NaN.
    #[inline(always)]
    #[allow(clippy::eq_op)] // only NaN differs from itself
    fn maximum(self, other: Self) -> Self {
        if self >= other || self != self {
            self
        } else {
            other
        }
    }
    /// The smaller one, or NaN if either is NaN.
    #[inline(always)]
    #[allow(clippy::eq_op)]
    fn minimum(self, other: Self) -> Self {
        if self <= other || self != self {
            self
        } else {
            other
        }
    }
    /// Limited to the range from `low` to `high`, or NaN if any of them is NaN.
    #[inline(always)]
    fn clip(self, low: Self, high: Self) -> Self {
        self.maximum(low).minimum(high)
    }
    /// The larger one. NaN only if both are.
    #[inline(always)]
    #[allow(clippy::eq_op)]
    fn fmax(self, other: Self) -> Self {
        if self >= other || other != other {
            self
        } else {
            other
        }
    }
    /// The smaller one. NaN only if both are.
    #[inline(always)]
    #[allow(clippy::eq_op)]
    fn fmin(self, other: Self) -> Self {
        if self <= other || other != other {
            self
        } else {
            other
        }
    }
}

/// Integers and floats.
pub trait Number: Element {
    fn subtract(self, other: Self) -> Self;
    fn negative(self) -> Self;
    fn absolute(self) -> Self;
    /// -1, 0 or 1; NaN for NaN.
    fn sign(self) -> Self;
    /// Rounds down, unlike `/` in Rust. Integers divided by zero give 0.
    fn floor_divide(self, other: Self) -> Self;
    /// Has the sign of the divisor, unlike `%` in Rust. Integers modulo zero give 0.
    fn remainder(self, other: Self) -> Self;
    /// [`Number::floor_divide`] and [`Number::remainder`] in one.
    #[inline]
    fn divmod(self, other: Self) -> (Self, Self) {
        (self.floor_divide(other), self.remainder(other))
    }
    /// The results of [`Number::divmod`] and [`Number::fmod`] for each pair, by a vectorized loop
    /// that gives the same bits. None where there is no such loop, or a pair is not one of numbers
    /// of moderate size.
    #[inline]
    fn divmod_block(_: &[Self; BLOCK], _: &[Self; BLOCK]) -> Option<[[Self; BLOCK]; 3]> {
        None
    }
    /// C-style remainder (`%`), keeping the sign of the dividend. Integers modulo zero give 0.
    fn fmod(self, other: Self) -> Self;
    /// `fmod` that cannot be represented: integer modulo zero.
    fn fmod_fails(self, other: Self) -> bool;
    /// Integers wrap around; a negative exponent rounds the result towards zero.
    fn power(self, exponent: Self) -> Self;
    /// An integer division that has no correct result: by zero, or the smallest integer by -1.
    fn division_fails(self, other: Self) -> bool;
    /// An integer power that has no integer result.
    fn power_fails(exponent: Self) -> bool;
    /// Rounds to `decimals` decimal places using ties-to-even; `factor` is `10^|decimals|`.
    fn round_decimals(self, decimals: i32, factor: f64) -> Self;
}

/// `bool` and integers.
pub trait Bits: Element {
    fn bitwise_and(self, other: Self) -> Self;
    fn bitwise_or(self, other: Self) -> Self;
    fn bitwise_xor(self, other: Self) -> Self;
    fn invert(self) -> Self;
}

/// Integers.
pub trait Integer: Number + Bits {
    /// Shifting by the width of the type or more gives 0.
    fn left_shift(self, other: Self) -> Self;
    /// Shifting by the width of the type or more gives 0, or -1 for negative numbers.
    fn right_shift(self, other: Self) -> Self;
    /// Greatest common divisor.
    fn gcd(self, other: Self) -> Self;
    /// Least common multiple.
    fn lcm(self, other: Self) -> Self;
    /// Number of 1-bits in the magnitude (`unsigned_abs`), matching NumPy.
    fn bitwise_count(self) -> u8;
}

/// How elements are summed, averaged and sorted.
pub trait Reduce: Element + Cast<Self::Sum> + Cast<Self::Mean> + Cast<f64> {
    /// `i64` or `u64` for integers and `bool`, so that small integers do not overflow.
    type Sum: Number;
    /// `f64` for integers and `bool`.
    type Mean: Float + Cast<f64>;
    const ONE: Self::Sum;
    const FLOAT: bool;
    /// An unsigned integer of the same size: loops over conditions are fastest in that type.
    type Mask: Bits + Ord + Into<u64>;
    /// Whether this element is NaN (always false for non-floats).
    #[inline(always)]
    fn is_nan(self) -> bool {
        false
    }
    /// `sum / count`
    fn average(sum: Self::Mean, count: f64) -> Self::Mean;
}

macro_rules! reduce {
    ($($order:ident $t:ident $mask:ident: $sum:ident $mean:ident;)*) => {$(
        impl Reduce for $t {
            type Sum = $sum;
            type Mean = $mean;
            type Mask = $mask;
            reduce!(@$order $t);
            const ONE: $sum = 1 as $sum;
            const FLOAT: bool = !matches!(stringify!($sum).as_bytes()[0], b'i' | b'u');
            fn average(sum: $mean, count: f64) -> $mean {
                (sum as f64 / count) as $mean
            }
        }
    )*};
    (@int $t:ident) => {};
    (@bool $t:ident) => {};
    (@float $t:ident) => {
        #[inline(always)]
        fn is_nan(self) -> bool {
            <$t>::is_nan(self)
        }
    };
}
reduce! {
    int i8 u8: i64 f64; int i16 u16: i64 f64; int i32 u32: i64 f64; int i64 u64: i64 f64;
    int u8 u8: u64 f64; int u16 u16: u64 f64; int u32 u32: u64 f64; int u64 u64: u64 f64;
    float f32 u32: f32 f32; float f64 u64: f64 f64;
    bool bool u8: i64 f64; bool RawBool u8: i64 f64;
}

/// Conversion between element types, with the rules of `as`. Anything but zero is `true`.
pub trait Cast<U> {
    fn cast(self) -> U;
}

macro_rules! float_trait {
    ($($name:ident $(= $rust:ident)?,)* ; $($odd:ident $(= $odd_rust:ident)?,)*) => {
        /// `f32` and `f64`. The functions have their NumPy names.
        pub trait Float: Number + crate::kernels::avx512::Blocks {
            const MAX_FINITE: Self;
            const MIN_FINITE: Self;
            /// The nearest number of this type.
            fn from_f64(x: f64) -> Self;
            fn divide(self, other: Self) -> Self;
            fn arctan2(self, x: Self) -> Self;
            fn hypot(self, other: Self) -> Self;
            fn copysign(self, sign: Self) -> Self;
            fn reciprocal(self) -> Self;
            fn heaviside(self, h0: Self) -> Self;
            fn logaddexp(self, other: Self) -> Self;
            fn logaddexp2(self, other: Self) -> Self;
            fn nextafter(self, other: Self) -> Self;
            fn spacing(self) -> Self;
            fn ldexp(self, exp: i32) -> Self;
            fn frexp(self) -> (Self, i32);
            fn modf(self) -> (Self, Self);
            fn sinc(self) -> Self;
            fn i0(self) -> Self;
            fn isnan(self) -> bool;
            fn isinf(self) -> bool;
            fn isposinf(self) -> bool;
            fn isneginf(self) -> bool;
            fn isfinite(self) -> bool;
            fn signbit(self) -> bool;
            fn arcsinh(self) -> Self;
            fn arccosh(self) -> Self;
            fn arctanh(self) -> Self;
            fn exp(self) -> Self;
            fn log(self) -> Self;
            fn tanh(self) -> Self;
            fn exp2(self) -> Self;
            fn log2(self) -> Self;
            fn log10(self) -> Self;
            fn expm1(self) -> Self;
            fn log1p(self) -> Self;
            fn sinh(self) -> Self;
            fn cosh(self) -> Self;
            fn cbrt(self) -> Self;
            fn arctan(self) -> Self;
            fn arcsin(self) -> Self;
            fn arccos(self) -> Self;
            fn sin(self) -> Self;
            fn cos(self) -> Self;
            fn tan(self) -> Self;
            fn sin_medium(self) -> Self;
            fn cos_medium(self) -> Self;
            fn tan_medium(self) -> Self;
            fn trig_needs_full(self) -> bool;
            $(fn $name(self) -> Self;)*
            $(fn $odd(self) -> Self;)*
        }
        float_trait!(@impl f32 $($name $(= $rust)?,)* ; $($odd $(= $odd_rust)?,)*);
        float_trait!(@impl f64 $($name $(= $rust)?,)* ; $($odd $(= $odd_rust)?,)*);
    };
    (@impl $t:ident $($name:ident $(= $rust:ident)?,)* ; $($odd:ident $(= $odd_rust:ident)?,)*) => {
        impl Float for $t {
            const MAX_FINITE: Self = <$t>::MAX;
            const MIN_FINITE: Self = <$t>::MIN;
            #[inline(always)] fn from_f64(x: f64) -> Self { x as $t }
            #[inline(always)] fn divide(self, other: Self) -> Self { self / other }
            #[inline(always)] fn arctan2(self, x: Self) -> Self { crate::kernels::math::Vector::arctan2_vector(self, x) }
            #[inline(always)] fn hypot(self, other: Self) -> Self { <$t>::hypot(self, other) }
            #[inline(always)] fn copysign(self, sign: Self) -> Self { <$t>::copysign(self, sign) }
            #[inline(always)] fn reciprocal(self) -> Self { 1.0 / self }
            #[inline(always)]
            fn heaviside(self, h0: Self) -> Self {
                if self.is_nan() {
                    self
                } else if self == 0.0 {
                    h0
                } else if self < 0.0 {
                    0.0
                } else {
                    1.0
                }
            }
            #[inline]
            fn logaddexp(self, other: Self) -> Self {
                if self.is_nan() || other.is_nan() {
                    let inf = std::hint::black_box(<$t>::INFINITY);
                    std::hint::black_box(inf - inf);
                    return self + other;
                }
                if self == other {
                    self + <$t>::from_f64(std::f64::consts::LN_2)
                } else {
                    let tmp = self - other;
                    if tmp > 0.0 {
                        self + (-tmp).exp().ln_1p()
                    } else {
                        other + tmp.exp().ln_1p()
                    }
                }
            }
            #[inline]
            fn logaddexp2(self, other: Self) -> Self {
                if self.is_nan() || other.is_nan() {
                    let inf = std::hint::black_box(<$t>::INFINITY);
                    std::hint::black_box(inf - inf);
                    return self + other;
                }
                if self == other {
                    self + 1.0
                } else {
                    let tmp = self - other;
                    let log2e = <$t>::from_f64(std::f64::consts::LOG2_E);
                    if tmp > 0.0 {
                        self + (-tmp).exp2().ln_1p() * log2e
                    } else {
                        other + tmp.exp2().ln_1p() * log2e
                    }
                }
            }
            #[inline(always)]
            fn nextafter(self, other: Self) -> Self {
                float_trait!(@nextafter $t self other)
            }
            #[inline]
            fn spacing(self) -> Self {
                if self.is_nan() {
                    return self; // with its sign and payload
                }
                if self.is_infinite() {
                    return <$t>::NAN;
                }
                if self == 0.0 {
                    return <$t>::from_bits(1);
                }
                let a = self.abs();
                let next = a.next_up();
                if next.is_infinite() {
                    let mx = std::hint::black_box(<$t>::MAX);
                    std::hint::black_box(mx * mx);
                    <$t>::INFINITY.copysign(self)
                } else {
                    (next - a).copysign(self)
                }
            }
            #[inline(always)]
            fn ldexp(self, exp: i32) -> Self {
                float_trait!(@ldexp $t self exp)
            }
            #[inline]
            fn frexp(self) -> (Self, i32) {
                if self == 0.0 {
                    (self, 0)
                } else if !self.is_finite() {
                    // What the C library gives, so what NumPy gives: Windows' frexp says -1.
                    (self, if cfg!(windows) { -1 } else { 0 })
                } else {
                    float_trait!(@frexp $t self)
                }
            }
            #[inline]
            fn modf(self) -> (Self, Self) {
                if self.is_nan() {
                    (self, self)
                } else if self.is_infinite() {
                    ((0.0 as $t).copysign(self), self)
                } else {
                    let i = self.trunc();
                    let f = self - i;
                    (if f == 0.0 { (0.0 as $t).copysign(self) } else { f }, i)
                }
            }
            #[inline]
            fn sinc(self) -> Self {
                if self == 0.0 {
                    1.0
                } else {
                    let y = <$t>::from_f64(std::f64::consts::PI) * self;
                    y.sin() / y
                }
            }
            #[inline]
            fn i0(self) -> Self {
                let x = self.abs();
                if x <= 8.0 {
                    x.exp() * chbevl(x / 2.0 - 2.0, &I0_A)
                } else {
                    // In two steps: the exponential alone overflows before the function does.
                    let half = (0.5 * x).exp();
                    if x == Self::INFINITY { return x }
                    half * (chbevl(32.0 / x - 2.0, &I0_B) / x.sqrt()) * half
                }
            }
            #[inline(always)] fn isnan(self) -> bool { self.is_nan() }
            #[inline(always)] fn isinf(self) -> bool { self.is_infinite() }
            #[inline(always)] fn isposinf(self) -> bool { self == <$t>::INFINITY }
            #[inline(always)] fn isneginf(self) -> bool { self == <$t>::NEG_INFINITY }
            #[inline(always)] fn isfinite(self) -> bool { self.is_finite() }
            #[inline(always)] fn signbit(self) -> bool { self.is_sign_negative() }
            // SAFETY: these are plain C functions without preconditions.
            #[inline(always)] fn arcsinh(self) -> Self { crate::kernels::math::Vector::arcsinh_vector(self) }
            #[inline(always)] fn arccosh(self) -> Self { crate::kernels::math::Vector::arccosh_vector(self) }
            #[inline(always)] fn arctanh(self) -> Self { crate::kernels::math::Vector::arctanh_vector(self) }
            #[inline(always)] fn exp(self) -> Self { crate::kernels::math::Vector::exp_vector(self) }
            #[inline(always)] fn log(self) -> Self { crate::kernels::math::Vector::log_vector(self) }
            #[inline(always)] fn tanh(self) -> Self { crate::kernels::math::Vector::tanh_vector(self) }
            #[inline(always)] fn exp2(self) -> Self { crate::kernels::math::Vector::exp2_vector(self) }
            #[inline(always)] fn log2(self) -> Self { crate::kernels::math::Vector::log2_vector(self) }
            #[inline(always)] fn log10(self) -> Self { crate::kernels::math::Vector::log10_vector(self) }
            #[inline(always)] fn expm1(self) -> Self { crate::kernels::math::Vector::expm1_vector(self) }
            #[inline(always)] fn log1p(self) -> Self { crate::kernels::math::Vector::log1p_vector(self) }
            #[inline(always)] fn sinh(self) -> Self { crate::kernels::math::Vector::sinh_vector(self) }
            #[inline(always)] fn cosh(self) -> Self { crate::kernels::math::Vector::cosh_vector(self) }
            #[inline(always)] fn cbrt(self) -> Self { crate::kernels::math::Vector::cbrt_vector(self) }
            #[inline(always)] fn arctan(self) -> Self { crate::kernels::math::Vector::arctan_vector(self) }
            #[inline(always)] fn arcsin(self) -> Self { crate::kernels::math::Vector::arcsin_vector(self) }
            #[inline(always)] fn arccos(self) -> Self { crate::kernels::math::Vector::arccos_vector(self) }
            #[inline(always)] fn sin(self) -> Self { crate::kernels::math::Vector::sin_vector(self) }
            #[inline(always)] fn cos(self) -> Self { crate::kernels::math::Vector::cos_vector(self) }
            #[inline(always)] fn tan(self) -> Self { crate::kernels::math::Vector::tan_vector(self) }
            #[inline(always)] fn sin_medium(self) -> Self { crate::kernels::math::Vector::sin_medium(self) }
            #[inline(always)] fn cos_medium(self) -> Self { crate::kernels::math::Vector::cos_medium(self) }
            #[inline(always)] fn tan_medium(self) -> Self { crate::kernels::math::Vector::tan_medium(self) }
            #[inline(always)] fn trig_needs_full(self) -> bool { crate::kernels::math::Vector::trig_needs_full(self) }
            $(#[inline(always)] fn $name(self) -> Self { float_trait!(@call $t self $name $($rust)?) })*
            $(#[inline(always)] fn $odd(self) -> Self {
                if float_trait!(@tiny $t self) { self } else { float_trait!(@call $t self $odd $($odd_rust)?) }
            })*
        }
    };
    // Zero or subnormal, on the bits.
    (@tiny $t:ident $x:ident) => { ($x.to_bits() << 1) < (<$t>::MIN_POSITIVE.to_bits() << 1) };
    (@call $t:ident $x:ident $name:ident $rust:ident) => { <$t>::$rust($x) };
    (@call $t:ident $x:ident $name:ident) => { <$t>::$name($x) };
    (@nextafter f32 $x:ident $y:ident) => { unsafe { nextafterf($x, $y) } };
    (@nextafter f64 $x:ident $y:ident) => { unsafe { nextafter($x, $y) } };
    // Through f64 the f32 results are the same as ldexpf's and frexpf's: exact, or rounded once.
    (@ldexp f32 $x:ident $e:ident) => { scalbn($x as f64, $e) as f32 };
    (@ldexp f64 $x:ident $e:ident) => { scalbn($x, $e) };
    (@frexp f32 $x:ident) => {{
        let (m, e) = frexp_finite($x as f64);
        (m as f32, e)
    }};
    (@frexp f64 $x:ident) => { frexp_finite($x) };
}

unsafe extern "C" {
    fn nextafter(x: f64, y: f64) -> f64;
    fn nextafterf(x: f32, y: f32) -> f32;
}

/// `x * 2**n`, rounded once: the C library's `scalbn` (musl's steps), so `ldexp`'s results.
#[inline]
fn scalbn(x: f64, mut n: i32) -> f64 {
    let two_1023 = f64::from_bits(0x7fe0_0000_0000_0000);
    // 2**-1022 * 2**53: the exponent is lowered in steps that stay normal, so only the
    // last product rounds.
    let two_m969 = f64::from_bits(0x0360_0000_0000_0000);
    let mut y = x;
    if n > 1023 {
        y *= two_1023;
        n -= 1023;
        if n > 1023 {
            y *= two_1023;
            n = (n - 1023).min(1023);
        }
    } else if n < -1022 {
        y *= two_m969;
        n += 1022 - 53;
        if n < -1022 {
            y *= two_m969;
            n = (n + 1022 - 53).max(-1022);
        }
    }
    y * f64::from_bits(((0x3ff + n) as u64) << 52)
}

/// `frexp` of a finite, non-zero `x`, on the bits: the mantissa in `[0.5, 1)`, exact.
#[inline]
fn frexp_finite(x: f64) -> (f64, i32) {
    let bits = x.to_bits();
    let exp = ((bits >> 52) & 0x7ff) as i32;
    if exp == 0 {
        // Subnormal: scaled by 2**64 it is normal, and exactly so.
        let (m, e) = frexp_finite(x * f64::from_bits(0x43f0_0000_0000_0000));
        return (m, e - 64);
    }
    (
        f64::from_bits((bits & !(0x7ff << 52)) | (1022 << 52)),
        exp - 1022,
    )
}

macro_rules! frexp_slice {
    ($name:ident, $part:ident, $t:ty) => {
        /// Whether any of `src` is subnormal, infinite or NaN: those come out wrong here.
        #[inline(always)]
        fn $part(src: &[$t], mant: &mut [$t], exp: &mut [i32]) -> bool {
            let mut special = false;
            for ((&x, m), e) in src.iter().zip(mant.iter_mut()).zip(exp.iter_mut()) {
                let bits = (x as f64).to_bits();
                let ex = ((bits >> 52) & 0x7ff) as i32;
                let normal = ex != 0 && ex != 0x7ff;
                let mn = f64::from_bits((bits & !(0x7ff << 52)) | (1022 << 52)) as $t;
                *m = if normal { mn } else { x };
                *e = if normal { ex - 1022 } else { 0 };
                special |= !normal & (x != 0.0);
            }
            special
        }

        /// [`Float::frexp`] of each of `src`, into `mant` and `exp` (all of one length): normal
        /// numbers in a loop the compiler vectorizes, then the rest one by one.
        pub(crate) fn $name(src: &[$t], mant: &mut [$t], exp: &mut [i32]) {
            let special = crate::kernels::walk::simd(
                #[inline(always)]
                || $part(src, mant, exp),
            );
            if special {
                for ((&x, m), e) in src.iter().zip(mant.iter_mut()).zip(exp.iter_mut()) {
                    if x != 0.0 && !x.is_normal() {
                        (*m, *e) = x.frexp();
                    }
                }
            }
        }
    };
}

frexp_slice!(frexp_f64, frexp_f64_part, f64);
frexp_slice!(frexp_f32, frexp_f32_part, f32);

macro_rules! modf_slice {
    ($name:ident, $part:ident, $t:ty) => {
        #[inline(always)]
        fn $part(src: &[$t], frac: &mut [$t], int: &mut [$t]) {
            for ((&x, f), i) in src.iter().zip(frac.iter_mut()).zip(int.iter_mut()) {
                let t = x.trunc();
                let d = x - t;
                *i = t;
                *f = if d == 0.0 || x.is_infinite() {
                    (0.0 as $t).copysign(x)
                } else {
                    d
                };
            }
        }

        /// [`Float::modf`] of each of `src`, into `frac` and `int` (all of one length), in a loop
        /// the compiler vectorizes.
        pub(crate) fn $name(src: &[$t], frac: &mut [$t], int: &mut [$t]) {
            crate::kernels::walk::simd(
                #[inline(always)]
                || $part(src, frac, int),
            )
        }
    };
}

modf_slice!(modf_f64, modf_f64_part, f64);
modf_slice!(modf_f32, modf_f32_part, f32);

/// Chebyshev evaluation, matching NumPy's `i0` (`_chbevl`) for Cephes Bessel I0.
#[inline]
fn chbevl<T: Float>(x: T, vals: &[f64]) -> T {
    let mut b0 = T::from_f64(vals[0]);
    let mut b1 = T::from_f64(0.0);
    let mut b2 = b1;
    for &v in &vals[1..] {
        b2 = b1;
        b1 = b0;
        b0 = x.multiply(b1).subtract(b2).add(T::from_f64(v));
    }
    T::from_f64(0.5).multiply(b0.subtract(b2))
}

const I0_A: [f64; 30] = [
    -4.4153416464793395e-18,
    3.3307945188222384e-17,
    -2.431279846547955e-16,
    1.715391285555133e-15,
    -1.1685332877993451e-14,
    7.676185498604936e-14,
    -4.856446783111929e-13,
    2.95505266312964e-12,
    -1.726826291441556e-11,
    9.675809035373237e-11,
    -5.189795601635263e-10,
    2.6598237246823866e-09,
    -1.300025009986248e-08,
    6.046995022541919e-08,
    -2.670793853940612e-07,
    1.1173875391201037e-06,
    -4.4167383584587505e-06,
    1.6448448070728896e-05,
    -5.754195010082104e-05,
    0.00018850288509584165,
    -0.0005763755745385824,
    0.0016394756169413357,
    -0.004324309995050576,
    0.010546460394594998,
    -0.02373741480589947,
    0.04930528423967071,
    -0.09490109704804764,
    0.17162090152220877,
    -0.3046826723431984,
    0.6767952744094761,
];

const I0_B: [f64; 25] = [
    -7.233180487874754e-18,
    -4.830504485944182e-18,
    4.46562142029676e-17,
    3.461222867697461e-17,
    -2.8276239805165836e-16,
    -3.425485619677219e-16,
    1.7725601330565263e-15,
    3.8116806693526224e-15,
    -9.554846698828307e-15,
    -4.150569347287222e-14,
    1.54008621752141e-14,
    3.8527783827421426e-13,
    7.180124451383666e-13,
    -1.7941785315068062e-12,
    -1.3215811840447713e-11,
    -3.1499165279632416e-11,
    1.1889147107846439e-11,
    4.94060238822497e-10,
    3.3962320257083865e-09,
    2.266668990498178e-08,
    2.0489185894690638e-07,
    2.8913705208347567e-06,
    6.889758346916825e-05,
    0.0033691164782556943,
    0.8044904110141088,
];

float_trait! {
    sqrt,
    floor, ceil, trunc, rint = round_ties_even,
    radians = to_radians, degrees = to_degrees,
    ;
}

/// `x % y`, which has no rounding error, from a quotient where that is not too big: a division and
/// a multiplication, not the loop over the digits of the quotient in the C library.
trait ExactRem {
    fn exact_rem(self, other: Self) -> Self;
    /// `floor(self / other)` from their [`ExactRem::exact_rem`].
    fn floor_from(self, other: Self, rem: Self) -> Self;
}

macro_rules! floor_from {
    ($t:ident) => {
        #[inline(always)]
        fn floor_from(self, other: $t, rem: $t) -> $t {
            let mut div = (self - rem) / other;
            if rem != 0.0 && (other < 0.0) != (rem < 0.0) {
                div -= 1.0;
            }
            if div == 0.0 {
                return (0.0 as $t).copysign(self / other);
            }
            let floor = div.floor();
            if div - floor > 0.5 {
                floor + 1.0
            } else {
                floor
            }
        }
    };
}

impl ExactRem for f64 {
    floor_from!(f64);
    #[inline(always)]
    fn exact_rem(self, other: f64) -> f64 {
        #[cfg(target_arch = "x86_64")]
        let fused = super::walk::level() > super::walk::Level::Generic;
        #[cfg(not(target_arch = "x86_64"))]
        let fused = cfg!(target_feature = "neon");
        let (x, y) = (self.abs(), other.abs());
        // Zeros, infinities, NaNs and products that could underflow go to the C library.
        if !(fused && x < f64::INFINITY && y > 1e-200 && y < f64::INFINITY) {
            return self % other;
        }
        let quotient = x / y;
        if quotient >= (1u64 << 52) as f64 {
            return self % other;
        }
        // The rounding may take the quotient up to the next whole number, but no further. Then
        // `rest` is negative by less than `y`, and exact as well, as is the sum.
        let rest = quotient.trunc().mul_add(-y, x);
        let rest = if rest < 0.0 { rest + y } else { rest };
        rest.copysign(self)
    }
}

impl ExactRem for f32 {
    floor_from!(f32);
    #[inline(always)]
    fn exact_rem(self, other: f32) -> f32 {
        let (x, y) = (f64::from(self.abs()), f64::from(other.abs()));
        if !(x < f64::INFINITY && y > 0.0 && y < f64::INFINITY) {
            return self % other;
        }
        let quotient = x / y;
        if quotient >= (1u32 << 28) as f64 {
            return self % other;
        }
        // As for `f64`, where the product has room for all digits of both factors.
        let rest = x - quotient.trunc() * y;
        let rest = if rest < 0.0 { rest + y } else { rest };
        (rest as f32).copysign(self)
    }
}

/// Pairs that [`Number::divmod_block`] takes at once.
pub(crate) const BLOCK: usize = 64;

/// The places of `//`, `%` and `fmod` in what [`Number::divmod_block`] gives.
pub(crate) const DIV: u8 = 0;
pub(crate) const MODULO: u8 = 1;
pub(crate) const FMOD: u8 = 2;

/// `//`, `%` or `fmod` for contiguous elements, or one for all where a step is 0: the loop of
/// blocks behind [`crate::kernels::avx512::Pair`].
///
/// # Safety
/// `n` elements, `sa` and `sb` (0 or 1) apart, are valid at `a` and `b`, and as many can be written
/// at `out`.
pub(crate) unsafe fn quotients<T: Number, const WHICH: u8>(
    a: *const T,
    sa: usize,
    b: *const T,
    sb: usize,
    out: *mut T,
    n: usize,
) {
    let mut i = 0;
    while i < n {
        let len = BLOCK.min(n - i);
        // SAFETY: elements `i..i + len` are valid; nothing is written before all of them are read.
        unsafe {
            let (a, b) = (a.add(i * sa), b.add(i * sb));
            let (mut x, mut y) = ([*a; BLOCK], [*b; BLOCK]);
            if sa == 1 {
                std::ptr::copy_nonoverlapping(a, x.as_mut_ptr(), len);
            }
            if sb == 1 {
                std::ptr::copy_nonoverlapping(b, y.as_mut_ptr(), len);
            }
            let own = match T::divmod_block(&x, &y) {
                Some(all) => all[WHICH as usize],
                None => {
                    for k in 0..len {
                        x[k] = match WHICH {
                            DIV => x[k].floor_divide(y[k]),
                            MODULO => x[k].remainder(y[k]),
                            _ => x[k].fmod(y[k]),
                        };
                    }
                    x
                }
            };
            std::ptr::copy_nonoverlapping(own.as_ptr(), out.add(i), len);
        }
        i += len;
    }
}

/// The exponent of a float as its bits hold it, from which its size is known without a comparison
/// of floats.
macro_rules! exponent {
    (f64 $x:expr) => {
        ($x.to_bits() >> 52 & 0x7ff) as i32
    };
    (f32 $x:expr) => {
        ($x.to_bits() >> 23 & 0xff) as i32
    };
}

/// The body of [`Number::divmod_block`]: [`ExactRem`] and what [`Number::divmod`] makes of it, with
/// choices in place of branches, which the signs of the operands make at random.
macro_rules! divmod_block {
    ($t:ident, $quotient_bits:literal, $least:literal, $greatest:literal, $rest:expr) => {
        #[inline]
        fn divmod_block(x: &[$t; BLOCK], y: &[$t; BLOCK]) -> Option<[[$t; BLOCK]; 3]> {
            #[cfg(target_arch = "x86_64")]
            let fused = super::walk::level() > super::walk::Level::Generic;
            #[cfg(not(target_arch = "x86_64"))]
            let fused = cfg!(target_feature = "neon");
            if !fused {
                return None;
            }
            super::walk::simd(
                    #[inline(always)]
                    || {
                        let mut ok = true;
                        for k in 0..BLOCK {
                            let (ex, ey) = (exponent!($t x[k]), exponent!($t y[k]));
                            ok &= (ex <= $greatest)
                                & (ey >= $least)
                                & (ey <= $greatest)
                                & (ex - ey < $quotient_bits);
                        }
                        if !ok {
                            return None;
                        }
                        let mut out = [[0.0; BLOCK]; 3];
                        let [div, modulo, fmod] = &mut out;
                        for k in 0..BLOCK {
                            let (x, y) = (x[k], y[k]);
                            let rem = ($rest)(x.abs(), y.abs()).copysign(x);
                            let zero = rem == 0.0;
                            let apart = !zero & ((y < 0.0) != (rem < 0.0));
                            let q = (x - rem) / y;
                            let q = if apart { q - 1.0 } else { q };
                            let floor = q.floor();
                            let floor = if q - floor > 0.5 { floor + 1.0 } else { floor };
                            let nothing = (0.0 as $t).copysign(x) * (1.0 as $t).copysign(y);
                            div[k] = if q == 0.0 { nothing } else { floor };
                            let own = if apart { rem + y } else { rem };
                            modulo[k] = if zero { (0.0 as $t).copysign(y) } else { own };
                            fmod[k] = rem;
                        }
                        Some(out)
                    },
                )
        }
    };
}

/// The remainder of numbers above zero, as [`ExactRem`] finds it.
#[inline(always)]
fn rest_f64(x: f64, y: f64) -> f64 {
    let rest = (x / y).trunc().mul_add(-y, x);
    if rest < 0.0 { rest + y } else { rest }
}

#[inline(always)]
fn rest_f32(x: f32, y: f32) -> f32 {
    let (x, y) = (f64::from(x), f64::from(y));
    let rest = x - (x / y).trunc() * y;
    (if rest < 0.0 { rest + y } else { rest }) as f32
}

macro_rules! by_blocks {
    // The quotient stays below 2**51, and the divisor above 2**-600.
    (f64) => {
        divmod_block!(f64, 51, 423, 2046, rest_f64);
    };
    (f32) => {
        divmod_block!(f32, 27, 1, 254, rest_f32);
    };
}

macro_rules! floats {
    ($($t:ident)*) => {$(
        impl sealed::Sealed for $t {}
        impl Element for $t {
            #[inline(always)] fn add(self, other: Self) -> Self { self + other }
            #[inline(always)] fn multiply(self, other: Self) -> Self { self * other }
            #[inline(always)] fn truthy(self) -> bool { self != 0.0 }
        }
        impl Number for $t {
            #[inline(always)] fn subtract(self, other: Self) -> Self { self - other }
            #[inline(always)] fn negative(self) -> Self { -self }
            #[inline(always)] fn absolute(self) -> Self { self.abs() }
            #[inline(always)]
            fn sign(self) -> Self {
                if self > 0.0 { 1.0 } else if self < 0.0 { -1.0 } else if self == 0.0 { 0.0 } else { self }
            }
            #[inline]
            fn floor_divide(self, other: Self) -> Self {
                if other == 0.0 {
                    return self / other;
                }
                self.floor_from(other, self.exact_rem(other))
            }
            #[inline]
            fn remainder(self, other: Self) -> Self {
                // NumPy finds the quotient too and warns when it overflows; the C library's fmod
                // raises the same errors on Linux only.
                let (div, modulo) = self.divmod(other);
                std::hint::black_box(div);
                modulo
            }
            #[inline]
            fn divmod(self, other: Self) -> (Self, Self) {
                if other == 0.0 {
                    return (self / other, self % other);
                }
                let modulo = self.exact_rem(other);
                let div = self.floor_from(other, modulo);
                let modulo = if modulo == 0.0 {
                    (0.0 as $t).copysign(other)
                } else if (other < 0.0) != (modulo < 0.0) {
                    modulo + other
                } else {
                    modulo
                };
                (div, modulo)
            }
            by_blocks!($t);
            #[inline(always)] fn fmod(self, other: Self) -> Self { self.exact_rem(other) }
            #[inline(always)] fn fmod_fails(self, _: Self) -> bool { false }
            #[inline(always)] fn power(self, exponent: Self) -> Self { self.powf(exponent) }
            #[inline(always)] fn division_fails(self, _: Self) -> bool { false }
            #[inline(always)] fn power_fails(_: Self) -> bool { false }
            #[inline]
            fn round_decimals(self, decimals: i32, factor: f64) -> Self {
                if decimals == 0 {
                    self.round_ties_even()
                } else if decimals > 0 {
                    let s = factor as $t;
                    (self * s).round_ties_even() / s
                } else {
                    let s = factor as $t;
                    (self / s).round_ties_even() * s
                }
            }
        }
    )*};
}
floats!(f32 f64);

macro_rules! integers {
    ($($t:ident $signed:tt,)*) => {$(
        impl sealed::Sealed for $t {}
        impl Element for $t {
            #[inline(always)] fn add(self, other: Self) -> Self { self.wrapping_add(other) }
            #[inline(always)] fn multiply(self, other: Self) -> Self { self.wrapping_mul(other) }
            #[inline(always)] fn truthy(self) -> bool { self != 0 }
        }
        impl Number for $t {
            #[inline(always)] fn subtract(self, other: Self) -> Self { self.wrapping_sub(other) }
            #[inline(always)] fn negative(self) -> Self { self.wrapping_neg() }
            #[inline(always)] fn absolute(self) -> Self { integers!(@abs $signed self) }
            #[inline(always)]
            fn sign(self) -> Self {
                (self > 0) as $t - integers!(@negative $signed self) as $t
            }
            #[inline]
            fn floor_divide(self, other: Self) -> Self {
                if other == 0 {
                    return 0;
                }
                let (div, modulo) = (self.wrapping_div(other), self.wrapping_rem(other));
                let down = modulo != 0 && integers!(@negative $signed modulo) != integers!(@negative $signed other);
                if down { div.wrapping_sub(1) } else { div }
            }
            #[inline]
            fn remainder(self, other: Self) -> Self {
                if other == 0 {
                    return 0;
                }
                let modulo = self.wrapping_rem(other);
                let wrong = modulo != 0 && integers!(@negative $signed modulo) != integers!(@negative $signed other);
                if wrong { modulo + other } else { modulo }
            }
            #[inline(always)]
            fn fmod(self, other: Self) -> Self {
                if other == 0 { 0 } else { self.wrapping_rem(other) }
            }
            #[inline(always)]
            fn fmod_fails(self, other: Self) -> bool {
                other == 0
            }
            fn power(self, exponent: Self) -> Self {
                if Self::power_fails(exponent) {
                    return match self {
                        1 => 1,
                        // -1 to an even or odd power
                        _ if self.wrapping_add(1) == 0 => if exponent % 2 == 0 { 1 } else { self },
                        _ => 0,
                    };
                }
                let (mut base, mut e, mut result) = (self, exponent, 1 as $t);
                while e != 0 {
                    if e & 1 == 1 {
                        result = result.wrapping_mul(base);
                    }
                    base = base.wrapping_mul(base);
                    e >>= 1;
                }
                result
            }
            #[inline(always)]
            fn division_fails(self, other: Self) -> bool {
                other == 0 || self.checked_div(other).is_none()
            }
            #[inline(always)] fn power_fails(exponent: Self) -> bool { integers!(@negative $signed exponent) }
            #[inline]
            fn round_decimals(self, decimals: i32, factor: f64) -> Self {
                if decimals >= 0 {
                    self
                } else {
                    ((self as f64 / factor).round_ties_even() * factor) as i128 as $t
                }
            }
        }
        impl Bits for $t {
            #[inline(always)] fn bitwise_and(self, other: Self) -> Self { self & other }
            #[inline(always)] fn bitwise_or(self, other: Self) -> Self { self | other }
            #[inline(always)] fn bitwise_xor(self, other: Self) -> Self { self ^ other }
            #[inline(always)] fn invert(self) -> Self { !self }
        }
        impl Integer for $t {
            #[inline(always)]
            fn left_shift(self, other: Self) -> Self {
                if (other as u64) < <$t>::BITS as u64 { self << other } else { 0 }
            }
            #[inline(always)]
            fn right_shift(self, other: Self) -> Self {
                let last = <$t>::BITS - 1;
                if (other as u64) <= last as u64 { self >> other } else { self >> last >> 1u32.min(last) }
            }
            #[inline]
            fn gcd(self, other: Self) -> Self {
                let ua = integers!(@uabs $signed self);
                let ub = integers!(@uabs $signed other);
                gcd_u64(ua, ub) as $t
            }
            #[inline]
            fn lcm(self, other: Self) -> Self {
                let ua = integers!(@uabs $signed self);
                let ub = integers!(@uabs $signed other);
                if ua == 0 || ub == 0 {
                    0
                } else {
                    (ua / gcd_u64(ua, ub)).wrapping_mul(ub) as $t
                }
            }
            #[inline(always)]
            fn bitwise_count(self) -> u8 {
                integers!(@uabs $signed self).count_ones() as u8
            }
        }
    )*};
    (@abs signed $x:ident) => { $x.wrapping_abs() };
    (@abs unsigned $x:ident) => { $x };
    (@uabs signed $x:ident) => { $x.unsigned_abs() as u64 };
    (@uabs unsigned $x:ident) => { $x as u64 };
    (@negative signed $x:ident) => { ($x < 0) };
    (@negative unsigned $x:ident) => {{
        let _ = $x;
        false
    }};
}
integers! {
    i8 signed, i16 signed, i32 signed, i64 signed,
    u8 unsigned, u16 unsigned, u32 unsigned, u64 unsigned,
}

#[inline]
fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

/// A NumPy `bool`. Unlike in Rust, any non-zero byte means true.
#[derive(Clone, Copy, Default)]
#[repr(transparent)]
pub struct RawBool(pub u8);

impl From<RawBool> for bool {
    #[inline(always)]
    fn from(x: RawBool) -> bool {
        x.0 != 0
    }
}
impl From<bool> for RawBool {
    #[inline(always)]
    fn from(x: bool) -> RawBool {
        RawBool(x as u8)
    }
}
impl PartialEq for RawBool {
    #[inline(always)]
    fn eq(&self, other: &Self) -> bool {
        bool::from(*self) == bool::from(*other)
    }
}
impl PartialOrd for RawBool {
    #[inline(always)]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        bool::from(*self).partial_cmp(&bool::from(*other))
    }
}

macro_rules! bools {
    ($($t:ident)*) => {$(
        impl sealed::Sealed for $t {}
        impl Element for $t {
            #[inline(always)] fn add(self, other: Self) -> Self { self.bitwise_or(other) }
            #[inline(always)] fn multiply(self, other: Self) -> Self { self.bitwise_and(other) }
            #[inline(always)] fn truthy(self) -> bool { self.into() }
        }
        impl Bits for $t {
            #[inline(always)] fn bitwise_and(self, other: Self) -> Self { (self.truthy() & other.truthy()).into() }
            #[inline(always)] fn bitwise_or(self, other: Self) -> Self { (self.truthy() | other.truthy()).into() }
            #[inline(always)] fn bitwise_xor(self, other: Self) -> Self { (self.truthy() ^ other.truthy()).into() }
            #[inline(always)] fn invert(self) -> Self { (!self.truthy()).into() }
        }
        impl Cast<$t> for $t {
            #[inline(always)] fn cast(self) -> $t { self }
        }
        bools!(@cast $t i8 i16 i32 i64 u8 u16 u32 u64 f32 f64);
    )*};
    (@cast $t:ident $($n:ident)*) => {$(
        impl Cast<$n> for $t {
            #[inline(always)] fn cast(self) -> $n { self.truthy() as u8 as $n }
        }
        impl Cast<$t> for $n {
            #[inline(always)] fn cast(self) -> $t { self.truthy().into() }
        }
    )*};
}
bools!(bool RawBool);

macro_rules! casts {
    ($($from:ident)*) => { $(casts!(@to $from i8 i16 i32 i64 u8 u16 u32 u64 f32 f64);)* };
    (@to $from:ident $($to:ident)*) => {$(
        impl Cast<$to> for $from {
            #[inline(always)] fn cast(self) -> $to { self as $to }
        }
    )*};
}
casts!(i8 i16 i32 i64 u8 u16 u32 u64 f32 f64);

// float16 converts through f32 (exact) and from f64 (one rounding).
macro_rules! f16_casts {
    ($($t:ident)*) => {$(
        impl Cast<$t> for crate::half::f16 {
            #[inline(always)] fn cast(self) -> $t { Cast::<$t>::cast(self.to_f32()) }
        }
        impl Cast<crate::half::f16> for $t {
            #[inline(always)]
            fn cast(self) -> crate::half::f16 { crate::half::f16::from_f64(Cast::<f64>::cast(self)) }
        }
    )*};
}
f16_casts!(i8 i16 i32 i64 u8 u16 u32 u64 f32 f64 RawBool);
impl Cast<crate::half::f16> for crate::half::f16 {
    #[inline(always)]
    fn cast(self) -> crate::half::f16 {
        self
    }
}

#[cfg(test)]
mod tests {
    use super::{frexp_finite, scalbn};

    unsafe extern "C" {
        fn ldexp(x: f64, exp: std::ffi::c_int) -> f64;
        fn frexp(x: f64, exp: *mut std::ffi::c_int) -> f64;
    }

    /// The vectorized `modf` gives [`super::Float::modf`]'s bits on every kind of number.
    #[test]
    fn modf_slice_matches_scalar() {
        use super::Float;
        let src = [
            0.0,
            -0.0,
            1.5,
            -1.5,
            2.0,
            -3.0,
            1e300,
            -1e-310,
            5e-324,
            0.3,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
            -f64::NAN,
            4503599627370497.5,
        ];
        let (mut f, mut i) = ([0.0; 15], [0.0; 15]);
        super::modf_f64(&src, &mut f, &mut i);
        for (k, &x) in src.iter().enumerate() {
            let (ef, ei) = x.modf();
            assert_eq!(
                (f[k].to_bits(), i[k].to_bits()),
                (ef.to_bits(), ei.to_bits()),
                "{x}"
            );
        }
        let src32: Vec<f32> = src.iter().map(|&x| x as f32).collect();
        let (mut f, mut i) = (vec![0.0f32; 15], vec![0.0f32; 15]);
        super::modf_f32(&src32, &mut f, &mut i);
        for (k, &x) in src32.iter().enumerate() {
            let (ef, ei) = x.modf();
            assert_eq!(
                (f[k].to_bits(), i[k].to_bits()),
                (ef.to_bits(), ei.to_bits()),
                "{x}"
            );
        }
    }

    /// The bit-level `scalbn` and `frexp` give the C library's results, bit for bit, on
    /// normal, subnormal, huge and tiny numbers and on exponents that overflow or underflow.
    #[test]
    #[cfg_attr(miri, ignore)] // calls into the C library
    fn ldexp_and_frexp_match_the_c_library() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let specials = [
            1.0,
            -1.0,
            0.5,
            f64::MIN_POSITIVE,
            5e-324,
            -5e-324,
            f64::MAX,
            1e-310,
            3.0,
        ];
        for i in 0..200_000 {
            let x = if i < specials.len() {
                specials[i]
            } else {
                f64::from_bits(next())
            };
            if !x.is_finite() || x == 0.0 {
                continue;
            }
            let n = (next() % 4400) as i32 - 2200;
            // SAFETY: plain C functions on numbers; `e` outlives the call.
            let (want, wm, we) = unsafe {
                let mut e = 0;
                (ldexp(x, n), frexp(x, &mut e), e)
            };
            assert_eq!(scalbn(x, n).to_bits(), want.to_bits(), "ldexp({x:e}, {n})");
            let (m, e) = frexp_finite(x);
            assert_eq!((m.to_bits(), e), (wm.to_bits(), we), "frexp({x:e})");
        }
    }

    #[test]
    fn exact_rem_is_that_of_the_c_library() {
        use super::ExactRem;
        let mut state = 11u64;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            state ^ state >> 31
        };
        let same = |x: f64, y: f64| {
            let (got, want) = (x.exact_rem(y), std::hint::black_box(x) % y);
            assert!(
                got.to_bits() == want.to_bits() || got.is_nan() && want.is_nan(),
                "{x} {y}"
            );
            let (x, y) = (x as f32, y as f32);
            let (got, want) = (x.exact_rem(y), std::hint::black_box(x) % y);
            assert!(
                got.to_bits() == want.to_bits() || got.is_nan() && want.is_nan(),
                "{x} {y}"
            );
        };
        let special = [
            0.0,
            -0.0,
            1.0,
            -3.0,
            0.1,
            f64::MAX,
            f64::MIN_POSITIVE,
            5e-324,
            1e-300,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
            4503599627370496.0,
            9007199254740991.0,
        ];
        for x in special {
            for y in special {
                same(x, y);
            }
        }
        let unit = |bits: u64| f64::from_bits(bits >> 12 | 1023 << 52);
        for _ in 0..200_000 {
            // Any quotient, whole ones and those next to them.
            let y = unit(next()) * 2f64.powi((next() % 40) as i32 - 20);
            let x = unit(next()) * 2f64.powi((next() % 120) as i32 - 60);
            same(x, y);
            let whole = (next() % 100_000) as f64 * y;
            for x in [whole, whole.next_down(), whole.next_up(), -whole] {
                same(x, y);
            }
            same(f64::from_bits(next()), f64::from_bits(next()));
        }
    }
}
