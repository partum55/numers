//! Complex number type (`Complex<T>`) and its NumPy ordering.

use std::cmp::Ordering;
use std::ops::{Add, AddAssign, Div, Mul, MulAssign, Neg, Sub, SubAssign};

use crate::kernels::element::Float;

/// A complex number with `#[repr(C)]` memory layout matching NumPy's `complex64` / `complex128`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Complex<T> {
    pub re: T,
    pub im: T,
}

// SAFETY: two floats one after the other, without padding; every pattern of bits is one.
unsafe impl<T: bytemuck::Zeroable> bytemuck::Zeroable for Complex<T> {}
// SAFETY: as above, and `T` has the same size and alignment for both parts.
unsafe impl<T: bytemuck::Pod> bytemuck::Pod for Complex<T> {}

impl<T> Complex<T> {
    /// Creates a new complex number `re + im * i`.
    #[inline(always)]
    pub const fn new(re: T, im: T) -> Self {
        Self { re, im }
    }
}

impl<T: ComplexFloat> Complex<T> {
    /// Zero (`0 + 0i`).
    #[inline(always)]
    pub fn zero() -> Self {
        Self::new(T::ZERO, T::ZERO)
    }

    /// Complex conjugate `re - im * i`.
    #[inline(always)]
    pub fn conj(self) -> Self {
        Self::new(self.re, -self.im)
    }

    /// Squared Euclidean norm `re^2 + im^2`.
    #[inline(always)]
    pub fn norm_sq(self) -> T {
        self.re * self.re + self.im * self.im
    }

    /// Magnitude `hypot(re, im)`.
    #[inline(always)]
    pub fn abs(self) -> T {
        Float::hypot(self.re, self.im)
    }

    /// Principal phase angle in `(-pi, pi]`, matching NumPy's `arctan2(im, re)`.
    #[inline(always)]
    pub fn arg(self) -> T {
        self.im.atan2_val(self.re)
    }

    /// Construct from polar coordinates `r * (cos(theta) + i sin(theta))`.
    #[inline(always)]
    pub fn from_polar(r: T, theta: T) -> Self {
        let (s, c) = theta.sin_cos_val();
        Self::new(r * c, r * s)
    }

    /// Whether either component is NaN.
    #[inline(always)]
    pub fn is_nan(self) -> bool {
        self.re.is_nan_val() || self.im.is_nan_val()
    }
}

impl<T: ComplexFloat> Add for Complex<T> {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        Self::new(self.re + rhs.re, self.im + rhs.im)
    }
}

impl<T: ComplexFloat> AddAssign for Complex<T> {
    #[inline(always)]
    fn add_assign(&mut self, rhs: Self) {
        self.re = self.re + rhs.re;
        self.im = self.im + rhs.im;
    }
}

impl<T: ComplexFloat> Sub for Complex<T> {
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.re - rhs.re, self.im - rhs.im)
    }
}

impl<T: ComplexFloat> SubAssign for Complex<T> {
    #[inline(always)]
    fn sub_assign(&mut self, rhs: Self) {
        self.re = self.re - rhs.re;
        self.im = self.im - rhs.im;
    }
}

impl<T: ComplexFloat> Mul for Complex<T> {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        Self::new(
            self.re * rhs.re - self.im * rhs.im,
            self.re * rhs.im + self.im * rhs.re,
        )
    }
}

impl<T: ComplexFloat> MulAssign for Complex<T> {
    #[inline(always)]
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}

impl<T: ComplexFloat> Mul<T> for Complex<T> {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: T) -> Self {
        Self::new(self.re * rhs, self.im * rhs)
    }
}

impl<T: ComplexFloat> Div for Complex<T> {
    type Output = Self;
    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        let d = rhs.norm_sq();
        Self::new(
            (self.re * rhs.re + self.im * rhs.im) / d,
            (self.im * rhs.re - self.re * rhs.im) / d,
        )
    }
}

impl<T: ComplexFloat> Neg for Complex<T> {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        Self::new(-self.re, -self.im)
    }
}

mod sealed {
    pub trait Sealed {}
    impl Sealed for f32 {}
    impl Sealed for f64 {}
}

/// Real floating-point scalar types (`f32`, `f64`) supported by [`Complex<T>`] and FFTs.
pub trait ComplexFloat:
    sealed::Sealed
    + Float
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + PartialOrd
{
    const ZERO: Self;
    const ONE: Self;
    const HALF: Self;
    const PI_VAL: Self;
    const RAD_TO_DEG: Self;
    const EPSILON_F64: f64;

    fn from_f64_val(v: f64) -> Self;
    fn to_f64_val(self) -> f64;
    fn abs_val(self) -> Self;
    fn atan2_val(self, x: Self) -> Self;
    /// `hypot(self, y)` within 1 ULP, in code that vectorizes, where [`Self::hypot_plain`].
    fn hypot_quick(self, y: Self) -> Self;
    /// Whether both are finite and their squares neither overflow nor lose digits.
    fn hypot_plain(self, y: Self) -> bool;
    fn sin_cos_val(self) -> (Self, Self);
    fn is_nan_val(self) -> bool;
    fn cos_sin_f64(angle: f64) -> (Self, Self);
}

impl ComplexFloat for f32 {
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;
    const HALF: Self = 0.5;
    const PI_VAL: Self = std::f32::consts::PI;
    const RAD_TO_DEG: Self = (180.0 / std::f64::consts::PI) as f32;
    const EPSILON_F64: f64 = f32::EPSILON as f64;

    #[inline(always)]
    fn from_f64_val(v: f64) -> Self {
        v as f32
    }
    #[inline(always)]
    fn to_f64_val(self) -> f64 {
        self as f64
    }
    #[inline(always)]
    fn abs_val(self) -> Self {
        self.abs()
    }
    #[inline(always)]
    fn hypot_quick(self, y: Self) -> Self {
        let (x, y) = (self as f64, y as f64);
        (x * x + y * y).sqrt() as f32
    }
    #[inline(always)]
    fn hypot_plain(self, y: Self) -> bool {
        self.is_finite() & y.is_finite()
    }
    #[inline(always)]
    fn atan2_val(self, x: Self) -> Self {
        self.atan2(x)
    }
    #[inline(always)]
    fn sin_cos_val(self) -> (Self, Self) {
        self.sin_cos()
    }
    #[inline(always)]
    fn is_nan_val(self) -> bool {
        self.is_nan()
    }
    #[inline(always)]
    fn cos_sin_f64(angle: f64) -> (Self, Self) {
        let (s, c) = angle.sin_cos();
        (c as f32, s as f32)
    }
}

impl ComplexFloat for f64 {
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;
    const HALF: Self = 0.5;
    const PI_VAL: Self = std::f64::consts::PI;
    const RAD_TO_DEG: Self = 180.0 / std::f64::consts::PI;
    const EPSILON_F64: f64 = f64::EPSILON;

    #[inline(always)]
    fn from_f64_val(v: f64) -> Self {
        v
    }
    #[inline(always)]
    fn to_f64_val(self) -> f64 {
        self
    }
    #[inline(always)]
    fn abs_val(self) -> Self {
        self.abs()
    }
    #[inline(always)]
    fn hypot_quick(self, y: Self) -> Self {
        // glibc's: of `a >= b`, `a^2 + b^2` or `(a - b)^2 + 2ab`, whichever is more exact.
        let (x, y) = (self.abs(), y.abs());
        let (a, b) = if x > y { (x, y) } else { (y, x) };
        let near = b + b >= a;
        let d = a - b;
        let (p, q, r) = if near {
            (b + b, a, d * d)
        } else {
            (a, a, b * b)
        };
        p.mul_add(q, r).sqrt()
    }
    #[inline(always)]
    fn hypot_plain(self, y: Self) -> bool {
        const LOW: f64 = f64::from_bits((1023 - 450) << 52);
        const HIGH: f64 = f64::from_bits((1023 + 500) << 52);
        let (x, y) = (self.abs(), y.abs());
        ((x <= HIGH) & (y <= HIGH)) & ((x >= LOW) | (y >= LOW) | ((x == 0.0) & (y == 0.0)))
    }
    #[inline(always)]
    fn atan2_val(self, x: Self) -> Self {
        self.atan2(x)
    }
    #[inline(always)]
    fn sin_cos_val(self) -> (Self, Self) {
        self.sin_cos()
    }
    #[inline(always)]
    fn is_nan_val(self) -> bool {
        self.is_nan()
    }
    #[inline(always)]
    fn cos_sin_f64(angle: f64) -> (Self, Self) {
        let (s, c) = angle.sin_cos();
        (c, s)
    }
}

#[inline]
fn cmp_float_nan_last<T: ComplexFloat>(a: T, b: T) -> Ordering {
    match (a.is_nan_val(), b.is_nan_val()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        (false, false) => a.partial_cmp(&b).unwrap_or(Ordering::Equal),
    }
}

/// NumPy-compatible lexicographic ordering `(re, im)` with any NaN sorted last (`-0.0 == +0.0`).
#[inline]
pub fn cmp_complex<T: ComplexFloat>(a: &Complex<T>, b: &Complex<T>) -> Ordering {
    match (a.is_nan(), b.is_nan()) {
        (false, true) => Ordering::Less,
        (true, false) => Ordering::Greater,
        _ => cmp_float_nan_last(a.re, b.re).then_with(|| cmp_float_nan_last(a.im, b.im)),
    }
}
