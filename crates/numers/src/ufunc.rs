//! NumPy-compatible universal functions (`ufunc`) on [`Array`] for all numeric dtypes
//! including `Complex<f32>` (`C64`) and `Complex<f64>` (`C128`), up to 64 dimensions.
//!
//! ```
//! use numers::ufunc::{Arg, Ufunc, call};
//! use numers::{Array, DType};
//!
//! let a = Array::from_vec(vec![1i32, 2, 3], &[3])?;
//! let done = call(Ufunc::Add, &[Arg::Array(&a), Arg::Float(0.5)], None)?;
//! assert_eq!(done.array.dtype(), DType::F64); // NEP 50 float next to integers
//! assert_eq!(done.array.to_vec::<f64>(), Some(vec![1.5, 2.5, 3.5]));
//! # Ok::<(), numers::Error>(())
//! ```

#![forbid(unsafe_code)]

use std::cmp::Ordering as CmpOrdering;
use std::ffi::CStr;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};

use crate::array::ArrayMut;
use crate::dtype::{Casting, DType, INTP, Item, can_cast, promote_types};
use crate::err_state::{ErrAction, FpFlags, get_err, report};
use crate::error::{Error, Result};
use crate::index::{IndexItem, IndexOutput};
use crate::kernels::avx512::Op as BlockOp;
use crate::kernels::complex::{Complex, ComplexFloat, cmp_complex};
use crate::kernels::element::{
    BLOCK, Bits, Cast, DIV, Element, FMOD, Float, Integer, MODULO, Number, RawBool, quotients,
};
use crate::kernels::ufunc_loops::{
    Loop, Operand, Slot, binary2_into, checked, one, one_fp, one_fp_block, one_fp_split, run_loop,
    slot_get, slot_put, slot_put_scalar, two, two_fp, two_fp_block, two_fp_grain, two_fp_with,
    unary2_into, with_real,
};
use crate::layout::{
    Dims, MAX_NDIM, Order, axis_order, broadcast_many, broadcast_strides, normalize_axes,
    resolve_axis,
};
use crate::reduce::{ReduceOptions, Reduction, pairwise_fold, reduce_with};
use crate::signals::{Narrowing, masked_cast, reporting_casts, watched_cast};
use crate::{Array, Scalar, f16};

/// An operand: an [`Array`], or a Python number (which follows NEP 50 weak-scalar promotion).
#[derive(Clone, Copy, Debug)]
pub enum Arg<'a> {
    Array(&'a Array),
    Int(i64),
    Float(f64),
}

/// Extended ufunc operand accepting [`Array`], typed [`Scalar`], or weak Python scalars
/// (`Int`, `Float`, `Complex`).
#[derive(Clone, Copy, Debug)]
pub enum Input<'a> {
    Array(&'a Array),
    Scalar(Scalar),
    Int(i64),
    Float(f64),
    Complex(Complex<f64>),
}

impl<'a> From<&'a Array> for Input<'a> {
    fn from(a: &'a Array) -> Self {
        Input::Array(a)
    }
}

impl From<Scalar> for Input<'_> {
    fn from(s: Scalar) -> Self {
        Input::Scalar(s)
    }
}

impl<'a> From<Arg<'a>> for Input<'a> {
    fn from(a: Arg<'a>) -> Self {
        match a {
            Arg::Array(x) => Input::Array(x),
            Arg::Int(v) => Input::Int(v),
            Arg::Float(v) => Input::Float(v),
        }
    }
}

impl<'a> From<&Arg<'a>> for Input<'a> {
    fn from(a: &Arg<'a>) -> Self {
        Input::from(*a)
    }
}

impl From<i64> for Input<'_> {
    fn from(v: i64) -> Self {
        Input::Int(v)
    }
}

impl From<f64> for Input<'_> {
    fn from(v: f64) -> Self {
        Input::Float(v)
    }
}

impl From<Complex<f64>> for Input<'_> {
    fn from(v: Complex<f64>) -> Self {
        Input::Complex(v)
    }
}

impl From<bool> for Input<'_> {
    fn from(v: bool) -> Self {
        Input::Scalar(Scalar::Bool(v))
    }
}

/// A ufunc result and whether an integer check failed (division by zero, overflow, or negative
/// integer power). Floating-point error actions (`Ignore`/`Warn`/`Raise`) are also dispatched
/// via [`crate::err_state::report`].
#[derive(Debug)]
pub struct Done {
    pub array: Array,
    pub failed: bool,
}

#[derive(Clone, Copy)]
enum Out {
    Same,
    Bool,
    U8,
    Real,
}

#[inline]
fn fp_tracking_enabled() -> bool {
    let st = get_err();
    st.divide != ErrAction::Ignore
        || st.over != ErrAction::Ignore
        || st.under != ErrAction::Ignore
        || st.invalid != ErrAction::Ignore
}

#[inline(always)]
fn float_underflow<F: Float + SubnormalCheck + Copy>(x: F) -> bool {
    !x.isnan() && x != F::default() && x.subnormal_val()
}

trait SubnormalCheck {
    fn subnormal_val(self) -> bool;
    /// Whether `p`, the rounded product `a * b` of finite numbers, is tiny (zero or subnormal) and
    /// not exact. The smaller factor is scaled up first, so that the residual is not tiny too.
    fn mul_inexact(a: Self, b: Self, p: Self) -> bool;
    /// Whether `q`, the rounded quotient `a / b` of finite numbers, is not exact, `a` scaled up as
    /// in [`SubnormalCheck::mul_inexact`].
    fn div_inexact(a: Self, b: Self, q: Self) -> bool;
}

impl SubnormalCheck for f32 {
    #[inline(always)]
    fn subnormal_val(self) -> bool {
        self.is_subnormal()
    }
    #[inline]
    fn mul_inexact(a: Self, b: Self, p: Self) -> bool {
        let s = (2.0 as Self).powi(64);
        let (small, big) = if a.abs() < b.abs() { (a, b) } else { (b, a) };
        // A product of nonzero numbers is never exactly zero.
        p == 0.0 || (small * s).mul_add(big, -(p * s)) != 0.0
    }
    #[inline]
    fn div_inexact(a: Self, b: Self, q: Self) -> bool {
        let s = (2.0 as Self).powi(64);
        q == 0.0 || (-(q * s)).mul_add(b, a * s) != 0.0
    }
}

impl SubnormalCheck for f64 {
    #[inline(always)]
    fn subnormal_val(self) -> bool {
        self.is_subnormal()
    }
    #[inline]
    fn mul_inexact(a: Self, b: Self, p: Self) -> bool {
        let s = (2.0 as Self).powi(600);
        let (small, big) = if a.abs() < b.abs() { (a, b) } else { (b, a) };
        // A product of nonzero numbers is never exactly zero.
        p == 0.0 || (small * s).mul_add(big, -(p * s)) != 0.0
    }
    #[inline]
    fn div_inexact(a: Self, b: Self, q: Self) -> bool {
        let s = (2.0 as Self).powi(600);
        q == 0.0 || (-(q * s)).mul_add(b, a * s) != 0.0
    }
}

#[inline]
fn check_unary_fp_real<F: Float + SubnormalCheck + Copy>(op: Ufunc, x: F, out: F) -> u8 {
    let mut f = 0u8;
    // Infinity has no next number, which `spacing` does not report.
    if !x.isnan() && (op != Ufunc::Spacing || x.isfinite()) {
        if out.isnan() {
            f |= FpFlags::INVALID.bits();
        } else if out.isinf() && x.isfinite() {
            if matches!(
                op,
                Ufunc::Log | Ufunc::Log2 | Ufunc::Log10 | Ufunc::Log1p | Ufunc::Arctanh
            ) || (op == Ufunc::Reciprocal && x == F::default())
            {
                f |= FpFlags::DIVIDE.bits();
            } else {
                f |= FpFlags::OVER.bits();
            }
        } else if x.isfinite()
            && x != F::default()
            && (float_underflow(out)
                || (out == F::default() && matches!(op, Ufunc::Exp | Ufunc::Exp2 | Ufunc::Square)))
        {
            f |= FpFlags::UNDER.bits();
        }
    }
    f
}

#[inline]
fn check_binary_fp_real<F: Float + SubnormalCheck + Copy>(op: Ufunc, a: F, b: F, out: F) -> u8 {
    let mut f = 0u8;
    if !a.isnan() && !b.isnan() {
        if out.isnan() {
            f |= FpFlags::INVALID.bits();
        } else if out.isinf() && a.isfinite() && (b.isfinite() || op == Ufunc::Nextafter) {
            let is_div = matches!(
                op,
                Ufunc::Divide
                    | Ufunc::TrueDivide
                    | Ufunc::FloorDivide
                    | Ufunc::Power
                    | Ufunc::FloatPower
            ) && b == F::default();
            if is_div
                || (matches!(op, Ufunc::Power | Ufunc::FloatPower)
                    && a == F::default()
                    && b.signbit())
            {
                f |= FpFlags::DIVIDE.bits();
            } else {
                f |= FpFlags::OVER.bits();
                // NumPy's floored quotient subtracts infinities on the way.
                if op == Ufunc::FloorDivide {
                    f |= FpFlags::INVALID.bits();
                }
            }
        } else if a.isfinite() && b.isfinite() && (out == F::default() || out.subnormal_val()) {
            // IEEE flags an underflow for a tiny result that is also inexact. Sums and differences
            // that are tiny are always exact.
            let zero = F::default();
            let under = match op {
                Ufunc::Add | Ufunc::Subtract => false,
                Ufunc::Multiply => a != zero && b != zero && F::mul_inexact(a, b, out),
                Ufunc::Divide | Ufunc::TrueDivide => a != zero && F::div_inexact(a, b, out),
                Ufunc::Power | Ufunc::FloatPower => a != zero,
                _ => out != zero && !float_underflow(a) && !float_underflow(b),
            };
            if under {
                f |= FpFlags::UNDER.bits();
            }
        }
    }
    f
}

#[inline]
fn check_unary_fp_complex<T: ComplexFloat + SubnormalCheck>(
    op: Ufunc,
    x: Complex<T>,
    out: Complex<T>,
) -> u8 {
    let mut f = 0u8;
    if !x.is_nan() {
        let x_finite = x.re.isfinite() && x.im.isfinite();
        let out_inf = out.re.isinf() || out.im.isinf();
        if out.is_nan() {
            f |= FpFlags::INVALID.bits();
            if op == Ufunc::Reciprocal && x.re == T::ZERO && x.im == T::ZERO {
                f |= FpFlags::DIVIDE.bits();
            }
        } else if out_inf && x_finite {
            if matches!(
                op,
                Ufunc::Log
                    | Ufunc::Log2
                    | Ufunc::Log10
                    | Ufunc::Log1p
                    | Ufunc::Reciprocal
                    | Ufunc::Arctanh
                    | Ufunc::Arctan
            ) {
                f |= FpFlags::DIVIDE.bits();
            } else {
                f |= FpFlags::OVER.bits();
            }
        }
    }
    f
}

/// Whether no part of `z` is a normal number.
#[inline(always)]
fn tiny<T: ComplexFloat + SubnormalCheck>(z: Complex<T>) -> bool {
    let small = |x: T| x == T::ZERO || x.subnormal_val();
    small(z.re) & small(z.im)
}

#[inline]
fn check_binary_fp_complex<T: ComplexFloat + SubnormalCheck>(
    op: Ufunc,
    a: Complex<T>,
    b: Complex<T>,
    out: Complex<T>,
) -> u8 {
    let mut f = 0u8;
    if !a.is_nan() && !b.is_nan() {
        let inputs_finite =
            a.re.isfinite() && a.im.isfinite() && b.re.isfinite() && b.im.isfinite();
        let out_inf = out.re.isinf() || out.im.isinf();
        let b_zero = b.re == T::ZERO && b.im == T::ZERO;
        let a_zero = a.re == T::ZERO && a.im == T::ZERO;
        let divides = matches!(op, Ufunc::Divide | Ufunc::TrueDivide);
        if out.is_nan() {
            f |= FpFlags::INVALID.bits();
            // `1 / 0` is (inf, nan): the division of the real part comes first.
            if divides && b_zero && !a_zero {
                f |= FpFlags::DIVIDE.bits();
            }
        } else if out_inf && inputs_finite {
            if (divides && b_zero) || (matches!(op, Ufunc::Power | Ufunc::FloatPower) && a_zero) {
                f |= FpFlags::DIVIDE.bits();
            } else {
                f |= FpFlags::OVER.bits();
            }
        } else if inputs_finite
            && !a_zero
            && !b_zero
            && (divides || op == Ufunc::Multiply)
            && tiny(out)
        {
            // Two operands that are not 0 give a part that is not 0, unless it was too small.
            f |= FpFlags::UNDER.bits();
        }
    }
    f
}

#[inline]
fn int_div_flag<T: Number>(a: T, b: T, _out: T) -> u8 {
    if b == T::default() {
        FpFlags::DIVIDE.bits()
    } else if a.division_fails(b) {
        FpFlags::OVER.bits()
    } else {
        0
    }
}

#[inline]
fn int_fmod_flag<T: Number>(a: T, b: T, _out: T) -> u8 {
    if a.fmod_fails(b) {
        FpFlags::DIVIDE.bits()
    } else {
        0
    }
}

#[inline]
fn int_power_flag<T: Number>(_a: T, b: T, _out: T) -> u8 {
    if T::power_fails(b) {
        FpFlags::INVALID.bits()
    } else {
        0
    }
}

trait RealLoopReport: Element + Sized {
    const IS_REAL_FLOAT: bool;
    /// Whether `out` of `op` cannot carry a floating-point flag (a normal number, or a zero
    /// where only a subnormal underflows), so the exact checks can be skipped.
    fn quiet(_op: Ufunc, _out: Self) -> bool {
        false
    }
    /// Whether `out = op(a, b)` cannot carry a floating-point flag, as [`Self::quiet`], where that
    /// takes a look at the inputs too: a product or quotient that is zero because an operand is.
    fn settled(op: Ufunc, _a: Self, _b: Self, out: Self) -> bool {
        Self::quiet(op, out)
    }
    fn check_unary_fp(_op: Ufunc, _a: Self, _out: Self) -> u8 {
        0
    }
    fn check_binary_fp(_op: Ufunc, _a: Self, _b: Self, _out: Self) -> u8 {
        0
    }
}

/// Whether a zero result of `op` can be an underflow.
#[inline(always)]
fn zero_may_underflow(op: Ufunc) -> bool {
    matches!(
        op,
        Ufunc::Exp
            | Ufunc::Exp2
            | Ufunc::Square
            | Ufunc::Multiply
            | Ufunc::Divide
            | Ufunc::TrueDivide
            | Ufunc::Power
            | Ufunc::FloatPower
    )
}

impl RealLoopReport for f32 {
    const IS_REAL_FLOAT: bool = true;
    #[inline(always)]
    fn quiet(op: Ufunc, out: Self) -> bool {
        // On the bits and without branches: the loops vectorize, and no NaN is compared, which
        // would raise an error of its own.
        let (bits, inf) = (out.to_bits(), Self::INFINITY.to_bits());
        let normal = (bits & inf != 0) & (bits & inf != inf);
        normal | ((bits << 1 == 0) & !zero_may_underflow(op))
    }
    #[inline(always)]
    fn settled(op: Ufunc, a: Self, b: Self, out: Self) -> bool {
        let zero = |x: Self| x.to_bits() << 1 == 0;
        let exact = match op {
            Ufunc::Multiply => zero(a) | zero(b),
            Ufunc::Divide | Ufunc::TrueDivide => zero(a),
            _ => false,
        };
        Self::quiet(op, out) | (zero(out) & exact)
    }
    #[inline]
    fn check_unary_fp(op: Ufunc, a: Self, out: Self) -> u8 {
        check_unary_fp_real(op, a, out)
    }
    #[inline]
    fn check_binary_fp(op: Ufunc, a: Self, b: Self, out: Self) -> u8 {
        check_binary_fp_real(op, a, b, out)
    }
}

impl RealLoopReport for f64 {
    const IS_REAL_FLOAT: bool = true;
    #[inline(always)]
    fn quiet(op: Ufunc, out: Self) -> bool {
        // On the bits and without branches: the loops vectorize, and no NaN is compared, which
        // would raise an error of its own.
        let (bits, inf) = (out.to_bits(), Self::INFINITY.to_bits());
        let normal = (bits & inf != 0) & (bits & inf != inf);
        normal | ((bits << 1 == 0) & !zero_may_underflow(op))
    }
    #[inline(always)]
    fn settled(op: Ufunc, a: Self, b: Self, out: Self) -> bool {
        let zero = |x: Self| x.to_bits() << 1 == 0;
        let exact = match op {
            Ufunc::Multiply => zero(a) | zero(b),
            Ufunc::Divide | Ufunc::TrueDivide => zero(a),
            _ => false,
        };
        Self::quiet(op, out) | (zero(out) & exact)
    }
    #[inline]
    fn check_unary_fp(op: Ufunc, a: Self, out: Self) -> u8 {
        check_unary_fp_real(op, a, out)
    }
    #[inline]
    fn check_binary_fp(op: Ufunc, a: Self, b: Self, out: Self) -> u8 {
        check_binary_fp_real(op, a, b, out)
    }
}

macro_rules! non_float_report {
    ($($t:ty)*) => { $(impl RealLoopReport for $t { const IS_REAL_FLOAT: bool = false; })* };
}
non_float_report!(RawBool i8 u8 i16 u16 i32 u32 i64 u64);

trait ElementLoop: Element + RealLoopReport {}
impl<T: Element + RealLoopReport> ElementLoop for T {}

trait NumberLoop: Number + RealLoopReport {}
impl<T: Number + RealLoopReport> NumberLoop for T {}

trait FloatLoop: Float + RealLoopReport {}
impl<T: Float + RealLoopReport> FloatLoop for T {}

macro_rules! ufuncs {
    ($(
        $trait:ident $of:ident {
            $($op:ident = $name:literal $arity:ident $out:ident $(, $flag:ident)*: $f:expr;)*
        }
    )*) => {
        /// The ufuncs that `numers` computes, by their NumPy names.
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        pub enum Ufunc { $($($op,)*)* }

        impl Ufunc {
            /// All ufuncs supported by `numers`.
            pub const ALL: &[Ufunc] = &[$($(Ufunc::$op,)*)*];

            /// NumPy's name for this ufunc.
            pub fn name(self) -> &'static CStr {
                match self { $($(Ufunc::$op => $name,)*)* }
            }

            /// [`Ufunc::name`] as text.
            fn text(self) -> &'static str {
                self.name().to_str().unwrap_or("ufunc")
            }

            /// Number of input operands (`1` or `2`).
            pub fn inputs(self) -> usize {
                match self { $($(Ufunc::$op => ufuncs!(@inputs $arity),)*)* }
            }

            /// Whether integer inputs are promoted to floating-point before evaluation.
            pub fn wants_float(self) -> bool {
                match self { $($(Ufunc::$op => ufuncs!(@has float $($flag)*),)*)* }
            }

            /// Whether NumPy reports floating-point errors for this ufunc via `errstate`.
            pub fn reports(self) -> bool {
                match self { $($(Ufunc::$op => ufuncs!(@has reports $($flag)*),)*)* }
            }
        }

        $(fn $of<T: $trait + Item>(op: Ufunc) -> Option<(Loop, Out)> {
            Some(match op {
                $(Ufunc::$op => (ufuncs!(@loop $op $arity $f), Out::$out),)*
                _ => return None,
            })
        })*
    };
    (@inputs one) => { 1 };
    (@inputs one_fp) => { 1 };
    (@inputs one_fp_block) => { 1 };
    (@inputs one_fp_slow) => { 1 };
    (@inputs two_fp_slow) => { 2 };
    (@inputs trig) => { 1 };
    (@inputs one_num_fp) => { 1 };
    (@inputs $two:ident) => { 2 };
    (@loop $op:ident one $f:expr) => { |c| one::<T, _>(c, $f) };
    (@loop $op:ident two $f:expr) => { |c| two::<T, _>(c, $f) };
    // The function in a closure that is always inlined: as a path it is called through a shim,
    // which may stay a function of its own, compiled without the vector instructions.
    (@loop $op:ident one_fp $f:expr) => {
        |c| one_fp::<T, _>(c, #[inline(always)] |x| ($f)(x), #[inline(always)] |o| T::quiet(Ufunc::$op, o), |a, o| T::check_unary_fp(Ufunc::$op, a, o))
    };
    // ($f, $op): with the whole-vector kernel of `$op` for contiguous runs, where there is one.
    (@loop $op:ident one_fp_block $f:expr) => {
        |c| one_fp_block::<T, _>(c, #[inline(always)] |x| (($f).0)(x), T::block(($f).1), #[inline(always)] |o| T::quiet(Ufunc::$op, o), |a, o| T::check_unary_fp(Ufunc::$op, a, o))
    };
    // sin, cos and tan: ($medium, $full), the medium version for blocks without huge inputs.
    (@loop $op:ident trig $f:expr) => {
        |c| match if Ufunc::$op == Ufunc::Tan { T::block(BlockOp::Tan) } else { None } {
            // The kernel does the medium reduction itself and leaves the rest to the full one.
            Some(block) => crate::kernels::ufunc_loops::one_fp_grain::<T, _>(c, #[inline(always)] |x| (($f).1)(x), Some(block), #[inline(always)] |o| T::quiet(Ufunc::$op, o), |a, o| T::check_unary_fp(Ufunc::$op, a, o), crate::kernels::walk::SLOW_GRAIN),
            None => one_fp_split::<T, _>(
            c,
            #[inline(always)] |x| (($f).0)(x),
            #[inline(always)] |x| (($f).1)(x),
            #[inline(always)] |x| T::trig_needs_full(x),
            #[inline(always)] |o| T::quiet(Ufunc::$op, o),
            |a, o| T::check_unary_fp(Ufunc::$op, a, o),
            // tan, some 5 ns an element, takes threads sooner than sin and cos.
            if Ufunc::$op == Ufunc::Tan { crate::kernels::walk::SLOW_GRAIN } else { crate::kernels::walk::GRAIN },
        ),
        }
    };
    // Functions of some 2 to 10 ns an element: threads from fewer elements.
    (@loop $op:ident one_fp_slow $f:expr) => {
        |c| crate::kernels::ufunc_loops::one_fp_grain::<T, _>(c, #[inline(always)] |x| (($f).0)(x), T::block(($f).1), #[inline(always)] |o| T::quiet(Ufunc::$op, o), |a, o| T::check_unary_fp(Ufunc::$op, a, o), crate::kernels::walk::SLOW_GRAIN)
    };
    // Through the C library, some 10 ns an element: threads from fewer elements.
    (@loop $op:ident two_fp_slow $f:expr) => {
        |c| two_fp_grain::<T, _>(c, #[inline(always)] |a, b| ($f)(a, b), #[inline(always)] |o| T::quiet(Ufunc::$op, o), #[inline(always)] |a, b, o| T::settled(Ufunc::$op, a, b, o), |a, b, o| T::check_binary_fp(Ufunc::$op, a, b, o), crate::kernels::walk::SLOW_GRAIN)
    };
    (@loop $op:ident two_fp $f:expr) => {
        |c| two_fp::<T, _>(c, #[inline(always)] |a, b| ($f)(a, b), #[inline(always)] |o| T::quiet(Ufunc::$op, o), #[inline(always)] |a, b, o| T::settled(Ufunc::$op, a, b, o), |a, b, o| T::check_binary_fp(Ufunc::$op, a, b, o))
    };
    (@loop $op:ident two_num_fp $f:expr) => {
        |c| {
            if T::IS_REAL_FLOAT {
                two_fp::<T, _>(c, #[inline(always)] |a, b| ($f)(a, b), #[inline(always)] |o| T::quiet(Ufunc::$op, o), #[inline(always)] |a, b, o| T::settled(Ufunc::$op, a, b, o), |a, b, o| T::check_binary_fp(Ufunc::$op, a, b, o))
            } else {
                two::<T, _>(c, $f)
            }
        }
    };
    (@loop $op:ident one_num_fp $f:expr) => {
        |c| {
            if T::IS_REAL_FLOAT {
                one_fp::<T, _>(c, $f, #[inline(always)] |o| T::quiet(Ufunc::$op, o), |a, o| T::check_unary_fp(Ufunc::$op, a, o))
            } else {
                one::<T, _>(c, $f)
            }
        }
    };
    // ($f, the loop of blocks for floats).
    (@loop $op:ident division $f:expr) => {
        |c| {
            if T::IS_REAL_FLOAT {
                two_fp_with::<T, _>(c, #[inline(always)] |a, b| (($f).0)(a, b), Some(($f).1), #[inline(always)] |o| T::quiet(Ufunc::$op, o), #[inline(always)] |a, b, o| T::settled(Ufunc::$op, a, b, o), |a, b, o| T::check_binary_fp(Ufunc::$op, a, b, o), crate::kernels::walk::GRAIN)
            } else {
                checked::<T>(c, int_div_flag, ($f).0)
            }
        }
    };
    (@loop $op:ident fmod $f:expr) => {
        |c| {
            if T::IS_REAL_FLOAT {
                two_fp_with::<T, _>(c, #[inline(always)] |a, b| (($f).0)(a, b), Some(($f).1), #[inline(always)] |o| T::quiet(Ufunc::$op, o), #[inline(always)] |a, b, o| T::settled(Ufunc::$op, a, b, o), |a, b, o| T::check_binary_fp(Ufunc::$op, a, b, o), crate::kernels::walk::GRAIN)
            } else {
                checked::<T>(c, int_fmod_flag, ($f).0)
            }
        }
    };
    (@loop $op:ident power $f:expr) => {
        |c| {
            if T::IS_REAL_FLOAT {
                two_fp_block::<T, _>(c, #[inline(always)] |a, b| ($f)(a, b), crate::kernels::avx512::power_block::<T>(), crate::kernels::avx512::power_shortcut::<T>, #[inline(always)] |o| T::quiet(Ufunc::$op, o), #[inline(always)] |a, b, o| T::settled(Ufunc::$op, a, b, o), |a, b, o| T::check_binary_fp(Ufunc::$op, a, b, o))
            } else {
                checked::<T>(c, int_power_flag, $f)
            }
        }
    };
    // A kernel of two inputs, with threads from fewer elements.
    (@loop $op:ident pair_slow $f:expr) => {
        |c| two_fp_block::<T, _>(c, #[inline(always)] |a, b| (($f).0)(a, b), ($f).1, |_| false, #[inline(always)] |o| T::quiet(Ufunc::$op, o), #[inline(always)] |a, b, o| T::settled(Ufunc::$op, a, b, o), |a, b, o| T::check_binary_fp(Ufunc::$op, a, b, o))
    };
    (@has $flag:ident) => { false };
    (@has float float $($rest:ident)*) => { true };
    (@has reports reports $($rest:ident)*) => { true };
    (@has $flag:ident $other:ident $($rest:ident)*) => { ufuncs!(@has $flag $($rest)*) };
}

ufuncs! {
    ElementLoop element {
        Add = c"add" two_num_fp Same, reports: T::add;
        Multiply = c"multiply" two_num_fp Same, reports: T::multiply;
        Maximum = c"maximum" two Same: T::maximum;
        Minimum = c"minimum" two Same: T::minimum;
        Fmax = c"fmax" two Same: T::fmax;
        Fmin = c"fmin" two Same: T::fmin;
        Equal = c"equal" two Bool: |a, b| RawBool::from(a == b);
        NotEqual = c"not_equal" two Bool: |a, b| RawBool::from(a != b);
        Less = c"less" two Bool: |a, b| RawBool::from(a < b);
        LessEqual = c"less_equal" two Bool: |a, b| RawBool::from(a <= b);
        Greater = c"greater" two Bool: |a, b| RawBool::from(a > b);
        GreaterEqual = c"greater_equal" two Bool: |a, b| RawBool::from(a >= b);
        LogicalAnd = c"logical_and" two Bool: |a, b| RawBool::from(a.truthy() & b.truthy());
        LogicalOr = c"logical_or" two Bool: |a, b| RawBool::from(a.truthy() | b.truthy());
        LogicalXor = c"logical_xor" two Bool: |a, b| RawBool::from(a.truthy() ^ b.truthy());
        LogicalNot = c"logical_not" one Bool: |x| RawBool::from(!x.truthy());
    }
    NumberLoop number {
        Subtract = c"subtract" two_num_fp Same, reports: T::subtract;
        FloorDivide = c"floor_divide" division Same, reports: (T::floor_divide, quotients::<T, DIV>);
        Remainder = c"remainder" fmod Same, reports: (T::remainder, quotients::<T, MODULO>);
        Fmod = c"fmod" fmod Same, reports: (T::fmod, quotients::<T, FMOD>);
        Power = c"power" power Same, reports: T::power;
        Negative = c"negative" one Same: T::negative;
        Positive = c"positive" one Same: |x| x;
        Conjugate = c"conjugate" one Same: |x| x;
        Absolute = c"absolute" one Same: T::absolute;
        Sign = c"sign" one Same: T::sign;
        Square = c"square" one_num_fp Same, reports: |x| x.multiply(x);
    }
    Bits bits {
        BitwiseAnd = c"bitwise_and" two Same: T::bitwise_and;
        BitwiseOr = c"bitwise_or" two Same: T::bitwise_or;
        BitwiseXor = c"bitwise_xor" two Same: T::bitwise_xor;
        Invert = c"invert" one Same: T::invert;
    }
    Integer integer {
        LeftShift = c"left_shift" two Same: T::left_shift;
        RightShift = c"right_shift" two Same: T::right_shift;
        Gcd = c"gcd" two Same: T::gcd;
        Lcm = c"lcm" two Same: T::lcm;
        BitwiseCount = c"bitwise_count" one U8: T::bitwise_count;
    }
    FloatLoop float {
        Divide = c"divide" two_fp Same, float, reports: T::divide;
        TrueDivide = c"true_divide" two_fp Same, float, reports: T::divide;
        FloatPower = c"float_power" power Same, float, reports: T::power;
        Arctan2 = c"arctan2" pair_slow Same, float, reports: (T::arctan2, crate::kernels::avx512::arctan2_block::<T>());
        Hypot = c"hypot" two_fp Same, float, reports: T::hypot;
        Copysign = c"copysign" two Same, float: T::copysign;
        Heaviside = c"heaviside" two Same, float: T::heaviside;
        Logaddexp = c"logaddexp" two_fp_slow Same, float, reports: T::logaddexp;
        Logaddexp2 = c"logaddexp2" two_fp_slow Same, float, reports: T::logaddexp2;
        Nextafter = c"nextafter" two_fp Same, float, reports: T::nextafter;
        Spacing = c"spacing" one_fp Same, float, reports: T::spacing;
        Sqrt = c"sqrt" one_fp Same, float, reports: T::sqrt;
        Cbrt = c"cbrt" one_fp_slow Same, float, reports: (T::cbrt, BlockOp::Cbrt);
        Exp = c"exp" one_fp_block Same, float, reports: (T::exp, BlockOp::Exp);
        Exp2 = c"exp2" one_fp_block Same, float, reports: (T::exp2, BlockOp::Exp2);
        Expm1 = c"expm1" one_fp_block Same, float, reports: (T::expm1, BlockOp::Expm1);
        Log = c"log" one_fp_block Same, float, reports: (T::log, BlockOp::Log);
        Log2 = c"log2" one_fp_block Same, float, reports: (T::log2, BlockOp::Log2);
        Log10 = c"log10" one_fp_block Same, float, reports: (T::log10, BlockOp::Log10);
        Log1p = c"log1p" one_fp_block Same, float, reports: (T::log1p, BlockOp::Log1p);
        Sin = c"sin" trig Same, float, reports: (T::sin_medium, T::sin);
        Cos = c"cos" trig Same, float, reports: (T::cos_medium, T::cos);
        Tan = c"tan" trig Same, float, reports: (T::tan_medium, T::tan);
        Arcsin = c"arcsin" one_fp_slow Same, float, reports: (T::arcsin, BlockOp::Arcsin);
        Arccos = c"arccos" one_fp_slow Same, float, reports: (T::arccos, BlockOp::Arccos);
        Arctan = c"arctan" one_fp_slow Same, float, reports: (T::arctan, BlockOp::Arctan);
        Sinh = c"sinh" one_fp_block Same, float, reports: (T::sinh, BlockOp::Sinh);
        Cosh = c"cosh" one_fp_block Same, float, reports: (T::cosh, BlockOp::Cosh);
        Tanh = c"tanh" one_fp_slow Same, float, reports: (T::tanh, BlockOp::Tanh);
        Arcsinh = c"arcsinh" one_fp_slow Same, float, reports: (T::arcsinh, BlockOp::Arcsinh);
        Arccosh = c"arccosh" one_fp_slow Same, float, reports: (T::arccosh, BlockOp::Arccosh);
        Arctanh = c"arctanh" one_fp_slow Same, float, reports: (T::arctanh, BlockOp::Arctanh);
        Deg2rad = c"deg2rad" one Same, float: T::radians;
        Radians = c"radians" one Same, float: T::radians;
        Rad2deg = c"rad2deg" one Same, float: T::degrees;
        Degrees = c"degrees" one Same, float: T::degrees;
        Fabs = c"fabs" one Same, float: T::absolute;
        Signbit = c"signbit" one Bool, float: |x| RawBool::from(x.signbit());
        Reciprocal = c"reciprocal" one_fp Same, reports: T::reciprocal;
        Floor = c"floor" one Same: T::floor;
        Ceil = c"ceil" one Same: T::ceil;
        Trunc = c"trunc" one Same: T::trunc;
        Rint = c"rint" one Same, float: T::rint;
        Isnan = c"isnan" one Bool: |x| RawBool::from(x.isnan());
        Isinf = c"isinf" one Bool: |x| RawBool::from(x.isinf());
        Isfinite = c"isfinite" one Bool: |x| RawBool::from(x.isfinite());
    }
}

// Complex<T> ufunc math

#[inline]
fn c_div<T: ComplexFloat>(z: Complex<T>, w: Complex<T>) -> Complex<T> {
    let (ar, ai) = (z.re.to_f64_val(), z.im.to_f64_val());
    let (br, bi) = (w.re.to_f64_val(), w.im.to_f64_val());
    if br == 0.0 && bi == 0.0 {
        if ar == 0.0 && ai == 0.0 {
            return Complex::new(T::from_f64_val(f64::NAN), T::from_f64_val(f64::NAN));
        }
        return Complex::new(T::from_f64_val(ar / 0.0), T::from_f64_val(ai / 0.0));
    }
    if br.is_infinite() || bi.is_infinite() {
        if ar.is_finite() && ai.is_finite() {
            return Complex::new(T::ZERO, T::ZERO);
        }
        return Complex::new(T::from_f64_val(f64::NAN), T::from_f64_val(f64::NAN));
    }
    if br.abs() >= bi.abs() {
        let r = bi / br;
        let den = br + r * bi;
        Complex::new(
            T::from_f64_val((ar + ai * r) / den),
            T::from_f64_val((ai - ar * r) / den),
        )
    } else {
        let r = br / bi;
        let den = bi + r * br;
        Complex::new(
            T::from_f64_val((ar * r + ai) / den),
            T::from_f64_val((ai * r - ar) / den),
        )
    }
}

#[inline]
fn c64_sqrt(x: f64, y: f64) -> (f64, f64) {
    if y.is_infinite() {
        return (f64::INFINITY, y);
    }
    if x.is_nan() || y.is_nan() {
        return match x {
            f64::INFINITY => (x, f64::NAN),
            f64::NEG_INFINITY => (f64::NAN, f64::INFINITY),
            _ => (f64::NAN, f64::NAN),
        };
    }
    if x == 0.0 && y == 0.0 {
        return (0.0, y);
    }
    let r = x.hypot(y);
    if x >= 0.0 {
        let re = ((r + x) * 0.5).sqrt();
        (re, y / (2.0 * re))
    } else {
        let im_abs = ((r - x) * 0.5).sqrt();
        let im = if y.is_sign_negative() {
            -im_abs
        } else {
            im_abs
        };
        (y.abs() / (2.0 * im_abs), im)
    }
}

#[inline]
fn c64_exp(x: f64, y: f64) -> (f64, f64) {
    if y == 0.0 {
        return (x.exp(), y);
    }
    if x.is_infinite() && !y.is_finite() {
        return match x > 0.0 {
            true => (x, f64::NAN),
            false => (0.0, 0.0_f64.copysign(y)),
        };
    }
    let ex = x.exp();
    let (s, c) = y.sin_cos();
    (ex * c, ex * s)
}

#[inline]
fn c64_expm1(x: f64, y: f64) -> (f64, f64) {
    if y == 0.0 {
        return (x.exp_m1(), y);
    }
    if x.abs() < 1.0 && y.abs() < 1.0 {
        let half_y = 0.5 * y;
        let sh = half_y.sin();
        let re = x.exp_m1() * y.cos() - 2.0 * sh * sh;
        let im = x.exp() * y.sin();
        (re, im)
    } else {
        let (er, ei) = c64_exp(x, y);
        (er - 1.0, ei)
    }
}

/// `ln |x + iy|`. Near the unit circle `hypot` rounds away what `ln` needs, so there it is
/// `ln_1p(x² + y² - 1) / 2` with the squares and their sum in twice the precision.
#[inline]
fn ln_abs(x: f64, y: f64) -> f64 {
    let h = x.hypot(y);
    if !(0.7..1.5).contains(&h) {
        return h.ln();
    }
    let (a, b) = (x.abs().max(y.abs()), x.abs().min(y.abs()));
    let square = |v: f64| {
        const SPLIT: f64 = 134_217_729.0; // 2^27 + 1
        let t = SPLIT * v;
        let hi = t - (t - v);
        let lo = v - hi;
        let p = v * v;
        (p, ((hi * hi - p) + 2.0 * hi * lo) + lo * lo)
    };
    let ((a2, a_err), (b2, b_err)) = (square(a), square(b));
    // Exact but for a2 below 1/2, where the sum is far from 0.
    let d = a2 - 1.0;
    let s = d + b2;
    let v = s - d;
    let s_err = (d - (s - v)) + (b2 - v);
    0.5 * (s + (s_err + a_err + b_err)).ln_1p()
}

#[inline]
fn c64_log(x: f64, y: f64) -> (f64, f64) {
    (ln_abs(x, y), y.atan2(x))
}

#[inline]
fn c64_log1p(x: f64, y: f64) -> (f64, f64) {
    if x.abs() < 0.5 && y.abs() < 0.5 {
        let re = 0.5 * (x * (2.0 + x) + y * y).ln_1p();
        let im = y.atan2(1.0 + x);
        (re, im)
    } else {
        c64_log(1.0 + x, y)
    }
}

#[inline]
fn c64_pow(xr: f64, xi: f64, yr: f64, yi: f64) -> (f64, f64) {
    if yr == 0.0 && yi == 0.0 {
        return (1.0, 0.0);
    }
    if xr == 0.0 && xi == 0.0 {
        return match yr > 0.0 {
            true => (0.0, 0.0),
            false => (f64::NAN, f64::NAN),
        };
    }
    if yi == 0.0 && yr == 1.0 {
        return (xr, xi);
    }
    if yi == 0.0 && yr == 2.0 {
        return (xr * xr - xi * xi, xr * xi + xi * xr);
    }
    // Small integer exponents by multiplication, in NumPy's order, which decides what infinities give.
    if yi == 0.0 && yr == 3.0 {
        let z = Complex::new(xr, xi);
        let cube = z * (z * z);
        return (cube.re, cube.im);
    }
    if yi == 0.0 && yr.fract() == 0.0 && yr.abs() < 100.0 {
        let mut e = yr as i32;
        let neg = e < 0;
        if neg {
            e = -e;
        }
        let mut acc = Complex::new(1.0_f64, 0.0);
        let mut base = Complex::new(xr, xi);
        while e > 0 {
            if e & 1 == 1 {
                acc *= base;
            }
            base *= base;
            e >>= 1;
        }
        if neg {
            if acc.is_nan() {
                return (f64::NAN, f64::NAN);
            }
            let d = c_div(Complex::new(1.0, 0.0), acc);
            return (d.re, d.im);
        }
        return (acc.re, acc.im);
    }
    let (lr, li) = c64_log(xr, xi);
    let pr = yr * lr - yi * li;
    let pi = yr * li + yi * lr;
    c64_exp(pr, pi)
}

// The values at infinities and NaNs below are those of C99's Annex G, which the array API standard
// asks for and NumPy has from the C library.

#[inline]
fn c64_sinh(x: f64, y: f64) -> (f64, f64) {
    if y == 0.0 {
        (x.sinh(), y)
    } else if x.is_finite() && y.is_finite() {
        (x.sinh() * y.cos(), x.cosh() * y.sin())
    } else if x == 0.0 {
        (x, f64::NAN)
    } else if x.is_infinite() && y.is_finite() {
        (x * y.cos(), f64::INFINITY * y.sin())
    } else if x.is_infinite() {
        (x, f64::NAN)
    } else {
        (f64::NAN, f64::NAN)
    }
}

#[inline]
fn c64_cosh(x: f64, y: f64) -> (f64, f64) {
    if y == 0.0 {
        (x.cosh(), y.copysign(x.signum() * y.signum()))
    } else if x.is_finite() && y.is_finite() {
        (x.cosh() * y.cos(), x.sinh() * y.sin())
    } else if x == 0.0 {
        (f64::NAN, 0.0)
    } else if x.is_infinite() && y.is_finite() {
        (f64::INFINITY * y.cos(), x * y.sin())
    } else if x.is_infinite() {
        (f64::INFINITY, f64::NAN)
    } else {
        (f64::NAN, f64::NAN)
    }
}

#[inline]
fn c64_sin(x: f64, y: f64) -> (f64, f64) {
    let (re, im) = c64_sinh(-y, x);
    (im, -re)
}

#[inline]
fn c64_cos(x: f64, y: f64) -> (f64, f64) {
    c64_cosh(-y, x)
}

#[inline]
fn c64_tan(x: f64, y: f64) -> (f64, f64) {
    let (re, im) = c64_tanh(-y, x);
    (im, -re)
}

#[inline]
fn c64_tanh(x: f64, y: f64) -> (f64, f64) {
    if x.is_infinite() {
        let side = if y.is_finite() { (2.0 * y).sin() } else { y };
        return (x.signum(), 0.0_f64.copysign(side));
    }
    if x.is_nan() || !y.is_finite() {
        return match (x == 0.0, y == 0.0) {
            (true, _) => (x, f64::NAN),
            (_, true) => (f64::NAN, y),
            _ => (f64::NAN, f64::NAN),
        };
    }
    if x.abs() > 20.0 {
        let im = 4.0 * y.sin() * y.cos() * (-2.0 * x.abs()).exp();
        return (x.signum(), im);
    }
    let d = (2.0 * x).cosh() + (2.0 * y).cos();
    ((2.0 * x).sinh() / d, (2.0 * y).sin() / d)
}

/// What `arcsin` and `arccosh` of `x + iy` share, for finite `x, y >= 0` below 1e150: the real
/// part of `arccosh` and the real parts of `arcsin` and `arccos`, by the method of Hull, Fairgrieve
/// and Tang ("Implementing the complex arcsine and arccosine functions using exception handling").
#[inline]
fn hull(x: f64, y: f64) -> (f64, f64, f64) {
    if y < 1e-140 && x != 1.0 {
        // y² would vanish.
        return if x < 1.0 {
            (y / ((1.0 - x) * (1.0 + x)).sqrt(), x.asin(), x.acos())
        } else {
            let root = ((x - 1.0) * (x + 1.0)).sqrt();
            (
                (x - 1.0 + root).ln_1p(),
                std::f64::consts::FRAC_PI_2,
                y / root,
            )
        };
    }
    let r = (x + 1.0).hypot(y);
    let s = (x - 1.0).hypot(y);
    let a = 0.5 * (r + s);
    // The distances of the foci, less those along the axis.
    let right = r + (x + 1.0);
    let re = if a <= 1.5 {
        let am1 = if x < 1.0 {
            0.5 * (y * (y / right) + y * (y / (s + (1.0 - x))))
        } else {
            0.5 * (y * (y / right) + (s + (x - 1.0)))
        };
        (am1 + (am1 * (a + 1.0)).sqrt()).ln_1p()
    } else {
        (a + (a * a - 1.0).sqrt()).ln()
    };
    let b = x / a;
    if b <= 0.6417 {
        return (re, b.asin(), b.acos());
    }
    let ax = a + x;
    let side = if x <= 1.0 {
        (0.5 * ax * (y * (y / right) + (s + (1.0 - x)))).sqrt()
    } else {
        y * (0.5 * (ax / right + ax / (s + (x - 1.0)))).sqrt()
    };
    (re, (x / side).atan(), (side / x).atan())
}

#[inline]
fn c64_arcsinh(x: f64, y: f64) -> (f64, f64) {
    use std::f64::consts::{FRAC_PI_2, FRAC_PI_4};
    if !x.is_finite() || !y.is_finite() {
        let (re, im) = match (x.is_infinite(), y.is_infinite()) {
            (true, true) => (f64::INFINITY, FRAC_PI_4),
            (true, _) if y.is_nan() => (f64::INFINITY, f64::NAN),
            (true, _) => (f64::INFINITY, 0.0),
            (_, true) if x.is_nan() => (f64::INFINITY, f64::NAN),
            (_, true) => (f64::INFINITY, FRAC_PI_2),
            _ if y == 0.0 => (f64::NAN, 0.0),
            _ => (f64::NAN, f64::NAN),
        };
        return (re.copysign(x), im.copysign(y));
    }
    if x == 0.0 && y == 0.0 {
        return (x, y);
    }
    let (ax, ay) = (x.abs(), y.abs());
    let (re, im) = if ax > 1e150 || ay > 1e150 {
        let (lr, li) = c64_log(ax, ay);
        (lr + std::f64::consts::LN_2, li)
    } else {
        let (re, im, _) = hull(ay, ax);
        (re, im)
    };
    (re.copysign(x), im.copysign(y))
}

#[inline]
fn c64_arcsin(x: f64, y: f64) -> (f64, f64) {
    let (wr, wi) = c64_arcsinh(-y, x);
    (wi, -wr)
}

#[inline]
fn c64_arccosh(x: f64, y: f64) -> (f64, f64) {
    use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI};
    if !x.is_finite() || !y.is_finite() {
        let (re, im) = match (x.is_infinite(), y.is_infinite()) {
            (true, true) if x > 0.0 => (f64::INFINITY, FRAC_PI_4),
            (true, true) => (f64::INFINITY, 3.0 * FRAC_PI_4),
            (true, _) if y.is_nan() => (f64::INFINITY, f64::NAN),
            (true, _) if x > 0.0 => (f64::INFINITY, 0.0),
            (true, _) => (f64::INFINITY, PI),
            (_, true) if x.is_nan() => (f64::INFINITY, f64::NAN),
            (_, true) => (f64::INFINITY, FRAC_PI_2),
            _ if x == 0.0 => (f64::NAN, FRAC_PI_2),
            _ => (f64::NAN, f64::NAN),
        };
        return (re, im.copysign(y));
    }
    if x.abs() > 1e150 || y.abs() > 1e150 {
        let (lr, li) = c64_log(x, y);
        return (lr + std::f64::consts::LN_2, li);
    }
    let (re, _, angle) = hull(x.abs(), y.abs());
    let im = if x < 0.0 { PI - angle } else { angle };
    (re, im.copysign(y))
}

#[inline]
fn c64_arccos(x: f64, y: f64) -> (f64, f64) {
    let (wr, wi) = c64_arccosh(x, y);
    if y.is_sign_negative() {
        (-wi, wr)
    } else {
        (wi, -wr)
    }
}

#[inline]
fn c64_arctanh(x: f64, y: f64) -> (f64, f64) {
    use std::f64::consts::FRAC_PI_2;
    if !x.is_finite() || !y.is_finite() {
        let (re, im) = if y.is_infinite() || x.is_infinite() && !y.is_nan() {
            (0.0, FRAC_PI_2)
        } else if x.is_infinite() || x == 0.0 {
            (0.0, f64::NAN)
        } else {
            (f64::NAN, f64::NAN)
        };
        return (re.copysign(x), im.copysign(y));
    }
    if x.abs() > 1e150 || y.abs() > 1e150 {
        let r2 = x * x + y * y;
        let re = x / r2;
        let im = std::f64::consts::FRAC_PI_2.copysign(y);
        return (re, im);
    }
    let omx = 1.0 - x;
    let den = omx * omx + y * y;
    let re = if den == 0.0 {
        f64::INFINITY.copysign(x)
    } else {
        0.25 * (4.0 * x / den).ln_1p()
    };
    let im = 0.5 * (2.0 * y).atan2(1.0 - x * x - y * y);
    (re, im)
}

#[inline]
fn c64_arctan(x: f64, y: f64) -> (f64, f64) {
    let (wr, wi) = c64_arctanh(-y, x);
    (wi, -wr)
}

#[inline]
fn c_map<T: ComplexFloat>(z: Complex<T>, f: impl Fn(f64, f64) -> (f64, f64)) -> Complex<T> {
    let (re, im) = f(z.re.to_f64_val(), z.im.to_f64_val());
    Complex::new(T::from_f64_val(re), T::from_f64_val(im))
}

#[inline]
fn c_cmp_ord<T: ComplexFloat>(a: Complex<T>, b: Complex<T>, op: Ufunc) -> RawBool {
    if a.is_nan() || b.is_nan() {
        return RawBool::from(op == Ufunc::NotEqual);
    }
    let ord = cmp_complex(&a, &b);
    let ok = match op {
        Ufunc::Equal => ord == CmpOrdering::Equal,
        Ufunc::NotEqual => ord != CmpOrdering::Equal,
        Ufunc::Less => ord == CmpOrdering::Less,
        Ufunc::LessEqual => ord != CmpOrdering::Greater,
        Ufunc::Greater => ord == CmpOrdering::Greater,
        Ufunc::GreaterEqual => ord != CmpOrdering::Less,
        _ => unreachable!(),
    };
    RawBool::from(ok)
}

#[inline]
fn c_extreme<T: ComplexFloat>(
    a: Complex<T>,
    b: Complex<T>,
    max: bool,
    ignore_nan: bool,
) -> Complex<T> {
    match (a.is_nan(), b.is_nan()) {
        (true, true) => a,
        (true, false) => {
            if ignore_nan {
                b
            } else {
                a
            }
        }
        (false, true) => {
            if ignore_nan {
                a
            } else {
                b
            }
        }
        (false, false) => {
            let ord = cmp_complex(&a, &b);
            if (max && ord != CmpOrdering::Less) || (!max && ord != CmpOrdering::Greater) {
                a
            } else {
                b
            }
        }
    }
}

fn find_complex<T: ComplexFloat + SubnormalCheck + Item>(op: Ufunc) -> Option<(Loop, Out)>
where
    Complex<T>: Item,
{
    use Ufunc::*;
    macro_rules! c1_fp {
        ($op_kind:ident, $f:expr) => {
            (
                |c| {
                    one_fp::<Complex<T>, Complex<T>>(
                        c,
                        $f,
                        // Only an infinity or a NaN carries a flag.
                        #[inline(always)]
                        |o: Complex<T>| o.re.isfinite() & o.im.isfinite(),
                        |a, o| check_unary_fp_complex(Ufunc::$op_kind, a, o),
                    )
                },
                Out::Same,
            )
        };
    }
    macro_rules! c2_fp {
        ($op_kind:ident, $f:expr) => {
            (
                |c| {
                    let fp = |a, b, o| check_binary_fp_complex(Ufunc::$op_kind, a, b, o);
                    // Underflow is ignored unless asked for, and looking for it takes time.
                    if get_err().under == ErrAction::Ignore {
                        two_fp::<Complex<T>, Complex<T>>(
                            c,
                            #[inline(always)]
                            |a, b| ($f)(a, b),
                            #[inline(always)]
                            |o| o.re.isfinite() & o.im.isfinite(),
                            |_, _, _| false,
                            fp,
                        )
                    } else {
                        two_fp::<Complex<T>, Complex<T>>(
                            c,
                            #[inline(always)]
                            |a, b| ($f)(a, b),
                            #[inline(always)]
                            |o| o.re.isfinite() & o.im.isfinite() & !tiny(o),
                            |_, _, _| false,
                            fp,
                        )
                    }
                },
                Out::Same,
            )
        };
    }
    macro_rules! c1_raw {
        ($out:ident, $o:ty, $f:expr) => {
            (|c| one::<Complex<T>, $o>(c, $f), Out::$out)
        };
    }
    macro_rules! c2_raw {
        ($out:ident, $o:ty, $f:expr) => {
            (|c| two::<Complex<T>, $o>(c, $f), Out::$out)
        };
    }

    Some(match op {
        Add => c2_fp!(Add, |a, b| a + b),
        Subtract => c2_fp!(Subtract, |a, b| a - b),
        Multiply => c2_fp!(Multiply, |a, b| a * b),
        Divide => c2_fp!(Divide, c_div),
        TrueDivide => c2_fp!(TrueDivide, c_div),
        Power => c2_fp!(Power, |a: Complex<T>, b: Complex<T>| {
            let (re, im) = c64_pow(
                a.re.to_f64_val(),
                a.im.to_f64_val(),
                b.re.to_f64_val(),
                b.im.to_f64_val(),
            );
            Complex::new(T::from_f64_val(re), T::from_f64_val(im))
        }),
        FloatPower => c2_fp!(FloatPower, |a: Complex<T>, b: Complex<T>| {
            let (re, im) = c64_pow(
                a.re.to_f64_val(),
                a.im.to_f64_val(),
                b.re.to_f64_val(),
                b.im.to_f64_val(),
            );
            Complex::new(T::from_f64_val(re), T::from_f64_val(im))
        }),
        Negative => c1_raw!(Same, Complex<T>, |z| -z),
        Positive => c1_raw!(Same, Complex<T>, |z| z),
        Conjugate => c1_raw!(Same, Complex<T>, Complex::conj),
        Absolute => (
            |c| {
                one_fp_split::<Complex<T>, T>(
                    c,
                    #[inline(always)]
                    |z| z.re.hypot_quick(z.im),
                    Complex::abs,
                    #[inline(always)]
                    |z| !z.re.hypot_plain(z.im),
                    #[inline(always)]
                    |_| true,
                    |_, _| 0,
                    crate::kernels::walk::GRAIN,
                )
            },
            Out::Real,
        ),
        Sign => c1_raw!(Same, Complex<T>, c_sign),
        Rint => c1_raw!(Same, Complex<T>, |z| Complex::new(z.re.rint(), z.im.rint())),
        Square => c1_fp!(Square, |z| z * z),
        Reciprocal => c1_fp!(Reciprocal, c_reciprocal),
        Equal => c2_raw!(Bool, RawBool, |a, b| c_cmp_ord(a, b, Ufunc::Equal)),
        NotEqual => c2_raw!(Bool, RawBool, |a, b| c_cmp_ord(a, b, Ufunc::NotEqual)),
        Less => c2_raw!(Bool, RawBool, |a, b| c_cmp_ord(a, b, Ufunc::Less)),
        LessEqual => c2_raw!(Bool, RawBool, |a, b| c_cmp_ord(a, b, Ufunc::LessEqual)),
        Greater => c2_raw!(Bool, RawBool, |a, b| c_cmp_ord(a, b, Ufunc::Greater)),
        GreaterEqual => c2_raw!(Bool, RawBool, |a, b| c_cmp_ord(a, b, Ufunc::GreaterEqual)),
        Maximum => c2_raw!(Same, Complex<T>, |a, b| c_extreme(a, b, true, false)),
        Minimum => c2_raw!(Same, Complex<T>, |a, b| c_extreme(a, b, false, false)),
        Fmax => c2_raw!(Same, Complex<T>, |a, b| c_extreme(a, b, true, true)),
        Fmin => c2_raw!(Same, Complex<T>, |a, b| c_extreme(a, b, false, true)),
        LogicalAnd => c2_raw!(Bool, RawBool, |a, b| RawBool::from(
            (a.re != T::ZERO || a.im != T::ZERO) && (b.re != T::ZERO || b.im != T::ZERO)
        )),
        LogicalOr => c2_raw!(Bool, RawBool, |a, b| RawBool::from(
            (a.re != T::ZERO || a.im != T::ZERO) || (b.re != T::ZERO || b.im != T::ZERO)
        )),
        LogicalXor => c2_raw!(Bool, RawBool, |a, b| RawBool::from(
            (a.re != T::ZERO || a.im != T::ZERO) ^ (b.re != T::ZERO || b.im != T::ZERO)
        )),
        LogicalNot => c1_raw!(Bool, RawBool, |z| RawBool::from(
            z.re == T::ZERO && z.im == T::ZERO
        )),
        Isnan => c1_raw!(Bool, RawBool, |z| RawBool::from(z.is_nan())),
        Isinf => c1_raw!(Bool, RawBool, |z| RawBool::from(
            z.re.isinf() || z.im.isinf()
        )),
        Isfinite => c1_raw!(Bool, RawBool, |z| RawBool::from(
            z.re.isfinite() && z.im.isfinite()
        )),
        Sqrt => c1_fp!(Sqrt, |z| c_map(z, c64_sqrt)),
        Exp => c1_fp!(Exp, |z| c_map(z, c64_exp)),
        Exp2 => c1_fp!(Exp2, |z| c_map(z, |x, y| c64_exp(
            x * std::f64::consts::LN_2,
            y * std::f64::consts::LN_2
        ))),
        Expm1 => c1_fp!(Expm1, |z| c_map(z, c64_expm1)),
        Log => c1_fp!(Log, |z| c_map(z, c64_log)),
        Log2 => c1_fp!(Log2, |z| c_map(z, |x, y| {
            let (lr, li) = c64_log(x, y);
            (lr * std::f64::consts::LOG2_E, li * std::f64::consts::LOG2_E)
        })),
        Log10 => c1_fp!(Log10, |z| c_map(z, |x, y| {
            let (lr, li) = c64_log(x, y);
            (
                lr * std::f64::consts::LOG10_E,
                li * std::f64::consts::LOG10_E,
            )
        })),
        Log1p => c1_fp!(Log1p, |z| c_map(z, c64_log1p)),
        Sin => c1_fp!(Sin, |z| c_map(z, c64_sin)),
        Cos => c1_fp!(Cos, |z| c_map(z, c64_cos)),
        Tan => c1_fp!(Tan, |z| c_map(z, c64_tan)),
        Sinh => c1_fp!(Sinh, |z| c_map(z, c64_sinh)),
        Cosh => c1_fp!(Cosh, |z| c_map(z, c64_cosh)),
        Tanh => c1_fp!(Tanh, |z| c_map(z, c64_tanh)),
        Arcsin => c1_fp!(Arcsin, |z| c_map(z, c64_arcsin)),
        Arccos => c1_fp!(Arccos, |z| c_map(z, c64_arccos)),
        Arctan => c1_fp!(Arctan, |z| c_map(z, c64_arctan)),
        Arcsinh => c1_fp!(Arcsinh, |z| c_map(z, c64_arcsinh)),
        Arccosh => c1_fp!(Arccosh, |z| c_map(z, c64_arccosh)),
        Arctanh => c1_fp!(Arctanh, |z| c_map(z, c64_arctanh)),
        _ => return None,
    })
}

/// Rounding and float tests of `bool` and integers, which are finite whole numbers.
fn whole<T: Item>(op: Ufunc) -> Option<(Loop, Out)> {
    Some(match op {
        Ufunc::Floor | Ufunc::Ceil | Ufunc::Trunc => (|c| one(c, |x: T| x), Out::Same),
        Ufunc::Isnan | Ufunc::Isinf => (|c| one(c, |_: T| RawBool::from(false)), Out::Bool),
        Ufunc::Isfinite => (|c| one(c, |_: T| RawBool::from(true)), Out::Bool),
        _ => return None,
    })
}

/// `1 / x` of integers, truncated. `1 / 0` is the infinity cast to `T`, as in NumPy: the smallest
/// `int32` and `int64`, 0 for the other dtypes.
fn int_reciprocal<T: Number + Item>(op: Ufunc) -> Option<(Loop, Out)>
where
    f64: Cast<T>,
{
    (op == Ufunc::Reciprocal).then_some((
        |c| {
            let zero = match T::DTYPE {
                DType::I32 | DType::I64 => Cast::<T>::cast(f64::NEG_INFINITY),
                _ => T::default(),
            };
            let inverse = move |x: T| match x == T::default() {
                true => zero,
                false if x.sign() == x => x,
                false => T::default(),
            };
            let flag = |x: T, _: T| match x == T::default() {
                true => FpFlags::DIVIDE.bits(),
                false => 0,
            };
            one_fp(c, inverse, |_| false, flag)
        },
        Out::Same,
    ))
}

/// `1 / z` by NumPy's steps, which keep the signs of zeros. `1 / 0` is (inf, nan), as in a division.
fn c_reciprocal<T: ComplexFloat>(z: Complex<T>) -> Complex<T> {
    if z.re == T::ZERO && z.im == T::ZERO {
        return Complex::new(T::ONE / z.re.abs_val(), T::from_f64_val(f64::NAN));
    }
    if z.im.abs_val() <= z.re.abs_val() {
        let r = z.im / z.re;
        let d = z.re + z.im * r;
        Complex::new(T::ONE / d, -r / d)
    } else {
        let r = z.re / z.im;
        let d = z.re * r + z.im;
        Complex::new(r / d, -T::ONE / d)
    }
}

/// `z / |z|`, the direction of `z`.
fn c_sign<T: ComplexFloat>(z: Complex<T>) -> Complex<T> {
    let unit = |x: T| if x > T::ZERO { T::ONE } else { -T::ONE };
    let size = z.abs();
    if size.isnan() || (z.re.isinf() && z.im.isinf()) {
        Complex::new(T::from_f64_val(f64::NAN), T::from_f64_val(f64::NAN))
    } else if z.re.isinf() {
        Complex::new(unit(z.re), T::ZERO)
    } else if z.im.isinf() {
        Complex::new(T::ZERO, unit(z.im))
    } else if size == T::ZERO {
        Complex::new(T::ZERO, T::ZERO)
    } else {
        Complex::new(z.re / size, z.im / size)
    }
}

impl Ufunc {
    /// Whether this ufunc compares its inputs.
    pub fn compares(self) -> bool {
        use Ufunc::*;
        matches!(
            self,
            Equal | NotEqual | Less | LessEqual | Greater | GreaterEqual
        )
    }

    fn find(self, dtype: DType) -> Option<(Loop, Out)> {
        macro_rules! any {
            ($t:ty: $($f:ident)*) => { None$(.or_else(|| $f::<$t>(self)))* };
        }
        match dtype {
            DType::Bool if matches!(self, Ufunc::Absolute | Ufunc::Positive) => {
                Some((|c| one(c, |x: RawBool| x), Out::Same))
            }
            DType::Bool => any!(RawBool: element bits whole),
            DType::I8 => any!(i8: element number bits integer whole int_reciprocal),
            DType::U8 => any!(u8: element number bits integer whole int_reciprocal),
            DType::I16 => any!(i16: element number bits integer whole int_reciprocal),
            DType::U16 => any!(u16: element number bits integer whole int_reciprocal),
            DType::I32 => any!(i32: element number bits integer whole int_reciprocal),
            DType::U32 => any!(u32: element number bits integer whole int_reciprocal),
            DType::I64 => any!(i64: element number bits integer whole int_reciprocal),
            DType::U64 => any!(u64: element number bits integer whole int_reciprocal),
            // Only the result kind is read for float16: `call_inputs` runs it in float32.
            DType::F16 => self.find(DType::F32),
            DType::F32 => any!(f32: element number float),
            DType::F64 => any!(f64: element number float),
            DType::C64 => find_complex::<f32>(self),
            DType::C128 => find_complex::<f64>(self),
            crate::dtype::not_numeric!() => None,
        }
    }

    /// The execution dtype and result dtype for `args`, or `None` if unsupported.
    pub fn types(self, args: &[Arg]) -> Option<(DType, DType)> {
        let inputs: Vec<Input<'_>> = args.iter().map(Input::from).collect();
        self.types_inputs(&inputs)
    }

    /// The execution dtype and result dtype for [`Input`] operands, or `None` if unsupported.
    pub fn types_inputs(self, args: &[Input]) -> Option<(DType, DType)> {
        let common = common_inputs(self, args)?;
        let typed = || {
            args.iter().filter_map(|a| match a {
                Input::Array(a) => Some(a.dtype()),
                Input::Scalar(s) => Some(s.dtype()),
                _ => None,
            })
        };
        let run = if self == Ufunc::FloatPower {
            if common.is_complex() {
                DType::C128
            } else {
                DType::F64
            }
        } else if !self.wants_float() || common.is_float() || common.is_complex() {
            common
        } else if matches!(self, Ufunc::Divide | Ufunc::TrueDivide) {
            DType::F64
        } else {
            typed().filter_map(to_float).max_by_key(|d| rank(*d))?
        };
        match self.find(run) {
            Some((_, out)) => Some((run, out.dtype(run))),
            // NumPy has no bool loop for these and takes the next one, int8.
            None if run == DType::Bool && self.bool_as_int8() => {
                let (_, out) = self.find(DType::I8)?;
                Some((DType::I8, out.dtype(DType::I8)))
            }
            None => None,
        }
    }

    fn bool_as_int8(self) -> bool {
        use Ufunc::*;
        matches!(
            self,
            FloorDivide
                | Remainder
                | Fmod
                | Power
                | LeftShift
                | RightShift
                | Square
                | Conjugate
                | Reciprocal
                | BitwiseCount
        )
    }

    fn label(self) -> &'static str {
        self.name().to_str().unwrap_or("ufunc")
    }

    /// The dtypes this ufunc has a loop for, each with the dtype of its result
    /// (`numpy.<ufunc>.types`).
    ///
    /// ```
    /// use numers::DType;
    /// use numers::ufunc::Ufunc;
    ///
    /// assert_eq!(Ufunc::FloatPower.loops(), [(DType::F64, DType::F64), (DType::C128, DType::C128)]);
    /// assert!(Ufunc::Less.loops().contains(&(DType::I32, DType::Bool)));
    /// ```
    pub fn loops(self) -> Vec<(DType, DType)> {
        LOOP_DTYPES
            .into_iter()
            .filter_map(|d| {
                self.types_inputs(&[Input::Scalar(Scalar::zero(d).ok()?); 2][..self.inputs()])
            })
            .fold(Vec::new(), |mut all, (run, res)| {
                if !all.contains(&(run, res)) {
                    all.push((run, res));
                }
                all
            })
    }

    /// The loop that NumPy's `dtype=dtype` (the dtype of the result) selects: the loop dtype, or
    /// `None` if the result has this dtype whatever the loop.
    pub fn loop_of_result(self, dtype: DType) -> Result<Option<DType>> {
        if dtype == DType::F128 && crate::float128::has_loop(self) {
            return Ok(Some(dtype));
        }
        let loops = self.loops();
        if loops.iter().all(|&(_, res)| res == dtype) {
            return Ok(None);
        }
        match loops
            .iter()
            .find(|&&(run, res)| run == dtype && res == dtype)
        {
            Some(_) => Ok(Some(dtype)),
            None => Err(self.unsupported(dtype)),
        }
    }

    fn unsupported(self, dtype: DType) -> Error {
        Error::UnsupportedDType {
            op: self.label(),
            dtype,
        }
    }

    /// The value that leaves the other operand as it is, the result of an empty reduction
    /// (`numpy.<ufunc>.identity`).
    pub fn identity(self) -> Option<Scalar> {
        use Ufunc::*;
        Some(match self {
            Add | BitwiseOr | BitwiseXor | Gcd | Hypot => Scalar::I64(0),
            Multiply => Scalar::I64(1),
            BitwiseAnd => Scalar::I64(-1),
            LogicalAnd => Scalar::Bool(true),
            LogicalOr | LogicalXor => Scalar::Bool(false),
            Logaddexp | Logaddexp2 => Scalar::F64(f64::NEG_INFINITY),
            _ => return None,
        })
    }

    /// Whether a reduction may combine the elements in any order, and so over several axes.
    pub fn reorderable(self) -> bool {
        use Ufunc::*;
        self.identity().is_some() || matches!(self, Maximum | Minimum | Fmax | Fmin)
    }

    /// The core reduction that computes `self.reduce`, if there is one.
    fn is_logical(self) -> bool {
        matches!(
            self,
            Ufunc::LogicalAnd | Ufunc::LogicalOr | Ufunc::LogicalXor
        )
    }

    /// [`Ufunc::reduce`] with a `float128` as `initial`, which no [`Scalar`] is.
    pub fn reduce_from(
        self,
        a: &Array,
        axes: Option<&[isize]>,
        opts: ReduceOptions<'_>,
        initial: crate::f128,
    ) -> Result<Array> {
        let what = self
            .reduction()
            .ok_or_else(|| self.unsupported(DType::F128))?;
        crate::reduce::reduce_from(a, what, axes, opts, initial)
    }

    fn reduction(self) -> Option<Reduction> {
        Some(match self {
            Ufunc::Add => Reduction::Sum,
            Ufunc::Multiply => Reduction::Prod,
            Ufunc::Maximum => Reduction::Max,
            Ufunc::Minimum => Reduction::Min,
            Ufunc::Fmax => Reduction::Fmax,
            Ufunc::Fmin => Reduction::Fmin,
            Ufunc::BitwiseAnd => Reduction::BitwiseAnd,
            Ufunc::BitwiseOr => Reduction::BitwiseOr,
            Ufunc::BitwiseXor => Reduction::BitwiseXor,
            Ufunc::LogicalAnd => Reduction::All,
            Ufunc::LogicalOr => Reduction::Any,
            Ufunc::LogicalXor => Reduction::LogicalXor,
            _ => return None,
        })
    }

    /// The dtype in which `reduce`, `accumulate` and `reduceat` of an array of dtype `a` run: the
    /// loop must give its own input dtype back, so `less` reduces only `bool`.
    pub fn reduction_dtype(
        self,
        a: DType,
        dtype: Option<DType>,
        out: Option<DType>,
    ) -> Result<DType> {
        use Ufunc::*;
        let wide =
            matches!(self, Add | Multiply) && (a.is_bool() || a.is_integer()) && a.size() < 8;
        let d = match (dtype, out) {
            (Some(d), _) => d,
            (None, Some(o))
                if !self.compares() && !matches!(self, LogicalAnd | LogicalOr | LogicalXor) =>
            {
                promote_types(a, o)?
            }
            _ if wide && a.is_unsigned() => DType::U64,
            _ if wide => DType::I64,
            _ => a,
        };
        d.numeric(self.label())?;
        let x = Input::Scalar(Scalar::zero(d)?);
        let (run, res) = self
            .types_inputs(&[x, x])
            .ok_or_else(|| self.unsupported(d))?;
        let ok = match dtype {
            Some(d) => run == d && res == d,
            None => run == res || !self.compares(),
        };
        if ok {
            Ok(res)
        } else {
            Err(self.unsupported(d))
        }
    }

    /// `self` applied to all elements along `axes` (all axes when `None`) from the first to the
    /// last, as `numpy.<ufunc>.reduce`. `opts.ddof` is not used.
    ///
    /// ```
    /// use numers::reduce::ReduceOptions;
    /// use numers::ufunc::Ufunc;
    /// use numers::{Array, Scalar};
    ///
    /// let a = Array::from_vec(vec![10i64, 1, 2, 20, 3, 4], &[2, 3])?;
    /// let r = Ufunc::Subtract.reduce(&a, Some(&[1]), ReduceOptions::default())?;
    /// assert_eq!(r.to_vec::<i64>(), Some(vec![7, 13]));
    /// // Subtraction depends on the order, so it has one axis only.
    /// assert!(Ufunc::Subtract.reduce(&a, None, ReduceOptions::default()).is_err());
    /// # Ok::<(), numers::Error>(())
    /// ```
    pub fn reduce(
        self,
        a: &Array,
        axes: Option<&[isize]>,
        opts: ReduceOptions<'_>,
    ) -> Result<Array> {
        self.check_binary("reduce")?;
        if let Some(out) = opts.out().filter(|o| !o.dtype().is_native()) {
            return through_native(out, |out| {
                let out = Some(ArrayMut::alias(out));
                self.reduce(a, axes, ReduceOptions { out, ..opts.dup() })
            });
        }
        if !a.dtype().is_native() {
            return self.reduce(&a.to_native()?, axes, opts.dup());
        }
        let wide = crate::float128::has_loop(self)
            && crate::float128_fn::wanted(a.dtype(), opts.dtype, opts.out());
        // The reductions of variable-width strings write into `out` themselves.
        if !a.dtype().is_vstring() && !wide {
            crate::element::numbers_only("out=", [opts.out().map(Array::dtype)])?;
        }
        // Raw bytes are true when one of them is not zero.
        if matches!(a.dtype(), DType::Opaque { .. })
            && matches!(
                self,
                Ufunc::LogicalAnd | Ufunc::LogicalOr | Ufunc::LogicalXor
            )
        {
            return self.reduce(&a.astype(DType::Bool)?, axes, opts.dup());
        }
        if a.dtype().is_numeric() && wide {
            return self.reduce(&a.astype(DType::F128)?, axes, opts.dup());
        }
        if !a.dtype().is_numeric() {
            return match self.reduction() {
                Some(what) => crate::element::reduce(a, what, axes, opts.dup()),
                None => Err(Error::NotYet {
                    op: "reduce",
                    dtype: a.dtype(),
                }),
            };
        }
        let name = self.label();
        let ndim = a.ndim();
        let axes: Vec<usize> = match axes {
            None => (0..ndim).collect(),
            Some([0 | -1]) if ndim == 0 => Vec::new(),
            Some(x) => normalize_axes(x, ndim)
                .map_err(|e| match e {
                    Error::InvalidValue => Error::Value("duplicate value in 'axis'".into()),
                    e => e,
                })?
                .to_vec(),
        };
        let dtype = self.reduction_dtype(a.dtype(), opts.dtype, opts.out().map(Array::dtype))?;
        if axes.len() > 1 && !self.reorderable() {
            return Err(Error::Value(format!(
                "reduction operation '{name}' is not reorderable, so at most one axis may be specified"
            )));
        }
        let start = opts.initial.or(self.identity());
        if opts.where_.is_some() && start.is_none() {
            return Err(Error::Value(format!(
                "reduction operation '{name}' does not have an identity, so to use a where mask one \
                 has to specify 'initial'"
            )));
        }
        if axes.is_empty() {
            // Nothing to combine but `initial`: an axis of length 1 is reduced instead.
            let widen = |x: &Array| {
                let (mut shape, mut strides) = (x.shape().to_vec(), x.strides().to_vec());
                shape.push(1);
                strides.push(0);
                x.view(0, &shape, &strides)
            };
            let mask = opts
                .where_
                .map(|m| widen(&m.broadcast_to(a.shape())?))
                .transpose()?;
            let opts = ReduceOptions {
                keepdims: false,
                where_: mask.as_ref(),
                ..opts.dup()
            };
            return self.reduce(&widen(a)?, Some(&[-1]), opts.dup());
        }
        let count: usize = axes.iter().map(|&i| a.shape()[i]).product();
        if count == 0 && start.is_none() {
            return Err(Error::Value(format!(
                "zero-size array to reduction operation {name} which has no identity"
            )));
        }
        if let Some(what) = self.reduction() {
            let logical = matches!(
                self,
                Ufunc::LogicalAnd | Ufunc::LogicalOr | Ufunc::LogicalXor
            );
            let cast = opts.out().is_some_and(|o| o.dtype() != a.dtype());
            let signed: Vec<isize> = axes.iter().map(|&i| i as isize).collect();
            let opts = ReduceOptions {
                dtype: (!logical && (opts.dtype.is_some() || cast)).then_some(dtype),
                ..opts.dup()
            };
            if matches!(
                self,
                Ufunc::BitwiseAnd | Ufunc::BitwiseOr | Ufunc::BitwiseXor
            ) {
                return reduce_with(&cast_to(a, dtype)?, what, Some(&signed), opts.dup());
            }
            return reduce_with(a, what, Some(&signed), opts.dup());
        }

        // Lanes to reduce: the kept axes, then the reduced ones as one axis.
        let kept: Vec<usize> = (0..ndim).filter(|i| !axes.contains(i)).collect();
        let out_shape: Vec<usize> = kept.iter().map(|&i| a.shape()[i]).collect();
        let perm: Vec<usize> = kept.iter().chain(&axes).copied().collect();
        let mut lane_shape = out_shape.clone();
        lane_shape.push(count);
        let lanes = |x: &Array| {
            let x = x.permute(&perm)?;
            if axes.len() == 1 {
                return Ok(x);
            }
            x.try_copy(Order::C)?
                .reshape(&lane_shape)
                .ok_or(Error::InvalidValue)
        };
        let mut src = lanes(&cast_to(a, dtype)?)?;
        if let Some(o) = opts.out()
            && o.dtype() != dtype
            && start.is_none()
        {
            // NumPy puts the first element in `out` and goes on with what that holds.
            src = src.try_copy(Order::C)?;
            let mut one = out_shape.clone();
            one.push(1);
            let first = src.view(0, &one, src.strides())?;
            assign(
                ArrayMut::alias(&first),
                &first.astype(o.dtype())?.astype(dtype)?,
            )?;
        }
        let r = if let Some(m) = opts.where_ {
            let mask = lanes(&m.broadcast_to(a.shape())?)?;
            let first = start.expect("checked above").cast_unsafe(dtype)?;
            let acc = Array::full(dtype, &out_shape, first, Order::C)?;
            let step = |x: &Array, i: usize| {
                let k = out_shape.len();
                x.view(i as isize * x.strides()[k], &out_shape, &x.strides()[..k])
            };
            for i in 0..count {
                let args = [Input::Array(&acc), Input::Array(&step(&src, i)?)];
                let mask = step(&mask, i)?;
                let done = call_inputs(
                    self,
                    &args,
                    Some(ArrayMut::alias(&acc)),
                    Some(&mask),
                    Casting::Unsafe,
                )?;
                if done.failed && self == Ufunc::Power {
                    return Err(negative_power());
                }
            }
            acc
        } else {
            let mut one = out_shape.clone();
            one.push(1);
            let dst = Array::zeros(dtype, &one, Order::C)?;
            self.run_lanes(&src, &dst, kept.len(), Lanes::Fold(start))?;
            dst.reshape(&out_shape).ok_or(Error::InvalidValue)?
        };
        let r = if opts.keepdims {
            let mut shape = a.shape().to_vec();
            axes.iter().for_each(|&i| shape[i] = 1);
            r.reshape(&shape).ok_or(Error::InvalidValue)?
        } else {
            r
        };
        store(r, opts.out())
    }

    /// Reductions over slices of `axis` (`numpy.<ufunc>.reduceat`): the `i`-th result reduces
    /// `indices[i]..indices[i + 1]` (to the end for the last one), or is the element at
    /// `indices[i]` if that slice is empty.
    ///
    /// ```
    /// use numers::Array;
    /// use numers::ufunc::Ufunc;
    ///
    /// let a = Array::from_vec(vec![1i64, 2, 3, 4, 5], &[5])?;
    /// let at = Array::from_vec(vec![0i64, 3, 1], &[3])?;
    /// let r = Ufunc::Add.reduceat(&a, &at, 0, None, None)?;
    /// assert_eq!(r.to_vec::<i64>(), Some(vec![6, 4, 14]));
    /// # Ok::<(), numers::Error>(())
    /// ```
    pub fn reduceat(
        self,
        a: &Array,
        indices: &Array,
        axis: isize,
        dtype: Option<DType>,
        out: Option<ArrayMut<'_>>,
    ) -> Result<Array> {
        let out = out.map(ArrayMut::get);
        self.check_binary("reduceat")?;
        if let Some(out) = out.filter(|o| !o.dtype().is_native()) {
            return through_native(out, |out| {
                self.reduceat(a, indices, axis, dtype, Some(ArrayMut::alias(out)))
            });
        }
        if !a.dtype().is_native() {
            return self.reduceat(
                &a.to_native()?,
                indices,
                axis,
                dtype,
                out.map(ArrayMut::alias),
            );
        }
        let out_dtype = out.map(Array::dtype);
        let quad = dtype.unwrap_or(a.dtype()) == DType::F128;
        if !quad {
            crate::element::numbers_only("reduceat", [Some(a.dtype()), dtype, out_dtype])?;
        }
        let ax = resolve_axis(axis, a.ndim())?;
        if indices.ndim() != 1 {
            let wrong = if indices.ndim() == 0 { "small" } else { "deep" };
            return Err(Error::Value(format!(
                "object of too {wrong} depth for desired array"
            )));
        }
        let len = a.shape()[ax];
        let at = indices
            .astype(INTP)?
            .values::<i64>()?
            .into_iter()
            .map(|i| match usize::try_from(i) {
                Ok(at) if at < len => Ok(at),
                _ => Err(Error::IndexOutOfRange {
                    index: i as isize,
                    axis: ax,
                    len,
                }),
            })
            .collect::<Result<Vec<usize>>>()?;
        if quad && dtype.is_none() && self.is_logical() {
            let a = a.astype(DType::Bool)?;
            return self.reduceat(&a, indices, axis, None, out.map(ArrayMut::alias));
        }
        if quad {
            return store(crate::float128::reduceat(self, a, &at, ax)?, out);
        }
        let dtype = self.reduction_dtype(a.dtype(), dtype, out.map(Array::dtype))?;
        if self == Ufunc::Add && dtype == DType::F16 {
            // NumPy's float16 sums accumulate in float32 and round once.
            let wide = self.reduceat(
                &cast_to(&cast_to(a, dtype)?, DType::F32)?,
                indices,
                axis,
                None,
                None,
            )?;
            return store(narrow_report(wide, "reduceat")?, out);
        }
        let parts: Vec<(usize, usize)> = at
            .iter()
            .zip(at.iter().skip(1).chain([&len]))
            .map(|(&from, &to)| (from, to.max(from + 1)))
            .collect();
        let mut shape = a.shape().to_vec();
        shape[ax] = parts.len();
        let dst = Array::zeros(dtype, &shape, Order::C)?;
        let src = cast_to(a, dtype)?;
        if !self.segments_fast(&src, &dst, ax, &parts)? {
            self.run_lanes(&src, &dst, ax, Lanes::Segments(&parts))?;
        }
        store(dst, out)
    }

    /// [`Ufunc::reduceat`] for `add`, `maximum`, `minimum`, `fmax` and `fmin` of real numbers,
    /// with a loop for the one function and no check of floating point errors per element: the
    /// same results. False, with `dst` to be written again, where a float result is not finite,
    /// so that the loop that checks finds the errors, or is a zero from `maximum` or `minimum`,
    /// whose sign depends on the order; and for the other functions and dtypes.
    fn segments_fast(
        self,
        src: &Array,
        dst: &Array,
        axis: usize,
        parts: &[(usize, usize)],
    ) -> Result<bool> {
        macro_rules! float {
            ($t:ty) => {{
                match self {
                    Ufunc::Add => {
                        segments::<$t>(src, dst, axis, parts, Fold::Pairwise, |a: $t, b: $t| {
                            a.add(b)
                        })?
                    }
                    Ufunc::Maximum => {
                        segments::<$t>(src, dst, axis, parts, Fold::Extreme, |a: $t, b: $t| {
                            Element::maximum(a, b)
                        })?
                    }
                    Ufunc::Minimum => {
                        segments::<$t>(src, dst, axis, parts, Fold::Extreme, |a: $t, b: $t| {
                            Element::minimum(a, b)
                        })?
                    }
                    Ufunc::Fmax => {
                        segments::<$t>(src, dst, axis, parts, Fold::Extreme, |a: $t, b: $t| {
                            a.fmax(b)
                        })?
                    }
                    Ufunc::Fmin => {
                        segments::<$t>(src, dst, axis, parts, Fold::Extreme, |a: $t, b: $t| {
                            a.fmin(b)
                        })?
                    }
                    _ => return Ok(false),
                }
                // A zero from `maximum` or `minimum` may have the other sign than in order.
                let zero_ok = self == Ufunc::Add;
                dst.as_slice::<$t>()
                    .is_some_and(|v| v.iter().all(|x| x.is_finite() && (zero_ok || *x != 0.0)))
            }};
        }
        macro_rules! integer {
            ($t:ty) => {{
                match self {
                    Ufunc::Add => {
                        segments::<$t>(src, dst, axis, parts, Fold::Left, |a, b| a.add(b))?
                    }
                    Ufunc::Maximum | Ufunc::Fmax => {
                        segments::<$t>(src, dst, axis, parts, Fold::Extreme, |a, b| a.maximum(b))?
                    }
                    Ufunc::Minimum | Ufunc::Fmin => {
                        segments::<$t>(src, dst, axis, parts, Fold::Extreme, |a, b| a.minimum(b))?
                    }
                    _ => return Ok(false),
                }
                true
            }};
        }
        Ok(match src.dtype() {
            DType::F32 => float!(f32),
            DType::F64 => float!(f64),
            DType::I8 => integer!(i8),
            DType::U8 => integer!(u8),
            DType::I16 => integer!(i16),
            DType::U16 => integer!(u16),
            DType::I32 => integer!(i32),
            DType::U32 => integer!(u32),
            DType::I64 => integer!(i64),
            DType::U64 => integer!(u64),
            _ => false,
        })
    }

    fn check_binary(self, method: &str) -> Result<()> {
        if self.inputs() == 2 {
            return Ok(());
        }
        Err(Error::Value(format!(
            "{method} only supported for binary functions"
        )))
    }

    /// Runs `kind` on every lane of `src` along `axis` into `dst` of the same dtype, and reports
    /// the floating-point errors.
    fn run_lanes(self, src: &Array, dst: &Array, axis: usize, kind: Lanes<'_>) -> Result<()> {
        let name = match kind {
            Lanes::Fold(_) => "reduce",
            Lanes::Segments(_) => "reduceat",
            Lanes::Scan => "accumulate",
        };
        let pairwise = self == Ufunc::Add && (src.dtype().is_float() || src.dtype().is_complex());
        let job = LaneJob {
            src,
            dst,
            axis,
            kind,
            pairwise,
        };
        let flags = self.with_scalar_fn(src.dtype(), job)?;
        self.report_scalar_flags(flags, src.dtype(), name)
    }

    fn report_scalar_flags(self, flags: u8, dtype: DType, name: &str) -> Result<()> {
        if self == Ufunc::Power && dtype.is_integer() && flags != 0 {
            return Err(negative_power());
        }
        if self.reports() {
            report(FpFlags::from_bits(flags), name)?;
        }
        Ok(())
    }

    /// Runs `job` with this binary ufunc on single elements of `dtype`, for a loop of that dtype
    /// that gives it back.
    fn with_scalar_fn<J: ScalarJob>(self, dtype: DType, job: J) -> Result<u8> {
        let same = |(_, out): (Loop, Out)| out.dtype(dtype) == dtype;
        if self.inputs() != 2 || !self.find(dtype).is_some_and(same) {
            return Err(self.unsupported(dtype));
        }
        // The usual operations get a loop each, so that the choice of operation is not made again
        // for every element; the rest share one.
        macro_rules! integer {
            ($t:ty) => {{
                macro_rules! plain {
                    ($f:expr) => {
                        job.run::<$t>(move |a, b| ($f(a, b), 0))
                    };
                }
                match self {
                    Ufunc::Add => plain!(|a: $t, b| a.add(b)),
                    Ufunc::Subtract => plain!(|a: $t, b| a.subtract(b)),
                    Ufunc::Multiply => plain!(|a: $t, b| a.multiply(b)),
                    Ufunc::Maximum => {
                        plain!(|a: $t, b| crate::kernels::element::Element::maximum(a, b))
                    }
                    Ufunc::Minimum => {
                        plain!(|a: $t, b| crate::kernels::element::Element::minimum(a, b))
                    }
                    Ufunc::BitwiseAnd => plain!(|a: $t, b| a.bitwise_and(b)),
                    Ufunc::BitwiseOr => plain!(|a: $t, b| a.bitwise_or(b)),
                    Ufunc::BitwiseXor => plain!(|a: $t, b| a.bitwise_xor(b)),
                    _ => job.run::<$t>(move |a, b| {
                        let y = match self {
                            Ufunc::Fmax => a.fmax(b),
                            Ufunc::Fmin => a.fmin(b),
                            Ufunc::LeftShift => a.left_shift(b),
                            Ufunc::RightShift => a.right_shift(b),
                            Ufunc::Gcd => a.gcd(b),
                            Ufunc::Lcm => a.lcm(b),
                            Ufunc::FloorDivide => {
                                return (a.floor_divide(b), int_div_flag(a, b, a));
                            }
                            Ufunc::Remainder => return (a.remainder(b), int_fmod_flag(a, b, a)),
                            Ufunc::Fmod => return (a.fmod(b), int_fmod_flag(a, b, a)),
                            Ufunc::Power => return (a.power(b), int_power_flag(a, b, a)),
                            _ => unreachable!("no integer loop"),
                        };
                        (y, 0)
                    }),
                }
            }};
        }
        // A float result that is a normal number other than 0 raises no error, which one test of
        // its exponent finds; only the others go through the whole check.
        macro_rules! float {
            ($t:ty, $exponent:expr) => {{
                macro_rules! checked {
                    ($f:expr) => {
                        job.run::<$t>(move |a, b| {
                            let y: $t = $f(a, b);
                            let e = y.to_bits() & $exponent;
                            let plain = e != 0 && e != $exponent;
                            (
                                y,
                                if plain {
                                    0
                                } else {
                                    check_binary_fp_real(self, a, b, y)
                                },
                            )
                        })
                    };
                }
                match self {
                    Ufunc::Add => checked!(|a: $t, b| a.add(b)),
                    Ufunc::Subtract => checked!(|a: $t, b| a.subtract(b)),
                    Ufunc::Multiply => checked!(|a: $t, b| a.multiply(b)),
                    Ufunc::Divide | Ufunc::TrueDivide => checked!(|a: $t, b| a.divide(b)),
                    Ufunc::Maximum => {
                        checked!(|a: $t, b| crate::kernels::element::Element::maximum(a, b))
                    }
                    Ufunc::Minimum => {
                        checked!(|a: $t, b| crate::kernels::element::Element::minimum(a, b))
                    }
                    Ufunc::Fmax => checked!(|a: $t, b| a.fmax(b)),
                    Ufunc::Fmin => checked!(|a: $t, b| a.fmin(b)),
                    _ => checked!(|a: $t, b| scalar_float(self, a, b)),
                }
            }};
        }
        match dtype {
            DType::Bool => job.run::<RawBool>(move |a, b| {
                let y = match self {
                    Ufunc::Add | Ufunc::LogicalOr | Ufunc::BitwiseOr => a.bitwise_or(b),
                    Ufunc::Multiply | Ufunc::LogicalAnd | Ufunc::BitwiseAnd => a.bitwise_and(b),
                    Ufunc::LogicalXor | Ufunc::BitwiseXor => a.bitwise_xor(b),
                    Ufunc::Maximum | Ufunc::Fmax => a.maximum(b),
                    Ufunc::Minimum | Ufunc::Fmin => a.minimum(b),
                    Ufunc::Equal => RawBool::from(a == b),
                    Ufunc::NotEqual => RawBool::from(a != b),
                    Ufunc::Less => RawBool::from(a < b),
                    Ufunc::LessEqual => RawBool::from(a <= b),
                    Ufunc::Greater => RawBool::from(a > b),
                    Ufunc::GreaterEqual => RawBool::from(a >= b),
                    _ => unreachable!("no bool loop"),
                };
                (y, 0)
            }),
            DType::I8 => integer!(i8),
            DType::U8 => integer!(u8),
            DType::I16 => integer!(i16),
            DType::U16 => integer!(u16),
            DType::I32 => integer!(i32),
            DType::U32 => integer!(u32),
            DType::I64 => integer!(i64),
            DType::U64 => integer!(u64),
            DType::F16 if self == Ufunc::Nextafter => job.run::<f16>(|a, b| (a.next_after(b), 0)),
            DType::F16 => job.run::<f16>(move |a, b| {
                let (a, b) = (a.to_f32(), b.to_f32());
                let y = scalar_float(self, a, b);
                let (h, fl) = narrow_f16(y);
                (h, check_binary_fp_real(self, a, b, y) | fl)
            }),
            DType::F32 => float!(f32, 0x7f80_0000),
            DType::F64 => float!(f64, 0x7ff0_0000_0000_0000),
            DType::C64 => job.run::<Complex<f32>>(move |a, b| {
                let y = scalar_complex(self, a, b);
                (y, check_binary_fp_complex(self, a, b, y))
            }),
            DType::C128 => job.run::<Complex<f64>>(move |a, b| {
                let y = scalar_complex(self, a, b);
                (y, check_binary_fp_complex(self, a, b, y))
            }),
            crate::dtype::not_numeric!() => unreachable!("no opaque loop"),
        }
    }

    /// Cumulative application of a binary ufunc along `axis` (`numpy.<ufunc>.accumulate`).
    pub fn accumulate(
        self,
        a: &Array,
        axis: isize,
        dtype: Option<DType>,
        out: Option<ArrayMut<'_>>,
    ) -> Result<Array> {
        let out = out.map(ArrayMut::get);
        self.check_binary("accumulate")?;
        if let Some(out) = out.filter(|o| !o.dtype().is_native()) {
            return through_native(out, |out| {
                self.accumulate(a, axis, dtype, Some(ArrayMut::alias(out)))
            });
        }
        if !a.dtype().is_native() {
            return self.accumulate(&a.to_native()?, axis, dtype, out.map(ArrayMut::alias));
        }
        if self == Ufunc::Add && matches!(a.dtype(), DType::Timedelta(_) | DType::VString(_)) {
            return crate::reduce::cumsum(a, Some(axis), dtype, out.map(ArrayMut::alias));
        }
        let out_dtype = out.map(Array::dtype);
        let ax = resolve_axis(axis, a.ndim())?;
        let truths = match dtype {
            Some(d) => d.is_bool(),
            None => self.is_logical(),
        };
        if truths && a.dtype() == DType::F128 {
            return self.accumulate(
                &a.astype(DType::Bool)?,
                axis,
                dtype,
                out.map(ArrayMut::alias),
            );
        }
        if dtype.unwrap_or(a.dtype()) == DType::F128 {
            return store(crate::float128::accumulate(self, a, ax)?, out);
        }
        crate::element::numbers_only("accumulate", [Some(a.dtype()), dtype, out_dtype])?;
        let dtype = self.reduction_dtype(a.dtype(), dtype, out.map(Array::dtype))?;
        let dst = match out {
            Some(o) if o.dtype() == dtype && o.shape() == a.shape() => o.clone(),
            _ => Array::alloc_k_order(dtype, a.shape(), &[a])?,
        };
        self.run_lanes(&cast_to(a, dtype)?, &dst, ax, Lanes::Scan)?;
        match out {
            Some(o) if !o.same_layout(&dst) => store(dst, out),
            _ => Ok(dst),
        }
    }

    /// Outer application of a binary ufunc (`numpy.<ufunc>.outer`), producing shape
    /// `a.shape() ++ b.shape()`.
    pub fn outer(self, a: &Arg, b: &Arg, out: Option<ArrayMut<'_>>) -> Result<Array> {
        let out = out.map(ArrayMut::get);
        self.outer_inputs(Input::from(*a), Input::from(*b), out.map(ArrayMut::alias))
    }

    /// Outer application of a binary ufunc on [`Input`] operands.
    pub fn outer_inputs(
        self,
        a: Input<'_>,
        b: Input<'_>,
        out: Option<ArrayMut<'_>>,
    ) -> Result<Array> {
        let out = out.map(ArrayMut::get);
        if self.inputs() != 2 {
            return Err(Error::InvalidValue);
        }
        let (x, y) = outer_views(a, b)?;
        let (a_arg, b_arg) = (
            x.as_ref().map_or(a, Input::Array),
            y.as_ref().map_or(b, Input::Array),
        );
        let done = call_inputs(
            self,
            &[a_arg, b_arg],
            out.map(ArrayMut::alias),
            None,
            Casting::SameKind,
        )?;
        if done.failed && self == Ufunc::Power {
            return Err(negative_power());
        }
        Ok(done.array)
    }

    /// Unbuffered in-place ufunc application along axis 0 at `indices` (`numpy.<ufunc>.at`),
    /// supporting duplicate indices.
    pub fn at(self, a: ArrayMut<'_>, indices: &Array, b: Option<&Arg>) -> Result<()> {
        let a = a.get();
        self.at_input(ArrayMut::alias(a), indices, b.copied().map(Input::from))
    }

    /// [`Ufunc::at`] with an [`Input`] operand; `indices` may be a boolean mask.
    pub fn at_input(self, a: ArrayMut<'_>, indices: &Array, b: Option<Input<'_>>) -> Result<()> {
        let a = a.get();
        let item = match indices.dtype() {
            DType::Bool => IndexItem::BoolMask(indices.clone()),
            _ => IndexItem::IntArray(indices.clone()),
        };
        self.at_index(ArrayMut::alias(a), &[item], b)
    }

    /// Unbuffered in-place application to `a[key]` (`numpy.<ufunc>.at`): an element selected
    /// several times is changed several times, in order. The result is cast to the dtype of `a`.
    ///
    /// ```
    /// use numers::Array;
    /// use numers::index::IndexItem;
    /// use numers::ufunc::{Input, Ufunc};
    ///
    /// let mut a = Array::from_vec(vec![0i64; 4], &[2, 2])?;
    /// let columns = Array::from_vec(vec![0i64, 0, 1], &[3])?;
    /// let key = [IndexItem::Int(1), IndexItem::IntArray(columns)];
    /// Ufunc::Add.at_index(a.writer()?, &key, Some(Input::Int(5)))?;
    /// assert_eq!(a.to_vec::<i64>(), Some(vec![0, 0, 10, 5]));
    /// # Ok::<(), numers::Error>(())
    /// ```
    pub fn at_index(self, a: ArrayMut<'_>, key: &[IndexItem], b: Option<Input<'_>>) -> Result<()> {
        let a = a.get();
        if !a.is_writeable() {
            return Err(Error::ReadOnly);
        }
        if !a.dtype().is_native() {
            let native = a.to_native()?;
            self.at_index(ArrayMut::alias(&native), key, b)?;
            return assign(ArrayMut::alias(a), &native);
        }
        if let Some(Input::Array(x)) = b
            && !x.dtype().is_native()
        {
            return self.at_index(ArrayMut::alias(a), key, Some(Input::Array(&x.to_native()?)));
        }
        match (self.inputs(), b.is_some()) {
            (1, true) => {
                return Err(Error::Value(
                    "second operand provided when ufunc is unary".into(),
                ));
            }
            (2, false) => return Err(Error::Value("second operand needed for ufunc".into())),
            _ => {}
        }
        let dtype = a.dtype();
        if dtype == DType::F128 {
            let (shape, slots) = selected(a, key)?;
            let b = b
                .map(|b| materialize_input(b, dtype)?.broadcast_to(&shape))
                .transpose()?;
            return crate::float128::at(self, ArrayMut::alias(a), &slots, b.as_ref());
        }
        dtype.numeric("ufunc.at")?;
        if let Some(d) = b.and_then(|b| match b {
            Input::Array(x) => Some(x.dtype()),
            Input::Scalar(s) => Some(s.dtype()),
            _ => None,
        }) {
            d.numeric("ufunc.at")?;
        }
        let (run, res) = match b {
            None => self.types_inputs(&[Input::Array(a)]),
            Some(b) => self.types_inputs(&[Input::Array(a), b]),
        }
        .ok_or_else(|| self.unsupported(dtype))?;
        if let Some(Input::Int(v)) = b
            && run.is_integer()
            && !run.holds_int(v.into())
        {
            return Err(Error::Bounds(format!(
                "Python integer {v} out of bounds for {}",
                run.name()
            )));
        }
        let (shape, slots) = selected(a, key)?;
        let b = b
            .map(|b| {
                materialize_input(b, run)?
                    .broadcast_to(&shape)
                    .map_err(|_| Error::Value("array is not broadcastable to correct shape".into()))
            })
            .transpose()?;

        // The elements are changed in a buffer: of the whole array if much of it is selected,
        // else of the selected elements only.
        let whole = slots.len().saturating_mul(8) >= a.len();
        // Straight in `a` when nothing else reads its memory: then no copy goes back either.
        let in_place =
            whole && a.is_c_contiguous() && !b.as_ref().is_some_and(|b| b.shares_storage(a));
        let mut used = Vec::new();
        let (work, slots) = if in_place {
            (a.reshape(&[a.len()]).ok_or(Error::InvalidValue)?, slots)
        } else if whole {
            let flat = a.try_copy(Order::C)?.reshape(&[a.len()]);
            (flat.ok_or(Error::InvalidValue)?, slots)
        } else {
            used = slots.clone();
            used.sort_unstable();
            used.dedup();
            let work = Array::zeros(dtype, &[used.len()], Order::C)?;
            for (i, &at) in used.iter().enumerate() {
                work.write_scalar(&[i], a.item_flat(at)?)?;
            }
            let at = |s: &usize| used.binary_search(s).expect("taken from slots");
            (work, slots.iter().map(at).collect())
        };
        match &b {
            Some(b) if run == dtype && res == dtype => {
                let job = AtJob {
                    work: &work,
                    slots: &slots,
                    b,
                };
                let flags = self.with_scalar_fn(dtype, job)?;
                self.report_scalar_flags(flags, dtype, self.label())?;
            }
            _ => {
                for (i, &slot) in slots.iter().enumerate() {
                    let x = Input::Scalar(work.get_scalar(&[slot])?);
                    let done = match &b {
                        None => call_inputs(self, &[x], None, None, Casting::Unsafe)?,
                        Some(b) => {
                            let args = [x, Input::Scalar(b.item_flat(i)?)];
                            call_inputs(self, &args, None, None, Casting::Unsafe)?
                        }
                    };
                    if done.failed && self == Ufunc::Power {
                        return Err(negative_power());
                    }
                    work.write_scalar(&[slot], done.array.get_scalar(&[])?.cast_unsafe(dtype)?)?;
                }
            }
        }
        if in_place {
            return Ok(());
        }
        if whole {
            return assign(
                ArrayMut::alias(a),
                &work.reshape(a.shape()).ok_or(Error::InvalidValue)?,
            );
        }
        let mut at = Dims::filled(a.ndim(), 0)?;
        for (i, &slot) in used.iter().enumerate() {
            unravel(slot, a.shape(), &mut at);
            a.write_scalar(&at, work.get_scalar(&[i])?)?;
        }
        Ok(())
    }
}

/// Every dtype a ufunc loop can have, in NumPy's order.
const LOOP_DTYPES: [DType; 14] = [
    DType::Bool,
    DType::I8,
    DType::U8,
    DType::I16,
    DType::U16,
    DType::I32,
    DType::U32,
    DType::I64,
    DType::U64,
    DType::F16,
    DType::F32,
    DType::F64,
    DType::C64,
    DType::C128,
];

impl Out {
    /// The result dtype of a loop of dtype `run`.
    fn dtype(self, run: DType) -> DType {
        match (self, run) {
            (Out::Bool, _) => DType::Bool,
            (Out::U8, _) => DType::U8,
            (Out::Real, DType::C64) => DType::F32,
            (Out::Real, DType::C128) => DType::F64,
            _ => run,
        }
    }
}

fn negative_power() -> Error {
    Error::Value("Integers to negative integer powers are not allowed.".into())
}

/// `a` itself if it has `dtype`, else a cast copy.
fn cast_to(a: &Array, dtype: DType) -> Result<Array> {
    if a.dtype() == dtype {
        Ok(a.clone())
    } else {
        a.astype(dtype)
    }
}

/// `r`, or `out` with `r` written to it.
fn store(r: Array, out: Option<&Array>) -> Result<Array> {
    let Some(out) = out else {
        return Ok(r);
    };
    assign(ArrayMut::alias(out), &r)?;
    Ok(out.clone())
}

/// Views of the array operands of `outer` that broadcast to `a.shape() ++ b.shape()`.
fn outer_views(a: Input<'_>, b: Input<'_>) -> Result<(Option<Array>, Option<Array>)> {
    let nd = |x: &Input| if let Input::Array(x) = x { x.ndim() } else { 0 };
    let (na, nb) = (nd(&a), nd(&b));
    if na + nb > MAX_NDIM {
        return Err(Error::TooManyDims(na + nb));
    }
    let spread = |x: Input, from: usize| {
        let Input::Array(x) = x else {
            return Ok(None);
        };
        let (mut shape, mut strides) = (vec![1; na + nb], vec![0; na + nb]);
        shape[from..from + x.ndim()].copy_from_slice(x.shape());
        strides[from..from + x.ndim()].copy_from_slice(x.strides());
        x.view(0, &shape, &strides).map(Some)
    };
    Ok((spread(a, 0)?, spread(b, na)?))
}

/// The shape of `a[key]` and the C-order position in `a` of each of its elements.
fn selected(a: &Array, key: &[IndexItem]) -> Result<(Vec<usize>, Vec<usize>)> {
    if let [IndexItem::IntArray(rows)] = key
        && a.ndim() > 0
    {
        let rest = &a.shape()[1..];
        let len: usize = rest.iter().product();
        let rows_at = extract_axis0_indices(rows, a.shape()[0])?;
        let slots = if len == 1 {
            rows_at
        } else {
            rows_at
                .into_iter()
                .flat_map(|row| row * len..(row + 1) * len)
                .collect()
        };
        return Ok(([rows.shape(), rest].concat(), slots));
    }
    let all = Array::from_vec((0..a.len() as i64).collect(), a.shape())?;
    let got = match all.get(key)? {
        IndexOutput::Array(x) => x,
        IndexOutput::Scalar(s) => Array::from_scalar(s)?,
        IndexOutput::Element(x) => x,
    };
    let slots = got.values::<i64>()?;
    let slots = slots.into_iter().map(|i| i as usize).collect();
    Ok((got.shape().to_vec(), slots))
}

/// Work with a binary ufunc on single elements: `f(a, b)` is the result and its error flags.
trait ScalarJob {
    fn run<T: Item>(self, f: impl Fn(T, T) -> (T, u8) + Sync) -> Result<u8>;
}

#[derive(Clone, Copy)]
enum Lanes<'a> {
    /// One result per lane, from this value or else from the first element.
    Fold(Option<Scalar>),
    /// One result per `from..to` of the lane.
    Segments(&'a [(usize, usize)]),
    /// Every partial result.
    Scan,
}

struct LaneJob<'a> {
    src: &'a Array,
    dst: &'a Array,
    axis: usize,
    kind: Lanes<'a>,
    /// Segments are summed pairwise, as NumPy's float `add` does.
    pairwise: bool,
}

impl ScalarJob for LaneJob<'_> {
    fn run<T: Item>(self, f: impl Fn(T, T) -> (T, u8) + Sync) -> Result<u8> {
        let LaneJob {
            src,
            dst,
            axis,
            kind,
            pairwise,
        } = self;
        let start = match kind {
            Lanes::Fold(Some(s)) => Array::from_scalar(s.cast_unsafe(T::DTYPE)?)?.to_vec::<T>(),
            _ => None,
        };
        let flags = AtomicU8::new(0);
        src.zip_lanes_into::<T, T, ()>(
            ArrayMut::alias(dst),
            axis,
            src.shape()[axis],
            || (),
            |_, x, out| {
                let mut seen = 0;
                let mut step = |a, b| {
                    let (y, fl) = f(a, b);
                    seen |= fl;
                    y
                };
                match kind {
                    Lanes::Fold(_) => {
                        let (first, rest) = match &start {
                            Some(s) => (s[0], x),
                            None => (x[0], &x[1..]),
                        };
                        out[0] = rest.iter().fold(first, |a, &b| step(a, b));
                    }
                    Lanes::Segments(parts) => {
                        for (o, &(from, to)) in out.iter_mut().zip(parts) {
                            let (first, rest) = (x[from], &x[from + 1..to]);
                            *o = if pairwise && !rest.is_empty() {
                                let sum = pairwise_fold(rest, &mut step);
                                step(first, sum)
                            } else {
                                rest.iter().fold(first, |a, &b| step(a, b))
                            };
                        }
                    }
                    Lanes::Scan => {
                        out[0] = x[0];
                        let mut last = x[0];
                        for (o, &b) in out.iter_mut().zip(x).skip(1) {
                            last = step(last, b);
                            *o = last;
                        }
                    }
                }
                if seen != 0 {
                    flags.fetch_or(seen, Ordering::Relaxed);
                }
            },
        )?;
        Ok(flags.into_inner())
    }
}

/// How [`segments`] folds a segment.
#[derive(Clone, Copy, PartialEq)]
enum Fold {
    /// The first element, then the rest summed pairwise, as NumPy's float `add` does.
    Pairwise,
    /// From the left.
    Left,
    /// In any order, in vector lanes: for functions where it makes no difference.
    Extreme,
}

/// `dst` along `axis` = `op` folded over `src[from..to]` along `axis`, for each of `parts`:
/// [`LaneJob`] for segments, with one function.
fn segments<T: Item + crate::kernels::element::Reduce>(
    src: &Array,
    dst: &Array,
    axis: usize,
    parts: &[(usize, usize)],
    fold: Fold,
    op: impl Fn(T, T) -> T + Copy + Sync,
) -> Result<()> {
    src.zip_lanes_into::<T, T, ()>(
        ArrayMut::alias(dst),
        axis,
        src.shape()[axis],
        || (),
        |_, x, out| {
            for (o, &(from, to)) in out.iter_mut().zip(parts) {
                let (first, rest) = (x[from], &x[from + 1..to]);
                *o = match fold {
                    _ if rest.is_empty() => first,
                    Fold::Pairwise => op(first, pairwise_fold(rest, op)),
                    Fold::Left => rest.iter().fold(first, |a, &b| op(a, b)),
                    Fold::Extreme => crate::kernels::extreme::fold(&x[from..to], op),
                };
            }
        },
    )
}

/// `work[slots[i]] = f(work[slots[i]], b[i])` for each `i` in order.
struct AtJob<'a> {
    work: &'a Array,
    slots: &'a [usize],
    b: &'a Array,
}

impl ScalarJob for AtJob<'_> {
    fn run<T: Item>(self, f: impl Fn(T, T) -> (T, u8) + Sync) -> Result<u8> {
        let mut flags = 0;
        // One value for all, as `1` broadcast, needs no copy of its own.
        if !self.b.is_empty() && self.b.strides().iter().all(|&s| s == 0) {
            let one = self.b.view(0, &[1], &[0])?;
            let b = one.values::<T>()?[0];
            self.work.update_rows::<T>(0, |_, work| {
                for &at in self.slots {
                    let (y, fl) = f(work[at], b);
                    work[at] = y;
                    flags |= fl;
                }
            })?;
            return Ok(flags);
        }
        let owned;
        let b = match self.b.as_slice::<T>() {
            Some(b) => b,
            None => {
                owned = self.b.values::<T>()?;
                &owned
            }
        };
        self.work.update_rows::<T>(0, |_, work| {
            for (&at, &b) in self.slots.iter().zip(b) {
                let (y, fl) = f(work[at], b);
                work[at] = y;
                flags |= fl;
            }
        })?;
        Ok(flags)
    }
}

fn extract_axis0_indices(indices: &Array, len: usize) -> Result<Vec<usize>> {
    // The usual index dtypes, read straight from memory.
    macro_rules! typed {
        ($t:ty) => {{
            // All of them in range, as is usual: two loops that vectorize.
            if let (Some(all), Ok(end)) = (indices.as_slice::<$t>(), <$t>::try_from(len)) {
                let (low, high) = crate::kernels::walk::simd(
                    #[inline(always)]
                    || {
                        all.iter().fold((0, 0), |(low, high): ($t, $t), &i| {
                            (low.min(i), high.max(i))
                        })
                    },
                );
                if low >= -end && high < end {
                    crate::memory::fits::<usize>(all.len())?;
                    let from_end = |i: $t| (i + (i >> (<$t>::BITS - 1) & end)) as usize;
                    return Ok(all.iter().map(|&i| from_end(i)).collect());
                }
            }
            let mut out = crate::memory::room(indices.len())?;
            let mut err = None;
            indices.for_each_strided::<$t>(|v| {
                if err.is_some() {
                    return;
                }
                let raw = v as i128;
                let norm = if raw < 0 { raw + len as i128 } else { raw };
                if (0..len as i128).contains(&norm) {
                    out.push(norm as usize);
                } else {
                    err = Some(Error::IndexOutOfRange {
                        index: isize::try_from(raw).unwrap_or(isize::MAX),
                        axis: 0,
                        len,
                    });
                }
            })?;
            return match err {
                Some(e) => Err(e),
                None => Ok(out),
            };
        }};
    }
    match indices.dtype() {
        DType::I64 => typed!(i64),
        DType::I32 => typed!(i32),
        _ => {}
    }
    let mut out = crate::memory::room(indices.len())?;
    let mut err = None;
    indices.for_each_scalar(|_, s| {
        if err.is_some() {
            return;
        }
        let raw = match s {
            Scalar::I8(v) => v as isize,
            Scalar::U8(v) => v as isize,
            Scalar::I16(v) => v as isize,
            Scalar::U16(v) => v as isize,
            Scalar::I32(v) => v as isize,
            Scalar::U32(v) => v as isize,
            Scalar::I64(v) => match isize::try_from(v) {
                Ok(x) => x,
                Err(_) => {
                    err = Some(Error::IndexOutOfRange {
                        index: isize::MAX,
                        axis: 0,
                        len,
                    });
                    return;
                }
            },
            Scalar::U64(v) => match usize::try_from(v) {
                Ok(u) if u < len => {
                    out.push(u);
                    return;
                }
                _ => {
                    err = Some(Error::IndexOutOfRange {
                        index: isize::MAX,
                        axis: 0,
                        len,
                    });
                    return;
                }
            },
            _ => {
                err = Some(Error::InvalidValue);
                return;
            }
        };
        let norm = if raw < 0 { raw + len as isize } else { raw };
        if norm < 0 || norm >= len as isize {
            err = Some(Error::IndexOutOfRange {
                index: raw,
                axis: 0,
                len,
            });
        } else {
            out.push(norm as usize);
        }
    })?;
    if let Some(e) = err {
        return Err(e);
    }
    Ok(out)
}

/// The index of the C-order position `flat` in an array of `shape`.
fn unravel(mut flat: usize, shape: &[usize], out: &mut [usize]) {
    for (slot, &dim) in out.iter_mut().zip(shape.iter()).rev() {
        *slot = flat % dim;
        flat /= dim;
    }
}

pub(crate) fn scalar_float<F: Float + Copy>(op: Ufunc, a: F, b: F) -> F {
    match op {
        Ufunc::Add => a.add(b),
        Ufunc::Subtract => a.subtract(b),
        Ufunc::Multiply => a.multiply(b),
        Ufunc::Divide | Ufunc::TrueDivide => a.divide(b),
        Ufunc::FloorDivide => a.floor_divide(b),
        Ufunc::Remainder => a.remainder(b),
        Ufunc::Fmod => a.fmod(b),
        Ufunc::Power | Ufunc::FloatPower => a.power(b),
        Ufunc::Maximum => a.maximum(b),
        Ufunc::Minimum => a.minimum(b),
        Ufunc::Fmax => a.fmax(b),
        Ufunc::Fmin => a.fmin(b),
        Ufunc::Arctan2 => a.arctan2(b),
        Ufunc::Hypot => a.hypot(b),
        Ufunc::Copysign => a.copysign(b),
        Ufunc::Heaviside => a.heaviside(b),
        Ufunc::Logaddexp => a.logaddexp(b),
        Ufunc::Logaddexp2 => a.logaddexp2(b),
        Ufunc::Nextafter => a.nextafter(b),
        _ => unreachable!("no float loop"),
    }
}

fn scalar_complex<T: ComplexFloat>(op: Ufunc, a: Complex<T>, b: Complex<T>) -> Complex<T> {
    match op {
        Ufunc::Add => a + b,
        Ufunc::Subtract => a - b,
        Ufunc::Multiply => a * b,
        Ufunc::Divide | Ufunc::TrueDivide => c_div(a, b),
        Ufunc::Power | Ufunc::FloatPower => {
            let (re, im) = c64_pow(
                a.re.to_f64_val(),
                a.im.to_f64_val(),
                b.re.to_f64_val(),
                b.im.to_f64_val(),
            );
            Complex::new(T::from_f64_val(re), T::from_f64_val(im))
        }
        Ufunc::Maximum => c_extreme(a, b, true, false),
        Ufunc::Minimum => c_extreme(a, b, false, false),
        Ufunc::Fmax => c_extreme(a, b, true, true),
        Ufunc::Fmin => c_extreme(a, b, false, true),
        _ => unreachable!("no complex loop"),
    }
}

/// Order of numeric types in NumPy promotion: narrower and unsigned first.
fn rank(d: DType) -> u8 {
    match d {
        DType::Bool => 0,
        DType::U8 => 1,
        DType::I8 => 2,
        DType::U16 => 3,
        DType::I16 => 4,
        DType::U32 => 5,
        DType::I32 => 6,
        DType::U64 => 7,
        DType::I64 => 8,
        DType::F16 => 9,
        DType::F32 => 10,
        DType::F64 => 11,
        DType::C64 => 12,
        DType::C128 => 13,
        crate::dtype::not_numeric!() => u8::MAX,
    }
}

pub(crate) fn is_float(d: DType) -> bool {
    d.is_float()
}

/// The float type in which NumPy computes `sqrt` and similar ufuncs.
pub(crate) fn to_float(d: DType) -> Option<DType> {
    match d {
        DType::Bool | DType::I8 | DType::U8 | DType::F16 => Some(DType::F16),
        DType::I16 | DType::U16 | DType::F32 => Some(DType::F32),
        DType::C64 => Some(DType::C64),
        DType::C128 => Some(DType::C128),
        _ => Some(DType::F64),
    }
}

pub(crate) fn common_inputs(op: Ufunc, args: &[Input]) -> Option<DType> {
    if let [Input::Array(a), rest @ ..] = args
        && rest
            .iter()
            .all(|b| matches!(b, Input::Array(b) if b.dtype() == a.dtype()))
    {
        return (rank(a.dtype()) != u8::MAX).then_some(a.dtype());
    }
    let mut typed = [DType::Bool; 4];
    let mut n_typed = 0usize;
    for a in args {
        let d = match a {
            Input::Array(arr) => arr.dtype(),
            Input::Scalar(s) => s.dtype(),
            _ => continue,
        };
        if rank(d) == u8::MAX || n_typed == typed.len() {
            return None;
        }
        typed[n_typed] = d;
        n_typed += 1;
    }
    if n_typed == 0 {
        return None;
    }
    let typed = &typed[..n_typed];
    let mut dtype = typed[0];
    let has_complex = typed.iter().any(|&d| d.is_complex());
    let has_float = typed.iter().any(|&d| is_float(d));

    if has_complex {
        let to_c = |d: DType| match d {
            DType::Bool
            | DType::I8
            | DType::U8
            | DType::I16
            | DType::U16
            | DType::F16
            | DType::F32
            | DType::C64 => DType::C64,
            _ => DType::C128,
        };
        dtype = to_c(dtype);
        for &x in &typed[1..] {
            let cx = to_c(x);
            if rank(cx) > rank(dtype) {
                dtype = cx;
            }
        }
    } else {
        for &x in &typed[1..] {
            if x == dtype {
                continue;
            }
            let both = if has_float {
                let f = |d| to_float(d).unwrap_or(DType::F32);
                if rank(f(dtype)) >= rank(f(x)) {
                    f(dtype)
                } else {
                    f(x)
                }
            } else {
                promote_types(dtype, x).ok()?
            };
            // NumPy compares int64 and uint64 without rounding them to floats.
            if op.compares() && is_float(both) && !is_float(dtype) && !is_float(x) {
                return None;
            }
            dtype = both;
        }
    }

    for a in args {
        dtype = match a {
            Input::Complex(_) if !dtype.is_complex() => {
                if matches!(dtype, DType::F16 | DType::F32) {
                    DType::C64
                } else {
                    DType::C128
                }
            }
            Input::Float(_) if !is_float(dtype) && !dtype.is_complex() => DType::F64,
            Input::Int(_) if dtype == DType::Bool => DType::I64,
            _ => continue,
        };
    }
    Some(dtype)
}

fn write_input_scalar(arg: Input, dtype: DType, slot: &mut Slot) -> Result<()> {
    match arg {
        Input::Array(_) => Err(Error::InvalidValue),
        Input::Scalar(s) => {
            let casted = s.cast_unsafe(dtype)?;
            slot_put_scalar(slot, casted);
            Ok(())
        }
        Input::Complex(z) => {
            if !dtype.is_complex() {
                return Err(Error::InvalidValue);
            }
            let s = if dtype == DType::C64 {
                Scalar::C64(Complex::new(z.re as f32, z.im as f32))
            } else {
                Scalar::C128(z)
            };
            slot_put_scalar(slot, s);
            Ok(())
        }
        Input::Float(x) => {
            if dtype.is_complex() {
                let s = if dtype == DType::C64 {
                    Scalar::C64(Complex::new(x as f32, 0.0))
                } else {
                    Scalar::C128(Complex::new(x, 0.0))
                };
                slot_put_scalar(slot, s);
                return Ok(());
            }
            with_real!(
                dtype,
                T => {
                    slot_put::<T>(slot, Cast::<T>::cast(x));
                    Ok(())
                },
                Err(Error::InvalidValue)
            )
        }
        Input::Int(x) => {
            if dtype.is_complex() {
                let s = if dtype == DType::C64 {
                    Scalar::C64(Complex::new(x as f32, 0.0))
                } else {
                    Scalar::C128(Complex::new(x as f64, 0.0))
                };
                slot_put_scalar(slot, s);
                return Ok(());
            }
            with_real!(
                dtype,
                T => {
                    let v: T = Cast::<T>::cast(x);
                    let unsigned = matches!(dtype, DType::U8 | DType::U16 | DType::U32 | DType::U64);
                    if !is_float(dtype) && (Cast::<i64>::cast(v) != x || (unsigned && x < 0)) {
                        return Err(Error::InvalidValue);
                    }
                    slot_put(slot, v);
                    Ok(())
                },
                Err(Error::InvalidValue)
            )
        }
    }
}

impl Array {
    /// Returns a copy of `self` cast to `dtype` (`numpy.astype` with `casting="unsafe"`).
    /// Returns a cheap clone if `self.dtype() == dtype`.
    pub fn astype(&self, dtype: DType) -> Result<Array> {
        if dtype == self.dtype() {
            return Ok(self.clone());
        }
        if !(dtype.is_numeric() && self.dtype().is_numeric()) {
            let cast = crate::element::cast(self, dtype)?;
            let out = Array::alloc_k_order(cast.dtype(), self.shape(), &[self])?;
            crate::kernels::shape::copy_into(&cast, &out)?;
            return Ok(out);
        }
        let out = Array::alloc_k_order(dtype, self.shape(), &[self])?;
        assign(ArrayMut::alias(&out), self)?;
        Ok(out)
    }

    /// `numpy.where(self, x, y)`: selects elements from `x` where `self` is truthy, else from `y`.
    pub fn where_select<'a>(
        &self,
        x: impl Into<Input<'a>>,
        y: impl Into<Input<'a>>,
    ) -> Result<Array> {
        where_select_impl(self, x.into(), y.into())
    }

    /// `numpy.clip(self, low, high, out=out)`: limits elements to `[low, high]`, propagating NaN.
    pub fn clip(
        &self,
        low: Option<Input<'_>>,
        high: Option<Input<'_>>,
        out: Option<ArrayMut<'_>>,
    ) -> Result<Array> {
        let out = out.map(ArrayMut::get);
        clip_impl(self, low, high, out)
    }
}

fn input_shape<'a>(inp: Input<'a>) -> &'a [usize] {
    match inp {
        Input::Array(a) => a.shape(),
        _ => &[],
    }
}

fn where_select_impl(cond: &Array, x: Input<'_>, y: Input<'_>) -> Result<Array> {
    if crate::element::is_foreign(&[x, y], None) {
        return crate::element::where_select(cond, x, y);
    }
    let dtype = match (x, y) {
        (Input::Array(_), _)
        | (_, Input::Array(_))
        | (Input::Scalar(_), _)
        | (_, Input::Scalar(_)) => common_inputs(Ufunc::Add, &[x, y]).ok_or(Error::InvalidValue)?,
        (Input::Complex(_), _) | (_, Input::Complex(_)) => DType::C128,
        (Input::Float(_), _) | (_, Input::Float(_)) => DType::F64,
        (Input::Int(_), Input::Int(_)) => INTP,
    };

    let shape = broadcast_many(&[cond.shape(), input_shape(x), input_shape(y)])?;
    let mut k_inputs: Vec<&Array> = vec![cond];
    if let Input::Array(a) = x {
        k_inputs.push(a);
    }
    if let Input::Array(b) = y {
        k_inputs.push(b);
    }
    let out = Array::alloc_k_order(dtype, &shape, &k_inputs)?;
    if out.is_empty() {
        return Ok(out);
    }

    let cond_bool = if cond.dtype() == DType::Bool {
        cond.clone()
    } else {
        cond.astype(DType::Bool)?
    };
    let x_arr = materialize_input(x, dtype)?;
    let y_arr = materialize_input(y, dtype)?;

    macro_rules! go {
        ($t:ty) => {
            cond_bool.map_ternary_into::<RawBool, $t, $t, $t>(
                &x_arr,
                &y_arr,
                ArrayMut::alias(&out),
                |c, a, b| {
                    if bool::from(c) { a } else { b }
                },
            )
        };
    }
    match dtype {
        DType::Bool => go!(RawBool)?,
        DType::I8 => go!(i8)?,
        DType::U8 => go!(u8)?,
        DType::I16 => go!(i16)?,
        DType::U16 => go!(u16)?,
        DType::I32 => go!(i32)?,
        DType::U32 => go!(u32)?,
        DType::I64 => go!(i64)?,
        DType::U64 => go!(u64)?,
        DType::F16 => go!(f16)?,
        DType::F32 => go!(f32)?,
        DType::F64 => go!(f64)?,
        DType::C64 => go!(Complex<f32>)?,
        DType::C128 => go!(Complex<f64>)?,
        d @ crate::dtype::not_numeric!() => {
            return Err(Error::NotYet {
                op: "where",
                dtype: d,
            });
        }
    }
    Ok(out)
}

fn clip_impl(
    a: &Array,
    low: Option<Input<'_>>,
    high: Option<Input<'_>>,
    out: Option<&Array>,
) -> Result<Array> {
    if let Some(o) = out.filter(|o| !o.dtype().is_native()) {
        let native = o.to_native()?;
        clip_impl(a, low, high, Some(&native))?;
        assign(ArrayMut::alias(o), &native)?;
        return Ok(o.clone());
    }
    // Times have no clipping loop of their own: the bounds are `maximum` and `minimum`.
    let bounds = [low, high].map(crate::element::dtype_of);
    if a.dtype().is_time() || bounds.contains(&Some(DType::F128)) || a.dtype() == DType::F128 {
        if let (Some(lo), Some(hi)) = (low, high) {
            let raised = clip_impl(a, Some(lo), None, None)?;
            return clip_impl(&raised, None, Some(hi), out);
        }
    } else {
        crate::element::numbers_only("clip", [Some(a.dtype()), out.map(Array::dtype)])?;
        crate::element::numbers_only("clip", bounds)?;
    }
    match (low, high) {
        (None, None) => {
            let res = a.try_copy_with(crate::layout::CopyOrder::K)?;
            if let Some(o) = out {
                if o.shape() != res.shape() {
                    return Err(Error::ShapeMismatch);
                }
                if !o.is_writeable() {
                    return Err(Error::ReadOnly);
                }
                if !can_cast(res.dtype(), o.dtype(), Casting::SameKind) {
                    return Err(Error::CastError {
                        from: res.dtype(),
                        to: o.dtype(),
                    });
                }
                assign(ArrayMut::alias(o), &res)?;
                return Ok(o.clone());
            }
            Ok(res)
        }
        (Some(lo), None) => {
            let done = call_inputs(
                Ufunc::Maximum,
                &[Input::Array(a), lo],
                out.map(ArrayMut::alias),
                None,
                Casting::SameKind,
            )?;
            Ok(done.array)
        }
        (None, Some(hi)) => {
            let done = call_inputs(
                Ufunc::Minimum,
                &[Input::Array(a), hi],
                out.map(ArrayMut::alias),
                None,
                Casting::SameKind,
            )?;
            Ok(done.array)
        }
        (Some(lo), Some(hi)) => {
            let args = [Input::Array(a), lo, hi];
            let dtype = common_inputs(Ufunc::Maximum, &args).ok_or(Error::InvalidValue)?;
            if dtype == DType::F16 {
                let raised = clip_impl(a, Some(lo), None, None)?;
                return clip_impl(&raised, None, Some(hi), out);
            }
            let shape = broadcast_many(&[a.shape(), input_shape(lo), input_shape(hi)])?;
            if let Some(o) = out {
                if o.shape() != &*shape {
                    return Err(Error::ShapeMismatch);
                }
                if !o.is_writeable() {
                    return Err(Error::ReadOnly);
                }
                if o.has_internal_overlap() || !can_cast(dtype, o.dtype(), Casting::SameKind) {
                    return Err(Error::InvalidValue);
                }
            }
            let mut k_inputs: Vec<&Array> = vec![a];
            if let Input::Array(x) = lo {
                k_inputs.push(x);
            }
            if let Input::Array(x) = hi {
                k_inputs.push(x);
            }
            let target = if let Some(o) = out
                && o.dtype() == dtype
            {
                o.clone()
            } else {
                Array::alloc_k_order(dtype, &shape, &k_inputs)?
            };
            if !target.is_empty() {
                let a_arr = materialize_input(Input::Array(a), dtype)?;
                let lo_arr = materialize_input(lo, dtype)?;
                let hi_arr = materialize_input(hi, dtype)?;
                macro_rules! go_real {
                    ($t:ty) => {
                        if let (None, Some(src), Some(&[l]), Some(&[h])) = (
                            out,
                            a_arr.as_slice::<$t>(),
                            lo_arr.as_slice::<$t>(),
                            hi_arr.as_slice::<$t>(),
                        ) && target.is_c_contiguous()
                            && src.len() == target.len()
                        {
                            // Scalar limits on contiguous data: one vectorized pass.
                            let flat = target.reshape(&[target.len()]).expect("contiguous");
                            flat.update_rows::<$t>(0, |_, d| {
                                crate::kernels::extreme::clip(src, d, l, h)
                            })
                        } else {
                            a_arr.map_ternary_into::<$t, $t, $t, $t>(
                                &lo_arr,
                                &hi_arr,
                                ArrayMut::alias(&target),
                                Element::clip,
                            )
                        }
                    };
                }
                match dtype {
                    DType::Bool => go_real!(RawBool)?,
                    DType::I8 => go_real!(i8)?,
                    DType::U8 => go_real!(u8)?,
                    DType::I16 => go_real!(i16)?,
                    DType::U16 => go_real!(u16)?,
                    DType::I32 => go_real!(i32)?,
                    DType::U32 => go_real!(u32)?,
                    DType::I64 => go_real!(i64)?,
                    DType::U64 => go_real!(u64)?,
                    DType::F16 => {
                        let w = |x: &Array| x.astype(DType::F32);
                        let r = w(&a_arr)?.map_ternary::<f32, f32, f32, f32>(
                            &w(&lo_arr)?,
                            &w(&hi_arr)?,
                            Element::clip,
                        )?;
                        assign(ArrayMut::alias(&target), &r)?;
                    }
                    DType::F32 => go_real!(f32)?,
                    DType::F64 => go_real!(f64)?,
                    DType::C64 => a_arr
                        .map_ternary_into::<Complex<f32>, Complex<f32>, Complex<f32>, Complex<f32>>(
                            &lo_arr,
                            &hi_arr,
                            ArrayMut::alias(&target),
                            |x, l, h| c_extreme(c_extreme(x, l, true, false), h, false, false),
                        )?,
                    DType::C128 => a_arr
                        .map_ternary_into::<Complex<f64>, Complex<f64>, Complex<f64>, Complex<f64>>(
                            &lo_arr,
                            &hi_arr,
                            ArrayMut::alias(&target),
                            |x, l, h| c_extreme(c_extreme(x, l, true, false), h, false, false),
                        )?,
                    d @ crate::dtype::not_numeric!() => {
                        return Err(Error::NotYet {
                            op: "clip",
                            dtype: d,
                        });
                    }
                }
            }
            if let Some(o) = out
                && o.dtype() != dtype
            {
                assign(ArrayMut::alias(o), &target)?;
                return Ok(o.clone());
            }
            Ok(target)
        }
    }
}

fn materialize_input(inp: Input<'_>, dtype: DType) -> Result<Array> {
    match inp {
        Input::Array(a) => a.astype(dtype),
        Input::Int(i) if dtype == DType::F128 => Array::from_scalar(Scalar::I64(i))?.astype(dtype),
        number if matches!(dtype, DType::F16 | DType::F128) => {
            materialize_input(number, DType::F64)?.astype(dtype)
        }
        other => {
            let mut slot = [0u64; 2];
            write_input_scalar(other, dtype, &mut slot)?;
            let s = slot_get(&slot, dtype)?;
            Array::from_scalar(s)
        }
    }
}

/// Copies `src` into `dst` of the same shape, casting each element (`casting="unsafe"`).
pub fn assign(dst: ArrayMut<'_>, src: &Array) -> Result<()> {
    let dst = dst.get();
    if dst.shape() != src.shape() {
        return Err(Error::ShapeMismatch);
    }
    if !dst.is_writeable() {
        return Err(Error::ReadOnly);
    }
    if dst.has_internal_overlap() {
        return Err(Error::InvalidValue);
    }
    if dst.is_empty() {
        return Ok(());
    }
    if !(dst.dtype().is_numeric() && src.dtype().is_numeric()) {
        // NumPy has no loops that write numbers or text into an `out=` of records.
        let void = |d: DType| matches!(d, DType::Opaque { .. });
        if (dst.dtype().fields().is_some() && src.dtype().fields().is_none())
            || (void(dst.dtype()) && !void(src.dtype()))
        {
            return Err(Error::CastError {
                from: src.dtype(),
                to: dst.dtype(),
            });
        }
        let cast = crate::element::cast(src, dst.dtype())?;
        return crate::kernels::shape::copy_into(&cast, dst);
    }
    let src_detached = if dst.may_overlap(src) && !dst.same_layout(src) {
        std::borrow::Cow::Owned(src.try_copy(Order::C)?)
    } else {
        std::borrow::Cow::Borrowed(src)
    };
    let s_ref = src_detached.as_ref();
    let check = watched_cast(s_ref.dtype(), dst.dtype());
    // Only a complex target takes the imaginary part along.
    let both = dst.dtype().is_complex();
    macro_rules! map {
        ($i:ty, $o:ty, $f:expr) => {
            cast_map::<$i, $o>(s_ref, dst, check, both, $f)
        };
    }

    // float16 goes through f32 (exact) or straight from f64, never rounding twice.
    match (s_ref.dtype(), dst.dtype()) {
        (DType::F16, DType::F16) => return map!(f16, f16, |x| x),
        (DType::F16, DType::C64) => {
            return map!(f16, Complex<f32>, |x| Complex::new(x.to_f32(), 0.0));
        }
        (DType::F16, DType::C128) => {
            return map!(f16, Complex<f64>, |x| Complex::new(x.to_f64(), 0.0));
        }
        (DType::F16, d) => {
            return with_real!(d, O => map!(f16, O, |x| {
                Cast::<O>::cast(x.to_f32())
            }), Err(Error::InvalidValue));
        }
        (DType::C64, DType::F16) => {
            return map!(Complex<f32>, f16, |z| f16::from_f32(z.re));
        }
        (DType::C128, DType::F16) => {
            return map!(Complex<f64>, f16, |z| f16::from_f64(z.re));
        }
        (s, DType::F16) => {
            return with_real!(s, I => map!(I, f16, |x| {
                f16::from_f64(Cast::<f64>::cast(x))
            }), Err(Error::InvalidValue));
        }
        _ => {}
    }

    if !dst.dtype().is_complex() && !s_ref.dtype().is_complex() {
        return with_real!(dst.dtype(), O => with_real!(s_ref.dtype(), I => {
            map!(I, O, |x: I| -> O { Cast::<O>::cast(x) })
        }, Err(Error::InvalidValue)), Err(Error::InvalidValue));
    }

    // Complex source or destination: use `map_unary_into` safely.
    macro_rules! c_cast_to_real {
        ($src_c:ty, $dst_t:ty) => {
            map!($src_c, $dst_t, |z| Cast::<$dst_t>::cast(z.re))
        };
    }
    macro_rules! real_cast_to_c {
        ($src_t:ty, $dst_f:ty) => {
            map!($src_t, Complex<$dst_f>, |x| {
                Complex::new(Cast::<$dst_f>::cast(x), 0.0 as $dst_f)
            })
        };
    }

    match (s_ref.dtype(), dst.dtype()) {
        (DType::C64, DType::C64) => map!(Complex<f32>, Complex<f32>, |z| z),
        (DType::C128, DType::C128) => {
            map!(Complex<f64>, Complex<f64>, |z| z)
        }
        (DType::C64, DType::C128) => map!(Complex<f32>, Complex<f64>, |z| {
            Complex::new(f64::from(z.re), f64::from(z.im))
        }),
        (DType::C128, DType::C64) => map!(Complex<f64>, Complex<f32>, |z| {
            Complex::new(z.re as f32, z.im as f32)
        }),
        (DType::C64, DType::Bool) => map!(Complex<f32>, RawBool, |z| {
            RawBool::from(z.re != 0.0 || z.im != 0.0)
        }),
        (DType::C128, DType::Bool) => map!(Complex<f64>, RawBool, |z| {
            RawBool::from(z.re != 0.0 || z.im != 0.0)
        }),
        (DType::C64, d) => {
            with_real!(d, O => c_cast_to_real!(Complex<f32>, O), Err(Error::InvalidValue))
        }
        (DType::C128, d) => {
            with_real!(d, O => c_cast_to_real!(Complex<f64>, O), Err(Error::InvalidValue))
        }
        (s, DType::C64) => with_real!(s, I => real_cast_to_c!(I, f32), Err(Error::InvalidValue)),
        (s, DType::C128) => with_real!(s, I => real_cast_to_c!(I, f64), Err(Error::InvalidValue)),
        _ => Err(Error::InvalidValue),
    }
}

/// What [`cast_flags`](crate::cast_flags) looks at in a value: its real and imaginary parts.
trait Parts: Item {
    fn parts(self) -> (f64, f64);
}

macro_rules! real_parts {
    ($($t:ty),*) => {$(impl Parts for $t {
        #[inline(always)]
        fn parts(self) -> (f64, f64) {
            (Cast::<f64>::cast(self), 0.0)
        }
    })*};
}
real_parts!(RawBool, i8, u8, i16, u16, i32, u32, i64, u64, f32, f64);

impl Parts for f16 {
    #[inline(always)]
    fn parts(self) -> (f64, f64) {
        (self.to_f64(), 0.0)
    }
}

impl Parts for Complex<f32> {
    #[inline(always)]
    fn parts(self) -> (f64, f64) {
        (f64::from(self.re), f64::from(self.im))
    }
}

impl Parts for Complex<f64> {
    #[inline(always)]
    fn parts(self) -> (f64, f64) {
        (self.re, self.im)
    }
}

/// Whether [`assign`] can lose something from `from` to `to`: only floats and `float16` can.
const fn may_narrow(from: DType, to: DType) -> bool {
    matches!(
        from,
        DType::F16 | DType::F32 | DType::F64 | DType::C64 | DType::C128
    ) || matches!(to, DType::F16)
}

/// The loop of [`assign`]: `src.map_unary_into(dst, f)`, and if the cast is watched, the values
/// that do not fit are found in the same pass and reported.
fn cast_map<I: Parts, O: Parts>(
    src: &Array,
    dst: &Array,
    check: Option<(Narrowing, &str)>,
    both: bool,
    f: impl Fn(I) -> O + Sync,
) -> Result<()> {
    // Constant for each pair, so that the second loop is compiled only where something can be lost.
    let check = if const { may_narrow(I::DTYPE, O::DTYPE) } {
        check
    } else {
        None
    };
    let Some((narrowing, name)) = check else {
        return src.map_unary_into(ArrayMut::alias(dst), f);
    };
    // A float result that is finite and normal lost nothing, which spares the look at the values.
    let tiny = match narrowing {
        Narrowing::ToFloat { tiny, .. } => tiny,
        _ => f64::INFINITY,
    };
    let quiet = move |y: O| {
        let normal = |y: f64| (y.abs() > tiny) & (y.abs() < f64::INFINITY);
        let (re, im) = y.parts();
        normal(re) & (!both | normal(im))
    };
    let flags = src.map_unary_into_flagged(dst, f, quiet, |x: I| {
        let (re, im) = x.parts();
        narrowing.flags(re) | if both { narrowing.flags(im) } else { 0 }
    })?;
    report(FpFlags::from_bits(flags), name)
}

/// Whether `a` and `b` reference the exact same elements in the exact same order.
pub(crate) fn same(a: &Array, b: &Array) -> bool {
    a.same_layout(b)
}

/// Whether `a` and `b` share underlying storage.
pub(crate) fn shares(a: &Array, b: &Array) -> bool {
    a.shares_storage(b)
}

/// Allocates a new array of `dtype` and `shape`, laid out in NumPy's `"K"` order from `strides`.
pub(crate) fn alloc_k_order(dtype: DType, shape: &[usize], strides: &[&[isize]]) -> Result<Array> {
    let ndim = shape.len();
    if ndim <= 1 || shape.contains(&0) {
        return Array::zeros(dtype, shape, Order::C);
    }
    let order = axis_order(ndim, strides)?;
    let mut laid = Dims::filled(ndim, 0)?;
    let mut back = Dims::filled(ndim, 0)?;
    for (i, &a) in order.iter().enumerate() {
        laid[i] = shape[a];
        back[a] = i;
    }
    Array::zeros(dtype, &laid, Order::C)?.permute(&back)
}

/// `op(*args)`, into `out` if given, as NumPy's ufunc call.
pub fn call(op: Ufunc, args: &[Arg], out: Option<ArrayMut<'_>>) -> Result<Done> {
    let out = out.map(ArrayMut::get);
    call_with(op, args, out.map(ArrayMut::alias), None, Casting::SameKind)
}

/// `op(*args)`, into optional `out`, masked by optional boolean `where_mask`, with `casting`.
pub fn call_with(
    op: Ufunc,
    args: &[Arg],
    out: Option<ArrayMut<'_>>,
    where_mask: Option<&Array>,
    casting: Casting,
) -> Result<Done> {
    let out = out.map(ArrayMut::get);
    let inputs: Vec<Input<'_>> = args.iter().map(Input::from).collect();
    call_inputs(op, &inputs, out.map(ArrayMut::alias), where_mask, casting)
}

/// `run` on a native copy of `out`, written back to `out` in its byte order.
pub(crate) fn through_native(
    out: &Array,
    run: impl FnOnce(&Array) -> Result<Array>,
) -> Result<Array> {
    if !out.is_writeable() {
        return Err(Error::ReadOnly);
    }
    let native = out.to_native()?;
    run(&native)?;
    assign(ArrayMut::alias(out), &native)?;
    Ok(out.clone())
}

/// [`call_inputs`] with operands or an `out=` in the other byte order: converted, and the result
/// written back in the order of `out`.
fn call_converted(
    op: Ufunc,
    args: &[Input],
    out: Option<&Array>,
    where_mask: Option<&Array>,
    casting: Casting,
) -> Result<Done> {
    let held = args
        .iter()
        .map(|a| match a {
            Input::Array(a) if !can_cast(a.dtype(), a.dtype().native(), casting) => {
                Err(Error::CastError {
                    from: a.dtype(),
                    to: a.dtype().native(),
                })
            }
            Input::Array(a) => a.to_native().map(Some),
            _ => Ok(None),
        })
        .collect::<Result<Vec<_>>>()?;
    let args: Vec<Input<'_>> = args
        .iter()
        .zip(&held)
        .map(|(a, h)| h.as_ref().map_or(*a, Input::Array))
        .collect();
    let Some(out) = out.filter(|o| !o.dtype().is_native()) else {
        return call_inputs(op, &args, out.map(ArrayMut::alias), where_mask, casting);
    };
    // A copy of `out`, so that what `where_mask` leaves alone stays.
    let into = out.to_native()?;
    let mut done = call_inputs(op, &args, Some(ArrayMut::alias(&into)), where_mask, casting)?;
    assign(ArrayMut::alias(out), &into)?;
    done.array = out.clone();
    Ok(done)
}

/// Like [`call_with`], accepting extended [`Input`] operands (`Scalar`, `Complex`, `Array`, etc.).
pub fn call_inputs(
    op: Ufunc,
    args: &[Input],
    out: Option<ArrayMut<'_>>,
    where_mask: Option<&Array>,
    casting: Casting,
) -> Result<Done> {
    let out = out.map(ArrayMut::get);
    if args.len() != op.inputs() {
        return Err(Error::InvalidValue);
    }
    let swapped = |d: DType| !d.is_native();
    if out.is_some_and(|o| swapped(o.dtype()))
        || args
            .iter()
            .any(|a| matches!(a, Input::Array(a) if swapped(a.dtype())))
    {
        return call_converted(op, args, out, where_mask, casting);
    }
    let Some((run, result)) = op.types_inputs(args) else {
        if crate::element::is_foreign(args, None) {
            return crate::element::ufunc(op, args, None, out, where_mask, casting);
        }
        crate::element::numbers_only("out=", [out.map(Array::dtype)])?;
        return compare_signed_unsigned(op, args, out, where_mask, casting);
    };
    if run == DType::F16 {
        return f16_via_f32(op, args, out, where_mask, casting, result);
    }
    let (f, _) = op.find(run).ok_or(Error::InvalidValue)?;
    // Arrays of one shape into a new one, the most usual call, have nothing to broadcast.
    if out.is_none()
        && where_mask.is_none()
        && let Some(arrays) = alike(args)
    {
        let arrays = &arrays[..args.len()];
        let track_fp = op.reports() && fp_tracking_enabled();
        let (array, ok, fp_bits) = crate::kernels::ufunc_loops::run_loop_fresh(
            f,
            run,
            result,
            &[
                Operand::Array(arrays[0]),
                Operand::Array(arrays[args.len() - 1]),
            ][..args.len()],
            arrays[0].shape(),
            arrays,
            track_fp,
        )?;
        if fp_bits != 0 {
            report(FpFlags::from_bits(fp_bits), op.label())?;
        }
        return Ok(Done { array, failed: !ok });
    }
    crate::element::numbers_only("out=", [out.map(Array::dtype)])?;

    if let Some(m) = where_mask
        && m.dtype() != DType::Bool
        && !can_cast(m.dtype(), DType::Bool, casting)
    {
        return Err(Error::CastError {
            from: m.dtype(),
            to: DType::Bool,
        });
    }

    let mut scalars: [Slot; 2] = [[0u64; 2]; 2];
    let mut arg_shapes: [&[usize]; 2] = [&[], &[]];

    for i in 0..args.len() {
        match args[i] {
            Input::Array(a) => arg_shapes[i] = a.shape(),
            other => write_input_scalar(other, run, &mut scalars[i])?,
        }
    }

    let last = args.len() - 1;
    let mask_shape = where_mask.map_or(&[][..], Array::shape);
    let bcast_dims = if where_mask.is_some() {
        broadcast_many(&[arg_shapes[0], arg_shapes[last], mask_shape])?
    } else {
        broadcast_many(&[arg_shapes[0], arg_shapes[last]])?
    };
    let shape = &*bcast_dims;

    let mask_owned = if let Some(m) = where_mask {
        let mb = m.broadcast_to(shape)?;
        let mb_bool = if mb.dtype() == DType::Bool {
            mb
        } else {
            mb.astype(DType::Bool)?
        };
        if let Some(o) = out
            && o.may_overlap(&mb_bool)
        {
            Some(mb_bool.try_copy(Order::C)?)
        } else {
            Some(mb_bool)
        }
    } else {
        None
    };

    if let Some(o) = out {
        if o.shape() != shape {
            // NumPy repeats the result along the axes that only `out` has.
            if broadcast_many(&[shape, o.shape()])?[..] != *o.shape() {
                return Err(Error::ShapeMismatch);
            }
            let done = call_inputs(op, args, None, where_mask, casting)?;
            if !can_cast(result, o.dtype(), casting) {
                return Err(Error::InvalidValue);
            }
            reporting_casts(op.text(), || {
                store_masked(o, &done.array, mask_owned.as_ref())
            })?;
            return Ok(Done {
                array: o.clone(),
                failed: done.failed,
            });
        }
        if !o.is_writeable() {
            return Err(Error::ReadOnly);
        }
        if o.has_internal_overlap() || !can_cast(result, o.dtype(), casting) {
            return Err(Error::InvalidValue);
        }
        let direct = o.dtype() == result
            && args.iter().all(|a| match a {
                Input::Array(x) => !o.may_overlap(x) || (x.dtype() == run && o.same_layout(x)),
                _ => true,
            });
        if !direct {
            let done = call_inputs(op, args, None, where_mask, casting)?;
            reporting_casts(op.text(), || match &mask_owned {
                Some(m) => assign_masked(o, &done.array, m),
                None => assign(ArrayMut::alias(o), &done.array),
            })?;
            return Ok(Done {
                array: o.clone(),
                failed: done.failed,
            });
        }
    }

    let mut k_inputs: Vec<&Array> = Vec::with_capacity(3);
    for a in args {
        if let Input::Array(arr) = a {
            k_inputs.push(arr);
        }
    }
    if let Some(m) = where_mask {
        k_inputs.push(m);
    }
    let ops: [Operand<'_>; 2] = std::array::from_fn(|i| match args.get(i) {
        Some(Input::Array(a)) => Operand::Array(a),
        _ => Operand::Slot(&scalars[i]),
    });
    let track_fp = op.reports() && fp_tracking_enabled();
    let (target, ok, fp_bits) = match (out, &mask_owned) {
        // A new result that the loop writes in full: its memory need not be cleared first.
        (None, None) => crate::kernels::ufunc_loops::run_loop_fresh(
            f,
            run,
            result,
            &ops[..args.len()],
            shape,
            &k_inputs,
            track_fp,
        )?,
        _ => {
            let target = match out {
                Some(o) => o.clone(),
                None => Array::alloc_k_order(result, shape, &k_inputs)?,
            };
            let (ok, fp_bits) = run_loop(
                f,
                run,
                result,
                &ops[..args.len()],
                &target,
                mask_owned.as_ref(),
                track_fp,
            )?;
            (target, ok, fp_bits)
        }
    };

    if fp_bits != 0 {
        report(
            FpFlags::from_bits(fp_bits),
            op.name().to_str().unwrap_or("ufunc"),
        )?;
    }

    Ok(Done {
        array: target,
        failed: !ok,
    })
}

/// The one or two `args` of a ufunc, if they are arrays of the same shape. One counts twice.
fn alike<'a>(args: &[Input<'a>]) -> Option<[&'a Array; 2]> {
    match *args {
        [Input::Array(a)] => Some([a, a]),
        [Input::Array(a), Input::Array(b)] if a.shape() == b.shape() => Some([a, b]),
        _ => None,
    }
}

/// Compares int64 with uint64 exactly, as NumPy's own loop for the two does: a negative number is
/// less than every uint64, all others are compared as uint64.
fn compare_signed_unsigned(
    op: Ufunc,
    args: &[Input],
    out: Option<&Array>,
    where_mask: Option<&Array>,
    casting: Casting,
) -> Result<Done> {
    let dtype = |x: &Input| match x {
        Input::Array(a) => Some(a.dtype()),
        Input::Scalar(s) => Some(s.dtype()),
        _ => None,
    };
    let kinds: Vec<_> = args.iter().map(dtype).collect();
    let signed = match kinds[..] {
        [Some(x), Some(DType::U64)] if x.is_signed() && op.compares() => 0,
        [Some(DType::U64), Some(x)] if x.is_signed() && op.compares() => 1,
        _ => return Err(Error::InvalidValue),
    };
    let x = materialize_input(args[signed], DType::I64)?;
    let y = materialize_input(args[1 - signed], DType::U64)?;
    let negative = call(Ufunc::Less, &[Arg::Array(&x), Arg::Int(0)], None)?.array;
    let x = x.astype(DType::U64)?;
    let pair = if signed == 0 { [&x, &y] } else { [&y, &x] };
    let same_sign = call(op, &pair.map(Arg::Array), None)?.array;
    let of_negative = match op {
        Ufunc::Less | Ufunc::LessEqual => signed == 0,
        Ufunc::Greater | Ufunc::GreaterEqual => signed == 1,
        _ => op == Ufunc::NotEqual,
    };
    let exact = negative.where_select(of_negative, &same_sign)?;
    call_inputs(
        Ufunc::LogicalOr,
        &[Input::Array(&exact), Input::Scalar(Scalar::Bool(false))],
        out.map(ArrayMut::alias),
        where_mask,
        casting,
    )
}

/// Writes `src` to `dst` where `mask` is true (everywhere without one), repeating both along the
/// axes that only `dst` has.
fn store_masked(dst: &Array, src: &Array, mask: Option<&Array>) -> Result<()> {
    let src = src.broadcast_to(dst.shape())?;
    let Some(mask) = mask else {
        return assign(ArrayMut::alias(dst), &src);
    };
    if !dst.is_writeable() {
        return Err(Error::ReadOnly);
    }
    assign_masked(dst, &src, &mask.broadcast_to(dst.shape())?)
}

fn assign_masked(dst: &Array, src: &Array, mask: &Array) -> Result<()> {
    let casted = if src.dtype() == dst.dtype() {
        src.clone()
    } else {
        masked_cast(src, mask, dst.dtype(), || src.astype(dst.dtype()))?
    };
    macro_rules! go {
        ($t:ty) => {
            dst.map_ternary_into::<$t, $t, RawBool, $t>(
                &casted,
                mask,
                ArrayMut::alias(dst),
                |old, new, m| {
                    if bool::from(m) { new } else { old }
                },
            )
        };
    }
    match dst.dtype() {
        DType::Bool => go!(RawBool),
        DType::I8 => go!(i8),
        DType::U8 => go!(u8),
        DType::I16 => go!(i16),
        DType::U16 => go!(u16),
        DType::I32 => go!(i32),
        DType::U32 => go!(u32),
        DType::I64 => go!(i64),
        DType::U64 => go!(u64),
        DType::F16 => go!(f16),
        DType::F32 => go!(f32),
        DType::F64 => go!(f64),
        DType::C64 => go!(Complex<f32>),
        DType::C128 => go!(Complex<f64>),
        d @ crate::dtype::not_numeric!() => Err(Error::NotYet {
            op: "where=",
            dtype: d,
        }),
    }
}

/// Rounds a float32 result to float16 with the flags NumPy's conversion raises: overflow to
/// infinity, and underflow when a nonzero value loses bits below the normal range.
pub(crate) fn narrow_f16(x: f32) -> (f16, u8) {
    let h = f16::from_f32(x);
    let flags = if x.is_finite() && !h.is_finite() {
        FpFlags::OVER.bits()
    } else if x != 0.0 && x.abs() < 6.103_515_6e-5 && h.to_f32() != x {
        FpFlags::UNDER.bits()
    } else {
        0
    };
    (h, flags)
}

/// `r` rounded to float16 if it is float32, reporting overflow and underflow as `name`.
pub(crate) fn narrow_report(r: Array, name: &str) -> Result<Array> {
    if r.dtype() != DType::F32 {
        return Ok(r);
    }
    if fp_tracking_enabled() {
        let mut flags = 0u8;
        r.for_each_strided::<f32>(|x| flags |= narrow_f16(x).1)?;
        if flags != 0 {
            report(FpFlags::from_bits(flags), name)?;
        }
    }
    r.map_unary::<f32, f16>(|x| narrow_f16(x).0)
}

/// Writes a float16 result into `out` if given.
fn into_out(r: Array, out: Option<&Array>) -> Result<Array> {
    let Some(o) = out else {
        return Ok(r);
    };
    check_single_out(o, r.shape(), r.dtype())?;
    assign(ArrayMut::alias(o), &r)?;
    Ok(o.clone())
}

/// NumPy's float16 loops: inputs widen to float32 (weak scalars round to float16 first), the
/// float32 loop runs, and a float result rounds back to float16.
fn f16_via_f32(
    op: Ufunc,
    args: &[Input],
    out: Option<&Array>,
    where_mask: Option<&Array>,
    casting: Casting,
    result: DType,
) -> Result<Done> {
    let wide = args
        .iter()
        .map(|a| match a {
            Input::Array(x) => x.astype(DType::F32).map(Some),
            _ => Ok(None),
        })
        .collect::<Result<Vec<_>>>()?;
    let narrow = |s: Scalar| s.cast_unsafe(DType::F16).map(|h| h.cast_unsafe(DType::F32));
    let mut inputs = Vec::with_capacity(args.len());
    for (a, w) in args.iter().zip(&wide) {
        inputs.push(match (a, w) {
            (_, Some(w)) => Input::Array(w),
            (Input::Scalar(s), _) => Input::Scalar(narrow(*s)??),
            (Input::Float(x), _) => Input::Scalar(narrow(Scalar::F64(*x))??),
            (Input::Int(i), _) => Input::Scalar(narrow(Scalar::I64(*i))??),
            (other, _) => *other,
        });
    }
    let name = op.text();
    let mut done = if matches!(op, Ufunc::Nextafter | Ufunc::Spacing) {
        // These step in float16 units, so they cannot run in float32.
        let mut x = materialize_input(args[0], DType::F16)?;
        if let Some(m) = where_mask {
            // Zeros, which report nothing, stand where the mask is false.
            let shape = crate::layout::broadcast_many(&[x.shape(), m.shape()])?;
            let picked = Array::zeros(DType::F16, &shape, Order::C)?;
            let (from, m) = (x.broadcast_to(&shape)?, m.broadcast_to(&shape)?);
            assign_masked(&picked, &from, &m.astype(DType::Bool)?)?;
            x = picked;
        }
        let flags = std::sync::atomic::AtomicU8::new(0);
        let flag = |f: FpFlags| {
            flags.fetch_or(f.bits(), std::sync::atomic::Ordering::Relaxed);
        };
        let r = if op == Ufunc::Spacing {
            x.map_unary::<f16, f32>(|x| {
                let r = x.spacing();
                if x.is_finite() && !r.is_finite() {
                    flag(FpFlags::OVER);
                }
                r.to_f32()
            })?
        } else {
            let y = materialize_input(args[1], DType::F16)?;
            x.map_binary::<f16, f16, f32>(&y, |x, y| {
                let r = x.next_after(y);
                if x.is_finite() && !r.is_finite() && !r.is_nan() {
                    flag(FpFlags::OVER);
                }
                r.to_f32()
            })?
        };
        report(FpFlags::from_bits(flags.into_inner()), name)?;
        Done {
            array: r,
            failed: false,
        }
    } else {
        call_inputs(op, &inputs, None, where_mask, casting)?
    };
    if result == DType::F16 {
        done.array = narrow_report(done.array, name)?;
    }
    let Some(o) = out else {
        return Ok(done);
    };
    // As the other loops: the inputs broadcast to the shape of `out`, never `out` to theirs.
    let Ok(fit) = done.array.broadcast_to(o.shape()) else {
        return Err(Error::ShapeMismatch);
    };
    if !o.is_writeable() {
        return Err(Error::ReadOnly);
    }
    if o.has_internal_overlap() || !can_cast(result, o.dtype(), casting) {
        return Err(Error::InvalidValue);
    }
    reporting_casts(name, || match where_mask {
        Some(m) => assign_masked(o, &fit, &m.broadcast_to(o.shape())?.astype(DType::Bool)?),
        None => assign(ArrayMut::alias(o), &fit),
    })?;
    Ok(Done {
        array: o.clone(),
        failed: done.failed,
    })
}

fn check_single_out(out: &Array, shape: &[usize], result_dtype: DType) -> Result<()> {
    if out.shape() != shape {
        return Err(Error::ShapeMismatch);
    }
    if !out.is_writeable() {
        return Err(Error::ReadOnly);
    }
    if out.has_internal_overlap() || !can_cast(result_dtype, out.dtype(), Casting::SameKind) {
        return Err(Error::InvalidValue);
    }
    Ok(())
}

/// `numpy.ldexp(x1, x2)`: `x1 * 2**x2`, into `out` if given.
pub fn ldexp(args: &[Arg], out: Option<ArrayMut<'_>>) -> Result<Array> {
    let out = out.map(ArrayMut::get);
    if args.len() != 2 {
        return Err(Error::InvalidValue);
    }
    if let [Arg::Array(x), n] = *args
        && x.dtype() == DType::F128
        && out.is_none()
    {
        return crate::float128::ldexp(x, &materialize_input(n.into(), DType::I64)?);
    }
    for a in args {
        if let Arg::Array(x) = a {
            x.dtype().number("ldexp")?;
        }
    }
    crate::element::numbers_only("out=", [out.map(Array::dtype)])?;
    let float_dtype = match args[0] {
        Arg::Array(a) => {
            let d = a.dtype();
            if d.is_complex() {
                return Err(Error::InvalidValue);
            }
            if is_float(d) {
                d
            } else {
                to_float(d).ok_or(Error::InvalidValue)?
            }
        }
        Arg::Int(_) | Arg::Float(_) => match args[1] {
            Arg::Array(_) => DType::F64,
            _ => return Err(Error::InvalidValue),
        },
    };
    let exp_dtype = match args[1] {
        Arg::Array(b) => {
            let d = b.dtype();
            // No signed integer holds every uint64.
            if d.is_complex() || !d.is_numeric() || is_float(d) || d == DType::U64 {
                return Err(Error::InvalidValue);
            }
            d
        }
        Arg::Int(v) => {
            if i32::try_from(v).is_err() {
                return Err(Error::InvalidValue);
            }
            DType::I32
        }
        Arg::Float(_) => return Err(Error::InvalidValue),
    };
    if let (DType::F16, Arg::Array(a)) = (float_dtype, args[0]) {
        let wide = crate::half::widen(a)?;
        let r = narrow_report(ldexp(&[Arg::Array(&wide), args[1]], None)?, "ldexp")?;
        return into_out(r, out);
    }

    let mut sa_raw = [0isize; MAX_NDIM];
    let mut sb_raw = [0isize; MAX_NDIM];
    let (a_shape, a_ndim) = match args[0] {
        Arg::Array(a) => {
            sa_raw = a.element_strides_buf();
            (a.shape(), a.ndim())
        }
        _ => (&[][..], 0),
    };
    let (b_shape, b_ndim) = match args[1] {
        Arg::Array(b) => {
            sb_raw = b.element_strides_buf();
            (b.shape(), b.ndim())
        }
        _ => (&[][..], 0),
    };
    let bcast = broadcast_many(&[a_shape, b_shape])?;
    let shape = &*bcast;
    let sa = broadcast_strides(a_shape, &sa_raw[..a_ndim], shape)?;
    let sb = broadcast_strides(b_shape, &sb_raw[..b_ndim], shape)?;

    if let Some(out) = out {
        check_single_out(out, shape, float_dtype)?;
        let direct = out.dtype() == float_dtype
            && match args[0] {
                Arg::Array(a) => !shares(a, out) || (a.dtype() == float_dtype && same(a, out)),
                _ => true,
            }
            && match args[1] {
                Arg::Array(b) => !shares(b, out),
                _ => true,
            };
        if !direct {
            let tmp = ldexp(args, None)?;
            assign(ArrayMut::alias(out), &tmp)?;
            return Ok(out.clone());
        }
    }

    let target = match out {
        Some(out) => out.clone(),
        None => alloc_k_order(float_dtype, shape, &[&sa, &sb])?,
    };

    let a_arr = materialize_input(Input::from(args[0]), float_dtype)?;
    let b_owned;
    let b_arr = match args[1] {
        Arg::Array(b) => b,
        Arg::Int(v) => {
            b_owned = Array::from_scalar(Scalar::I32(v as i32))?;
            &b_owned
        }
        Arg::Float(_) => unreachable!(),
    };
    let flags = AtomicU8::new(0);
    let track = fp_tracking_enabled();
    macro_rules! run_ldexp {
        ($flt:ty, $exp:ty, $conv:expr) => {
            a_arr.map_binary_into::<$flt, $exp, $flt>(b_arr, ArrayMut::alias(&target), |x, e| {
                let y = <$flt as Float>::ldexp(x, $conv(e));
                if track && x.is_finite() {
                    if y.is_infinite() {
                        flags.fetch_or(FpFlags::OVER.bits(), Ordering::Relaxed);
                    } else if x != 0.0 && (y == 0.0 || y.is_subnormal()) {
                        flags.fetch_or(FpFlags::UNDER.bits(), Ordering::Relaxed);
                    }
                }
                y
            })?
        };
    }
    macro_rules! dispatch_exp {
        ($flt:ty) => {
            match exp_dtype {
                DType::Bool => run_ldexp!($flt, RawBool, |e: RawBool| bool::from(e) as i32),
                DType::I8 => run_ldexp!($flt, i8, |e: i8| e as i32),
                DType::U8 => run_ldexp!($flt, u8, |e: u8| e as i32),
                DType::I16 => run_ldexp!($flt, i16, |e: i16| e as i32),
                DType::U16 => run_ldexp!($flt, u16, |e: u16| e as i32),
                DType::I32 => run_ldexp!($flt, i32, |e: i32| e),
                DType::U32 => run_ldexp!($flt, u32, |e: u32| e.min(i32::MAX as u32) as i32),
                DType::I64 => {
                    run_ldexp!(
                        $flt,
                        i64,
                        |e: i64| e.clamp(i32::MIN as i64, i32::MAX as i64) as i32
                    )
                }
                DType::U64 => run_ldexp!($flt, u64, |e: u64| e.min(i32::MAX as u64) as i32),
                _ => unreachable!(),
            }
        };
    }
    match float_dtype {
        DType::F32 => dispatch_exp!(f32),
        DType::F64 => dispatch_exp!(f64),
        _ => unreachable!(),
    }
    let fb = flags.into_inner();
    if fb != 0 {
        report(FpFlags::from_bits(fb), "ldexp")?;
    }
    Ok(target)
}

/// `numpy.divmod(a, b)`: `(floor_divide(a, b), remainder(a, b))`, and whether division failed.
pub fn divmod(args: &[Arg], out: Option<(&Array, &Array)>) -> Result<(Array, Array, bool)> {
    if args.len() != 2 {
        return Err(Error::InvalidValue);
    }
    if args
        .iter()
        .any(|a| matches!(a, Arg::Array(x) if x.dtype().is_time()))
        && out.is_none()
    {
        let inputs: Vec<Input<'_>> = args.iter().map(|&a| Input::from(a)).collect();
        let (q, r) = crate::datetime::divmod(&inputs)?;
        return Ok((q, r, false));
    }
    if out.is_none()
        && args
            .iter()
            .any(|a| matches!(a, Arg::Array(x) if x.dtype() == DType::F128))
    {
        let one = |a: Arg<'_>| materialize_input(a.into(), DType::F128);
        let (q, r) = crate::float128::divmod(&one(args[0])?, &one(args[1])?)?;
        return Ok((q, r, false));
    }
    for a in args {
        if let Arg::Array(x) = a {
            x.dtype().numeric("divmod")?;
        }
    }
    if let Some((q, r)) = out {
        crate::element::numbers_only("out=", [Some(q.dtype()), Some(r.dtype())])?;
    }
    let (run, _) = Ufunc::FloorDivide.types(args).ok_or(Error::InvalidValue)?;
    if run == DType::Bool || run.is_complex() {
        return Err(Error::InvalidValue);
    }
    if run == DType::F16 {
        let wide = args
            .iter()
            .map(|a| match a {
                Arg::Array(x) => crate::half::widen(x).map(Some),
                _ => Ok(None),
            })
            .collect::<Result<Vec<_>>>()?;
        let wargs: Vec<Arg> = args
            .iter()
            .zip(&wide)
            .map(|(a, w)| match (a, w) {
                (_, Some(w)) => Arg::Array(w),
                (Arg::Float(x), _) => Arg::Float(f16::from_f64(*x).to_f64()),
                (other, _) => *other,
            })
            .collect();
        let (q, r, failed) = divmod(&wargs, None)?;
        let (q, r) = (narrow_report(q, "divmod")?, narrow_report(r, "divmod")?);
        return Ok(match out {
            Some((o1, o2)) => (into_out(q, Some(o1))?, into_out(r, Some(o2))?, failed),
            None => (q, r, failed),
        });
    }
    let a = materialize_input(Input::from(args[0]), run)?;
    let b = materialize_input(Input::from(args[1]), run)?;
    let (na, nb) = (a.ndim(), b.ndim());
    let orig_sa = match args[0] {
        Arg::Array(x) => x.element_strides_buf(),
        _ => [0; MAX_NDIM],
    };
    let orig_sb = match args[1] {
        Arg::Array(x) => x.element_strides_buf(),
        _ => [0; MAX_NDIM],
    };
    let bcast = broadcast_many(&[a.shape(), b.shape()])?;
    let shape = &*bcast;
    let k_sa = broadcast_strides(a.shape(), &orig_sa[..na], shape)?;
    let k_sb = broadcast_strides(b.shape(), &orig_sb[..nb], shape)?;

    if let Some((o1, o2)) = out {
        check_single_out(o1, shape, run)?;
        check_single_out(o2, shape, run)?;
    }
    let q = alloc_k_order(run, shape, &[&k_sa, &k_sb])?;
    let r = alloc_k_order(run, shape, &[&k_sa, &k_sb])?;
    let failed = AtomicBool::new(false);
    let fp_flags = AtomicU8::new(0);
    let track = fp_tracking_enabled();
    macro_rules! run_divmod {
        ($t:ty, $is_flt:expr) => {{
            // The pairs of such a block have nothing to report.
            let block = <$t as Number>::divmod_block;
            let block = |x: &[$t; BLOCK], y: &[$t; BLOCK]| {
                let [q, r, _] = block(x, y)?;
                Some((q, r))
            };
            binary2_into::<$t, $t, $t, $t>(&a, &b, &q, &r, block, |x, y| {
                let (qv, rv) = <$t as Number>::divmod(x, y);
                if !$is_flt && <$t as Number>::division_fails(x, y) {
                    failed.store(true, Ordering::Relaxed);
                    let fl = int_div_flag(x, y, qv);
                    fp_flags.fetch_or(fl, Ordering::Relaxed);
                } else if $is_flt && track {
                    let fl = <$t as RealLoopReport>::check_binary_fp(Ufunc::FloorDivide, x, y, qv)
                        | <$t as RealLoopReport>::check_binary_fp(Ufunc::Remainder, x, y, rv);
                    if fl != 0 {
                        fp_flags.fetch_or(fl, Ordering::Relaxed);
                    }
                }
                (qv, rv)
            })?
        }};
    }
    match run {
        DType::I8 => run_divmod!(i8, false),
        DType::U8 => run_divmod!(u8, false),
        DType::I16 => run_divmod!(i16, false),
        DType::U16 => run_divmod!(u16, false),
        DType::I32 => run_divmod!(i32, false),
        DType::U32 => run_divmod!(u32, false),
        DType::I64 => run_divmod!(i64, false),
        DType::U64 => run_divmod!(u64, false),
        DType::F32 => run_divmod!(f32, true),
        DType::F64 => run_divmod!(f64, true),
        _ => unreachable!(),
    }
    let fb = fp_flags.into_inner();
    if fb != 0 {
        report(FpFlags::from_bits(fb), "divmod")?;
    }
    let failed = failed.into_inner();
    if let Some((o1, o2)) = out
        && !failed
    {
        assign(ArrayMut::alias(o1), &q)?;
        assign(ArrayMut::alias(o2), &r)?;
        return Ok((o1.clone(), o2.clone(), false));
    }
    Ok((q, r, failed))
}

/// `numpy.frexp(a)`: `(mantissa, exponent)` where `a = mantissa * 2**exponent`.
pub fn frexp(a: &Array, out: Option<(&Array, &Array)>) -> Result<(Array, Array)> {
    two_out_unary(a, out, true)
}

/// `numpy.modf(a)`: `(fractional, integral)` parts of `a`.
pub fn modf(a: &Array, out: Option<(&Array, &Array)>) -> Result<(Array, Array)> {
    two_out_unary(a, out, false)
}

/// `op(*args, dtype=dtype)`, NumPy's `dtype=`: array and typed-scalar inputs are cast to `dtype`
/// under `casting` first, so the loop runs in `dtype`; Python numbers stay weak.
///
/// ```
/// use numers::ufunc::{Input, Ufunc, call_dtype};
/// use numers::{Array, Casting, DType};
///
/// let a = Array::from_vec(vec![1i32, 2], &[2])?;
/// let args = [Input::Array(&a), Input::Int(1)];
/// let done = call_dtype(Ufunc::Add, &args, DType::F32, None, None, Casting::SameKind)?;
/// assert_eq!(done.array.to_vec::<f32>(), Some(vec![2.0, 3.0]));
/// assert!(call_dtype(Ufunc::Add, &args, DType::I8, None, None, Casting::Safe).is_err());
/// # Ok::<(), numers::Error>(())
/// ```
pub fn call_dtype(
    op: Ufunc,
    args: &[Input],
    dtype: DType,
    out: Option<ArrayMut<'_>>,
    where_mask: Option<&Array>,
    casting: Casting,
) -> Result<Done> {
    let out = out.map(ArrayMut::get);
    if crate::element::is_foreign(args, Some(dtype)) {
        return crate::element::ufunc(op, args, Some(dtype), out, where_mask, casting);
    }
    let check = |from: DType| {
        if can_cast(from, dtype, casting) {
            Ok(())
        } else {
            Err(Error::CastError { from, to: dtype })
        }
    };
    let mut held = Vec::with_capacity(args.len());
    for a in args {
        if let Input::Array(x) = a {
            check(x.dtype())?;
            held.push(x.astype(dtype)?);
        }
    }
    let mut held = held.iter();
    let mut inputs = Vec::with_capacity(args.len());
    for a in args {
        inputs.push(match *a {
            Input::Array(_) => Input::Array(held.next().expect("one per array")),
            Input::Scalar(s) => {
                check(s.dtype())?;
                Input::Scalar(s.cast_unsafe(dtype)?)
            }
            // A Python number of a higher kind than `dtype` must cast to it like any operand.
            Input::Float(v) if !dtype.is_float() && !dtype.is_complex() => {
                check(DType::F64)?;
                Input::Scalar(Scalar::F64(v).cast_unsafe(dtype)?)
            }
            Input::Complex(v) if !dtype.is_complex() => {
                check(DType::C128)?;
                Input::Scalar(Scalar::C128(v).cast_unsafe(dtype)?)
            }
            weak => weak,
        });
    }
    call_inputs(op, &inputs, out.map(ArrayMut::alias), where_mask, casting)
}

/// The loop dtype that compares an integer operand of dtype `run` exactly with a Python int `v`
/// that `run` cannot hold (NumPy 2 compares such values instead of failing): `int64` unless
/// `run` is `uint64` or `v` needs more than 64 bits, then `float64`, which keeps the order.
///
/// ```
/// use numers::DType;
/// use numers::ufunc::compare_dtype;
///
/// assert_eq!(compare_dtype(DType::I8, 300), DType::I64);
/// assert_eq!(compare_dtype(DType::U64, -1), DType::F64);
/// ```
pub fn compare_dtype(run: DType, v: i128) -> DType {
    if run != DType::U64 && i64::try_from(v).is_ok() {
        DType::I64
    } else {
        DType::F64
    }
}

/// The elementwise ufuncs that have two results, or operands of different dtypes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MixedUfunc {
    Divmod,
    Frexp,
    Modf,
    Ldexp,
    Isnat,
}

impl MixedUfunc {
    /// Every one of them.
    pub const ALL: [MixedUfunc; 5] = [
        MixedUfunc::Divmod,
        MixedUfunc::Frexp,
        MixedUfunc::Modf,
        MixedUfunc::Ldexp,
        MixedUfunc::Isnat,
    ];

    /// NumPy's name for this ufunc.
    pub fn name(self) -> &'static str {
        match self {
            MixedUfunc::Divmod => "divmod",
            MixedUfunc::Frexp => "frexp",
            MixedUfunc::Modf => "modf",
            MixedUfunc::Ldexp => "ldexp",
            MixedUfunc::Isnat => "isnat",
        }
    }

    /// The number of operands.
    pub fn inputs(self) -> usize {
        match self {
            MixedUfunc::Divmod | MixedUfunc::Ldexp => 2,
            MixedUfunc::Frexp | MixedUfunc::Modf | MixedUfunc::Isnat => 1,
        }
    }

    /// The number of results.
    pub fn outputs(self) -> usize {
        match self {
            MixedUfunc::Ldexp | MixedUfunc::Isnat => 1,
            _ => 2,
        }
    }

    /// The dtypes of the operands, then of the results, of every loop.
    pub fn loops(self) -> Vec<Vec<DType>> {
        let floats = [DType::F16, DType::F32, DType::F64];
        match self {
            MixedUfunc::Divmod => {
                let loops = Ufunc::FloorDivide.loops();
                loops.iter().map(|&(d, _)| vec![d; 4]).collect()
            }
            MixedUfunc::Frexp => floats.map(|d| vec![d, d, DType::I32]).to_vec(),
            MixedUfunc::Modf => floats.map(|d| vec![d; 3]).to_vec(),
            MixedUfunc::Ldexp => floats
                .iter()
                .flat_map(|&d| [vec![d, DType::I32, d], vec![d, DType::I64, d]])
                .collect(),
            MixedUfunc::Isnat => [DType::Datetime, DType::Timedelta]
                .map(|of| vec![of(crate::datetime::TimeUnit::GENERIC), DType::Bool])
                .to_vec(),
        }
    }

    /// The results for `args`, each in its `out` if one is given. `dtype` is NumPy's `dtype=`;
    /// elements where `where_mask` is false are not computed: they keep their value in `out` and
    /// are 0 in a new array.
    ///
    /// ```
    /// use numers::ufunc::{Arg, MixedUfunc};
    /// use numers::{Array, Casting};
    ///
    /// let a = Array::from_vec(vec![7i64, -7], &[2])?;
    /// let args = [Arg::Array(&a), Arg::Int(3)];
    /// let r = MixedUfunc::Divmod.call(&args, None, vec![None, None], None, Casting::SameKind)?;
    /// assert_eq!(r[0].to_vec::<i64>(), Some(vec![2, -3]));
    /// assert_eq!(r[1].to_vec::<i64>(), Some(vec![1, 2]));
    /// # Ok::<(), numers::Error>(())
    /// ```
    pub fn call(
        self,
        args: &[Arg],
        dtype: Option<DType>,
        out: Vec<Option<ArrayMut<'_>>>,
        where_mask: Option<&Array>,
        casting: Casting,
    ) -> Result<Vec<Array>> {
        let out: Vec<Option<&Array>> = out.into_iter().map(|o| o.map(ArrayMut::get)).collect();
        let out = &out[..];
        if args.len() != self.inputs() || out.len() != self.outputs() {
            return Err(Error::InvalidValue);
        }
        if out.iter().flatten().any(|o| !o.dtype().is_native()) {
            if out.iter().flatten().any(|o| !o.is_writeable()) {
                return Err(Error::ReadOnly);
            }
            let held = out
                .iter()
                .map(|o| o.map(Array::to_native).transpose())
                .collect::<Result<Vec<_>>>()?;
            let native: Vec<Option<&Array>> = held.iter().map(Option::as_ref).collect();
            let into = native.iter().map(|o| o.map(ArrayMut::alias)).collect();
            let mut made = self.call(args, dtype, into, where_mask, casting)?;
            for ((o, n), m) in out.iter().zip(&held).zip(&mut made) {
                if let (Some(o), Some(n)) = (o, n) {
                    assign(ArrayMut::alias(o), n)?;
                    *m = (*o).clone();
                }
            }
            return Ok(made);
        }
        crate::element::numbers_only("out=", out.iter().map(|o| o.map(Array::dtype)))?;
        let mut held: Vec<Option<Array>> = vec![None; args.len()];
        if let Some(d) = dtype {
            // `dtype=` names all results. The exponents of `ldexp` keep their dtype.
            if !self
                .loops()
                .iter()
                .any(|l| l[0] == d && l[self.inputs()..].iter().all(|r| *r == d))
            {
                return Err(Error::UnsupportedDType {
                    op: self.name(),
                    dtype: d,
                });
            }
            let typed = if self == MixedUfunc::Ldexp {
                1
            } else {
                args.len()
            };
            for (h, a) in held.iter_mut().zip(&args[..typed]) {
                if let Arg::Array(x) = a {
                    // With an exponent of another dtype, NumPy looks for a loop by safe casts.
                    if self == MixedUfunc::Ldexp && !can_cast(x.dtype(), d, Casting::Safe) {
                        return Err(Error::UnsupportedDType {
                            op: self.name(),
                            dtype: d,
                        });
                    }
                    if !can_cast(x.dtype(), d, casting) {
                        return Err(Error::CastError {
                            from: x.dtype(),
                            to: d,
                        });
                    }
                    *h = Some(cast_to(x, d)?);
                }
            }
        }
        let mut shape = Dims::filled(0, 0)?;
        let given = args.iter().filter_map(|a| match a {
            Arg::Array(x) => Some(*x),
            _ => None,
        });
        for x in given.chain(out.iter().copied().flatten()).chain(where_mask) {
            shape = broadcast_many(&[&shape, x.shape()])?;
        }
        let mask = where_mask
            .map(|m| cast_to(m, DType::Bool)?.broadcast_to(&shape))
            .transpose()?;
        if let Some(m) = &mask
            && self != MixedUfunc::Isnat
        {
            // An operand that raises no error stands in for the ones that are not computed.
            let run = match self {
                MixedUfunc::Divmod => Ufunc::FloorDivide
                    .types(args)
                    .map(|(run, _)| dtype.unwrap_or(run)),
                _ => None,
            };
            let harmless = i64::from(self == MixedUfunc::Divmod);
            for (h, &a) in held.iter_mut().zip(args) {
                let x = match (h.take(), a, run) {
                    (Some(x), ..) => x,
                    (None, a, Some(run)) => materialize_input(Input::from(a), run)?,
                    (None, Arg::Array(x), None) => x.clone(),
                    (None, _, None) => continue,
                };
                let x = x.broadcast_to(&shape)?;
                *h = Some(m.where_select(&x, harmless)?);
            }
        }
        let args: Vec<Arg> = args
            .iter()
            .zip(&held)
            .map(|(&a, h)| h.as_ref().map_or(a, Arg::Array))
            .collect();
        let unary = || match args[0] {
            Arg::Array(x) => Ok(x.clone()),
            Arg::Int(v) => Array::from_scalar(Scalar::I64(v)),
            Arg::Float(v) => Array::from_scalar(Scalar::F64(v)),
        };
        let results = match self {
            MixedUfunc::Divmod => {
                let (q, r, _) = divmod(&args, None)?;
                vec![q, r]
            }
            MixedUfunc::Frexp => frexp(&unary()?, None).map(|(m, e)| vec![m, e])?,
            MixedUfunc::Modf => modf(&unary()?, None).map(|(f, i)| vec![f, i])?,
            MixedUfunc::Ldexp => vec![ldexp(&args, None)?],
            MixedUfunc::Isnat => vec![crate::datetime::isnat(&unary()?)?],
        };
        for (r, o) in results.iter().zip(out) {
            if let Some(o) = o
                && !can_cast(r.dtype(), o.dtype(), casting)
            {
                return Err(Error::CastError {
                    from: r.dtype(),
                    to: o.dtype(),
                });
            }
        }
        let finish = |(r, o): (Array, &Option<&Array>)| match (o, &mask) {
            (Some(o), _) => {
                store_masked(o, &r, mask.as_ref())?;
                Ok((*o).clone())
            }
            (None, Some(m)) => m.where_select(&r, 0i64),
            (None, None) if r.shape() != &*shape => {
                Ok(r.broadcast_to(&shape)?.try_copy(Order::C)?)
            }
            (None, None) => Ok(r),
        };
        results.into_iter().zip(out).map(finish).collect()
    }

    /// `numpy.<ufunc>.outer`: the results for every pair of an element of `a` and one of `b`.
    pub fn outer(self, a: &Array, b: &Array) -> Result<Vec<Array>> {
        if self.inputs() != 2 {
            return Err(Error::Value(
                "outer product only supported for binary functions".into(),
            ));
        }
        let (x, y) = outer_views(Input::Array(a), Input::Array(b))?;
        let args = [&x, &y].map(|v| Arg::Array(v.as_ref().expect("made from an array")));
        self.call(
            &args,
            None,
            std::iter::repeat_with(|| None)
                .take(self.outputs())
                .collect(),
            None,
            Casting::SameKind,
        )
    }
}

/// The products that are ufuncs over vectors and matrices ("generalized ufuncs").
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Gufunc {
    Matmul,
    Matvec,
    Vecdot,
    Vecmat,
}

/// The optional arguments of [`Gufunc::call`].
#[derive(Debug)]
pub struct GufuncOptions<'a> {
    pub out: Option<ArrayMut<'a>>,
    pub dtype: Option<DType>,
    pub casting: Casting,
    /// The axes of the vectors and matrices in `a`, in `b` and, if given, in the result.
    pub axes: Option<&'a [Vec<isize>]>,
    /// Keeps the summed axis of `vecdot` with length 1.
    pub keepdims: bool,
}

impl<'a> GufuncOptions<'a> {
    pub(crate) fn out(&self) -> Option<&'a Array> {
        self.out.as_ref().map(ArrayMut::peek)
    }

    /// A copy, for the library to call itself with.
    pub(crate) fn dup(&self) -> Self {
        GufuncOptions {
            out: self.out().map(ArrayMut::alias),
            dtype: self.dtype,
            casting: self.casting,
            axes: self.axes,
            keepdims: self.keepdims,
        }
    }
}

impl Default for GufuncOptions<'_> {
    fn default() -> Self {
        GufuncOptions {
            out: None,
            dtype: None,
            casting: Casting::SameKind,
            axes: None,
            keepdims: false,
        }
    }
}

impl Gufunc {
    /// Every one of them.
    pub const ALL: [Gufunc; 4] = [
        Gufunc::Matmul,
        Gufunc::Matvec,
        Gufunc::Vecdot,
        Gufunc::Vecmat,
    ];

    /// NumPy's name for this ufunc.
    pub fn name(self) -> &'static str {
        match self {
            Gufunc::Matmul => "matmul",
            Gufunc::Matvec => "matvec",
            Gufunc::Vecdot => "vecdot",
            Gufunc::Vecmat => "vecmat",
        }
    }

    /// The core dimensions of the operands and the result (`numpy.<ufunc>.signature`).
    pub fn signature(self) -> &'static str {
        match self {
            Gufunc::Matmul => "(n?,k),(k,m?)->(n?,m?)",
            Gufunc::Matvec => "(m,n),(n)->(m)",
            Gufunc::Vecdot => "(n),(n)->()",
            Gufunc::Vecmat => "(n),(n,m)->(m)",
        }
    }

    /// The dtypes of the loops, the same for the operands and the result.
    pub fn loops(self) -> Vec<DType> {
        LOOP_DTYPES.to_vec()
    }

    /// How many core dimensions operands with `na` and `nb` dimensions and their result have.
    pub fn core_dims(self, na: usize, nb: usize) -> [usize; 3] {
        match self {
            Gufunc::Matmul => [
                na.clamp(1, 2),
                nb.clamp(1, 2),
                usize::from(na > 1) + usize::from(nb > 1),
            ],
            Gufunc::Matvec => [2, 1, 1],
            Gufunc::Vecdot => [1, 1, 0],
            Gufunc::Vecmat => [1, 2, 1],
        }
    }

    /// The product of `a` and `b` with NumPy's ufunc keywords.
    ///
    /// ```
    /// use numers::ufunc::{Gufunc, GufuncOptions};
    /// use numers::{Array, DType, Order};
    ///
    /// let a = Array::from_vec(vec![1i64, 2, 3, 4], &[2, 2])?;
    /// let mut out = Array::zeros(DType::F64, &[2, 2], Order::C)?;
    /// let opts = GufuncOptions { out: Some(out.writer()?), ..Default::default() };
    /// Gufunc::Matmul.call(&a, &a, opts)?;
    /// assert_eq!(out.to_vec::<f64>(), Some(vec![7.0, 10.0, 15.0, 22.0]));
    /// let columns = [vec![0], vec![0]];
    /// let opts = GufuncOptions { axes: Some(&columns), ..Default::default() };
    /// assert_eq!(Gufunc::Vecdot.call(&a, &a, opts)?.to_vec::<i64>(), Some(vec![10, 20]));
    /// # Ok::<(), numers::Error>(())
    /// ```
    pub fn call(self, a: &Array, b: &Array, opts: GufuncOptions<'_>) -> Result<Array> {
        use crate::linalg;
        if let Some(out) = opts.out().filter(|o| !o.dtype().is_native()) {
            return through_native(out, |out| {
                let out = Some(ArrayMut::alias(out));
                self.call(a, b, GufuncOptions { out, ..opts.dup() })
            });
        }
        let (name, signature) = (self.name(), self.signature());
        let others = [opts.dtype, opts.out().map(Array::dtype)];
        let given = [Some(a.dtype()), Some(b.dtype())];
        for d in given.into_iter().chain(others).flatten() {
            if d != DType::F128 {
                d.number(name)?;
            }
        }
        let [ca, cb, mut co] = self.core_dims(a.ndim(), b.ndim());
        for (i, (x, need)) in [(a, ca), (b, cb)].into_iter().enumerate() {
            if x.ndim() < need {
                return Err(Error::Value(format!(
                    "{name}: Input operand {i} does not have enough dimensions (has {}, gufunc \
                     core with signature {signature} requires {need})",
                    x.ndim()
                )));
            }
        }
        if opts.keepdims {
            if self != Gufunc::Vecdot {
                return Err(Error::Value(format!("{name} does not support keepdims")));
            }
            co = 1;
        }
        let mut axes = [None, None, None];
        if let Some(given) = opts.axes {
            if given.len() != 3 && !(given.len() == 2 && (co == 0 || opts.keepdims)) {
                return Err(Error::Value(
                    "axes should be a list with an entry for all 3 inputs and outputs; entries for \
                     outputs can only be omitted if none of them has core axes."
                        .into(),
                ));
            }
            for (i, (ax, need)) in given.iter().zip([ca, cb, co]).enumerate() {
                if ax.len() != need {
                    return Err(Error::Value(format!(
                        "{name}: operand {i} has {need} core dimensions, but {} dimensions are \
                         specified by axes tuple.",
                        ax.len()
                    )));
                }
                axes[i] = Some(&ax[..]);
            }
        }
        let back = |n: usize| (1..=n as isize).rev().map(|i| -i).collect::<Vec<_>>();
        let to_back = |x: &Array, ax: Option<&[isize]>| match ax {
            Some(ax) => x.moveaxis(ax, &back(ax.len())),
            None => Ok(x.clone()),
        };
        let (mut x, mut y) = (to_back(a, axes[0])?, to_back(b, axes[1])?);
        let (kx, ky) = (x.shape()[x.ndim() - 1], y.shape()[y.ndim() - cb]);
        if kx != ky {
            return Err(Error::Value(format!(
                "{name}: Input operand 1 has a mismatch in its core dimension 0, with gufunc \
                 signature {signature} (size {ky} is different from {kx})"
            )));
        }
        if let Some(d) = opts.dtype {
            for x in [&mut x, &mut y] {
                if !can_cast(x.dtype(), d, opts.casting) {
                    return Err(Error::CastError {
                        from: x.dtype(),
                        to: d,
                    });
                }
                *x = cast_to(x, d)?;
            }
        }
        let mut r = match self {
            Gufunc::Matmul => linalg::matmul(&x, &y)?,
            Gufunc::Matvec => linalg::matvec(&x, &y)?,
            Gufunc::Vecdot => linalg::vecdot(&x, &y, -1)?,
            Gufunc::Vecmat => linalg::vecmat(&x, &y)?,
        };
        if opts.keepdims {
            let (mut shape, mut strides) = (r.shape().to_vec(), r.strides().to_vec());
            shape.push(1);
            strides.push(0);
            r = r.view(0, &shape, &strides)?;
        }
        let Some(out) = opts.out() else {
            return match axes[2] {
                Some(ax) => r.moveaxis(&back(ax.len()), ax),
                None => Ok(r),
            };
        };
        if !can_cast(r.dtype(), out.dtype(), opts.casting) {
            return Err(Error::CastError {
                from: r.dtype(),
                to: out.dtype(),
            });
        }
        if out.ndim() < co {
            return Err(Error::Value(format!(
                "{name}: Output operand 0 does not have enough dimensions (has {}, gufunc core \
                 with signature {signature} requires {co})",
                out.ndim()
            )));
        }
        let target = to_back(out, axes[2])?;
        let got = &target.shape()[target.ndim() - co..];
        let want = &r.shape()[r.ndim() - co..];
        if let Some(i) = (0..co).find(|&i| got[i] != want[i]) {
            return Err(Error::Value(format!(
                "{name}: Output operand 0 has a mismatch in its core dimension {i}, with gufunc \
                 signature {signature} (size {} is different from {})",
                got[i], want[i]
            )));
        }
        let r = r.broadcast_to(target.shape())?;
        reporting_casts("cast", || assign(ArrayMut::alias(&target), &r))?;
        Ok(out.clone())
    }
}

fn two_out_unary(
    a: &Array,
    out: Option<(&Array, &Array)>,
    is_frexp: bool,
) -> Result<(Array, Array)> {
    let d = a.dtype();
    if d == DType::F128 && out.is_none() {
        return match is_frexp {
            true => crate::float128::frexp(a),
            false => crate::float128::modf(a),
        };
    }
    d.number(if is_frexp { "frexp" } else { "modf" })?;
    if let Some((x, y)) = out {
        crate::element::numbers_only("out=", [Some(x.dtype()), Some(y.dtype())])?;
    }
    if d.is_complex() {
        return Err(Error::InvalidValue);
    }
    let float_dtype = if is_float(d) {
        d
    } else {
        to_float(d).ok_or(Error::InvalidValue)?
    };
    if float_dtype == DType::F16 {
        // Exact in float32.
        let (r1, r2) = two_out_unary(&crate::half::widen(a)?, None, is_frexp)?;
        let (r1, r2) = (crate::half::narrow(r1)?, crate::half::narrow(r2)?);
        return Ok(match out {
            Some((o1, o2)) => (into_out(r1, Some(o1))?, into_out(r2, Some(o2))?),
            None => (r1, r2),
        });
    }
    if is_frexp && out.is_none() {
        let shape = a.shape();
        let n = a.len();
        macro_rules! frexp_c {
            ($t:ty, $f:ident) => {
                if let Some(src) = a.as_slice::<$t>() {
                    let (mut m, mut e) = (vec![0.0 as $t; n], vec![0i32; n]);
                    crate::kernels::element::$f(src, &mut m, &mut e);
                    return Ok((Array::from_vec(m, shape)?, Array::from_vec(e, shape)?));
                }
            };
        }
        match float_dtype {
            DType::F64 => frexp_c!(f64, frexp_f64),
            DType::F32 => frexp_c!(f32, frexp_f32),
            _ => {}
        }
    }
    // Only short arrays: from about 24 KB on, the loop below is faster, on threads when long.
    if !is_frexp && out.is_none() && a.len() * float_dtype.size() <= 24 << 10 {
        let shape = a.shape();
        let n = a.len();
        macro_rules! modf_c {
            ($t:ty, $f:ident) => {
                if let Some(src) = a.as_slice::<$t>() {
                    let (mut f, mut i) = (vec![0.0 as $t; n], vec![0.0 as $t; n]);
                    crate::kernels::element::$f(src, &mut f, &mut i);
                    return Ok((Array::from_vec(f, shape)?, Array::from_vec(i, shape)?));
                }
            };
        }
        match float_dtype {
            DType::F64 => modf_c!(f64, modf_f64),
            DType::F32 => modf_c!(f32, modf_f32),
            _ => {}
        }
    }
    let dtype2 = if is_frexp { DType::I32 } else { float_dtype };
    let shape = a.shape();
    let ndim = a.ndim();

    if let Some((o1, o2)) = out {
        check_single_out(o1, shape, float_dtype)?;
        check_single_out(o2, shape, dtype2)?;
        let direct = o1.dtype() == float_dtype
            && o2.dtype() == dtype2
            && !shares(o1, o2)
            && (!shares(a, o1) || (a.dtype() == float_dtype && same(a, o1)))
            && !shares(a, o2);
        if !direct {
            let (r1, r2) = two_out_unary(a, None, is_frexp)?;
            assign(ArrayMut::alias(o1), &r1)?;
            assign(ArrayMut::alias(o2), &r2)?;
            return Ok((o1.clone(), o2.clone()));
        }
    }

    let orig_sa = a.element_strides();
    let (r1, r2) = match out {
        Some((o1, o2)) => (o1.clone(), o2.clone()),
        None => (
            alloc_k_order(float_dtype, shape, &[&orig_sa[..ndim]])?,
            alloc_k_order(dtype2, shape, &[&orig_sa[..ndim]])?,
        ),
    };
    let src = a.astype(float_dtype)?;
    match (is_frexp, float_dtype) {
        (true, DType::F32) => unary2_into::<f32, f32, i32>(&src, &r1, &r2, Float::frexp)?,
        (true, DType::F64) => unary2_into::<f64, f64, i32>(&src, &r1, &r2, Float::frexp)?,
        (false, DType::F32) => unary2_into::<f32, f32, f32>(&src, &r1, &r2, Float::modf)?,
        (false, DType::F64) => unary2_into::<f64, f64, f64>(&src, &r1, &r2, Float::modf)?,
        _ => unreachable!(),
    }
    Ok((r1, r2))
}

/// NumPy's `a == b` (`op` is [`Ufunc::Equal`]) and `a != b` ([`Ufunc::NotEqual`]) for operands of
/// shapes `a` and `b` that `op` has no loop for, a string and a number say: all unequal. The
/// ufunc itself raises; only the operators do this.
pub fn unequal_operands(op: Ufunc, a: &[usize], b: &[usize]) -> Result<Array> {
    let shape = broadcast_many(&[a, b])?;
    let n = crate::memory::elements::<RawBool>(&shape)?;
    Array::from_vec(vec![RawBool::from(op == Ufunc::NotEqual); n], &shape)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dtype::Item;
    use crate::err_state::{ErrAction, ErrState, capture_events, with_errstate};

    fn arr<T: Item>(v: Vec<T>, shape: &[usize]) -> Array {
        Array::from_vec(v, shape).unwrap()
    }

    /// Every ufunc on every dtype pair (plain, masked, and with Python scalars) runs its loop
    /// on the dtypes the loop was built for: none trips the loop's dtype assert.
    #[test]
    fn no_loop_runs_on_wrong_dtypes() {
        use std::panic::{AssertUnwindSafe, catch_unwind};
        const DTYPES: [DType; 14] = [
            DType::Bool,
            DType::I8,
            DType::U8,
            DType::I16,
            DType::U16,
            DType::I32,
            DType::U32,
            DType::I64,
            DType::U64,
            DType::F16,
            DType::F32,
            DType::F64,
            DType::C64,
            DType::C128,
        ];
        let base = Array::from_vec(vec![1i32, 2, 3], &[3]).unwrap();
        let arrays: Vec<Array> = DTYPES.iter().map(|&d| base.astype(d).unwrap()).collect();
        let mask = Array::from_vec(vec![RawBool(1), RawBool(0), RawBool(1)], &[3]).unwrap();
        let mut panics = Vec::new();
        let mut run = |op: Ufunc, args: &[Input], mask: Option<&Array>| {
            let r = catch_unwind(AssertUnwindSafe(|| {
                let _ = call_inputs(op, args, None, mask, Casting::Unsafe);
            }));
            if r.is_err() {
                panics.push(format!("{op:?} {args:?} masked={}", mask.is_some()));
            }
        };
        for &op in Ufunc::ALL {
            for a in &arrays {
                if op.inputs() == 1 {
                    run(op, &[Input::Array(a)], None);
                    run(op, &[Input::Array(a)], Some(&mask));
                    continue;
                }
                for b in &arrays {
                    run(op, &[Input::Array(a), Input::Array(b)], None);
                    run(op, &[Input::Array(a), Input::Array(b)], Some(&mask));
                }
                let scalars = [
                    Input::Int(2),
                    Input::Float(2.0),
                    Input::Complex(Complex::new(2.0, 1.0)),
                ];
                for s in scalars {
                    run(op, &[Input::Array(a), s], None);
                    run(op, &[s, Input::Array(a)], None);
                }
            }
        }
        assert!(panics.is_empty(), "{panics:#?}");
    }

    #[test]
    fn types_follow_numpy() {
        let i16a = arr(vec![1i16, 4], &[2]);
        let u8a = arr(vec![1u8, 4], &[2]);
        let f32a = arr(vec![1f32, 4.0], &[2]);
        let b = arr(vec![RawBool(1), RawBool(0)], &[2]);
        let t = |op: Ufunc, args: &[Arg]| op.types(args);
        assert_eq!(
            t(Ufunc::Sqrt, &[Arg::Array(&i16a)]),
            Some((DType::F32, DType::F32))
        );
        assert_eq!(
            t(Ufunc::Add, &[Arg::Array(&i16a), Arg::Array(&u8a)]),
            Some((DType::I16, DType::I16))
        );
        assert_eq!(
            t(Ufunc::Add, &[Arg::Array(&u8a), Arg::Int(300)]),
            Some((DType::U8, DType::U8))
        );
        assert_eq!(
            t(Ufunc::Add, &[Arg::Array(&i16a), Arg::Float(0.5)]),
            Some((DType::F64, DType::F64))
        );
        assert_eq!(
            t(Ufunc::Add, &[Arg::Array(&f32a), Arg::Float(0.5)]),
            Some((DType::F32, DType::F32))
        );
        assert_eq!(
            t(Ufunc::Add, &[Arg::Array(&b), Arg::Int(1)]),
            Some((DType::I64, DType::I64))
        );
        assert_eq!(
            t(Ufunc::Less, &[Arg::Array(&i16a), Arg::Array(&f32a)]),
            Some((DType::F32, DType::Bool))
        );
        assert_eq!(
            t(Ufunc::Divide, &[Arg::Array(&i16a), Arg::Array(&i16a)]),
            Some((DType::F64, DType::F64))
        );
        assert_eq!(
            t(Ufunc::Sqrt, &[Arg::Array(&u8a)]),
            Some((DType::F16, DType::F16))
        );
        assert_eq!(
            t(Ufunc::FloatPower, &[Arg::Array(&f32a), Arg::Array(&f32a)]),
            Some((DType::F64, DType::F64))
        );
    }

    #[test]
    fn computes_broadcasts_and_writes_out() {
        let a = arr(vec![1i32, 2, 3, 4, 5, 6], &[2, 3]);
        let b = arr(vec![10i64, 20, 30], &[3]);
        let done = call(Ufunc::Add, &[Arg::Array(&a), Arg::Array(&b)], None).unwrap();
        assert!(!done.failed);
        assert_eq!(done.array.dtype(), DType::I64);
        assert_eq!(
            done.array.to_vec::<i64>(),
            Some(vec![11, 22, 33, 14, 25, 36])
        );

        call(
            Ufunc::Add,
            &[Arg::Array(&a), Arg::Int(1)],
            Some(ArrayMut::alias(&a)),
        )
        .unwrap();
        assert_eq!(a.to_vec::<i32>(), Some(vec![2, 3, 4, 5, 6, 7]));

        let f = Array::zeros(DType::F64, &[2, 3], Order::C).unwrap();
        call(
            Ufunc::Multiply,
            &[Arg::Array(&a), Arg::Int(2)],
            Some(ArrayMut::alias(&f)),
        )
        .unwrap();
        assert_eq!(
            f.to_vec::<f64>(),
            Some(vec![4.0, 6.0, 8.0, 10.0, 12.0, 14.0])
        );
        assert!(call(Ufunc::Sqrt, &[Arg::Array(&a)], Some(ArrayMut::alias(&a))).is_err());

        let v = arr(vec![1.0f64, 2.0, 3.0], &[3]);
        let r = v.slice(0, 2, -1, 3).unwrap();
        call(
            Ufunc::Add,
            &[Arg::Array(&v), Arg::Float(0.0)],
            Some(ArrayMut::alias(&r)),
        )
        .unwrap();
        assert_eq!(v.to_vec::<f64>(), Some(vec![3.0, 2.0, 1.0]));
    }

    #[test]
    fn keeps_layout_and_reports_failures() {
        let f = arr(vec![1.0f64, 2.0, 3.0, 4.0], &[2, 2]).t();
        let done = call(Ufunc::Negative, &[Arg::Array(&f)], None).unwrap();
        assert!(done.array.is_f_contiguous());
        let i = arr(vec![1i16, 2, 3, 4], &[2, 2]).t();
        let done = call(Ufunc::Sqrt, &[Arg::Array(&i)], None).unwrap();
        assert!(done.array.is_f_contiguous() && !done.array.is_c_contiguous());

        let z = arr(vec![1i32, 0], &[2]);
        let done = call(Ufunc::FloorDivide, &[Arg::Array(&z), Arg::Array(&z)], None).unwrap();
        assert!(done.failed);
        assert!(
            call(
                Ufunc::Add,
                &[Arg::Array(&arr(vec![1u8], &[1])), Arg::Int(-1)],
                None
            )
            .is_err()
        );
        assert!(
            call(
                Ufunc::Add,
                &[Arg::Array(&z), Arg::Array(&arr(vec![1i32; 3], &[3]))],
                None
            )
            .is_err()
        );
    }

    #[test]
    fn complex_arithmetic_comparisons_and_math() {
        let c1 = arr(
            vec![Complex::new(3.0_f64, 4.0), Complex::new(-1.0, 0.0)],
            &[2],
        );
        let c2 = arr(
            vec![Complex::new(1.0_f64, -2.0), Complex::new(2.0, 3.0)],
            &[2],
        );

        // Absolute -> real F64 (and C64 -> F32)
        let abs_res = call(Ufunc::Absolute, &[Arg::Array(&c1)], None)
            .unwrap()
            .array;
        assert_eq!(abs_res.dtype(), DType::F64);
        assert_eq!(abs_res.to_vec::<f64>(), Some(vec![5.0, 1.0]));

        let c32 = arr(vec![Complex::new(3.0_f32, 4.0)], &[1]);
        let abs32 = call(Ufunc::Absolute, &[Arg::Array(&c32)], None)
            .unwrap()
            .array;
        assert_eq!(abs32.dtype(), DType::F32);
        assert_eq!(abs32.to_vec::<f32>(), Some(vec![5.0]));

        let sum = call(Ufunc::Add, &[Arg::Array(&c1), Arg::Array(&c2)], None)
            .unwrap()
            .array;
        assert_eq!(
            sum.to_vec::<Complex<f64>>(),
            Some(vec![Complex::new(4.0, 2.0), Complex::new(1.0, 3.0)])
        );
        let conj = call(Ufunc::Conjugate, &[Arg::Array(&c1)], None)
            .unwrap()
            .array;
        assert_eq!(
            conj.to_vec::<Complex<f64>>(),
            Some(vec![Complex::new(3.0, -4.0), Complex::new(-1.0, -0.0)])
        );
        let div = call(Ufunc::TrueDivide, &[Arg::Array(&c1), Arg::Array(&c2)], None)
            .unwrap()
            .array;
        let dv = div.to_vec::<Complex<f64>>().unwrap();
        // (3+4j)/(1-2j) = (3-8 + (4+6)j)/5 = -1 + 2j
        assert!((dv[0].re - (-1.0)).abs() < 1e-12 && (dv[0].im - 2.0).abs() < 1e-12);

        let sq = call(Ufunc::Square, &[Arg::Array(&c1)], None).unwrap().array;
        assert_eq!(
            sq.to_vec::<Complex<f64>>(),
            Some(vec![Complex::new(-7.0, 24.0), Complex::new(1.0, -0.0)])
        );

        let rec = call(Ufunc::Reciprocal, &[Arg::Array(&c2)], None)
            .unwrap()
            .array;
        let rv = rec.to_vec::<Complex<f64>>().unwrap();
        assert!((rv[0].re - 0.2).abs() < 1e-12 && (rv[0].im - 0.4).abs() < 1e-12);

        let pw = call_inputs(
            Ufunc::Power,
            &[
                Input::Scalar(Scalar::C128(Complex::new(0.0, 1.0))),
                Input::Int(2),
            ],
            None,
            None,
            Casting::SameKind,
        )
        .unwrap()
        .array;
        assert_eq!(
            pw.get_scalar(&[]).unwrap(),
            Scalar::C128(Complex::new(-1.0, 0.0))
        );

        // Lexicographic comparisons + NaN rules
        let ca = arr(
            vec![
                Complex::new(1.0_f64, 5.0),
                Complex::new(2.0, 1.0),
                Complex::new(f64::NAN, 0.0),
            ],
            &[3],
        );
        let cb = arr(
            vec![
                Complex::new(2.0_f64, 0.0),
                Complex::new(2.0, 1.0),
                Complex::new(1.0, 0.0),
            ],
            &[3],
        );
        let to_bools = |arr: &Array| {
            arr.to_vec::<RawBool>()
                .unwrap()
                .into_iter()
                .map(bool::from)
                .collect::<Vec<_>>()
        };
        let lt = call(Ufunc::Less, &[Arg::Array(&ca), Arg::Array(&cb)], None)
            .unwrap()
            .array;
        assert_eq!(to_bools(&lt), vec![true, false, false]);
        let eq = call(Ufunc::Equal, &[Arg::Array(&ca), Arg::Array(&cb)], None)
            .unwrap()
            .array;
        assert_eq!(to_bools(&eq), vec![false, true, false]);
        let ne = call(Ufunc::NotEqual, &[Arg::Array(&ca), Arg::Array(&cb)], None)
            .unwrap()
            .array;
        assert_eq!(to_bools(&ne), vec![true, false, true]);

        let isnan = call(Ufunc::Isnan, &[Arg::Array(&ca)], None).unwrap().array;
        assert_eq!(to_bools(&isnan), vec![false, false, true]);

        let neg_one = arr(vec![Complex::new(-1.0_f64, 0.0)], &[1]);
        let s = call(Ufunc::Sqrt, &[Arg::Array(&neg_one)], None)
            .unwrap()
            .array
            .to_vec::<Complex<f64>>()
            .unwrap()[0];
        assert!(s.re.abs() < 1e-12 && (s.im - 1.0).abs() < 1e-12);

        let z_test = arr(vec![Complex::new(0.4_f64, -0.3)], &[1]);
        for op in [
            Ufunc::Exp,
            Ufunc::Exp2,
            Ufunc::Expm1,
            Ufunc::Log,
            Ufunc::Log2,
            Ufunc::Log10,
            Ufunc::Log1p,
            Ufunc::Sin,
            Ufunc::Cos,
            Ufunc::Tan,
            Ufunc::Sinh,
            Ufunc::Cosh,
            Ufunc::Tanh,
            Ufunc::Arcsin,
            Ufunc::Arccos,
            Ufunc::Arctan,
            Ufunc::Arcsinh,
            Ufunc::Arccosh,
            Ufunc::Arctanh,
        ] {
            let out = call(op, &[Arg::Array(&z_test)], None).unwrap().array;
            assert_eq!(out.dtype(), DType::C128);
            let val = out.to_vec::<Complex<f64>>().unwrap()[0];
            assert!(val.re.is_finite() && val.im.is_finite());
        }
        // sin(arcsin(z)) == z
        let sin_asin = call(
            Ufunc::Sin,
            &[Arg::Array(
                &call(Ufunc::Arcsin, &[Arg::Array(&z_test)], None)
                    .unwrap()
                    .array,
            )],
            None,
        )
        .unwrap()
        .array
        .to_vec::<Complex<f64>>()
        .unwrap()[0];
        assert!((sin_asin.re - 0.4).abs() < 1e-12 && (sin_asin.im + 0.3).abs() < 1e-12);

        // Weak Complex + F32 -> C64
        let f32a = arr(vec![1.0_f32, 2.0], &[2]);
        let c_weak = call_inputs(
            Ufunc::Add,
            &[Input::Array(&f32a), Input::Complex(Complex::new(0.0, 1.0))],
            None,
            None,
            Casting::SameKind,
        )
        .unwrap()
        .array;
        assert_eq!(c_weak.dtype(), DType::C64);
    }

    #[test]
    fn err_state_where_casting_and_methods() {
        let a = arr(vec![1.0_f64, 2.0, 3.0], &[3]);
        let b = arr(vec![2.0_f64, 0.0, 4.0], &[3]);
        let mask = arr(vec![RawBool(1), RawBool(0), RawBool(1)], &[3]);
        let mut out = arr(vec![99.0_f64, 99.0, 99.0], &[3]);

        // Raise on divide-by-zero when unmasked, but NOT when masked out!
        let raise_div = ErrState {
            divide: ErrAction::Raise,
            ..Default::default()
        };
        with_errstate(raise_div, || {
            assert_eq!(
                call(Ufunc::Divide, &[Arg::Array(&a), Arg::Array(&b)], None).unwrap_err(),
                Error::FloatingPointError(FpFlags::DIVIDE)
            );
            // Masked out index 1 (divide by 0) must succeed and leave 99.0 untouched!
            call_with(
                Ufunc::Divide,
                &[Arg::Array(&a), Arg::Array(&b)],
                Some(out.writer().unwrap()),
                Some(&mask),
                Casting::SameKind,
            )
            .unwrap();
        });
        assert_eq!(out.to_vec::<f64>(), Some(vec![0.5, 99.0, 0.75]));

        let warn_div = ErrState {
            divide: ErrAction::Warn,
            ..Default::default()
        };
        let (done, events) = capture_events(|| {
            with_errstate(warn_div, || {
                call(Ufunc::Divide, &[Arg::Array(&a), Arg::Array(&b)], None).unwrap()
            })
        });
        assert!(done.array.to_vec::<f64>().unwrap()[1].is_infinite());
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].flags, FpFlags::DIVIDE);

        with_errstate(
            ErrState {
                divide: ErrAction::Ignore,
                ..Default::default()
            },
            || {
                let d = call(Ufunc::Divide, &[Arg::Array(&a), Arg::Array(&b)], None).unwrap();
                assert!(d.array.to_vec::<f64>().unwrap()[1].is_infinite());
            },
        );

        // Explicit Casting::Unsafe vs Casting::Safe
        let mut out_i32 = Array::zeros(DType::I32, &[3], Order::C).unwrap();
        assert!(
            call_with(
                Ufunc::Divide,
                &[Arg::Array(&a), Arg::Float(2.0)],
                Some(out_i32.writer().unwrap()),
                None,
                Casting::Safe
            )
            .is_err()
        );
        call_with(
            Ufunc::Divide,
            &[Arg::Array(&a), Arg::Float(2.0)],
            Some(out_i32.writer().unwrap()),
            None,
            Casting::Unsafe,
        )
        .unwrap();
        assert_eq!(out_i32.to_vec::<i32>(), Some(vec![0, 1, 1]));

        let acc_in = arr(vec![1i32, 2, 3, 4], &[2, 2]);
        let acc_res = Ufunc::Add.accumulate(&acc_in, 1, None, None).unwrap();
        assert_eq!(acc_res.dtype(), DType::I64);
        assert_eq!(acc_res.to_vec::<i64>(), Some(vec![1, 3, 3, 7]));

        let x = arr(vec![1i32, 2], &[2]);
        let y = arr(vec![10i32, 20, 30], &[3]);
        let out_outer = Ufunc::Multiply
            .outer(&Arg::Array(&x), &Arg::Array(&y), None)
            .unwrap();
        assert_eq!(out_outer.shape(), &[2, 3]);
        assert_eq!(
            out_outer.to_vec::<i32>(),
            Some(vec![10, 20, 30, 20, 40, 60])
        );

        // at with duplicate indices!
        let mut target = arr(vec![10i32, 20, 30], &[3]);
        let idx = arr(vec![0i64, 0, -1, 0], &[4]);
        let vals = arr(vec![1i32, 2, 5, 3], &[4]);
        Ufunc::Add
            .at(target.writer().unwrap(), &idx, Some(&Arg::Array(&vals)))
            .unwrap();
        assert_eq!(target.to_vec::<i32>(), Some(vec![16, 20, 35]));

        let cond = arr(vec![RawBool(1), RawBool(0), RawBool(1)], &[3]);
        let ws = cond.where_select(&a, 0.5_f64).unwrap();
        assert_eq!(ws.to_vec::<f64>(), Some(vec![1.0, 0.5, 3.0]));
        let cl = a
            .clip(Some(Input::Float(1.5)), Some(Input::Float(2.5)), None)
            .unwrap();
        assert_eq!(cl.to_vec::<f64>(), Some(vec![1.5, 2.0, 2.5]));
    }

    #[test]
    fn high_dimensional_64d_ufunc() {
        let s64 = [1usize; MAX_NDIM];
        let a64 = Array::full(DType::F64, &s64, Scalar::F64(2.0), Order::C).unwrap();
        let b64 = Array::full(DType::F64, &s64, Scalar::F64(3.0), Order::C).unwrap();
        let res = call(Ufunc::Add, &[Arg::Array(&a64), Arg::Array(&b64)], None)
            .unwrap()
            .array;
        assert_eq!(res.ndim(), 64);
        assert_eq!(res.get_scalar(&[0; 64]).unwrap(), Scalar::F64(5.0));

        let mut s10_a = [1usize; 10];
        s10_a[2] = 2;
        let mut s10_b = [1usize; 10];
        s10_b[7] = 3;
        let a10 = Array::full(
            DType::C128,
            &s10_a,
            Scalar::C128(Complex::new(1.0, 2.0)),
            Order::C,
        )
        .unwrap();
        let b10 = Array::full(
            DType::C128,
            &s10_b,
            Scalar::C128(Complex::new(3.0, -1.0)),
            Order::C,
        )
        .unwrap();
        let c10 = call(Ufunc::Multiply, &[Arg::Array(&a10), Arg::Array(&b10)], None)
            .unwrap()
            .array;
        assert_eq!(c10.ndim(), 10);
        assert_eq!(c10.len(), 6);
        assert_eq!(
            c10.to_vec::<Complex<f64>>(),
            Some(vec![Complex::new(5.0, 5.0); 6])
        );
    }

    #[test]
    fn ldexp_divmod_frexp_modf() {
        let a = arr(vec![1.5f64, -2.25], &[2]);
        let exp = arr(vec![2i32, 3], &[2]);
        let l = ldexp(&[Arg::Array(&a), Arg::Array(&exp)], None).unwrap();
        assert_eq!(l.to_vec::<f64>(), Some(vec![6.0, -18.0]));
        assert!(ldexp(&[Arg::Array(&a), Arg::Int(i64::from(i32::MAX) + 1)], None).is_err());

        let x = arr(vec![7i32, -7, 7], &[3]);
        let y = arr(vec![3i32, 3, 0], &[3]);
        let (_, _, failed) = divmod(&[Arg::Array(&x), Arg::Array(&y)], None).unwrap();
        assert!(failed);
        let (q, r, failed) = divmod(&[Arg::Array(&x), Arg::Int(3)], None).unwrap();
        assert!(!failed);
        assert_eq!(q.to_vec::<i32>(), Some(vec![2, -3, 2]));
        assert_eq!(r.to_vec::<i32>(), Some(vec![1, 2, 1]));

        let f = arr(vec![1.5f32, -2.25], &[2]);
        let (m, e) = frexp(&f, None).unwrap();
        assert_eq!((m.dtype(), e.dtype()), (DType::F32, DType::I32));
        assert_eq!(m.to_vec::<f32>(), Some(vec![0.75, -0.5625]));
        assert_eq!(e.to_vec::<i32>(), Some(vec![1, 2]));

        let (frac, intg) = modf(&a, None).unwrap();
        assert_eq!(frac.to_vec::<f64>(), Some(vec![0.5, -0.25]));
        assert_eq!(intg.to_vec::<f64>(), Some(vec![1.0, -2.0]));
    }
}
