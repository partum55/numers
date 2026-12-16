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

use std::cmp::Ordering as CmpOrdering;
use std::ffi::CStr;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};

use crate::dtype::{Casting, DType, INTP, can_cast, promote_types};
use crate::err_state::{ErrAction, FpFlags, get_err, report};
use crate::error::{Error, Result};
use crate::kernels::complex::{Complex, ComplexFloat, cmp_complex};
use crate::kernels::element::{Bits, Cast, Element, Float, Integer, Number, RawBool};
use crate::kernels::walk::{binary, binary2, simd, unary, unary2, walk_par};
use crate::layout::{
    Dims, MAX_NDIM, Order, axis_order, broadcast_many, broadcast_strides, resolve_axis,
};
use crate::{Array, Scalar};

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

/// What a loop gets. Strides count elements.
struct Call<'a> {
    shape: &'a [usize],
    a: (*const u8, &'a [isize]),
    b: (*const u8, &'a [isize]),
    out: (*mut u8, &'a [isize]),
    mask: Option<(*const RawBool, &'a [isize])>,
    track_fp: bool,
}

/// Returns `(ok, fp_flag_bits)`.
type Loop = unsafe fn(&Call) -> (bool, u8);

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
}

impl SubnormalCheck for f32 {
    #[inline(always)]
    fn subnormal_val(self) -> bool {
        self.is_subnormal()
    }
}

impl SubnormalCheck for f64 {
    #[inline(always)]
    fn subnormal_val(self) -> bool {
        self.is_subnormal()
    }
}

#[inline]
fn check_unary_fp_real<F: Float + SubnormalCheck + Copy>(op: Ufunc, x: F, out: F) -> u8 {
    let mut f = 0u8;
    if !x.isnan() {
        if out.isnan() {
            f |= FpFlags::INVALID.bits();
        } else if out.isinf() && x.isfinite() {
            if matches!(
                op,
                Ufunc::Log
                    | Ufunc::Log2
                    | Ufunc::Log10
                    | Ufunc::Log1p
                    | Ufunc::Reciprocal
                    | Ufunc::Arctanh
            ) {
                f |= FpFlags::DIVIDE.bits();
            } else {
                f |= FpFlags::OVER.bits();
            }
        } else if x.isfinite()
            && x != F::default()
            && (float_underflow(out)
                || (out == F::default() && matches!(op, Ufunc::Exp | Ufunc::Exp2)))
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
        } else if out.isinf() && a.isfinite() && b.isfinite() {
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
            }
        } else if a.isfinite()
            && b.isfinite()
            && float_underflow(out)
            && !float_underflow(a)
            && !float_underflow(b)
        {
            f |= FpFlags::UNDER.bits();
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
        if out.is_nan() {
            f |= FpFlags::INVALID.bits();
        } else if out_inf && inputs_finite {
            let b_zero = b.re == T::ZERO && b.im == T::ZERO;
            let a_zero = a.re == T::ZERO && a.im == T::ZERO;
            if (matches!(op, Ufunc::Divide | Ufunc::TrueDivide) && b_zero)
                || (matches!(op, Ufunc::Power | Ufunc::FloatPower) && a_zero)
            {
                f |= FpFlags::DIVIDE.bits();
            } else {
                f |= FpFlags::OVER.bits();
            }
        }
    }
    f
}

unsafe fn one<A: Copy, O: Copy>(c: &Call, f: impl Fn(A) -> O + Sync) -> (bool, u8) {
    if let Some(m) = c.mask {
        // SAFETY: `call` validated shapes, strides, mask, and output writability.
        unsafe {
            walk_par(c.shape, [c.out.1, c.a.1, m.1], |at, len, step| {
                let (o, a, mp) = (
                    c.out.0.cast::<O>().offset(at[0]),
                    c.a.0.cast::<A>().offset(at[1]),
                    m.0.offset(at[2]),
                );
                for i in 0..len as isize {
                    if bool::from(*mp.offset(i * step[2])) {
                        o.offset(i * step[0]).write(f(*a.offset(i * step[1])));
                    }
                }
            });
        }
        return (true, 0);
    }
    // SAFETY: `call` checked arrays and strides.
    unsafe {
        unary(
            c.shape,
            (c.a.0.cast(), c.a.1),
            (c.out.0.cast::<O>(), c.out.1),
            f,
        )
    };
    (true, 0)
}

unsafe fn two<A: Copy, O: Copy>(c: &Call, f: impl Fn(A, A) -> O + Sync) -> (bool, u8) {
    if let Some(m) = c.mask {
        // SAFETY: `call` validated shapes, strides, mask, and output writability.
        unsafe {
            walk_par(c.shape, [c.out.1, c.a.1, c.b.1, m.1], |at, len, step| {
                let (o, a, b, mp) = (
                    c.out.0.cast::<O>().offset(at[0]),
                    c.a.0.cast::<A>().offset(at[1]),
                    c.b.0.cast::<A>().offset(at[2]),
                    m.0.offset(at[3]),
                );
                for i in 0..len as isize {
                    if bool::from(*mp.offset(i * step[3])) {
                        o.offset(i * step[0])
                            .write(f(*a.offset(i * step[1]), *b.offset(i * step[2])));
                    }
                }
            });
        }
        return (true, 0);
    }
    // SAFETY: `call` checked arrays and strides.
    unsafe {
        binary(
            c.shape,
            (c.a.0.cast(), c.a.1),
            (c.b.0.cast(), c.b.1),
            (c.out.0.cast::<O>(), c.out.1),
            f,
        )
    };
    (true, 0)
}

unsafe fn one_fp<A: Copy, O: Copy>(
    c: &Call,
    f: impl Fn(A) -> O + Sync,
    fp: impl Fn(A, O) -> u8 + Sync,
) -> (bool, u8) {
    if !c.track_fp {
        return unsafe { one::<A, O>(c, f) };
    }
    let flags = AtomicU8::new(0);
    if let Some(m) = c.mask {
        unsafe {
            walk_par(c.shape, [c.out.1, c.a.1, m.1], |at, len, step| {
                let (o, a, mp) = (
                    c.out.0.cast::<O>().offset(at[0]),
                    c.a.0.cast::<A>().offset(at[1]),
                    m.0.offset(at[2]),
                );
                let mut local = 0u8;
                for i in 0..len as isize {
                    if bool::from(*mp.offset(i * step[2])) {
                        let x = *a.offset(i * step[1]);
                        let y = f(x);
                        local |= fp(x, y);
                        o.offset(i * step[0]).write(y);
                    }
                }
                if local != 0 {
                    flags.fetch_or(local, Ordering::Relaxed);
                }
            });
        }
        return (true, flags.into_inner());
    }
    unsafe {
        unary::<A, O>(
            c.shape,
            (c.a.0.cast(), c.a.1),
            (c.out.0.cast::<O>(), c.out.1),
            |x| {
                let y = f(x);
                let fl = fp(x, y);
                if fl != 0 {
                    flags.fetch_or(fl, Ordering::Relaxed);
                }
                y
            },
        );
    }
    (true, flags.into_inner())
}

unsafe fn two_fp<A: Copy, O: Copy>(
    c: &Call,
    f: impl Fn(A, A) -> O + Sync,
    fp: impl Fn(A, A, O) -> u8 + Sync,
) -> (bool, u8) {
    if !c.track_fp {
        return unsafe { two::<A, O>(c, f) };
    }
    let flags = AtomicU8::new(0);
    if let Some(m) = c.mask {
        unsafe {
            walk_par(c.shape, [c.out.1, c.a.1, c.b.1, m.1], |at, len, step| {
                let (o, a, b, mp) = (
                    c.out.0.cast::<O>().offset(at[0]),
                    c.a.0.cast::<A>().offset(at[1]),
                    c.b.0.cast::<A>().offset(at[2]),
                    m.0.offset(at[3]),
                );
                let mut local = 0u8;
                for i in 0..len as isize {
                    if bool::from(*mp.offset(i * step[3])) {
                        let av = *a.offset(i * step[1]);
                        let bv = *b.offset(i * step[2]);
                        let y = f(av, bv);
                        local |= fp(av, bv, y);
                        o.offset(i * step[0]).write(y);
                    }
                }
                if local != 0 {
                    flags.fetch_or(local, Ordering::Relaxed);
                }
            });
        }
        return (true, flags.into_inner());
    }
    unsafe {
        binary::<A, A, O>(
            c.shape,
            (c.a.0.cast(), c.a.1),
            (c.b.0.cast(), c.b.1),
            (c.out.0.cast::<O>(), c.out.1),
            |a, b| {
                let y = f(a, b);
                let fl = fp(a, b, y);
                if fl != 0 {
                    flags.fetch_or(fl, Ordering::Relaxed);
                }
                y
            },
        );
    }
    (true, flags.into_inner())
}

/// A binary loop that checks integer or float failure conditions and records FP flags.
unsafe fn checked<A: Copy>(
    c: &Call,
    flag_fn: impl Fn(A, A, A) -> u8 + Sync,
    f: impl Fn(A, A) -> A + Sync,
) -> (bool, u8) {
    let failed = AtomicBool::new(false);
    let flags = AtomicU8::new(0);
    // SAFETY: `call` validated shapes, strides, and buffers.
    unsafe {
        two::<A, A>(c, |a, b| {
            let y = f(a, b);
            let fl = flag_fn(a, b, y);
            if fl != 0 {
                failed.store(true, Ordering::Relaxed);
                flags.fetch_or(fl, Ordering::Relaxed);
            }
            y
        });
    }
    (!failed.into_inner(), flags.into_inner())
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
    fn check_unary_fp(_op: Ufunc, _a: Self, _out: Self) -> u8 {
        0
    }
    fn check_binary_fp(_op: Ufunc, _a: Self, _b: Self, _out: Self) -> u8 {
        0
    }
}

impl RealLoopReport for f32 {
    const IS_REAL_FLOAT: bool = true;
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

        $(fn $of<T: $trait>(op: Ufunc) -> Option<(Loop, Out)> {
            Some(match op {
                $(Ufunc::$op => (ufuncs!(@loop $op $arity $f), Out::$out),)*
                _ => return None,
            })
        })*
    };
    (@inputs one) => { 1 };
    (@inputs one_fp) => { 1 };
    (@inputs one_num_fp) => { 1 };
    (@inputs $two:ident) => { 2 };
    (@loop $op:ident one $f:expr) => { |c| unsafe { one::<T, _>(c, $f) } };
    (@loop $op:ident two $f:expr) => { |c| unsafe { two::<T, _>(c, $f) } };
    (@loop $op:ident one_fp $f:expr) => {
        |c| unsafe { one_fp::<T, _>(c, $f, |a, o| T::check_unary_fp(Ufunc::$op, a, o)) }
    };
    (@loop $op:ident two_fp $f:expr) => {
        |c| unsafe { two_fp::<T, _>(c, $f, |a, b, o| T::check_binary_fp(Ufunc::$op, a, b, o)) }
    };
    (@loop $op:ident two_num_fp $f:expr) => {
        |c| unsafe {
            if T::IS_REAL_FLOAT {
                two_fp::<T, _>(c, $f, |a, b, o| T::check_binary_fp(Ufunc::$op, a, b, o))
            } else {
                two::<T, _>(c, $f)
            }
        }
    };
    (@loop $op:ident one_num_fp $f:expr) => {
        |c| unsafe {
            if T::IS_REAL_FLOAT {
                one_fp::<T, _>(c, $f, |a, o| T::check_unary_fp(Ufunc::$op, a, o))
            } else {
                one::<T, _>(c, $f)
            }
        }
    };
    (@loop $op:ident division $f:expr) => {
        |c| unsafe {
            if T::IS_REAL_FLOAT {
                two_fp::<T, _>(c, $f, |a, b, o| T::check_binary_fp(Ufunc::$op, a, b, o))
            } else {
                checked::<T>(c, int_div_flag, $f)
            }
        }
    };
    (@loop $op:ident fmod $f:expr) => {
        |c| unsafe {
            if T::IS_REAL_FLOAT {
                two_fp::<T, _>(c, $f, |a, b, o| T::check_binary_fp(Ufunc::$op, a, b, o))
            } else {
                checked::<T>(c, int_fmod_flag, $f)
            }
        }
    };
    (@loop $op:ident power $f:expr) => {
        |c| unsafe {
            if T::IS_REAL_FLOAT {
                two_fp::<T, _>(c, $f, |a, b, o| T::check_binary_fp(Ufunc::$op, a, b, o))
            } else {
                checked::<T>(c, int_power_flag, $f)
            }
        }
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
        FloorDivide = c"floor_divide" division Same, reports: T::floor_divide;
        Remainder = c"remainder" division Same, reports: T::remainder;
        Fmod = c"fmod" fmod Same, reports: T::fmod;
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
        FloatPower = c"float_power" two_fp Same, float, reports: T::power;
        Arctan2 = c"arctan2" two_fp Same, float, reports: T::arctan2;
        Hypot = c"hypot" two_fp Same, float, reports: T::hypot;
        Copysign = c"copysign" two Same, float: T::copysign;
        Heaviside = c"heaviside" two Same, float: T::heaviside;
        Logaddexp = c"logaddexp" two_fp Same, float, reports: T::logaddexp;
        Logaddexp2 = c"logaddexp2" two_fp Same, float, reports: T::logaddexp2;
        Nextafter = c"nextafter" two_fp Same, float, reports: T::nextafter;
        Spacing = c"spacing" one_fp Same, float, reports: T::spacing;
        Sqrt = c"sqrt" one_fp Same, float, reports: T::sqrt;
        Cbrt = c"cbrt" one_fp Same, float, reports: T::cbrt;
        Exp = c"exp" one_fp Same, float, reports: T::exp;
        Exp2 = c"exp2" one_fp Same, float, reports: T::exp2;
        Expm1 = c"expm1" one_fp Same, float, reports: T::expm1;
        Log = c"log" one_fp Same, float, reports: T::log;
        Log2 = c"log2" one_fp Same, float, reports: T::log2;
        Log10 = c"log10" one_fp Same, float, reports: T::log10;
        Log1p = c"log1p" one_fp Same, float, reports: T::log1p;
        Sin = c"sin" one_fp Same, float, reports: T::sin;
        Cos = c"cos" one_fp Same, float, reports: T::cos;
        Tan = c"tan" one_fp Same, float, reports: T::tan;
        Arcsin = c"arcsin" one_fp Same, float, reports: T::arcsin;
        Arccos = c"arccos" one_fp Same, float, reports: T::arccos;
        Arctan = c"arctan" one_fp Same, float, reports: T::arctan;
        Sinh = c"sinh" one_fp Same, float, reports: T::sinh;
        Cosh = c"cosh" one_fp Same, float, reports: T::cosh;
        Tanh = c"tanh" one_fp Same, float, reports: T::tanh;
        Arcsinh = c"arcsinh" one_fp Same, float, reports: T::arcsinh;
        Arccosh = c"arccosh" one_fp Same, float, reports: T::arccosh;
        Arctanh = c"arctanh" one_fp Same, float, reports: T::arctanh;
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
        Rint = c"rint" one Same: T::rint;
        Isnan = c"isnan" one Bool: |x| RawBool::from(x.isnan());
        Isinf = c"isinf" one Bool: |x| RawBool::from(x.isinf());
        Isfinite = c"isfinite" one Bool: |x| RawBool::from(x.isfinite());
    }
}

// ---------- Complex<T> ufunc math ----------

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
    if x.is_nan() || y.is_nan() {
        if x.is_infinite() {
            return (f64::INFINITY, y);
        }
        if y.is_infinite() {
            return (f64::INFINITY, f64::INFINITY);
        }
        return (f64::NAN, f64::NAN);
    }
    if x == 0.0 && y == 0.0 {
        return (0.0, y.copysign(0.0));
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
    if x == f64::NEG_INFINITY && y.is_finite() {
        return (0.0 * y.cos(), 0.0 * y.sin());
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

#[inline]
fn c64_log(x: f64, y: f64) -> (f64, f64) {
    (x.hypot(y).ln(), y.atan2(x))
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
        if yi == 0.0 && yr > 0.0 {
            return (0.0, 0.0);
        }
        if yi == 0.0 && yr < 0.0 {
            return (f64::INFINITY, 0.0);
        }
        return (f64::NAN, f64::NAN);
    }
    // Exact small integer exponent fast path.
    if yi == 0.0 && yr.fract() == 0.0 && yr.abs() <= 32.0 && xr.is_finite() && xi.is_finite() {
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

#[inline]
fn c64_tan(x: f64, y: f64) -> (f64, f64) {
    if y.abs() > 20.0 && y.is_finite() && x.is_finite() {
        return (0.0, y.signum());
    }
    let d = (2.0 * x).cos() + (2.0 * y).cosh();
    ((2.0 * x).sin() / d, (2.0 * y).sinh() / d)
}

#[inline]
fn c64_tanh(x: f64, y: f64) -> (f64, f64) {
    if x.abs() > 20.0 && x.is_finite() && y.is_finite() {
        return (x.signum(), 0.0);
    }
    let d = (2.0 * x).cosh() + (2.0 * y).cos();
    ((2.0 * x).sinh() / d, (2.0 * y).sin() / d)
}

#[inline]
fn c64_arcsinh(x: f64, y: f64) -> (f64, f64) {
    if x.is_nan() || y.is_nan() {
        return (f64::NAN, f64::NAN);
    }
    let neg = x.is_sign_negative();
    let (ax, ay) = if neg { (-x, -y) } else { (x, y) };
    let (re, im) = if ax > 1e150 || ay.abs() > 1e150 {
        let (lr, li) = c64_log(ax, ay);
        (lr + std::f64::consts::LN_2, li)
    } else if ax < 1e-4 && ay.abs() < 1e-4 {
        let z2r = ax * ax - ay * ay;
        let z2i = 2.0 * ax * ay;
        let (sr, si) = c64_sqrt(1.0 + z2r, z2i);
        let d = c_div(Complex::new(z2r, z2i), Complex::new(1.0 + sr, si));
        c64_log1p(ax + d.re, ay + d.im)
    } else {
        let z2r = ax * ax - ay * ay;
        let z2i = 2.0 * ax * ay;
        let (sr, si) = c64_sqrt(1.0 + z2r, z2i);
        c64_log(ax + sr, ay + si)
    };
    if neg { (-re, -im) } else { (re, im) }
}

#[inline]
fn c64_arcsin(x: f64, y: f64) -> (f64, f64) {
    let (wr, wi) = c64_arcsinh(-y, x);
    (wi, -wr)
}

#[inline]
fn c64_arccosh(x: f64, y: f64) -> (f64, f64) {
    if x.is_nan() || y.is_nan() {
        return (f64::NAN, f64::NAN);
    }
    if x.abs() > 1e150 || y.abs() > 1e150 {
        let (lr, li) = c64_log(x, y);
        return (lr + std::f64::consts::LN_2, li);
    }
    let (r1, i1) = c64_sqrt(x - 1.0, y);
    let (r2, i2) = c64_sqrt(x + 1.0, y);
    let pr = r1 * r2 - i1 * i2;
    let pi = r1 * i2 + i1 * r2;
    c64_log(x + pr, y + pi)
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
    if x.is_nan() || y.is_nan() {
        return (f64::NAN, f64::NAN);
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

fn find_complex<T: ComplexFloat + SubnormalCheck>(op: Ufunc) -> Option<(Loop, Out)> {
    use Ufunc::*;
    macro_rules! c1_fp {
        ($op_kind:ident, $f:expr) => {
            (
                |c| unsafe {
                    one_fp::<Complex<T>, Complex<T>>(c, $f, |a, o| {
                        check_unary_fp_complex(Ufunc::$op_kind, a, o)
                    })
                },
                Out::Same,
            )
        };
    }
    macro_rules! c2_fp {
        ($op_kind:ident, $f:expr) => {
            (
                |c| unsafe {
                    two_fp::<Complex<T>, Complex<T>>(c, $f, |a, b, o| {
                        check_binary_fp_complex(Ufunc::$op_kind, a, b, o)
                    })
                },
                Out::Same,
            )
        };
    }
    macro_rules! c1_raw {
        ($out:ident, $o:ty, $f:expr) => {
            (|c| unsafe { one::<Complex<T>, $o>(c, $f) }, Out::$out)
        };
    }
    macro_rules! c2_raw {
        ($out:ident, $o:ty, $f:expr) => {
            (|c| unsafe { two::<Complex<T>, $o>(c, $f) }, Out::$out)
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
        Absolute => c1_raw!(Real, T, Complex::abs),
        Square => c1_fp!(Square, |z| z * z),
        Reciprocal => c1_fp!(Reciprocal, |z| c_div(Complex::new(T::ONE, T::ZERO), z)),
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
        Sin => c1_fp!(Sin, |z| c_map(z, |x, y| (
            x.sin() * y.cosh(),
            x.cos() * y.sinh()
        ))),
        Cos => c1_fp!(Cos, |z| c_map(z, |x, y| (
            x.cos() * y.cosh(),
            -x.sin() * y.sinh()
        ))),
        Tan => c1_fp!(Tan, |z| c_map(z, c64_tan)),
        Sinh => c1_fp!(Sinh, |z| c_map(z, |x, y| (
            x.sinh() * y.cos(),
            x.cosh() * y.sin()
        ))),
        Cosh => c1_fp!(Cosh, |z| c_map(z, |x, y| (
            x.cosh() * y.cos(),
            x.sinh() * y.sin()
        ))),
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

/// Evaluates `$body` with `$t` as the Rust type of `$dtype`, one of the real types.
macro_rules! with_real {
    ($dtype:expr, $t:ident => $body:expr, $else:expr) => {
        match $dtype {
            DType::Bool => {
                type $t = RawBool;
                $body
            }
            DType::I8 => {
                type $t = i8;
                $body
            }
            DType::U8 => {
                type $t = u8;
                $body
            }
            DType::I16 => {
                type $t = i16;
                $body
            }
            DType::U16 => {
                type $t = u16;
                $body
            }
            DType::I32 => {
                type $t = i32;
                $body
            }
            DType::U32 => {
                type $t = u32;
                $body
            }
            DType::I64 => {
                type $t = i64;
                $body
            }
            DType::U64 => {
                type $t = u64;
                $body
            }
            DType::F32 => {
                type $t = f32;
                $body
            }
            DType::F64 => {
                type $t = f64;
                $body
            }
            _ => $else,
        }
    };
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
            DType::Bool => any!(RawBool: element bits),
            DType::I8 => any!(i8: element number bits integer),
            DType::U8 => any!(u8: element number bits integer),
            DType::I16 => any!(i16: element number bits integer),
            DType::U16 => any!(u16: element number bits integer),
            DType::I32 => any!(i32: element number bits integer),
            DType::U32 => any!(u32: element number bits integer),
            DType::I64 => any!(i64: element number bits integer),
            DType::U64 => any!(u64: element number bits integer),
            DType::F32 => any!(f32: element number float),
            DType::F64 => any!(f64: element number float),
            DType::C64 => find_complex::<f32>(self),
            DType::C128 => find_complex::<f64>(self),
            DType::Opaque { .. } => None,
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
        let (_, out) = self.find(run)?;
        let res = match out {
            Out::Same => run,
            Out::Bool => DType::Bool,
            Out::U8 => DType::U8,
            Out::Real => match run {
                DType::C64 => DType::F32,
                DType::C128 => DType::F64,
                d => d,
            },
        };
        Some((run, res))
    }

    /// Cumulative application of a binary ufunc along `axis` (`numpy.<ufunc>.accumulate`).
    pub fn accumulate(
        self,
        a: &Array,
        axis: isize,
        dtype: Option<DType>,
        out: Option<&Array>,
    ) -> Result<Array> {
        if self.inputs() != 2 {
            return Err(Error::InvalidValue);
        }
        let ax = resolve_axis(axis, a.ndim())?;
        let default_dt = match (self, a.dtype()) {
            (Ufunc::Add | Ufunc::Multiply, DType::Bool | DType::I8 | DType::I16 | DType::I32) => {
                DType::I64
            }
            (Ufunc::Add | Ufunc::Multiply, DType::U8 | DType::U16 | DType::U32) => DType::U64,
            _ => self
                .types_inputs(&[Input::Array(a), Input::Array(a)])
                .map(|(_, res)| res)
                .ok_or(Error::InvalidValue)?,
        };
        let acc_dt = dtype.unwrap_or(default_dt);
        if acc_dt.is_opaque() || self.find(acc_dt).is_none() {
            return Err(Error::InvalidValue);
        }
        if let Some(o) = out {
            if o.shape() != a.shape() {
                return Err(Error::ShapeMismatch);
            }
            if !o.is_writeable() {
                return Err(Error::ReadOnly);
            }
            if o.has_internal_overlap() || !can_cast(acc_dt, o.dtype(), Casting::SameKind) {
                return Err(Error::InvalidValue);
            }
        }

        let src = if a.dtype() == acc_dt {
            if let Some(o) = out
                && o.may_overlap(a)
            {
                a.copy(Order::C)
            } else {
                a.clone()
            }
        } else {
            a.astype(acc_dt)?
        };
        let target = if let Some(o) = out
            && o.dtype() == acc_dt
        {
            o.clone()
        } else {
            Array::alloc_k_order(acc_dt, a.shape(), &[a])?
        };

        if !src.is_empty() {
            let flags = accumulate_typed(self, &src, &target, ax)?;
            if self.reports() {
                report(
                    FpFlags::from_bits(flags),
                    self.name().to_str().unwrap_or("ufunc"),
                )?;
            }
        }

        if let Some(o) = out
            && o.dtype() != acc_dt
        {
            assign(o, &target)?;
            return Ok(o.clone());
        }
        Ok(target)
    }

    /// Outer application of a binary ufunc (`numpy.<ufunc>.outer`), producing shape
    /// `a.shape() ++ b.shape()`.
    pub fn outer(self, a: &Arg, b: &Arg, out: Option<&Array>) -> Result<Array> {
        self.outer_inputs(Input::from(*a), Input::from(*b), out)
    }

    /// Outer application of a binary ufunc on [`Input`] operands.
    pub fn outer_inputs(self, a: Input<'_>, b: Input<'_>, out: Option<&Array>) -> Result<Array> {
        if self.inputs() != 2 {
            return Err(Error::InvalidValue);
        }
        let na = match a {
            Input::Array(arr) => arr.ndim(),
            _ => 0,
        };
        let nb = match b {
            Input::Array(arr) => arr.ndim(),
            _ => 0,
        };
        if na + nb > MAX_NDIM {
            return Err(Error::TooManyDims(na + nb));
        }

        let a_view_owned;
        let a_arg = match a {
            Input::Array(arr) if nb > 0 => {
                let mut sh = Dims::filled(na + nb, 1)?;
                let mut st = vec![0isize; na + nb];
                sh[..na].copy_from_slice(arr.shape());
                st[..na].copy_from_slice(arr.strides());
                a_view_owned = arr.view(0, &sh, &st)?;
                Input::Array(&a_view_owned)
            }
            other => other,
        };
        let b_view_owned;
        let b_arg = match b {
            Input::Array(arr) if na > 0 => {
                let mut sh = Dims::filled(na + nb, 1)?;
                let mut st = vec![0isize; na + nb];
                sh[na..].copy_from_slice(arr.shape());
                st[na..].copy_from_slice(arr.strides());
                b_view_owned = arr.view(0, &sh, &st)?;
                Input::Array(&b_view_owned)
            }
            other => other,
        };
        let done = call_inputs(self, &[a_arg, b_arg], out, None, Casting::SameKind)?;
        Ok(done.array)
    }

    /// Unbuffered in-place ufunc application along axis 0 at `indices` (`numpy.<ufunc>.at`),
    /// supporting duplicate indices.
    pub fn at(self, a: &Array, indices: &Array, b: Option<&Arg>) -> Result<()> {
        self.at_input(a, indices, b.copied().map(Input::from))
    }

    /// Unbuffered in-place ufunc application along axis 0 using [`Input`].
    pub fn at_input(self, a: &Array, indices: &Array, b: Option<Input<'_>>) -> Result<()> {
        if !a.is_writeable() {
            return Err(Error::ReadOnly);
        }
        if a.ndim() == 0 || a.dtype().is_opaque() {
            return Err(Error::InvalidValue);
        }
        match (self.inputs(), b.is_some()) {
            (1, true) | (2, false) => return Err(Error::InvalidValue),
            _ => {}
        }

        let (run, res_dt) = match b {
            None => self
                .types_inputs(&[Input::Array(a)])
                .ok_or(Error::InvalidValue)?,
            Some(bv) => self
                .types_inputs(&[Input::Array(a), bv])
                .ok_or(Error::InvalidValue)?,
        };
        if !can_cast(res_dt, a.dtype(), Casting::SameKind) {
            return Err(Error::CastError {
                from: res_dt,
                to: a.dtype(),
            });
        }

        if indices.dtype() == DType::Bool {
            return self.at_bool_mask(a, indices, b, run);
        }
        if !indices.dtype().is_integer() {
            return Err(Error::InvalidValue);
        }

        let len0 = a.shape()[0];
        let idx_list = extract_axis0_indices(indices, len0)?;
        let mut target_shape = Vec::with_capacity(indices.ndim() + a.ndim() - 1);
        target_shape.extend_from_slice(indices.shape());
        target_shape.extend_from_slice(&a.shape()[1..]);
        if target_shape.len() > MAX_NDIM {
            return Err(Error::TooManyDims(target_shape.len()));
        }

        // Prepare `b` broadcasted to `indices.shape() ++ a.shape()[1..]`.
        let b_prep = match b {
            None => None,
            Some(bv) => Some(prepare_at_rhs(bv, &target_shape, a)?),
        };

        let tail_shape = &a.shape()[1..];
        let tail_len: usize = tail_shape.iter().product();
        let mut flags = 0u8;

        for (idx_i, &ax0_pos) in idx_list.iter().enumerate() {
            if tail_len == 0 {
                continue;
            }
            let mut coord = Dims::filled(a.ndim(), 0)?;
            coord[0] = ax0_pos;
            for t in 0..tail_len {
                unravel_tail(t, tail_shape, &mut coord[1..]);
                let cur = a.get_scalar(&coord)?;
                let rhs = match &b_prep {
                    None => Scalar::Bool(false),
                    Some(AtRhs::Scalar(s)) => *s,
                    Some(AtRhs::Array(arr)) => arr.item_flat(idx_i * tail_len + t)?,
                };
                let (out_val, fl) = eval_scalar_op(self, run, cur, rhs)?;
                flags |= fl;
                let casted = out_val.cast_checked(a.dtype())?;
                a.set_scalar(&coord, casted)?;
            }
        }
        if self.reports() || flags != 0 {
            report(
                FpFlags::from_bits(flags),
                self.name().to_str().unwrap_or("ufunc"),
            )?;
        }
        Ok(())
    }

    fn at_bool_mask(self, a: &Array, mask: &Array, b: Option<Input<'_>>, run: DType) -> Result<()> {
        if mask.ndim() > a.ndim() || mask.shape() != &a.shape()[..mask.ndim()] {
            return Err(Error::ShapeMismatch);
        }
        let mut n_true = 0usize;
        let mut mask_coords: Vec<Vec<usize>> = Vec::new();
        mask.for_each_scalar(|idx, s| {
            if s.to_bool() {
                n_true += 1;
                mask_coords.push(idx.to_vec());
            }
        })?;
        let mut sel_shape = Vec::with_capacity(1 + a.ndim() - mask.ndim());
        sel_shape.push(n_true);
        sel_shape.extend_from_slice(&a.shape()[mask.ndim()..]);

        let b_prep = match b {
            None => None,
            Some(bv) => Some(prepare_at_rhs(bv, &sel_shape, a)?),
        };
        let tail_shape = &a.shape()[mask.ndim()..];
        let tail_len: usize = tail_shape.iter().product();
        let mut flags = 0u8;

        for (i, prefix) in mask_coords.iter().enumerate() {
            let mut coord = Dims::filled(a.ndim(), 0)?;
            coord[..prefix.len()].copy_from_slice(prefix);
            for t in 0..tail_len {
                unravel_tail(t, tail_shape, &mut coord[prefix.len()..]);
                let cur = a.get_scalar(&coord)?;
                let rhs = match &b_prep {
                    None => Scalar::Bool(false),
                    Some(AtRhs::Scalar(s)) => *s,
                    Some(AtRhs::Array(arr)) => arr.item_flat(i * tail_len + t)?,
                };
                let (out_val, fl) = eval_scalar_op(self, run, cur, rhs)?;
                flags |= fl;
                let casted = out_val.cast_checked(a.dtype())?;
                a.set_scalar(&coord, casted)?;
            }
        }
        if self.reports() || flags != 0 {
            report(
                FpFlags::from_bits(flags),
                self.name().to_str().unwrap_or("ufunc"),
            )?;
        }
        Ok(())
    }
}

enum AtRhs {
    Scalar(Scalar),
    Array(Array),
}

fn prepare_at_rhs(bv: Input<'_>, target_shape: &[usize], a: &Array) -> Result<AtRhs> {
    Ok(match bv {
        Input::Array(arr) => {
            let bc = arr.broadcast_to(target_shape)?;
            if bc.may_overlap(a) {
                AtRhs::Array(bc.copy(Order::C))
            } else {
                AtRhs::Array(bc)
            }
        }
        Input::Scalar(s) => AtRhs::Scalar(s),
        Input::Int(v) => AtRhs::Scalar(Scalar::I64(v)),
        Input::Float(v) => AtRhs::Scalar(Scalar::F64(v)),
        Input::Complex(v) => AtRhs::Scalar(Scalar::C128(v)),
    })
}

fn extract_axis0_indices(indices: &Array, len: usize) -> Result<Vec<usize>> {
    let mut out = Vec::with_capacity(indices.len());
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
            err = Some(Error::IndexOutOfRange { index: raw, len });
        } else {
            out.push(norm as usize);
        }
    })?;
    if let Some(e) = err {
        return Err(e);
    }
    Ok(out)
}

fn unravel_tail(mut flat: usize, shape: &[usize], out: &mut [usize]) {
    for (slot, &dim) in out.iter_mut().zip(shape.iter()).rev() {
        *slot = flat % dim;
        flat /= dim;
    }
}

fn eval_scalar_op(op: Ufunc, run: DType, a: Scalar, b: Scalar) -> Result<(Scalar, u8)> {
    let sa = Array::from_scalar(a.cast_unsafe(run)?)?;
    let res = if op.inputs() == 1 {
        call_inputs(op, &[Input::Array(&sa)], None, None, Casting::Unsafe)?
    } else {
        let sb = Array::from_scalar(b.cast_unsafe(run)?)?;
        call_inputs(
            op,
            &[Input::Array(&sa), Input::Array(&sb)],
            None,
            None,
            Casting::Unsafe,
        )?
    };
    let flags = if res.failed {
        FpFlags::INVALID.bits()
    } else {
        0
    };
    Ok((res.array.get_scalar(&[])?, flags))
}

fn accumulate_typed(op: Ufunc, src: &Array, dst: &Array, axis: usize) -> Result<u8> {
    let mut flags = 0u8;
    let ax = axis as isize;
    macro_rules! run_real_acc {
        ($t:ty, $apply:expr) => {{
            let mut rows = Vec::new();
            src.for_each_row::<$t>(ax, |_, row| {
                let mut out_row = Vec::with_capacity(row.len());
                let mut acc = row[0];
                out_row.push(acc);
                for &x in &row[1..] {
                    let (next, fl) = $apply(acc, x);
                    flags |= fl;
                    acc = next;
                    out_row.push(acc);
                }
                rows.push(out_row);
            })?;
            let mut i = 0usize;
            dst.for_each_row_mut::<$t>(ax, |_, out_row| {
                out_row.copy_from_slice(&rows[i]);
                i += 1;
            })?;
        }};
    }
    macro_rules! dispatch_num {
        ($t:ty, $is_flt:expr) => {
            run_real_acc!($t, |a: $t, b: $t| {
                let y = match op {
                    Ufunc::Add => a.add(b),
                    Ufunc::Subtract => a.subtract(b),
                    Ufunc::Multiply => a.multiply(b),
                    Ufunc::Maximum => a.maximum(b),
                    Ufunc::Minimum => a.minimum(b),
                    Ufunc::Fmax => a.fmax(b),
                    Ufunc::Fmin => a.fmin(b),
                    Ufunc::FloorDivide => a.floor_divide(b),
                    Ufunc::Remainder => a.remainder(b),
                    Ufunc::Fmod => a.fmod(b),
                    Ufunc::Power => a.power(b),
                    _ => return (a, 0),
                };
                (y, 0u8)
            })
        };
    }

    match src.dtype() {
        DType::Bool => run_real_acc!(RawBool, |a: RawBool, b: RawBool| {
            let y = match op {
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
                _ => a,
            };
            (y, 0u8)
        }),
        DType::I8 => dispatch_num!(i8, false),
        DType::U8 => dispatch_num!(u8, false),
        DType::I16 => dispatch_num!(i16, false),
        DType::U16 => dispatch_num!(u16, false),
        DType::I32 => dispatch_num!(i32, false),
        DType::U32 => dispatch_num!(u32, false),
        DType::I64 => dispatch_num!(i64, false),
        DType::U64 => dispatch_num!(u64, false),
        DType::F32 => run_real_acc!(f32, |a: f32, b: f32| {
            let y = eval_float_acc(op, a, b);
            (y, check_binary_fp_real(op, a, b, y))
        }),
        DType::F64 => run_real_acc!(f64, |a: f64, b: f64| {
            let y = eval_float_acc(op, a, b);
            (y, check_binary_fp_real(op, a, b, y))
        }),
        DType::C64 => run_real_acc!(Complex<f32>, |a: Complex<f32>, b: Complex<f32>| {
            let y = eval_complex_acc(op, a, b);
            (y, check_binary_fp_complex(op, a, b, y))
        }),
        DType::C128 => run_real_acc!(Complex<f64>, |a: Complex<f64>, b: Complex<f64>| {
            let y = eval_complex_acc(op, a, b);
            (y, check_binary_fp_complex(op, a, b, y))
        }),
        DType::Opaque { .. } => return Err(Error::InvalidValue),
    }
    // Check bitwise / integer-only ops on integer arrays cleanly via scalar fallback if needed.
    if matches!(
        op,
        Ufunc::BitwiseAnd
            | Ufunc::BitwiseOr
            | Ufunc::BitwiseXor
            | Ufunc::LeftShift
            | Ufunc::RightShift
            | Ufunc::Gcd
            | Ufunc::Lcm
    ) && src.dtype().is_integer()
    {
        return accumulate_via_scalar(op, src, dst, axis);
    }
    Ok(flags)
}

fn eval_float_acc<F: Float + Copy>(op: Ufunc, a: F, b: F) -> F {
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
        _ => a,
    }
}

fn eval_complex_acc<T: ComplexFloat>(op: Ufunc, a: Complex<T>, b: Complex<T>) -> Complex<T> {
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
        _ => a,
    }
}

fn accumulate_via_scalar(op: Ufunc, src: &Array, dst: &Array, axis: usize) -> Result<u8> {
    let dt = src.dtype();
    let n = src.shape()[axis];
    if n == 0 {
        return Ok(0);
    }
    let mut flags = 0u8;
    let total = src.len() / n;
    let mut tail_shape = src.shape().to_vec();
    tail_shape.remove(axis);
    for outer in 0..total {
        let mut idx = vec![0usize; src.ndim()];
        let mut rem = outer;
        for ax in (0..src.ndim()).rev() {
            if ax == axis {
                continue;
            }
            idx[ax] = rem % src.shape()[ax];
            rem /= src.shape()[ax];
        }
        idx[axis] = 0;
        let mut acc = src.get_scalar(&idx)?;
        dst.set_scalar(&idx, acc)?;
        for k in 1..n {
            idx[axis] = k;
            let rhs = src.get_scalar(&idx)?;
            let (next, fl) = eval_scalar_op(op, dt, acc, rhs)?;
            flags |= fl;
            acc = next;
            dst.set_scalar(&idx, acc)?;
        }
    }
    Ok(flags)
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
        DType::F32 => 9,
        DType::F64 => 10,
        DType::C64 => 11,
        DType::C128 => 12,
        DType::Opaque { .. } => u8::MAX,
    }
}

pub(crate) fn is_float(d: DType) -> bool {
    matches!(d, DType::F32 | DType::F64)
}

/// The float type in which NumPy computes `sqrt` and similar ufuncs (`None` for float16).
pub(crate) fn to_float(d: DType) -> Option<DType> {
    match d {
        DType::Bool | DType::I8 | DType::U8 => None,
        DType::I16 | DType::U16 | DType::F32 => Some(DType::F32),
        DType::C64 => Some(DType::C64),
        DType::C128 => Some(DType::C128),
        _ => Some(DType::F64),
    }
}

/// The common type of [`Arg`] inputs for `op`.
pub(crate) fn common(op: Ufunc, args: &[Arg]) -> Option<DType> {
    let inputs: Vec<Input<'_>> = args.iter().map(Input::from).collect();
    common_inputs(op, &inputs)
}

pub(crate) fn common_inputs(op: Ufunc, args: &[Input]) -> Option<DType> {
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
                if dtype == DType::F32 {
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

/// Writes a Python number into `slot` as `dtype` (real types only).
pub(crate) fn write_scalar(arg: Arg, dtype: DType, slot: &mut u64) -> Result<()> {
    let mut wide = [*slot, 0u64];
    write_input_scalar(Input::from(arg), dtype, &mut wide)?;
    *slot = wide[0];
    Ok(())
}

fn write_input_scalar(arg: Input, dtype: DType, slot: &mut [u64; 2]) -> Result<()> {
    let ptr = slot.as_mut_ptr().cast::<u8>();
    match arg {
        Input::Array(_) => Err(Error::InvalidValue),
        Input::Scalar(s) => {
            let casted = s.cast_unsafe(dtype)?;
            // SAFETY: `slot` is `[u64; 2]` (16 bytes, 8-byte aligned), wide enough for every DType.
            unsafe { casted.write_to(ptr) };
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
            // SAFETY: `slot` holds up to 16 aligned bytes.
            unsafe { s.write_to(ptr) };
            Ok(())
        }
        Input::Float(x) => {
            if dtype.is_complex() {
                let s = if dtype == DType::C64 {
                    Scalar::C64(Complex::new(x as f32, 0.0))
                } else {
                    Scalar::C128(Complex::new(x, 0.0))
                };
                // SAFETY: `slot` holds up to 16 aligned bytes.
                unsafe { s.write_to(ptr) };
                return Ok(());
            }
            with_real!(
                dtype,
                T => {
                    // SAFETY: `slot` is 8-byte aligned and at least as wide as every real `T`.
                    unsafe { ptr.cast::<T>().write(Cast::<T>::cast(x)) };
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
                // SAFETY: `slot` holds up to 16 aligned bytes.
                unsafe { s.write_to(ptr) };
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
                    // SAFETY: `slot` is 8-byte aligned and at least as wide as every real `T`.
                    unsafe { ptr.cast::<T>().write(v) };
                    Ok(())
                },
                Err(Error::InvalidValue)
            )
        }
    }
}

/// Casts `len` elements of `src` (with element stride `step`) from `from` to `to` into `dst`.
///
/// # Safety
/// `src` must be valid for `len` elements separated by `step`; `dst` must be writable for `len`
/// contiguous elements of `to`.
unsafe fn cast_1d(from: DType, to: DType, src: *const u8, step: isize, dst: *mut u8, len: usize) {
    if !from.is_complex() && !to.is_complex() {
        with_real!(to, O => with_real!(from, I => {
            let src = src.cast::<I>();
            let dst = dst.cast::<O>();
            simd(#[inline(always)] || unsafe {
                if step == 1 {
                    for i in 0..len {
                        dst.add(i).write(Cast::<O>::cast(*src.add(i)));
                    }
                } else if step == 0 {
                    let v: O = Cast::<O>::cast(*src);
                    for i in 0..len {
                        dst.add(i).write(v);
                    }
                } else {
                    for i in 0..len as isize {
                        dst.offset(i).write(Cast::<O>::cast(*src.offset(i * step)));
                    }
                }
            });
        }, ()), ());
        return;
    }
    // Complex conversions
    for i in 0..len as isize {
        unsafe {
            let s = Scalar::read_from(from, src.offset(i * step * from.size() as isize))
                .expect("valid numeric dtype");
            let c = s.cast_unsafe(to).expect("valid numeric cast");
            c.write_to(dst.offset(i * to.size() as isize));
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
        let out = Array::alloc_k_order(dtype, self.shape(), &[self])?;
        assign(&out, self)?;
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
        out: Option<&Array>,
    ) -> Result<Array> {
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
    if cond.dtype().is_opaque() {
        return Err(Error::InvalidValue);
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
            cond_bool.map_ternary_into::<RawBool, $t, $t, $t>(&x_arr, &y_arr, &out, |c, a, b| {
                if bool::from(c) { a } else { b }
            })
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
        DType::F32 => go!(f32)?,
        DType::F64 => go!(f64)?,
        DType::C64 => go!(Complex<f32>)?,
        DType::C128 => go!(Complex<f64>)?,
        DType::Opaque { .. } => return Err(Error::InvalidValue),
    }
    Ok(out)
}

fn clip_impl(
    a: &Array,
    low: Option<Input<'_>>,
    high: Option<Input<'_>>,
    out: Option<&Array>,
) -> Result<Array> {
    if a.dtype().is_opaque() {
        return Err(Error::InvalidValue);
    }
    match (low, high) {
        (None, None) => {
            let res = a.copy_with(crate::layout::CopyOrder::K);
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
                assign(o, &res)?;
                return Ok(o.clone());
            }
            Ok(res)
        }
        (Some(lo), None) => {
            let done = call_inputs(
                Ufunc::Maximum,
                &[Input::Array(a), lo],
                out,
                None,
                Casting::SameKind,
            )?;
            Ok(done.array)
        }
        (None, Some(hi)) => {
            let done = call_inputs(
                Ufunc::Minimum,
                &[Input::Array(a), hi],
                out,
                None,
                Casting::SameKind,
            )?;
            Ok(done.array)
        }
        (Some(lo), Some(hi)) => {
            let args = [Input::Array(a), lo, hi];
            let dtype = common_inputs(Ufunc::Maximum, &args).ok_or(Error::InvalidValue)?;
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
                        a_arr.map_ternary_into::<$t, $t, $t, $t>(
                            &lo_arr,
                            &hi_arr,
                            &target,
                            Element::clip,
                        )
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
                    DType::F32 => go_real!(f32)?,
                    DType::F64 => go_real!(f64)?,
                    DType::C64 => a_arr
                        .map_ternary_into::<Complex<f32>, Complex<f32>, Complex<f32>, Complex<f32>>(
                            &lo_arr,
                            &hi_arr,
                            &target,
                            |x, l, h| c_extreme(c_extreme(x, l, true, false), h, false, false),
                        )?,
                    DType::C128 => a_arr
                        .map_ternary_into::<Complex<f64>, Complex<f64>, Complex<f64>, Complex<f64>>(
                            &lo_arr,
                            &hi_arr,
                            &target,
                            |x, l, h| c_extreme(c_extreme(x, l, true, false), h, false, false),
                        )?,
                    DType::Opaque { .. } => return Err(Error::InvalidValue),
                }
            }
            if let Some(o) = out
                && o.dtype() != dtype
            {
                assign(o, &target)?;
                return Ok(o.clone());
            }
            Ok(target)
        }
    }
}

fn materialize_input(inp: Input<'_>, dtype: DType) -> Result<Array> {
    match inp {
        Input::Array(a) => a.astype(dtype),
        other => {
            let mut slot = [0u64; 2];
            write_input_scalar(other, dtype, &mut slot)?;
            // SAFETY: `write_input_scalar` wrote a valid initialized element of `dtype`.
            let s = unsafe { Scalar::read_from(dtype, slot.as_ptr().cast::<u8>()) }?;
            Array::from_scalar(s)
        }
    }
}

/// Copies `src` into `dst` of the same shape, casting each element (`casting="unsafe"`).
pub fn assign(dst: &Array, src: &Array) -> Result<()> {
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
    let src_detached = if dst.may_overlap(src) && !dst.same_layout(src) {
        std::borrow::Cow::Owned(src.copy(Order::C))
    } else {
        std::borrow::Cow::Borrowed(src)
    };
    let s_ref = src_detached.as_ref();

    if !dst.dtype().is_complex() && !s_ref.dtype().is_complex() {
        let n = dst.ndim();
        let (sd, ss) = (dst.element_strides(), s_ref.element_strides());
        return with_real!(dst.dtype(), O => with_real!(s_ref.dtype(), I => {
            // SAFETY: `s_ref` was detached if it overlapped `dst` incompatibly; `dst` is writeable.
            unsafe {
                unary(
                    dst.shape(),
                    (s_ref.as_ptr().cast_const().cast::<I>(), &ss[..n]),
                    (dst.as_ptr().cast::<O>(), &sd[..n]),
                    |x: I| -> O { Cast::<O>::cast(x) },
                )
            };
            Ok(())
        }, Err(Error::InvalidValue)), Err(Error::InvalidValue));
    }

    // Complex source or destination: use `map_unary_into` safely.
    macro_rules! c_cast_to_real {
        ($src_c:ty, $dst_t:ty) => {
            s_ref.map_unary_into::<$src_c, $dst_t>(dst, |z| Cast::<$dst_t>::cast(z.re))
        };
    }
    macro_rules! real_cast_to_c {
        ($src_t:ty, $dst_f:ty) => {
            s_ref.map_unary_into::<$src_t, Complex<$dst_f>>(dst, |x| {
                Complex::new(Cast::<$dst_f>::cast(x), 0.0 as $dst_f)
            })
        };
    }

    match (s_ref.dtype(), dst.dtype()) {
        (DType::C64, DType::C64) => s_ref.map_unary_into::<Complex<f32>, Complex<f32>>(dst, |z| z),
        (DType::C128, DType::C128) => {
            s_ref.map_unary_into::<Complex<f64>, Complex<f64>>(dst, |z| z)
        }
        (DType::C64, DType::C128) => s_ref.map_unary_into::<Complex<f32>, Complex<f64>>(dst, |z| {
            Complex::new(f64::from(z.re), f64::from(z.im))
        }),
        (DType::C128, DType::C64) => s_ref.map_unary_into::<Complex<f64>, Complex<f32>>(dst, |z| {
            Complex::new(z.re as f32, z.im as f32)
        }),
        (DType::C64, DType::Bool) => s_ref.map_unary_into::<Complex<f32>, RawBool>(dst, |z| {
            RawBool::from(z.re != 0.0 || z.im != 0.0)
        }),
        (DType::C128, DType::Bool) => s_ref.map_unary_into::<Complex<f64>, RawBool>(dst, |z| {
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
pub fn call(op: Ufunc, args: &[Arg], out: Option<&Array>) -> Result<Done> {
    call_with(op, args, out, None, Casting::SameKind)
}

/// `op(*args)`, into optional `out`, masked by optional boolean `where_mask`, with `casting`.
pub fn call_with(
    op: Ufunc,
    args: &[Arg],
    out: Option<&Array>,
    where_mask: Option<&Array>,
    casting: Casting,
) -> Result<Done> {
    let inputs: Vec<Input<'_>> = args.iter().map(Input::from).collect();
    call_inputs(op, &inputs, out, where_mask, casting)
}

/// Like [`call_with`], accepting extended [`Input`] operands (`Scalar`, `Complex`, `Array`, etc.).
pub fn call_inputs(
    op: Ufunc,
    args: &[Input],
    out: Option<&Array>,
    where_mask: Option<&Array>,
    casting: Casting,
) -> Result<Done> {
    if args.len() != op.inputs() {
        return Err(Error::InvalidValue);
    }
    let (run, result) = op.types_inputs(args).ok_or(Error::InvalidValue)?;
    let (f, _) = op.find(run).ok_or(Error::InvalidValue)?;

    if let Some(m) = where_mask
        && m.dtype() != DType::Bool
        && !can_cast(m.dtype(), DType::Bool, casting)
    {
        return Err(Error::CastError {
            from: m.dtype(),
            to: DType::Bool,
        });
    }

    let mut scalars = [[0u64; 2]; 2];
    let mut ptrs = [std::ptr::null::<u8>(); 2];
    let mut src_dtypes = [run; 2];
    let mut arg_shapes: [&[usize]; 2] = [&[], &[]];
    let mut raw_strides = [[0isize; MAX_NDIM]; 2];
    let mut needs_cast = [false; 2];

    for i in 0..args.len() {
        match args[i] {
            Input::Array(a) => {
                ptrs[i] = a.as_ptr().cast_const();
                src_dtypes[i] = a.dtype();
                arg_shapes[i] = a.shape();
                raw_strides[i] = a.element_strides_buf();
                needs_cast[i] = a.dtype() != run;
            }
            other => {
                write_input_scalar(other, run, &mut scalars[i])?;
                ptrs[i] = scalars[i].as_ptr().cast();
            }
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
    let ndim = shape.len();

    let mut strides = [[0isize; MAX_NDIM]; 2];
    for i in 0..args.len() {
        let bs = broadcast_strides(arg_shapes[i], &raw_strides[i][..arg_shapes[i].len()], shape)?;
        strides[i][..ndim].copy_from_slice(&bs);
    }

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
            Some(mb_bool.copy(Order::C))
        } else {
            Some(mb_bool)
        }
    } else {
        None
    };

    if let Some(o) = out {
        if o.shape() != shape {
            return Err(Error::ShapeMismatch);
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
            if let Some(m) = &mask_owned {
                assign_masked(o, &done.array, m)?;
            } else {
                assign(o, &done.array)?;
            }
            return Ok(Done {
                array: o.clone(),
                failed: done.failed,
            });
        }
    }

    let target = if let Some(o) = out {
        o.clone()
    } else {
        let mut k_inputs: Vec<&Array> = Vec::with_capacity(3);
        for a in args {
            if let Input::Array(arr) = a {
                k_inputs.push(arr);
            }
        }
        if let Some(m) = where_mask {
            k_inputs.push(m);
        }
        Array::alloc_k_order(result, shape, &k_inputs)?
    };

    let mask_strides = mask_owned.as_ref().map(|m| m.element_strides());
    let mask_ptr = mask_owned.as_ref().map(|m| {
        (
            m.as_ptr().cast_const().cast::<RawBool>(),
            &mask_strides.as_ref().unwrap()[..ndim],
        )
    });
    let track_fp = op.reports() && fp_tracking_enabled();

    let so = target.element_strides();
    let (ok, fp_bits) = if target.is_empty() {
        (true, 0u8)
    } else if !needs_cast[0] && !needs_cast[last] {
        let c = Call {
            shape,
            a: (ptrs[0], &strides[0][..ndim]),
            b: (ptrs[last], &strides[last][..ndim]),
            out: (target.as_ptr(), &so[..ndim]),
            mask: mask_ptr,
            track_fp,
        };
        // SAFETY: dtypes and strides match `shape`; `target` has no incompatible overlap.
        unsafe { f(&c) }
    } else if mask_ptr.is_some() {
        // Materialize cast inputs once when masked so mask filtering stays exact and simple.
        let ca = if needs_cast[0] {
            if let Input::Array(a) = args[0] {
                Some(a.astype(run)?)
            } else {
                None
            }
        } else {
            None
        };
        let cb = if args.len() == 2 && needs_cast[1] {
            if let Input::Array(b) = args[1] {
                Some(b.astype(run)?)
            } else {
                None
            }
        } else {
            None
        };
        let pa = ca.as_ref().map_or(ptrs[0], |a| a.as_ptr().cast_const());
        let pb = cb.as_ref().map_or(ptrs[last], |b| b.as_ptr().cast_const());
        let sa_buf;
        let sa = if let Some(a) = &ca {
            sa_buf = broadcast_strides(a.shape(), &a.element_strides(), shape)?;
            &*sa_buf
        } else {
            &strides[0][..ndim]
        };
        let sb_buf;
        let sb = if let Some(b) = &cb {
            sb_buf = broadcast_strides(b.shape(), &b.element_strides(), shape)?;
            &*sb_buf
        } else {
            &strides[last][..ndim]
        };
        let c = Call {
            shape,
            a: (pa, sa),
            b: (pb, sb),
            out: (target.as_ptr(), &so[..ndim]),
            mask: mask_ptr,
            track_fp,
        };
        // SAFETY: cast inputs match `run` and do not alias `target`.
        unsafe { f(&c) }
    } else {
        // Unmasked L1 chunked cast-on-the-fly path (supports up to 16-byte C128 via `[u64; 2]`).
        const CHUNK: usize = 1024;
        let out_size = result.size() as isize;
        let in_size = run.size() as isize;
        let ok = AtomicBool::new(true);
        let fp_acc = AtomicU8::new(0);
        if args.len() == 1 {
            // SAFETY: `target` is non-overlapping (or identical with same dtype, excluded above).
            unsafe {
                walk_par(
                    shape,
                    [&so[..ndim], &strides[0][..ndim]],
                    |at, len, step| {
                        let mut buf = [[0u64; 2]; CHUNK];
                        let buf_ptr = buf.as_mut_ptr().cast::<u8>();
                        let mut done = 0usize;
                        while done < len {
                            let n = (len - done).min(CHUNK);
                            let a_ptr = ptrs[0].offset(
                                (at[1] + done as isize * step[1]) * src_dtypes[0].size() as isize,
                            );
                            let o_ptr = target
                                .as_ptr()
                                .offset((at[0] + done as isize * step[0]) * out_size);
                            cast_1d(src_dtypes[0], run, a_ptr, step[1], buf_ptr, n);
                            let c = Call {
                                shape: &[n],
                                a: (buf_ptr, &[1]),
                                b: (buf_ptr, &[1]),
                                out: (o_ptr, &[step[0]]),
                                mask: None,
                                track_fp,
                            };
                            let (step_ok, fl) = f(&c);
                            if !step_ok {
                                ok.store(false, Ordering::Relaxed);
                            }
                            if fl != 0 {
                                fp_acc.fetch_or(fl, Ordering::Relaxed);
                            }
                            done += n;
                        }
                    },
                );
            }
        } else {
            // SAFETY: `target` does not alias any input needing cast (`direct` checked above).
            unsafe {
                walk_par(
                    shape,
                    [&so[..ndim], &strides[0][..ndim], &strides[1][..ndim]],
                    |at, len, step| {
                        let mut buf_a = [[0u64; 2]; CHUNK];
                        let mut buf_b = [[0u64; 2]; CHUNK];
                        let pa_buf = buf_a.as_mut_ptr().cast::<u8>();
                        let pb_buf = buf_b.as_mut_ptr().cast::<u8>();
                        if needs_cast[0] && step[1] == 0 {
                            let a_ptr = ptrs[0].offset(at[1] * src_dtypes[0].size() as isize);
                            cast_1d(src_dtypes[0], run, a_ptr, 0, pa_buf, 1);
                        }
                        if needs_cast[1] && step[2] == 0 {
                            let b_ptr = ptrs[1].offset(at[2] * src_dtypes[1].size() as isize);
                            cast_1d(src_dtypes[1], run, b_ptr, 0, pb_buf, 1);
                        }
                        let mut done = 0usize;
                        while done < len {
                            let n = (len - done).min(CHUNK);
                            let (a_ptr, sa) = if !needs_cast[0] {
                                (
                                    ptrs[0].offset((at[1] + done as isize * step[1]) * in_size),
                                    step[1],
                                )
                            } else if step[1] == 0 {
                                (pa_buf.cast_const(), 0)
                            } else {
                                let src = ptrs[0].offset(
                                    (at[1] + done as isize * step[1])
                                        * src_dtypes[0].size() as isize,
                                );
                                cast_1d(src_dtypes[0], run, src, step[1], pa_buf, n);
                                (pa_buf.cast_const(), 1)
                            };
                            let (b_ptr, sb) = if !needs_cast[1] {
                                (
                                    ptrs[1].offset((at[2] + done as isize * step[2]) * in_size),
                                    step[2],
                                )
                            } else if step[2] == 0 {
                                (pb_buf.cast_const(), 0)
                            } else {
                                let src = ptrs[1].offset(
                                    (at[2] + done as isize * step[2])
                                        * src_dtypes[1].size() as isize,
                                );
                                cast_1d(src_dtypes[1], run, src, step[2], pb_buf, n);
                                (pb_buf.cast_const(), 1)
                            };
                            let o_ptr = target
                                .as_ptr()
                                .offset((at[0] + done as isize * step[0]) * out_size);
                            let c = Call {
                                shape: &[n],
                                a: (a_ptr, &[sa]),
                                b: (b_ptr, &[sb]),
                                out: (o_ptr, &[step[0]]),
                                mask: None,
                                track_fp,
                            };
                            let (step_ok, fl) = f(&c);
                            if !step_ok {
                                ok.store(false, Ordering::Relaxed);
                            }
                            if fl != 0 {
                                fp_acc.fetch_or(fl, Ordering::Relaxed);
                            }
                            done += n;
                        }
                    },
                );
            }
        }
        (ok.into_inner(), fp_acc.into_inner())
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

fn assign_masked(dst: &Array, src: &Array, mask: &Array) -> Result<()> {
    let casted = if src.dtype() == dst.dtype() {
        src.clone()
    } else {
        src.astype(dst.dtype())?
    };
    macro_rules! go {
        ($t:ty) => {
            dst.map_ternary_into::<$t, $t, RawBool, $t>(&casted, mask, dst, |old, new, m| {
                if bool::from(m) { new } else { old }
            })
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
        DType::F32 => go!(f32),
        DType::F64 => go!(f64),
        DType::C64 => go!(Complex<f32>),
        DType::C128 => go!(Complex<f64>),
        DType::Opaque { .. } => Err(Error::InvalidValue),
    }
}

fn arg_shape_strides(
    arg: Arg<'_>,
    scalar_slot: &mut u64,
    dtype: DType,
) -> Result<(*const u8, [usize; MAX_NDIM], usize, [isize; MAX_NDIM])> {
    match arg {
        Arg::Array(a) => {
            let mut s = [1; MAX_NDIM];
            s[..a.ndim()].copy_from_slice(a.shape());
            Ok((
                a.as_ptr().cast_const(),
                s,
                a.ndim(),
                a.element_strides_buf(),
            ))
        }
        other => {
            write_scalar(other, dtype, scalar_slot)?;
            Ok((
                (scalar_slot as *const u64).cast(),
                [1; MAX_NDIM],
                0,
                [0; MAX_NDIM],
            ))
        }
    }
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
pub fn ldexp(args: &[Arg], out: Option<&Array>) -> Result<Array> {
    if args.len() != 2 {
        return Err(Error::InvalidValue);
    }
    let float_dtype = match args[0] {
        Arg::Array(a) => {
            let d = a.dtype();
            if d.is_complex() || d.is_opaque() {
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
            if d.is_complex() || d.is_opaque() || is_float(d) {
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
    let ndim = shape.len();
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
            assign(out, &tmp)?;
            return Ok(out.clone());
        }
    }

    let target = match out {
        Some(out) => out.clone(),
        None => alloc_k_order(float_dtype, shape, &[&sa, &sb])?,
    };

    let mut slot_a = 0u64;
    let mut slot_b = 0u64;
    let owned_a;
    let (ptr_a, sa) = match args[0] {
        Arg::Array(a) => {
            owned_a = a.astype(float_dtype)?;
            (
                owned_a.as_ptr().cast_const(),
                broadcast_strides(
                    owned_a.shape(),
                    &owned_a.element_strides()[..owned_a.ndim()],
                    shape,
                )?,
            )
        }
        other => {
            write_scalar(other, float_dtype, &mut slot_a)?;
            (
                (&raw const slot_a).cast(),
                crate::layout::Strides::filled(ndim, 0)?,
            )
        }
    };
    let ptr_b = match args[1] {
        Arg::Array(b) => b.as_ptr().cast_const(),
        Arg::Int(v) => {
            // SAFETY: `slot_b` is aligned for `i32`.
            unsafe { (&raw mut slot_b).cast::<i32>().write(v as i32) };
            (&raw const slot_b).cast()
        }
        Arg::Float(_) => unreachable!(),
    };
    let so = target.element_strides();
    let flags = AtomicU8::new(0);
    let track = fp_tracking_enabled();
    macro_rules! run_ldexp {
        ($flt:ty, $exp:ty, $conv:expr) => {
            // SAFETY: `ptr_a` holds `$flt`, `ptr_b` holds `$exp`, `target` holds `$flt`, strides match `shape`.
            unsafe {
                binary::<$flt, $exp, $flt>(
                    shape,
                    (ptr_a.cast(), &sa),
                    (ptr_b.cast(), &sb),
                    (target.as_ptr().cast(), &so[..ndim]),
                    |x, e| {
                        let y = <$flt as Float>::ldexp(x, $conv(e));
                        if track && x.is_finite() {
                            if y.is_infinite() {
                                flags.fetch_or(FpFlags::OVER.bits(), Ordering::Relaxed);
                            } else if x != 0.0 && (y == 0.0 || y.is_subnormal()) {
                                flags.fetch_or(FpFlags::UNDER.bits(), Ordering::Relaxed);
                            }
                        }
                        y
                    },
                )
            }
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
    let (run, _) = Ufunc::FloorDivide.types(args).ok_or(Error::InvalidValue)?;
    if run == DType::Bool || run.is_complex() {
        return Err(Error::InvalidValue);
    }
    let mut slot_a = 0u64;
    let mut slot_b = 0u64;
    let owned_a;
    let owned_b;
    let a = match args[0] {
        Arg::Array(a) => {
            owned_a = a.astype(run)?;
            Arg::Array(&owned_a)
        }
        other => other,
    };
    let b = match args[1] {
        Arg::Array(b) => {
            owned_b = b.astype(run)?;
            Arg::Array(&owned_b)
        }
        other => other,
    };
    let (pa, sa_buf, na, sa_raw) = arg_shape_strides(a, &mut slot_a, run)?;
    let (pb, sb_buf, nb, sb_raw) = arg_shape_strides(b, &mut slot_b, run)?;
    let orig_sa = match args[0] {
        Arg::Array(x) => x.element_strides_buf(),
        _ => [0; MAX_NDIM],
    };
    let orig_sb = match args[1] {
        Arg::Array(x) => x.element_strides_buf(),
        _ => [0; MAX_NDIM],
    };
    let bcast = broadcast_many(&[&sa_buf[..na], &sb_buf[..nb]])?;
    let shape = &*bcast;
    let ndim = shape.len();
    let sa = broadcast_strides(&sa_buf[..na], &sa_raw[..na], shape)?;
    let sb = broadcast_strides(&sb_buf[..nb], &sb_raw[..nb], shape)?;
    let k_sa = broadcast_strides(&sa_buf[..na], &orig_sa[..na], shape)?;
    let k_sb = broadcast_strides(&sb_buf[..nb], &orig_sb[..nb], shape)?;

    if let Some((o1, o2)) = out {
        check_single_out(o1, shape, run)?;
        check_single_out(o2, shape, run)?;
    }
    let q = alloc_k_order(run, shape, &[&k_sa, &k_sb])?;
    let r = alloc_k_order(run, shape, &[&k_sa, &k_sb])?;
    let sq = q.element_strides();
    let sr = r.element_strides();
    let failed = AtomicBool::new(false);
    let fp_flags = AtomicU8::new(0);
    let track = fp_tracking_enabled();
    macro_rules! run_divmod {
        ($t:ty, $is_flt:expr) => {
            // SAFETY: `pa`/`pb` hold `$t`; `q`/`r` are fresh arrays of `$t`; strides fit `shape`.
            unsafe {
                binary2::<$t, $t, $t, $t>(
                    shape,
                    (pa.cast(), &sa),
                    (pb.cast(), &sb),
                    (q.as_ptr().cast(), &sq[..ndim]),
                    (r.as_ptr().cast(), &sr[..ndim]),
                    |x, y| {
                        let qv = <$t as Number>::floor_divide(x, y);
                        let rv = <$t as Number>::remainder(x, y);
                        if !$is_flt && <$t as Number>::division_fails(x, y) {
                            failed.store(true, Ordering::Relaxed);
                            let fl = int_div_flag(x, y, qv);
                            fp_flags.fetch_or(fl, Ordering::Relaxed);
                        } else if $is_flt && track {
                            let fl = <$t as RealLoopReport>::check_binary_fp(
                                Ufunc::FloorDivide,
                                x,
                                y,
                                qv,
                            ) | <$t as RealLoopReport>::check_binary_fp(
                                Ufunc::Remainder,
                                x,
                                y,
                                rv,
                            );
                            if fl != 0 {
                                fp_flags.fetch_or(fl, Ordering::Relaxed);
                            }
                        }
                        (qv, rv)
                    },
                )
            }
        };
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
        assign(o1, &q)?;
        assign(o2, &r)?;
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

fn two_out_unary(
    a: &Array,
    out: Option<(&Array, &Array)>,
    is_frexp: bool,
) -> Result<(Array, Array)> {
    let d = a.dtype();
    if d.is_complex() || d.is_opaque() {
        return Err(Error::InvalidValue);
    }
    let float_dtype = if is_float(d) {
        d
    } else {
        to_float(d).ok_or(Error::InvalidValue)?
    };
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
            assign(o1, &r1)?;
            assign(o2, &r2)?;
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
    let sa = src.element_strides();
    let s1 = r1.element_strides();
    let s2 = r2.element_strides();
    // SAFETY: `src` holds `float_dtype`; `r1`/`r2` hold output dtypes; strides fit `shape`.
    unsafe {
        match (is_frexp, float_dtype) {
            (true, DType::F32) => unary2::<f32, f32, i32>(
                shape,
                (src.as_ptr().cast(), &sa[..ndim]),
                (r1.as_ptr().cast(), &s1[..ndim]),
                (r2.as_ptr().cast(), &s2[..ndim]),
                Float::frexp,
            ),
            (true, DType::F64) => unary2::<f64, f64, i32>(
                shape,
                (src.as_ptr().cast(), &sa[..ndim]),
                (r1.as_ptr().cast(), &s1[..ndim]),
                (r2.as_ptr().cast(), &s2[..ndim]),
                Float::frexp,
            ),
            (false, DType::F32) => unary2::<f32, f32, f32>(
                shape,
                (src.as_ptr().cast(), &sa[..ndim]),
                (r1.as_ptr().cast(), &s1[..ndim]),
                (r2.as_ptr().cast(), &s2[..ndim]),
                Float::modf,
            ),
            (false, DType::F64) => unary2::<f64, f64, f64>(
                shape,
                (src.as_ptr().cast(), &sa[..ndim]),
                (r1.as_ptr().cast(), &s1[..ndim]),
                (r2.as_ptr().cast(), &s2[..ndim]),
                Float::modf,
            ),
            _ => unreachable!(),
        }
    }
    Ok((r1, r2))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dtype::Item;
    use crate::err_state::{ErrAction, ErrState, capture_events, with_errstate};

    fn arr<T: Item>(v: Vec<T>, shape: &[usize]) -> Array {
        Array::from_vec(v, shape).unwrap()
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
        assert_eq!(t(Ufunc::Sqrt, &[Arg::Array(&u8a)]), None);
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

        call(Ufunc::Add, &[Arg::Array(&a), Arg::Int(1)], Some(&a)).unwrap();
        assert_eq!(a.to_vec::<i32>(), Some(vec![2, 3, 4, 5, 6, 7]));

        let f = Array::zeros(DType::F64, &[2, 3], Order::C).unwrap();
        call(Ufunc::Multiply, &[Arg::Array(&a), Arg::Int(2)], Some(&f)).unwrap();
        assert_eq!(
            f.to_vec::<f64>(),
            Some(vec![4.0, 6.0, 8.0, 10.0, 12.0, 14.0])
        );
        assert!(call(Ufunc::Sqrt, &[Arg::Array(&a)], Some(&a)).is_err());

        let v = arr(vec![1.0f64, 2.0, 3.0], &[3]);
        let r = v.slice(0, 2, -1, 3).unwrap();
        call(Ufunc::Add, &[Arg::Array(&v), Arg::Float(0.0)], Some(&r)).unwrap();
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

        // Arithmetic: Add, Subtract, Multiply, TrueDivide, Conjugate, Power, Reciprocal, Square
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

        // Predicates
        let isnan = call(Ufunc::Isnan, &[Arg::Array(&ca)], None).unwrap().array;
        assert_eq!(to_bools(&isnan), vec![false, false, true]);

        // Elementary complex math: sqrt(-1) = i, exp(i*pi) = -1, log(e*i) = 1 + i*pi/2, sin/cos/tan/sinh/cosh/tanh/arcsin/arccos/arctan/arcsinh/arccosh/arctanh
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
        let out = arr(vec![99.0_f64, 99.0, 99.0], &[3]);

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
                Some(&out),
                Some(&mask),
                Casting::SameKind,
            )
            .unwrap();
        });
        assert_eq!(out.to_vec::<f64>(), Some(vec![0.5, 99.0, 0.75]));

        // Capture Warn events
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

        // Ignore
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
        let out_i32 = Array::zeros(DType::I32, &[3], Order::C).unwrap();
        assert!(
            call_with(
                Ufunc::Divide,
                &[Arg::Array(&a), Arg::Float(2.0)],
                Some(&out_i32),
                None,
                Casting::Safe
            )
            .is_err()
        );
        call_with(
            Ufunc::Divide,
            &[Arg::Array(&a), Arg::Float(2.0)],
            Some(&out_i32),
            None,
            Casting::Unsafe,
        )
        .unwrap();
        assert_eq!(out_i32.to_vec::<i32>(), Some(vec![0, 1, 1]));

        // accumulate
        let acc_in = arr(vec![1i32, 2, 3, 4], &[2, 2]);
        let acc_res = Ufunc::Add.accumulate(&acc_in, 1, None, None).unwrap();
        assert_eq!(acc_res.dtype(), DType::I64);
        assert_eq!(acc_res.to_vec::<i64>(), Some(vec![1, 3, 3, 7]));

        // outer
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
        let target = arr(vec![10i32, 20, 30], &[3]);
        let idx = arr(vec![0i64, 0, -1, 0], &[4]);
        let vals = arr(vec![1i32, 2, 5, 3], &[4]);
        Ufunc::Add
            .at(&target, &idx, Some(&Arg::Array(&vals)))
            .unwrap();
        assert_eq!(target.to_vec::<i32>(), Some(vec![16, 20, 35]));

        // where_select and clip on Array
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
