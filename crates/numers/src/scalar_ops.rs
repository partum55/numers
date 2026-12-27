//! Ufuncs of single numbers, without the arrays of the general path: what arithmetic on scalars
//! runs in Python. Only plain cases are done here, those that report nothing whatever the error
//! state is; the ufunc itself gives all others, with the same values.

use crate::kernels::element::{Float, Number};
use crate::ufunc::{Input, Ufunc, scalar_float};
use crate::{DType, Scalar, promote_types};

impl Ufunc {
    /// `op(a, b)` of two real numbers, of which a Python number takes the dtype of the other as in
    /// NEP 50. `None` if [`call_inputs`](crate::ufunc::call_inputs) has to give the answer: for
    /// arrays, bool, float16 and complex numbers, for other ufuncs than the operators of Python,
    /// and where there is or could be something to report (overflow, NaN, a division by zero).
    ///
    /// ```
    /// use numers::Scalar;
    /// use numers::ufunc::{Input, Ufunc};
    ///
    /// let half = Input::Scalar(Scalar::F32(0.5));
    /// assert_eq!(Ufunc::Add.on_numbers(half, Input::Int(1)), Some(Scalar::F32(1.5)));
    /// assert_eq!(Ufunc::Divide.on_numbers(half, Input::Int(0)), None);
    /// ```
    pub fn on_numbers(self, a: Input<'_>, b: Input<'_>) -> Option<Scalar> {
        let dtype = common(a, b)?;
        match (at(a, dtype)?, at(b, dtype)?) {
            (Scalar::F64(x), Scalar::F64(y)) => float(self, x, y, Scalar::F64, f64::is_normal),
            (Scalar::F32(x), Scalar::F32(y)) => float(self, x, y, Scalar::F32, f32::is_normal),
            (Scalar::I64(x), Scalar::I64(y)) => integer(self, x, y, Scalar::I64),
            (Scalar::I32(x), Scalar::I32(y)) => integer(self, x, y, Scalar::I32),
            (Scalar::I16(x), Scalar::I16(y)) => integer(self, x, y, Scalar::I16),
            (Scalar::I8(x), Scalar::I8(y)) => integer(self, x, y, Scalar::I8),
            (Scalar::U64(x), Scalar::U64(y)) => integer(self, x, y, Scalar::U64),
            (Scalar::U32(x), Scalar::U32(y)) => integer(self, x, y, Scalar::U32),
            (Scalar::U16(x), Scalar::U16(y)) => integer(self, x, y, Scalar::U16),
            (Scalar::U8(x), Scalar::U8(y)) => integer(self, x, y, Scalar::U8),
            _ => None,
        }
    }

    /// `op(a)` of a real number for the operators `-`, `+` and `abs`; `None` as for
    /// [`on_numbers`](Self::on_numbers).
    pub fn on_number(self, a: Scalar) -> Option<Scalar> {
        macro_rules! each {
            ($($kind:ident)*, $($unsigned:ident)*) => {
                match (self, a) {
                    (Ufunc::Negative, Scalar::F64(x)) => Scalar::F64(-x),
                    (Ufunc::Negative, Scalar::F32(x)) => Scalar::F32(-x),
                    (Ufunc::Absolute, Scalar::F64(x)) => Scalar::F64(x.abs()),
                    (Ufunc::Absolute, Scalar::F32(x)) => Scalar::F32(x.abs()),
                    $((Ufunc::Negative, Scalar::$kind(x)) => Scalar::$kind(x.checked_neg()?),
                      (Ufunc::Absolute, Scalar::$kind(x)) => Scalar::$kind(x.checked_abs()?),)*
                    (
                        Ufunc::Positive,
                        Scalar::F64(_) | Scalar::F32(_) $(| Scalar::$kind(_))* $(| Scalar::$unsigned(_))*,
                    ) => a,
                    $((Ufunc::Absolute, Scalar::$unsigned(_)) => a,)*
                    _ => return None,
                }
            };
        }
        Some(each!(I8 I16 I32 I64, U8 U16 U32 U64))
    }
}

/// The dtype that `a` and `b` are brought to: that of the loop, but for the division of integers.
fn common(a: Input<'_>, b: Input<'_>) -> Option<DType> {
    let weak = |strong: Scalar, float: bool| match strong.dtype() {
        d if d.is_float() => Some(d),
        d if d.is_integer() => Some(if float { DType::F64 } else { d }),
        _ => None,
    };
    match (a, b) {
        (Input::Scalar(a), Input::Scalar(b)) => match (a.dtype(), b.dtype()) {
            (a, b) if a == b => Some(a),
            // Integers of two dtypes compare by value, also where float64 is their common dtype.
            (a, b) if a.is_float() || b.is_float() => promote_types(a, b).ok(),
            _ => None,
        },
        (Input::Scalar(s), Input::Int(_)) | (Input::Int(_), Input::Scalar(s)) => weak(s, false),
        (Input::Scalar(s), Input::Float(_)) | (Input::Float(_), Input::Scalar(s)) => weak(s, true),
        _ => None,
    }
}

/// `a` as an element of `dtype`, if it is one but for the rounding of a float.
fn at(a: Input<'_>, dtype: DType) -> Option<Scalar> {
    let s = match a {
        Input::Scalar(s) => s,
        // From here on an integer is a float without rounding, so that it is not rounded twice.
        Input::Int(v) if dtype.is_float() && v.unsigned_abs() > 1 << 24 => return None,
        Input::Int(v) => Scalar::I64(v),
        Input::Float(v) => Scalar::F64(v),
        Input::Array(_) | Input::Complex(_) => return None,
    };
    if s.dtype() == dtype {
        return Some(s);
    }
    let there = s.cast_checked(dtype).ok()?;
    // A cast that overflows or underflows reports it.
    let same = |x: f64, y: f64| x == y || x.is_finite() && (y as f32).is_normal();
    let narrowed = dtype == DType::F32 && !same(s.to_f64()?, there.to_f64()?);
    (!narrowed).then_some(there)
}

fn compare<T: PartialOrd>(op: Ufunc, x: T, y: T) -> Option<Scalar> {
    Some(Scalar::Bool(match op {
        Ufunc::Equal => x == y,
        Ufunc::NotEqual => x != y,
        Ufunc::Less => x < y,
        Ufunc::LessEqual => x <= y,
        Ufunc::Greater => x > y,
        Ufunc::GreaterEqual => x >= y,
        _ => return None,
    }))
}

fn float<T: Float + Copy + PartialOrd>(
    op: Ufunc,
    x: T,
    y: T,
    made: impl Fn(T) -> Scalar,
    normal: impl Fn(T) -> bool,
) -> Option<Scalar> {
    let zero = T::default();
    if !(x.isfinite() && y.isfinite()) {
        return None;
    }
    // Whether a result of 0 is exact, so that nothing was lost below the smallest numbers.
    let exact = match op {
        Ufunc::Add | Ufunc::Subtract => true,
        Ufunc::Multiply => x == zero || y == zero,
        Ufunc::Divide | Ufunc::TrueDivide if y != zero => x == zero,
        Ufunc::FloorDivide | Ufunc::Remainder if y != zero => true,
        Ufunc::Power => false,
        Ufunc::Divide | Ufunc::TrueDivide | Ufunc::FloorDivide | Ufunc::Remainder => return None,
        _ => return compare(op, x, y),
    };
    let r = scalar_float(op, x, y);
    (normal(r) || exact && r == zero).then(|| made(r))
}

/// An operation of two integers of one dtype whose result that dtype holds.
trait Checked: Number + PartialOrd {
    fn arithmetic(op: Ufunc, x: Self, y: Self) -> Option<Self>;
    fn ratio(x: Self, y: Self) -> f64;
}

macro_rules! checked {
    ($($t:ty)*) => {$(
        impl Checked for $t {
            #[inline]
            fn arithmetic(op: Ufunc, x: Self, y: Self) -> Option<Self> {
                match op {
                    Ufunc::Add => x.checked_add(y),
                    Ufunc::Subtract => x.checked_sub(y),
                    Ufunc::Multiply => x.checked_mul(y),
                    Ufunc::FloorDivide if !x.division_fails(y) => Some(Number::floor_divide(x, y)),
                    Ufunc::Remainder if !x.division_fails(y) => Some(Number::remainder(x, y)),
                    Ufunc::Power => x.checked_pow(u32::try_from(y).ok()?),
                    Ufunc::BitwiseAnd => Some(x & y),
                    Ufunc::BitwiseOr => Some(x | y),
                    Ufunc::BitwiseXor => Some(x ^ y),
                    _ => None,
                }
            }
            #[inline]
            fn ratio(x: Self, y: Self) -> f64 {
                x as f64 / y as f64
            }
        }
    )*};
}
checked!(i8 i16 i32 i64 u8 u16 u32 u64);

fn integer<T: Checked>(op: Ufunc, x: T, y: T, made: impl Fn(T) -> Scalar) -> Option<Scalar> {
    match op {
        Ufunc::Divide | Ufunc::TrueDivide if y != T::default() => Some(Scalar::F64(T::ratio(x, y))),
        Ufunc::Divide | Ufunc::TrueDivide => None,
        _ => T::arithmetic(op, x, y)
            .map(made)
            .or_else(|| compare(op, x, y)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ufunc::call_inputs;
    use crate::{Casting, ErrAction, ErrState, capture_events, with_errstate};

    const OPS: [Ufunc; 16] = [
        Ufunc::Add,
        Ufunc::Subtract,
        Ufunc::Multiply,
        Ufunc::Divide,
        Ufunc::FloorDivide,
        Ufunc::Remainder,
        Ufunc::Power,
        Ufunc::BitwiseAnd,
        Ufunc::BitwiseOr,
        Ufunc::BitwiseXor,
        Ufunc::Equal,
        Ufunc::NotEqual,
        Ufunc::Less,
        Ufunc::LessEqual,
        Ufunc::Greater,
        Ufunc::GreaterEqual,
    ];

    fn bits(s: Scalar) -> (DType, u64) {
        let bits = match s {
            Scalar::F64(v) => v.to_bits(),
            Scalar::F32(v) => v.to_bits().into(),
            Scalar::U64(v) => v,
            Scalar::Bool(v) => v.into(),
            s => s.to_i64().unwrap() as u64,
        };
        (s.dtype(), bits)
    }

    /// What the ufunc gives, or `None` if it fails or reports anything.
    fn general(op: Ufunc, args: &[Input<'_>]) -> Option<Scalar> {
        let state = ErrState::all(ErrAction::Warn);
        let call = || call_inputs(op, args, None, None, Casting::SameKind);
        let (done, events) = capture_events(|| with_errstate(state, call));
        let done = done.ok()?;
        (events.is_empty() && !done.failed).then(|| done.array.get_scalar(&[]).unwrap())
    }

    fn operands() -> Vec<Input<'static>> {
        let ints = [
            0,
            1,
            2,
            3,
            -1,
            -7,
            100,
            127,
            -128,
            200,
            65_535,
            1 << 31,
            i64::MAX,
            i64::MIN,
        ];
        let floats = [
            0.0,
            -0.0,
            1.0,
            -1.5,
            2.0,
            0.5,
            0.1,
            3.7,
            -1e-3,
            1e10,
            1e38,
            1e39,
            1e300,
            1e-38,
            1e-45,
            1e-46,
            5e-324,
            2.3e-308,
            f64::MAX,
            f64::INFINITY,
            f64::NAN,
            16_777_217.0,
        ];
        let mut all = Vec::new();
        for v in ints {
            all.push(Input::Int(v));
            for d in [
                DType::I8,
                DType::U8,
                DType::I16,
                DType::U16,
                DType::I32,
                DType::U32,
                DType::I64,
                DType::U64,
                DType::F32,
                DType::F64,
                DType::Bool,
                DType::F16,
            ] {
                all.extend(Scalar::I64(v).cast_checked(d).map(Input::Scalar));
            }
        }
        for v in floats {
            all.push(Input::Float(v));
            all.push(Input::Scalar(Scalar::F64(v)));
            all.push(Input::Scalar(Scalar::F32(v as f32)));
        }
        all
    }

    /// Every answer is the ufunc's, bit for bit, and there is none where the ufunc reports.
    #[test]
    fn answers_are_the_ufuncs() {
        let all = operands();
        let mut answered = 0;
        for op in OPS {
            for &a in &all {
                for &b in &all {
                    if let Some(r) = op.on_numbers(a, b) {
                        answered += 1;
                        let want = general(op, &[a, b]).map(bits);
                        assert_eq!(Some(bits(r)), want, "{op:?} {a:?} {b:?}");
                    }
                }
            }
        }
        assert!(answered > 50_000, "{answered}");
    }

    #[test]
    fn answers_of_one_number_are_the_ufuncs() {
        for op in [Ufunc::Negative, Ufunc::Positive, Ufunc::Absolute] {
            for a in operands() {
                let Input::Scalar(s) = a else { continue };
                if let Some(r) = op.on_number(s) {
                    assert_eq!(Some(bits(r)), general(op, &[a]).map(bits), "{op:?} {s:?}");
                }
            }
        }
    }

    /// The usual numbers do not take the long way.
    #[test]
    fn plain_numbers_are_answered() {
        let f = |v| Input::Scalar(Scalar::F64(v));
        assert_eq!(
            Ufunc::Multiply.on_numbers(f(1.5), f(2.0)),
            Some(Scalar::F64(3.0))
        );
        assert_eq!(
            Ufunc::Subtract.on_numbers(Input::Int(28), f(1.0)),
            Some(Scalar::F64(27.0))
        );
        assert_eq!(
            Ufunc::Power.on_numbers(f(3.0), Input::Int(2)),
            Some(Scalar::F64(9.0))
        );
        let i = |v| Input::Scalar(Scalar::I8(v));
        assert_eq!(
            Ufunc::Add.on_numbers(i(100), Input::Int(27)),
            Some(Scalar::I8(127))
        );
        assert_eq!(Ufunc::Add.on_numbers(i(100), Input::Int(28)), None); // overflows
        assert_eq!(Ufunc::Add.on_numbers(i(100), Input::Int(128)), None); // no int8
        assert_eq!(Ufunc::Divide.on_numbers(i(1), i(2)), Some(Scalar::F64(0.5)));
        assert_eq!(Ufunc::Negative.on_number(Scalar::I8(-128)), None);
    }
}
