//! `numpy.testing`'s array assertions, reporting failures as a structured [`AssertionDiff`] whose
//! `Display` is NumPy's `AssertionError` message.
//!
//! ```
//! use numers::testing::assert_allclose;
//! use numers::Array;
//!
//! let a = Array::from_vec(vec![1.0, 2.0, 3.1], &[3])?;
//! let b = Array::from_vec(vec![1.0, 2.0, 3.0], &[3])?;
//! let diff = assert_allclose(&a, &b, 1e-7, 0.0, true, false).unwrap_err();
//! assert!(diff.to_string().contains("Mismatched elements: 1 / 3 (33.3%)"));
//! # Ok::<(), numers::Error>(())
//! ```
#![forbid(unsafe_code)]

use std::fmt;

use crate::array::Array;
use crate::dtype::DType;
use crate::error::Error;
use crate::io_text::{format_printf, scalar_str};
use crate::kernels::complex::Complex;
use crate::kernels::element::RawBool;
use crate::print::{array_repr, array2string, get_printoptions};
use crate::scalar::Scalar;
use crate::ufunc::{Arg, Ufunc};

/// Why two arrays were found to differ.
#[derive(Clone, Debug, PartialEq)]
pub enum Reason {
    /// The shapes differ (and neither is 0-d, unless the comparison is strict).
    Shapes(Vec<usize>, Vec<usize>),
    /// A strict comparison of arrays of different dtypes.
    DTypes(DType, DType),
    /// NaNs (`"nan"`) or infinities (`"+inf"`, `"-inf"`) are at different positions.
    Location(&'static str),
    Mismatch(Mismatch),
    /// [`assert_array_max_ulp`]: the largest distance found, in units in the last place.
    Ulp {
        maxulp: f64,
        max: f64,
    },
    /// [`assert_approx_equal`]: the operands differ in their leading digits.
    Digits,
    /// The operands cannot be compared (an opaque dtype, complex numbers ordered).
    Invalid(Error),
}

/// Elements that fail the comparison.
#[derive(Clone, Debug, PartialEq)]
pub struct Mismatch {
    pub mismatched: usize,
    pub total: usize,
    /// The C-order index of the first failing element.
    pub first_index: Vec<usize>,
    /// The largest `|x - y|` among the failures, in the arithmetic of the operands; `None` for booleans.
    pub max_abs: Option<Scalar>,
    /// The largest `|x - y| / |y|` among the failures.
    pub max_rel: Option<f64>,
}

/// A failed assertion: NumPy's message, kept as data.
#[derive(Clone, Debug, PartialEq)]
pub struct AssertionDiff {
    /// The first line: what was asserted, such as `Arrays are not equal`.
    pub header: String,
    /// Boxed to keep `Result<(), AssertionDiff>` small.
    pub reason: Box<Reason>,
    /// Each operand's name (`ACTUAL`, `x`, ...) and representation.
    pub operands: Vec<(&'static str, String)>,
}

impl fmt::Display for AssertionDiff {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let num = |x: Scalar| {
            let a = Array::from_scalar(x).expect("a scalar");
            array2string(&a, &get_printoptions(), " ", "")
        };
        match &*self.reason {
            Reason::Ulp { .. } => return write!(f, "{}", self.header),
            Reason::Digits => write!(f, "\n{}", self.header)?,
            reason => {
                write!(f, "\n{}\n\n", self.header)?;
                match reason {
                    Reason::Shapes(a, b) => {
                        write!(f, "(shapes {}, {} mismatch)", tuple(a), tuple(b))?
                    }
                    Reason::DTypes(a, b) => {
                        write!(f, "(dtypes {}, {} mismatch)", a.name(), b.name())?
                    }
                    Reason::Location(what) => write!(f, "{what} location mismatch:")?,
                    Reason::Invalid(e) => write!(f, "{e}")?,
                    Reason::Mismatch(m) => {
                        let pct = 100.0 * m.mismatched as f64 / m.total as f64;
                        let pct =
                            format_printf("%.3g", &[Scalar::F64(pct)]).map_err(|_| fmt::Error)?;
                        write!(
                            f,
                            "Mismatched elements: {} / {} ({pct}%)",
                            m.mismatched, m.total
                        )?;
                        if let Some(abs) = m.max_abs {
                            write!(
                                f,
                                "\nMax absolute difference among violations: {}",
                                num(abs)
                            )?;
                        }
                        if let Some(rel) = m.max_rel {
                            write!(
                                f,
                                "\nMax relative difference among violations: {}",
                                num(Scalar::F64(rel))
                            )?;
                        }
                    }
                    Reason::Ulp { .. } | Reason::Digits => unreachable!("handled above"),
                }
            }
        }
        for (name, repr) in &self.operands {
            write!(f, "\n {name}: {repr}")?;
        }
        Ok(())
    }
}

impl std::error::Error for AssertionDiff {}

/// A shape as Python prints a tuple: `()`, `(3,)`, `(2, 2)`.
fn tuple(shape: &[usize]) -> String {
    match shape {
        [n] => format!("({n},)"),
        _ => format!(
            "({})",
            shape
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

/// The comparison an assertion makes, element by element.
#[derive(Clone, Copy)]
enum Test {
    Equal,
    Close { rtol: f64, atol: f64 },
    Decimal(f64),
    Less,
}

/// An element in the arithmetic of the comparison.
#[derive(Clone, Copy, PartialEq)]
enum V {
    I(i128),
    F(f64),
    C(Complex<f64>),
}

fn value(x: Scalar, mode: Mode) -> V {
    match mode {
        Mode::Int => V::I(match x {
            Scalar::U64(v) => i128::from(v),
            other => i128::from(other.to_i64().expect("integer")),
        }),
        Mode::Float => V::F(x.to_f64().expect("real")),
        Mode::Complex => V::C(x.to_c128().expect("a number")),
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Int,
    Float,
    Complex,
}

impl V {
    fn is_nan(self) -> bool {
        match self {
            V::I(_) => false,
            V::F(x) => x.is_nan(),
            V::C(z) => z.re.is_nan() || z.im.is_nan(),
        }
    }

    fn equals(self, inf: f64) -> bool {
        match self {
            V::I(_) => false,
            V::F(x) => x == inf,
            V::C(z) => z.re == inf && z.im == 0.0,
        }
    }

    /// `|self - other|` as a scalar of the comparison's arithmetic.
    fn distance(self, other: V) -> Scalar {
        match (self, other) {
            (V::I(a), V::I(b)) => {
                let d = (a - b).unsigned_abs();
                i64::try_from(d).map_or(Scalar::U64(d as u64), Scalar::I64)
            }
            (V::F(a), V::F(b)) => Scalar::F64((a - b).abs()),
            (V::C(a), V::C(b)) => Scalar::F64((a.re - b.re).hypot(a.im - b.im)),
            _ => unreachable!("one mode"),
        }
    }

    fn magnitude(self) -> f64 {
        match self {
            V::I(a) => a.unsigned_abs() as f64,
            V::F(a) => a.abs(),
            V::C(z) => z.re.hypot(z.im),
        }
    }
}

fn passes(test: Test, x: V, y: V) -> bool {
    let d = || x.distance(y).to_f64().expect("real");
    match test {
        Test::Equal => x == y,
        Test::Close { rtol, atol } => x == y || d() <= atol + rtol * y.magnitude(),
        Test::Decimal(limit) => d() < limit,
        Test::Less => match (x, y) {
            (V::I(a), V::I(b)) => a < b,
            (V::F(a), V::F(b)) => a < b,
            _ => false,
        },
    }
}

struct Check<'a> {
    header: String,
    names: [&'static str; 2],
    x: &'a Array,
    y: &'a Array,
    strict: bool,
    equal_nan: bool,
    equal_inf: bool,
    test: Test,
}

impl Check<'_> {
    fn fail(&self, reason: Reason) -> AssertionDiff {
        let o = get_printoptions();
        AssertionDiff {
            header: self.header.clone(),
            reason: Box::new(reason),
            operands: vec![
                (self.names[0], array_repr(self.x, &o)),
                (self.names[1], array_repr(self.y, &o)),
            ],
        }
    }

    /// `run` for elements that are not numbers (strings, say): compared with `==` or `<`.
    fn run_elements(&self) -> Result<(), AssertionDiff> {
        let op = match self.test {
            Test::Equal => Ufunc::Equal,
            Test::Less => Ufunc::Less,
            _ => {
                return Err(self.fail(Reason::Invalid(Error::NotImplemented(
                    "comparing opaque elements",
                ))));
            }
        };
        let invalid = |e| self.fail(Reason::Invalid(e));
        let args = [Arg::Array(self.x), Arg::Array(self.y)];
        let records = self.x.dtype().kind_char() == 'V' && self.y.dtype().kind_char() == 'V';
        let held = if records && op == Ufunc::Equal {
            crate::structured::compare(self.x, self.y, false).map_err(invalid)?
        } else {
            crate::ufunc::call(op, &args, None).map_err(invalid)?.array
        };
        let held: Vec<RawBool> = held.to_vec().ok_or_else(|| invalid(Error::InvalidValue))?;
        let failing: Vec<usize> = (0..held.len()).filter(|&i| !bool::from(held[i])).collect();
        let Some(&first) = failing.first() else {
            return Ok(());
        };
        let shape = if self.x.ndim() == 0 {
            self.y.shape()
        } else {
            self.x.shape()
        };
        let mut first_index = vec![0; shape.len()];
        let mut rem = first;
        for (k, &d) in shape.iter().enumerate().rev() {
            first_index[k] = rem % d;
            rem /= d;
        }
        Err(self.fail(Reason::Mismatch(Mismatch {
            mismatched: failing.len(),
            total: held.len(),
            first_index,
            max_abs: None,
            max_rel: None,
        })))
    }

    /// NumPy's `assert_array_compare`.
    fn run(&self) -> Result<(), AssertionDiff> {
        let (x, y) = (self.x, self.y);
        let same_shape = x.shape() == y.shape();
        if self.strict && !(same_shape && x.dtype() == y.dtype())
            || !self.strict && !(same_shape || x.ndim() == 0 || y.ndim() == 0)
        {
            return Err(self.fail(if same_shape {
                Reason::DTypes(x.dtype(), y.dtype())
            } else {
                Reason::Shapes(x.shape().to_vec(), y.shape().to_vec())
            }));
        }
        if !x.dtype().is_numeric() || !y.dtype().is_numeric() {
            return self.run_elements();
        }
        let complex = x.dtype().is_complex() || y.dtype().is_complex();
        let float = |d: DType| matches!(d, DType::F32 | DType::F64);
        let mode = match self.test {
            _ if complex => Mode::Complex,
            Test::Equal | Test::Less if !float(x.dtype()) && !float(y.dtype()) => Mode::Int,
            _ => Mode::Float,
        };
        if complex && matches!(self.test, Test::Less) {
            return Err(self.fail(Reason::Invalid(Error::NotImplemented(
                "ordering complex numbers",
            ))));
        }
        let shape = if x.ndim() == 0 { y.shape() } else { x.shape() }.to_vec();
        let broadcast = |a: &Array| {
            a.broadcast_to(&shape)
                .map_err(|e| self.fail(Reason::Invalid(e)))
        };
        let (bx, by) = (broadcast(x)?, broadcast(y)?);
        let read = |a: &Array, i| {
            a.item_flat(i)
                .map(|s| value(s, mode))
                .map_err(|e| self.fail(Reason::Invalid(e)))
        };
        let n = bx.len();
        let mut pairs = Vec::with_capacity(n);
        for i in 0..n {
            pairs.push((read(&bx, i)?, read(&by, i)?));
        }

        let mut flagged = vec![false; n];
        let mut locate = |what: &'static str, test: &dyn Fn(V) -> bool| {
            for (i, &(a, b)) in pairs.iter().enumerate() {
                match (test(a), test(b)) {
                    (true, true) => flagged[i] = true,
                    (false, false) => {}
                    _ => return Err(what),
                }
            }
            Ok(())
        };
        let mut found = Ok(());
        if self.equal_nan {
            found = found.and_then(|()| locate("nan", &|v| v.is_nan()));
        }
        if self.equal_inf {
            found = found
                .and_then(|()| locate("+inf", &|v| v.equals(f64::INFINITY)))
                .and_then(|()| locate("-inf", &|v| v.equals(f64::NEG_INFINITY)));
        }
        found.map_err(|what| self.fail(Reason::Location(what)))?;

        let failing: Vec<usize> = (0..n)
            .filter(|&i| !flagged[i] && !passes(self.test, pairs[i].0, pairs[i].1))
            .collect();
        let Some(&first) = failing.first() else {
            return Ok(());
        };
        let numeric = !(x.dtype() == DType::Bool && y.dtype() == DType::Bool);
        let max_abs = failing
            .iter()
            .map(|&i| pairs[i].0.distance(pairs[i].1))
            .max_by(|a, b| {
                a.to_f64()
                    .partial_cmp(&b.to_f64())
                    .unwrap_or(std::cmp::Ordering::Less)
            });
        let max_rel = failing
            .iter()
            .map(|&i| {
                pairs[i].0.distance(pairs[i].1).to_f64().expect("real") / pairs[i].1.magnitude()
            })
            .fold(None, |m: Option<f64>, r| {
                Some(m.map_or(r, |m| if r > m || r.is_nan() { r } else { m }))
            });
        let mut first_index = vec![0; shape.len()];
        let mut rem = first;
        for (k, &d) in shape.iter().enumerate().rev() {
            first_index[k] = rem % d;
            rem /= d;
        }
        Err(self.fail(Reason::Mismatch(Mismatch {
            mismatched: failing.len(),
            total: n,
            first_index,
            max_abs: max_abs.filter(|_| numeric),
            max_rel: max_rel.filter(|_| numeric),
        })))
    }
}

/// `numpy.testing.assert_array_equal`: equal elements, NaNs and infinities at the same places. Without
/// `strict`, a 0-d operand is compared with every element of the other.
pub fn assert_array_equal(
    actual: &Array,
    desired: &Array,
    strict: bool,
) -> Result<(), AssertionDiff> {
    Check {
        header: "Arrays are not equal".into(),
        names: ["ACTUAL", "DESIRED"],
        x: actual,
        y: desired,
        strict,
        equal_nan: true,
        equal_inf: true,
        test: Test::Equal,
    }
    .run()
}

/// `numpy.testing.assert_allclose`: `|actual - desired| <= atol + rtol * |desired|`.
pub fn assert_allclose(
    actual: &Array,
    desired: &Array,
    rtol: f64,
    atol: f64,
    equal_nan: bool,
    strict: bool,
) -> Result<(), AssertionDiff> {
    let g = |v: f64| format_printf("%g", &[Scalar::F64(v)]).unwrap_or_else(|_| v.to_string());
    Check {
        header: format!("Not equal to tolerance rtol={}, atol={}", g(rtol), g(atol)),
        names: ["ACTUAL", "DESIRED"],
        x: actual,
        y: desired,
        strict,
        equal_nan,
        equal_inf: true,
        test: Test::Close { rtol, atol },
    }
    .run()
}

/// `numpy.testing.assert_almost_equal` of arrays: `|desired - actual| < 1.5 * 10**-decimal`.
pub fn assert_almost_equal(
    actual: &Array,
    desired: &Array,
    decimal: i32,
) -> Result<(), AssertionDiff> {
    Check {
        header: format!("Arrays are not almost equal to {decimal} decimals"),
        names: ["ACTUAL", "DESIRED"],
        x: actual,
        y: desired,
        strict: false,
        equal_nan: true,
        equal_inf: true,
        test: Test::Decimal(1.5 * 10f64.powi(-decimal)),
    }
    .run()
}

/// `numpy.testing.assert_array_less`: every element of `x` below that of `y`; NaNs must be at the
/// same places.
pub fn assert_array_less(x: &Array, y: &Array, strict: bool) -> Result<(), AssertionDiff> {
    Check {
        header: "Arrays are not strictly ordered `x < y`".into(),
        names: ["x", "y"],
        x,
        y,
        strict,
        equal_nan: true,
        equal_inf: false,
        test: Test::Less,
    }
    .run()
}

/// `numpy.testing.assert_approx_equal`: two numbers agree to `significant` digits.
pub fn assert_approx_equal(
    actual: f64,
    desired: f64,
    significant: i32,
) -> Result<(), AssertionDiff> {
    if actual == desired {
        return Ok(());
    }
    let fail = || AssertionDiff {
        header: format!("Items are not equal to {significant} significant digits:"),
        reason: Box::new(Reason::Digits),
        operands: vec![
            ("ACTUAL", scalar_str(Scalar::F64(actual))),
            ("DESIRED", scalar_str(Scalar::F64(desired))),
        ],
    };
    if !actual.is_finite() || !desired.is_finite() {
        // Equal infinities returned above; NaNs pass only together.
        return if actual.is_nan() && desired.is_nan() {
            Ok(())
        } else {
            Err(fail())
        };
    }
    let scale = 10f64.powf((0.5 * (actual.abs() + desired.abs())).log10().floor());
    let sc = |v: f64| if scale == 0.0 { 0.0 } else { v / scale };
    if (sc(desired) - sc(actual)).abs() >= 10f64.powi(-(significant - 1)) {
        return Err(fail());
    }
    Ok(())
}

/// The bits of a float mapped so that adjacent floats map to adjacent integers.
fn ordered(bits: i64, sign_bit: i64) -> i128 {
    if bits < 0 {
        i128::from(sign_bit) - i128::from(bits)
    } else {
        i128::from(bits)
    }
}

/// `numpy.testing.assert_array_max_ulp`: corresponding elements at most `maxulp` representable floats
/// apart, counted in `dtype` (by default `float32` if both are, else `float64`).
pub fn assert_array_max_ulp(
    a: &Array,
    b: &Array,
    maxulp: f64,
    dtype: Option<DType>,
) -> Result<(), AssertionDiff> {
    let invalid = |e: Error| AssertionDiff {
        header: "Arrays cannot be compared in ULP".into(),
        reason: Box::new(Reason::Invalid(e)),
        operands: Vec::new(),
    };
    let dtype = dtype.unwrap_or(if a.dtype() == DType::F32 && b.dtype() == DType::F32 {
        DType::F32
    } else {
        DType::F64
    });
    if !matches!(dtype, DType::F32 | DType::F64) || a.dtype().is_complex() || b.dtype().is_complex()
    {
        return Err(invalid(Error::IncompatibleDType {
            expected: DType::F64,
            got: dtype,
        }));
    }
    if a.shape() != b.shape() {
        return Err(invalid(Error::ShapeMismatch));
    }
    let ints = |x: &Array| -> Result<Vec<i128>, Error> {
        let x = x.astype(dtype)?;
        Ok(if dtype == DType::F32 {
            x.to_vec::<f32>()
                .expect("F32")
                .iter()
                .map(|v| if v.is_nan() { f32::NAN } else { *v }) // all NaNs are one
                .map(|v| ordered(i64::from(v.to_bits() as i32), i64::from(i32::MIN)))
                .collect()
        } else {
            x.to_vec::<f64>()
                .expect("F64")
                .iter()
                .map(|v| if v.is_nan() { f64::NAN } else { *v })
                .map(|v| ordered(v.to_bits() as i64, i64::MIN))
                .collect()
        })
    };
    let (x, y) = (ints(a).map_err(invalid)?, ints(b).map_err(invalid)?);
    let max = x
        .iter()
        .zip(&y)
        .map(|(a, b)| (a - b).unsigned_abs() as f64)
        .fold(0.0, f64::max);
    if max <= maxulp {
        return Ok(());
    }
    let g = |v: f64| format_printf("%g", &[Scalar::F64(v)]).unwrap_or_else(|_| v.to_string());
    Err(AssertionDiff {
        header: format!(
            "Arrays are not almost equal up to {} ULP (max difference is {} ULP)",
            g(maxulp),
            g(max)
        ),
        reason: Box::new(Reason::Ulp { maxulp, max }),
        operands: Vec::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Order;

    fn arr(v: &[f64]) -> Array {
        Array::from_vec(v.to_vec(), &[v.len()]).unwrap()
    }

    #[test]
    fn passing_and_failing() {
        let a = arr(&[1.0, f64::NAN, f64::INFINITY]);
        assert!(assert_array_equal(&a, &a, true).is_ok());
        assert!(
            assert_allclose(
                &a,
                &arr(&[1.0 + 1e-9, f64::NAN, f64::INFINITY]),
                1e-7,
                0.0,
                true,
                false
            )
            .is_ok()
        );
        assert!(assert_allclose(&a, &a, 1e-7, 0.0, false, false).is_err());
        let d =
            assert_array_equal(&arr(&[1.0, 2.0, 3.0]), &arr(&[1.0, 5.0, 3.0]), false).unwrap_err();
        let Reason::Mismatch(m) = *d.reason else {
            panic!()
        };
        assert_eq!((m.mismatched, m.first_index), (1, vec![1]));
        assert!(assert_array_less(&arr(&[1.0]), &arr(&[2.0]), false).is_ok());
        assert!(assert_approx_equal(1.2341, 1.2342, 4).is_ok());
        assert!(assert_array_max_ulp(&arr(&[1.0]), &arr(&[1.0 + f64::EPSILON]), 1.0, None).is_ok());
        assert!(assert_array_max_ulp(&arr(&[-0.0]), &arr(&[0.0]), 0.0, None).is_ok());
        let nan = f64::from_bits(f64::NAN.to_bits() | 1);
        assert!(assert_array_max_ulp(&arr(&[nan]), &arr(&[-f64::NAN]), 0.0, None).is_ok());
        let d = DType::parse("i4,f8").unwrap();
        let (a, b) = (
            Array::zeros(d, &[2], Order::C).unwrap(),
            Array::ones(DType::I32, &[2], Order::C).unwrap(),
        );
        assert!(assert_array_equal(&a, &a, true).is_ok());
        let c = a.copy(Order::C);
        crate::structured::set_field(&c, "f0", &b).unwrap();
        assert!(assert_array_equal(&a, &c, true).is_err());
    }
}
