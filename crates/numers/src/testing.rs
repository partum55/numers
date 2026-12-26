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
use crate::layout::Order;
use crate::print::{array_repr, array_str, array2string, get_printoptions};
use crate::scalar::Scalar;
use crate::ufunc::{Arg, Ufunc};

/// Why two arrays were found to differ.
#[derive(Clone, Debug, PartialEq)]
pub enum Reason {
    /// The shapes differ (and neither is 0-d, unless the comparison is strict).
    Shapes(Vec<usize>, Vec<usize>),
    /// A strict comparison of arrays of different dtypes.
    DTypes(DType, DType),
    /// NaNs (`"nan"`) or infinities (`"inf"`) are at different positions.
    Location(&'static str),
    /// Infinities at the same positions differ; the elements there.
    InfValues,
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
    /// NumPy's lines that show the first failing elements; empty for scalars.
    pub at: String,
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

impl fmt::Display for Reason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let num = |x: Scalar| {
            let a = Array::from_scalar(x).expect("a scalar");
            array2string(&a, &get_printoptions(), " ", "")
        };
        match self {
            Reason::Shapes(a, b) => write!(f, "(shapes {}, {} mismatch)", tuple(a), tuple(b)),
            Reason::DTypes(a, b) => write!(f, "(dtypes {a}, {b} mismatch)"),
            Reason::Location(what) => write!(f, "{what} location mismatch:"),
            Reason::InfValues => write!(f, "inf values mismatch:"),
            Reason::Invalid(e) => write!(f, "{e}"),
            Reason::Mismatch(m) => {
                let pct = 100.0 * m.mismatched as f64 / m.total as f64;
                let pct = format_printf("%.3g", &[Scalar::F64(pct)]).map_err(|_| fmt::Error)?;
                write!(
                    f,
                    "Mismatched elements: {} / {} ({pct}%)",
                    m.mismatched, m.total
                )?;
                f.write_str(&m.at)?;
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
                Ok(())
            }
            // The header says it all.
            Reason::Ulp { .. } | Reason::Digits => Ok(()),
        }
    }
}

impl fmt::Display for AssertionDiff {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &*self.reason {
            Reason::Ulp { .. } => return write!(f, "{}", self.header),
            Reason::Digits => write!(f, "\n{}", self.header)?,
            reason => write!(f, "\n{}\n\n{reason}", self.header)?,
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

    fn is_inf(self) -> bool {
        match self {
            V::I(_) => false,
            V::F(x) => x.is_infinite(),
            V::C(z) => z.re.is_infinite() || z.im.is_infinite(),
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

/// The operands of `assert_array_compare` have one shape, or one of them is 0-d; with `strict`, one shape
/// and one dtype.
fn comparable(x: &Array, y: &Array, strict: bool) -> Result<(), Reason> {
    let same_shape = x.shape() == y.shape();
    if strict && !(same_shape && x.dtype() == y.dtype())
        || !strict && !(same_shape || x.ndim() == 0 || y.ndim() == 0)
    {
        return Err(if same_shape {
            Reason::DTypes(x.dtype(), y.dtype())
        } else {
            Reason::Shapes(x.shape().to_vec(), y.shape().to_vec())
        });
    }
    Ok(())
}

/// The shape of a comparison and its elements side by side, a 0-d operand repeated.
#[allow(clippy::type_complexity)]
fn pairs(x: &Array, y: &Array, mode: Mode) -> Result<(Vec<usize>, Vec<(V, V)>), Error> {
    let shape = if x.ndim() == 0 { y.shape() } else { x.shape() }.to_vec();
    let (x, y) = (x.broadcast_to(&shape)?, y.broadcast_to(&shape)?);
    let pairs = (0..x.len())
        .map(|i| Ok((value(x.item_flat(i)?, mode), value(y.item_flat(i)?, mode))))
        .collect::<Result<_, Error>>()?;
    Ok((shape, pairs))
}

/// Where both operands have a NaN (`equal_nan`) or an infinity (`equal_inf`), which must be the same;
/// the error says which of these does not hold.
fn same_places(pairs: &[(V, V)], equal_nan: bool, equal_inf: bool) -> Result<Vec<bool>, Reason> {
    let mut flagged = vec![false; pairs.len()];
    if equal_nan {
        for (i, &(a, b)) in pairs.iter().enumerate() {
            if a.is_nan() != b.is_nan() {
                return Err(Reason::Location("nan"));
            }
            flagged[i] = a.is_nan();
        }
    }
    if equal_inf {
        let inf: Vec<bool> = pairs.iter().map(|&(a, _)| a.is_inf()).collect();
        for (i, &(_, b)) in pairs.iter().enumerate() {
            if !flagged[i] && inf[i] != b.is_inf() {
                return Err(Reason::Location("inf"));
            }
        }
        for (i, &(a, b)) in pairs.iter().enumerate() {
            if !flagged[i] && inf[i] {
                if a != b {
                    return Err(Reason::InfValues);
                }
                flagged[i] = true;
            }
        }
    }
    Ok(flagged)
}

/// What `assert_array_compare` checks before a comparison given by the caller: the shapes (and, with
/// `strict`, dtypes), and that NaNs and infinities of numbers are at the same places. Returns those
/// places as a boolean array; they pass whatever the comparison says.
///
/// ```
/// use numers::Array;
/// use numers::testing::{Reason, same_locations};
///
/// let x = Array::from_vec(vec![f64::NAN, 1.0], &[2])?;
/// let y = Array::from_vec(vec![1.0, 1.0], &[2])?;
/// assert_eq!(same_locations(&x, &y, true, true, false).unwrap_err(), Reason::Location("nan"));
/// let same = same_locations(&x, &x, true, true, false).unwrap();
/// assert_eq!(same.shape(), [2]);
/// # Ok::<(), numers::Error>(())
/// ```
pub fn same_locations(
    x: &Array,
    y: &Array,
    equal_nan: bool,
    equal_inf: bool,
    strict: bool,
) -> Result<Array, Reason> {
    comparable(x, y, strict)?;
    let shape = if x.ndim() == 0 { y.shape() } else { x.shape() };
    let flagged = if x.dtype().native().is_numeric() && y.dtype().native().is_numeric() {
        let complex = x.dtype().native().is_complex() || y.dtype().native().is_complex();
        let mode = if complex { Mode::Complex } else { Mode::Float };
        let (_, pairs) = pairs(x, y, mode).map_err(Reason::Invalid)?;
        same_places(&pairs, equal_nan, equal_inf)?
    } else {
        vec![false; shape.iter().product()]
    };
    let flagged: Vec<RawBool> = flagged.into_iter().map(RawBool::from).collect();
    Array::from_vec(flagged, shape).map_err(Reason::Invalid)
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

    /// The mismatch of the elements at `failing` (C order, not empty) of `total`.
    fn mismatch(&self, failing: &[usize], total: usize) -> Mismatch {
        let shape = self.shape();
        let index = |mut i: usize| {
            let mut at = vec![0; shape.len()];
            for (k, &d) in shape.iter().enumerate().rev() {
                at[k] = i % d;
                i /= d;
            }
            at
        };
        let mut at = String::new();
        if !shape.is_empty() {
            at.push_str(match failing.len() {
                1 => "\nMismatch at index:",
                2..=5 => "\nMismatch at indices:",
                _ => "\nFirst 5 mismatches are at indices:",
            });
            let o = get_printoptions();
            // `str()` of the element of `a` at `i`; a 0-d operand is the same everywhere.
            let element = |a: &Array, i: &[usize]| -> Result<String, Error> {
                let full = a.broadcast_to(shape)?;
                let offset = i
                    .iter()
                    .zip(full.strides())
                    .map(|(&i, &s)| i as isize * s)
                    .sum();
                let element = full.view_with_dtype(a.dtype(), offset, &[], &[])?;
                Ok(match a.dtype().native().is_numeric() {
                    true => scalar_str(element.get_scalar(&[])?),
                    false => array_str(&element, &o),
                })
            };
            for &i in failing.iter().take(5) {
                let i = index(i);
                if let (Ok(x), Ok(y)) = (element(self.x, &i), element(self.y, &i)) {
                    let [x_name, y_name] = self.names;
                    at.push_str(&format!("\n {i:?}: {x} ({x_name}), {y} ({y_name})"));
                }
            }
        }
        Mismatch {
            mismatched: failing.len(),
            total,
            first_index: index(failing[0]),
            at,
            max_abs: None,
            max_rel: None,
        }
    }

    /// The shape of the comparison: that of the operand that is no scalar.
    fn shape(&self) -> &[usize] {
        if self.x.ndim() == 0 {
            self.y.shape()
        } else {
            self.x.shape()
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
            match crate::ufunc::call(op, &args, None) {
                // No loop for text and numbers: `==` says all unequal, nothing where there is nothing.
                Err(Error::Type(_)) if op == Ufunc::Equal => {
                    crate::ufunc::unequal_operands(op, self.x.shape(), self.y.shape())
                        .map_err(invalid)?
                }
                r => r.map_err(invalid)?.array,
            }
        };
        let mut held: Vec<RawBool> = held.to_vec().ok_or_else(|| invalid(Error::InvalidValue))?;
        // As NumPy does, NaT equals NaT.
        let times = self.x.dtype().native().is_time()
            && self.x.dtype().kind_char() == self.y.dtype().kind_char();
        if op == Ufunc::Equal && self.equal_nan && times {
            let nat = |a: &Array| -> Result<Vec<RawBool>, Error> {
                let n = crate::datetime::isnat(&a.to_native()?.broadcast_to(self.shape())?)?;
                n.copy(Order::C).to_vec().ok_or(Error::InvalidValue)
            };
            let (x, y) = (nat(self.x).map_err(invalid)?, nat(self.y).map_err(invalid)?);
            for (h, (x, y)) in held.iter_mut().zip(x.into_iter().zip(y)) {
                h.0 |= x.0 & y.0;
            }
        }
        // And a missing string that is like NaN equals another.
        if op == Ufunc::Equal && self.equal_nan {
            let nan = |a| crate::vstring::nan_places(a, self.shape()).map_err(invalid);
            let (x, y) = (nan(self.x)?, nan(self.y)?);
            for (h, (x, y)) in held.iter_mut().zip(x.into_iter().zip(y)) {
                h.0 |= u8::from(x && y);
            }
        }
        let failing: Vec<usize> = (0..held.len()).filter(|&i| !bool::from(held[i])).collect();
        if failing.is_empty() {
            return Ok(());
        }
        Err(self.fail(Reason::Mismatch(self.mismatch(&failing, held.len()))))
    }

    /// `run` with a `float128` operand, computed in that.
    // ponytail: the report has no largest differences, whose `Scalar` cannot hold a float128.
    fn run_float128(&self) -> Result<(), AssertionDiff> {
        let num = crate::f128::from_f64;
        let failing = crate::float128_fn::failing(self.x, self.y, |a, b| {
            let near = |tolerance: crate::f128| (a - b).abs() <= tolerance;
            let held = match self.test {
                Test::Equal => a == b,
                Test::Less => a < b,
                Test::Close { rtol, atol } => {
                    a == b || b.is_finite() && near(num(atol) + b.abs() * num(rtol))
                }
                Test::Decimal(limit) => a == b || (a - b).abs() < num(limit),
            };
            held || self.equal_nan && a.is_nan() && b.is_nan()
                || self.equal_inf && a.is_infinite() && a == b
        })
        .map_err(|e| self.fail(Reason::Invalid(e)))?;
        if failing.is_empty() {
            return Ok(());
        }
        let total = self.shape().iter().product();
        Err(self.fail(Reason::Mismatch(self.mismatch(&failing, total))))
    }

    /// NumPy's `assert_array_compare`.
    fn run(&self) -> Result<(), AssertionDiff> {
        let (x, y) = (self.x, self.y);
        comparable(x, y, self.strict).map_err(|r| self.fail(r))?;
        let (xd, yd) = (x.dtype().native(), y.dtype().native());
        if crate::float128_fn::any(&[x, y])
            && [xd, yd].iter().all(|&d| d == DType::F128 || d.is_numeric())
        {
            return self.run_float128();
        }
        if !xd.is_numeric() || !yd.is_numeric() {
            return self.run_elements();
        }
        let complex = xd.is_complex() || yd.is_complex();
        let float = |d: DType| matches!(d, DType::F16 | DType::F32 | DType::F64);
        let mode = match self.test {
            _ if complex => Mode::Complex,
            Test::Equal | Test::Less if !float(xd) && !float(yd) => Mode::Int,
            _ => Mode::Float,
        };
        if complex && matches!(self.test, Test::Less) {
            return self.run_elements(); // in NumPy's order, the real part first
        }
        let (_, pairs) = pairs(x, y, mode).map_err(|e| self.fail(Reason::Invalid(e)))?;
        let n = pairs.len();
        let flagged = same_places(&pairs, self.equal_nan, self.equal_inf).map_err(|reason| {
            if reason == Reason::InfValues && x.ndim() > 0 && y.ndim() > 0 {
                let mask: Vec<RawBool> =
                    pairs.iter().map(|p| RawBool::from(p.0.is_inf())).collect();
                let mut failed = self.fail(reason);
                if let Ok(mask) = Array::from_vec(mask, &[n]) {
                    for (operand, a) in failed.operands.iter_mut().zip([x, y]) {
                        if let Ok(held) = crate::manip::compress(&mask, a, None) {
                            operand.1 = array_repr(&held, &get_printoptions());
                        }
                    }
                }
                failed
            } else {
                self.fail(reason)
            }
        })?;

        let failing: Vec<usize> = (0..n)
            .filter(|&i| !flagged[i] && !passes(self.test, pairs[i].0, pairs[i].1))
            .collect();
        if failing.is_empty() {
            return Ok(());
        }
        let numeric = !(x.dtype() == DType::Bool && y.dtype() == DType::Bool);
        let max_abs = failing
            .iter()
            .map(|&i| pairs[i].0.distance(pairs[i].1))
            .max_by(|a, b| {
                a.to_f64()
                    .partial_cmp(&b.to_f64())
                    .unwrap_or(std::cmp::Ordering::Less)
            });
        // Integers differ by an integer, whatever the comparison computes in.
        let integers = !complex && !float(xd) && !float(yd);
        let max_abs = max_abs.map(|d| match d {
            Scalar::F64(v) if integers => Scalar::I64(v as i64),
            d => d,
        });
        // NumPy divides by the elements that are not zero; without one the difference is infinite.
        let max_rel = failing
            .iter()
            .filter(|&&i| pairs[i].1.magnitude() != 0.0)
            .map(|&i| {
                pairs[i].0.distance(pairs[i].1).to_f64().expect("real") / pairs[i].1.magnitude()
            })
            .fold(None, |m: Option<f64>, r| {
                Some(m.map_or(r, |m| if r > m || r.is_nan() { r } else { m }))
            })
            .or(Some(f64::INFINITY));
        Err(self.fail(Reason::Mismatch(Mismatch {
            max_abs: max_abs.filter(|_| numeric),
            max_rel: max_rel.filter(|_| numeric),
            ..self.mismatch(&failing, n)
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
    let narrow = matches!(a.dtype(), DType::F16 | DType::F32);
    let dtype = dtype.unwrap_or(if narrow && a.dtype() == b.dtype() {
        a.dtype()
    } else {
        DType::F64
    });
    if !matches!(dtype, DType::F16 | DType::F32 | DType::F64)
        || a.dtype().is_complex()
        || b.dtype().is_complex()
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
        Ok(if dtype == DType::F16 {
            x.values::<crate::f16>()?
                .iter()
                .map(|v| if v.is_nan() { crate::f16::NAN } else { *v })
                .map(|v| ordered(i64::from(v.to_bits() as i16), i64::from(i16::MIN)))
                .collect()
        } else if dtype == DType::F32 {
            x.values::<f32>()?
                .iter()
                .map(|v| if v.is_nan() { f32::NAN } else { *v }) // all NaNs are one
                .map(|v| ordered(i64::from(v.to_bits() as i32), i64::from(i32::MIN)))
                .collect()
        } else {
            x.values::<f64>()?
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

/// `numpy.testing.assert_array_almost_equal_nulp`: `|x - y| <= nulp * spacing(max(|x|, |y|))`.
pub fn assert_array_almost_equal_nulp(
    x: &Array,
    y: &Array,
    nulp: f64,
) -> Result<(), AssertionDiff> {
    let fail = |header: String, reason: Reason| AssertionDiff {
        header,
        reason: Box::new(reason),
        operands: Vec::new(),
    };
    let invalid = |e: Error| {
        fail(
            "Arrays cannot be compared in ULP".into(),
            Reason::Invalid(e),
        )
    };
    let run = |op, args: &[&Array]| -> Result<Array, AssertionDiff> {
        let args: Vec<Arg> = args.iter().map(|a| Arg::Array(a)).collect();
        Ok(crate::ufunc::call(op, &args, None).map_err(invalid)?.array)
    };
    let (ax, ay) = (run(Ufunc::Absolute, &[x])?, run(Ufunc::Absolute, &[y])?);
    let gap = run(Ufunc::Spacing, &[&run(Ufunc::Maximum, &[&ax, &ay])?])?;
    let diff = run(Ufunc::Absolute, &[&run(Ufunc::Subtract, &[x, y])?])?;
    let floats = |a: &Array| -> Result<Vec<f64>, AssertionDiff> {
        let a = a.astype(DType::F64).map_err(invalid)?;
        Ok(a.to_vec().expect("F64"))
    };
    let (gap, diff) = (floats(&gap)?, floats(&diff)?);
    if diff.iter().zip(&gap).all(|(d, s)| *d <= nulp * s) {
        return Ok(());
    }
    let g = |v: f64| format_printf("%g", &[Scalar::F64(v)]).unwrap_or_else(|_| v.to_string());
    let max = diff
        .iter()
        .zip(&gap)
        .map(|(d, s)| d / s)
        .fold(0.0, |m: f64, r| if r > m || r.is_nan() { r } else { m });
    let mut header = format!("Arrays are not equal to {} ULP", g(nulp));
    if !x.dtype().is_complex() && !y.dtype().is_complex() {
        header += &format!(" (max is {})", g(max));
    }
    Err(fail(header, Reason::Ulp { maxulp: nulp, max }))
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
        let mut c = a.copy(Order::C);
        crate::structured::set_field(c.writer().unwrap(), "f0", &b).unwrap();
        assert!(assert_array_equal(&a, &c, true).is_err());
    }

    #[test]
    fn locations_must_match() {
        let inf = f64::INFINITY;
        let places =
            |a: f64, b: f64| same_locations(&arr(&[a]), &arr(&[b]), true, true, false).map(drop);
        assert_eq!(places(-inf, inf), Err(Reason::InfValues));
        assert_eq!(places(inf, 1.0), Err(Reason::Location("inf")));
        assert_eq!(places(f64::NAN, 1.0), Err(Reason::Location("nan")));
        assert_eq!(places(-inf, -inf), Ok(()));
    }

    #[test]
    fn nulp() {
        let near = |b: f64, n| assert_array_almost_equal_nulp(&arr(&[1.0]), &arr(&[b]), n);
        assert!(near(1.0 + f64::EPSILON, 1.0).is_ok());
        let e = near(1.0 + 3.0 * f64::EPSILON, 1.0).unwrap_err();
        assert_eq!(e.to_string(), "Arrays are not equal to 1 ULP (max is 3)");
        assert!(near(f64::NAN, 1.0).is_err());
    }
}
