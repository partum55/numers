//! Calls into the core: the GIL, floating-point errors, casts that warn, and messages.
//! `numers::Error` as Python exceptions is in numers-pyo3.
#![forbid(unsafe_code)]

use pyo3::exceptions::{PyDeprecationWarning, PyOverflowError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyString};

use numers::{
    Array, DType, ErrAction, ErrState, FpEvent, FpFlags, Scalar, capture_events, with_errstate,
};
pub use numers_pyo3::{numers_error, to_pyerr as to_py};

/// Runs a core call for the operation `op` (`"divide"`, `"scalar divide"`, `"sum"`) without the
/// GIL, then reports its floating-point events per the context's `ErrState` and maps its error.
/// Calls into the core that can raise floating-point errors go through here or [`run`], or their
/// `_sized` forms, exactly once.
pub fn guard<T: Send>(
    py: Python<'_>,
    op: &str,
    f: impl FnOnce() -> numers::Result<T> + Send,
) -> PyResult<T> {
    run(py, op, f)?.map_err(|e| to_py(py, e, op))
}

/// [`guard`] for a call that only makes a view: it does no arithmetic, so there are no floating
/// point errors to catch, and it keeps the GIL.
pub fn guard_view<T>(
    py: Python<'_>,
    op: &str,
    f: impl FnOnce() -> numers::Result<T>,
) -> PyResult<T> {
    f().map_err(|e| to_py(py, e, op))
}

/// [`guard`] for a call that works on about `work` elements. One on an empty array still reports:
/// the mean of nothing is an invalid value.
pub fn guard_sized<T: Send>(
    py: Python<'_>,
    op: &str,
    work: usize,
    f: impl FnOnce() -> numers::Result<T> + Send,
) -> PyResult<T> {
    run_sized(py, op, work, f)?.map_err(|e| to_py(py, e, op))
}

/// [`guard`] for callers that turn core errors into exceptions themselves.
pub fn run<T: Send>(
    py: Python<'_>,
    op: &str,
    f: impl FnOnce() -> numers::Result<T> + Send,
) -> PyResult<numers::Result<T>> {
    run_sized(py, op, usize::MAX, f)
}

/// Calls on fewer elements keep the GIL: to release it and take it back costs more than they do.
pub const RELEASE_GIL: usize = 4096;

/// Calls on fewer elements do not look whether all errors are ignored: it would cost more than
/// finding them does.
const LOOK_AHEAD: usize = 1 << 10;

/// [`run`] for a call that works on about `work` elements.
pub fn run_sized<T: Send>(
    py: Python<'_>,
    op: &str,
    work: usize,
    f: impl FnOnce() -> numers::Result<T> + Send,
) -> PyResult<numers::Result<T>> {
    // With all errors ignored the loops need not look for any. A call of unknown size does not
    // look either: most are small, for which looking costs more than it saves.
    let sized = (LOOK_AHEAD..usize::MAX).contains(&work);
    let mut look = ErrState::all(ErrAction::Warn);
    if sized {
        let state = crate::options::err_state(py)?;
        if state == ErrState::all(ErrAction::Ignore) {
            look = state;
        } else if state.under == ErrAction::Ignore {
            look.under = ErrAction::Ignore; // the default, and the search that costs most
        }
    }
    let (out, events) = capture_as(py, work, look, f);
    // A failed call raises its error alone, as NumPy stops at the first problem.
    if out.is_ok() && !events.is_empty() {
        signal(py, op, events)?;
    }
    Ok(out)
}

/// Runs a core call and gives every floating-point error it reports, whatever the `ErrState`:
/// what to do about them is decided by [`signal`].
pub fn capture<T: Send>(
    py: Python<'_>,
    work: usize,
    f: impl FnOnce() -> numers::Result<T> + Send,
) -> (numers::Result<T>, Vec<FpEvent>) {
    capture_as(py, work, ErrState::all(ErrAction::Warn), f)
}

fn capture_as<T: Send>(
    py: Python<'_>,
    work: usize,
    look: ErrState,
    f: impl FnOnce() -> numers::Result<T> + Send,
) -> (numers::Result<T>, Vec<FpEvent>) {
    let all = || {
        let out = with_errstate(look, f);
        // What was written to the copy of an unaligned field belongs into its records.
        let settled = numers::structured::settle();
        out.and_then(|out| settled.map(|()| out))
    };
    match work < RELEASE_GIL {
        true => capture_events(all),
        false => py.detach(|| capture_events(all)),
    }
}

/// [`numers_pyo3::signal`] under the context's `ErrState`.
pub fn signal(py: Python<'_>, op: &str, events: Vec<FpEvent>) -> PyResult<()> {
    numers_pyo3::signal(py, &crate::options::err_state(py)?, op, events)
}

/// Warns as NumPy does when the elements of `src` are cast to `to`: `ComplexWarning` for the
/// imaginary parts it drops, and the floating-point errors of values that do not fit.
pub fn check_cast(py: Python<'_>, src: &Array, to: DType) -> PyResult<()> {
    check_imaginary(py, src.dtype(), to)?;
    guard_sized(py, "cast", src.len(), || {
        numers::report_fp(numers::cast_flags(src, to)?, "cast")
    })
}

/// `ComplexWarning` if a cast from `from` to `to` drops imaginary parts.
pub fn check_imaginary(py: Python<'_>, from: DType, to: DType) -> PyResult<()> {
    match numers::discards_imaginary(from, to) {
        true => complex_warning(py),
        false => Ok(()),
    }
}

/// [`guard_sized`] for a call whose casts NumPy warns about.
pub fn guard_casts<T: Send>(
    py: Python<'_>,
    op: &str,
    work: usize,
    f: impl FnOnce() -> numers::Result<T> + Send,
) -> PyResult<T> {
    guard_sized(py, op, work, || numers::reporting_casts("cast", f))
}

/// [`check_cast`] of one value, without its `ComplexWarning`. NumPy does not report underflow for
/// a Python number (`python`).
pub fn check_scalar_cast(py: Python<'_>, s: Scalar, to: DType, python: bool) -> PyResult<()> {
    let mut flags = numers::cast_scalar_flags(s, to);
    if python {
        flags = FpFlags::from_bits(flags.bits() & !FpFlags::UNDER.bits());
    }
    if flags.is_empty() {
        return Ok(());
    }
    guard_sized(py, "cast", 1, || numers::report_fp(flags, "cast"))
}

/// [`complex_warning`] for `float()` and `int()` of a complex scalar.
#[pyfunction]
pub fn _complex_warning(py: Python<'_>) -> PyResult<()> {
    complex_warning(py)
}

/// A `DeprecationWarning` with NumPy's words.
pub fn deprecated(py: Python<'_>, msg: &str) -> PyResult<()> {
    let msg = std::ffi::CString::new(msg).expect("no NUL in a message");
    PyErr::warn(py, &py.get_type::<PyDeprecationWarning>(), &msg, 1)
}

/// An integer argument where NumPy still takes a float.
pub enum Lenient {
    Int(isize),
    /// An integer that does not fit the machine's.
    Huge,
    /// Anything else that is a number, and the deprecation warning for it, which a function gives
    /// once however many of its arguments need one.
    Float(f64, String),
}

impl<'a, 'py> FromPyObject<'a, 'py> for Lenient {
    type Error = PyErr;

    fn extract(obj: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        let flag = obj.is_instance_of::<PyBool>() || obj.get_type().name()? == "bool";
        let int = obj.extract::<isize>();
        match &int {
            Ok(i) if !flag => return Ok(Lenient::Int(*i)),
            Err(e) if e.is_instance_of::<PyOverflowError>(obj.py()) => return Ok(Lenient::Huge),
            _ => {}
        }
        let Ok(value) = obj.extract::<f64>() else {
            return int.map(Lenient::Int);
        };
        let warning = format!(
            "Cannot convert {} safely to an integer. This will raise an error in future versions \
             (Deprecated NumPy 2.5)",
            obj.get_type().name()?
        );
        Ok(Lenient::Float(value, warning))
    }
}

/// `numers.exceptions.ComplexWarning`, as NumPy words it.
pub fn complex_warning(py: Python<'_>) -> PyResult<()> {
    let class = py.import("numers.exceptions")?.getattr("ComplexWarning")?;
    let msg = c"Casting complex values to real discards the imaginary part";
    PyErr::warn(py, &class, msg, 1)
}

/// The `TypeError` for an array cast that `rule` (`'same_kind'`) does not allow.
pub fn cast_error(from: numers::DType, to: numers::DType, rule: &str) -> PyErr {
    PyTypeError::new_err(format!(
        "Cannot cast array data from dtype({}) to dtype({}) according to the rule '{rule}'",
        from.repr_text(),
        to.repr_text()
    ))
}

/// The `ValueError` for shapes that cannot be broadcast together, naming the first two.
pub fn broadcast_error(shapes: &[&[usize]]) -> Option<PyErr> {
    let (i, j) = numers::layout::broadcast_conflict(shapes)?;
    Some(PyValueError::new_err(format!(
        "shape mismatch: objects cannot be broadcast to a single shape.  Mismatch is between arg \
         {i} with shape {} and arg {j} with shape {}.",
        shape_text(shapes[i]),
        shape_text(shapes[j])
    )))
}

/// A shape as Python writes it: `(2, 3)`, `(2,)`.
pub fn shape_text(shape: &[usize]) -> String {
    match shape {
        [n] => format!("({n},)"),
        _ => {
            let dims: Vec<String> = shape.iter().map(ToString::to_string).collect();
            format!("({})", dims.join(", "))
        }
    }
}

/// The `TypeError` for a dtype that numers does not have (yet).
pub fn unsupported(what: impl std::fmt::Display) -> PyErr {
    PyTypeError::new_err(format!("unsupported dtype: {what}"))
}

/// `repr()` of a Python object, for messages.
pub fn repr(obj: &Bound<'_, PyAny>) -> String {
    obj.repr().map_or_else(
        |_| "<object>".into(),
        |s: Bound<'_, PyString>| s.to_string(),
    )
}
