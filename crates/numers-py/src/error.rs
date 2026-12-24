//! `numers::Error` as Python exceptions, and floating-point events as NumPy reports them.
#![forbid(unsafe_code)]

use pyo3::exceptions::{
    PyDeprecationWarning, PyFloatingPointError, PyIndexError, PyNameError, PyNotImplementedError,
    PyOSError, PyOverflowError, PyRuntimeWarning, PyTypeError, PyUnicodeDecodeError,
    PyUnicodeEncodeError, PyValueError,
};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyString};

use numers::{
    Array, DType, ErrAction, ErrState, Error, FpEvent, FpFlags, Scalar, capture_events,
    with_errstate,
};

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
const RELEASE_GIL: usize = 4096;

/// Calls on fewer elements do not look whether all errors are ignored: it would cost more than
/// finding them does.
const LOOK_AHEAD: usize = 1 << 14;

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
    let action = match sized && crate::options::all_ignored(py)? {
        true => ErrAction::Ignore,
        false => ErrAction::Warn,
    };
    let (out, events) = capture_as(py, work, action, f);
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
    capture_as(py, work, ErrAction::Warn, f)
}

fn capture_as<T: Send>(
    py: Python<'_>,
    work: usize,
    action: ErrAction,
    f: impl FnOnce() -> numers::Result<T> + Send,
) -> (numers::Result<T>, Vec<FpEvent>) {
    let all = || with_errstate(ErrState::all(action), f);
    match work < RELEASE_GIL {
        true => capture_events(all),
        false => py.detach(|| capture_events(all)),
    }
}

/// Handles the floating-point events of `op` as the context's `ErrState` says, each kind once
/// and in NumPy's order: divide, over, under, invalid.
pub fn signal(py: Python<'_>, op: &str, mut events: Vec<FpEvent>) -> PyResult<()> {
    let state = crate::options::err_state(py)?;
    let status = events.iter().fold(0, |bits, e| bits | e.flags.bits());
    // NumPy names the casts inside an operation `cast`, and the squares of a variance `square`.
    let cast = |e: &FpEvent| e.op == "cast" || e.op == "square";
    events.sort_by_key(|e| (!cast(e), e.flags.bits()));
    events.dedup_by_key(|e| (cast(e), e.flags.bits()));
    for e in events {
        let kind = e.flags.label();
        let op = if cast(&e) { e.op.as_str() } else { op };
        let msg = format!("{kind} encountered in {op}");
        // `numers.seterrcall` keeps its function here.
        let errcall = || {
            let call = py.import("numers")?.getattr("_errcall")?;
            PyResult::Ok((!call.is_none()).then_some(call))
        };
        match state.action_for(e.flags) {
            ErrAction::Ignore => {}
            ErrAction::Warn => warn(py, &msg)?,
            ErrAction::Raise => return Err(PyFloatingPointError::new_err(msg)),
            ErrAction::Print => {
                let print = py.import("builtins")?.getattr("print")?;
                print.call1((format!("Warning: {msg}"),))?;
            }
            ErrAction::Call => match errcall()? {
                Some(call) => drop(call.call1((kind, status))?),
                None => {
                    return Err(PyNameError::new_err(format!(
                        "python callback specified for {kind} (in  {op}) but no function found."
                    )));
                }
            },
            ErrAction::Log => match errcall()? {
                Some(log) => drop(log.call_method1("write", (format!("Warning: {msg}\n"),))?),
                None => {
                    return Err(PyNameError::new_err(format!(
                        "log specified for {kind} (in {op}) but no object with write method found."
                    )));
                }
            },
        }
    }
    Ok(())
}

fn warn(py: Python<'_>, msg: &str) -> PyResult<()> {
    let msg = std::ffi::CString::new(msg).expect("no NUL in a message");
    PyErr::warn(py, &py.get_type::<PyRuntimeWarning>(), &msg, 1)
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

/// The Python exception for `e`, raised by the operation `op`.
pub fn to_py(py: Python<'_>, e: Error, op: &str) -> PyErr {
    let msg = e.to_string();
    match e {
        Error::IndexOutOfRange { .. } | Error::Index(_) => PyIndexError::new_err(msg),
        Error::Type(_) | Error::UnsupportedDType { .. } => PyTypeError::new_err(msg),
        Error::Promotion(_) => numers_error(py, "exceptions", "DTypePromotionError", msg),
        Error::LinAlg(_) => numers_error(py, "linalg", "LinAlgError", msg),
        Error::AxisOutOfRange { axis, ndim } => numers_error(
            py,
            "exceptions",
            "AxisError",
            format!("axis {axis} is out of bounds for array of dimension {ndim}"),
        ),
        Error::ShapeMismatch => {
            PyValueError::new_err("operands could not be broadcast together".to_string())
        }
        Error::NotAPermutation => PyValueError::new_err("axes don't match array"),
        Error::ReadOnly => PyValueError::new_err("assignment destination is read-only"),
        Error::Singular => numers_error(py, "linalg", "LinAlgError", "Singular matrix".into()),
        Error::NotPositiveDefinite => numers_error(
            py,
            "linalg",
            "LinAlgError",
            "Matrix is not positive definite".into(),
        ),
        Error::NoConvergence => numers_error(py, "linalg", "LinAlgError", msg),
        Error::IncompatibleDType { .. } | Error::CastError { .. } => PyTypeError::new_err(msg),
        Error::Overflow => PyOverflowError::new_err(msg),
        Error::FloatingPointError(flags) => {
            PyFloatingPointError::new_err(format!("{} encountered in {op}", flags.label()))
        }
        Error::NotImplemented(_) | Error::NotYet { .. } => PyNotImplementedError::new_err(msg),
        Error::Io(_) => PyOSError::new_err(msg),
        Error::Runtime(_) => pyo3::exceptions::PyRuntimeError::new_err(msg),
        Error::Bounds(_) => PyOverflowError::new_err(msg),
        Error::Memory(_) => pyo3::exceptions::PyMemoryError::new_err(msg),
        Error::Recursion(_) => pyo3::exceptions::PyRecursionError::new_err(msg),
        Error::Codec {
            encode,
            encoding,
            input,
            start,
            end,
            reason,
        } => codec_error(py, encode, encoding, &input, start, end, &reason).unwrap_or_else(|e| e),
        _ => PyValueError::new_err(msg),
    }
}

/// Python's `UnicodeEncodeError` or `UnicodeDecodeError` for a failed codec.
fn codec_error(
    py: Python<'_>,
    encode: bool,
    encoding: &str,
    input: &[u32],
    start: usize,
    end: usize,
    reason: &str,
) -> PyResult<PyErr> {
    let e = if encode {
        let text: String = input
            .iter()
            .map(|&c| char::from_u32(c).unwrap_or('\u{fffd}'))
            .collect();
        let args = (encoding, text, start, end, reason);
        py.get_type::<PyUnicodeEncodeError>().call1(args)?
    } else {
        let bytes: Vec<u8> = input.iter().map(|&b| b as u8).collect();
        let args = (encoding, PyBytes::new(py, &bytes), start, end, reason);
        py.get_type::<PyUnicodeDecodeError>().call1(args)?
    };
    Ok(PyErr::from_value(e))
}

/// An exception class that numers defines in Python (`numers.linalg.LinAlgError`), made lazily.
pub fn numers_error(py: Python<'_>, module: &str, class: &str, msg: String) -> PyErr {
    match py
        .import(format!("numers.{module}"))
        .and_then(|m| m.getattr(class))
    {
        Ok(cls) => PyErr::from_type(cls.cast_into().expect("an exception class"), msg),
        Err(e) => e,
    }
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
