//! `numers::Error` as Python exceptions, and floating-point events as NumPy reports them.
#![forbid(unsafe_code)]

use pyo3::exceptions::{
    PyFloatingPointError, PyIndexError, PyNotImplementedError, PyOSError, PyOverflowError,
    PyRuntimeWarning, PyTypeError, PyUnicodeDecodeError, PyUnicodeEncodeError, PyValueError,
};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyString};

use numers::{ErrAction, Error, FpFlags, capture_events};

/// Runs a core call for the operation `op` (`"divide"`, `"scalar divide"`, `"sum"`) without the
/// GIL, then reports its floating-point events per the thread's `ErrState` and maps its error.
/// Calls into the core that can raise floating-point errors go through here or [`run`], or their
/// `_sized` forms, exactly once.
pub fn guard<T: Send>(
    py: Python<'_>,
    op: &str,
    f: impl FnOnce() -> numers::Result<T> + Send,
) -> PyResult<T> {
    run(py, op, f)?.map_err(|e| to_py(py, e, op))
}

/// [`guard`] for a call that works on about `work` elements, 0 for one that only makes a view.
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

/// [`run`] for a call that works on about `work` elements.
pub fn run_sized<T: Send>(
    py: Python<'_>,
    op: &str,
    work: usize,
    f: impl FnOnce() -> numers::Result<T> + Send,
) -> PyResult<numers::Result<T>> {
    let (out, events) = match work < RELEASE_GIL {
        true => capture_events(f),
        false => py.detach(|| capture_events(f)),
    };
    // A failed call raises its error alone, as NumPy stops at the first problem.
    for e in events.into_iter().filter(|_| out.is_ok()) {
        emit(py, op, e.action, e.flags)?;
    }
    Ok(out)
}

/// One floating-point event of the operation `op`, as `action` of the `ErrState` has it.
pub fn emit(py: Python<'_>, op: &str, action: ErrAction, flags: FpFlags) -> PyResult<()> {
    let msg = format!("{} encountered in {op}", flags.label());
    match action {
        ErrAction::Ignore => {}
        ErrAction::Raise => return Err(to_py(py, Error::FloatingPointError(flags), op)),
        ErrAction::Print => {
            let print = py.import("builtins")?.getattr("print")?;
            print.call1((format!("Warning: {msg}"),))?;
        }
        ErrAction::Call => {
            // `numers.seterrcall` keeps its function here; NumPy calls it like this.
            let call = py.import("numers")?.getattr("_errcall").ok();
            match call.filter(|c| !c.is_none()) {
                Some(c) => drop(c.call1((flags.label(), flags.bits()))?),
                None => warn(py, &msg)?,
            }
        }
        ErrAction::Warn => warn(py, &msg)?,
    }
    Ok(())
}

fn warn(py: Python<'_>, msg: &str) -> PyResult<()> {
    let msg = std::ffi::CString::new(msg).expect("no NUL in a message");
    PyErr::warn(py, &py.get_type::<PyRuntimeWarning>(), &msg, 1)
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
