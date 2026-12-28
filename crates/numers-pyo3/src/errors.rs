//! `numers::Error` as Python exceptions, and floating-point events as NumPy reports them.
#![forbid(unsafe_code)]

use pyo3::exceptions::{
    PyFloatingPointError, PyIndexError, PyMemoryError, PyNameError, PyNotImplementedError,
    PyOSError, PyOverflowError, PyRecursionError, PyRuntimeError, PyRuntimeWarning, PyTypeError,
    PyUnicodeDecodeError, PyUnicodeEncodeError, PyValueError,
};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

use numers::{ErrAction, ErrState, Error, FpEvent, capture_events, with_errstate};

/// The floating-point error handling that `numers.errstate` and `numers.seterr` set, as
/// `numers.geterr()` gives it in this thread or task.
pub fn err_state(py: Python<'_>) -> PyResult<ErrState> {
    if let Some(state) = crate::api::state(py)? {
        return Ok(state);
    }
    let state = py.import("numers")?.call_method0("geterr")?;
    let state = state.cast::<PyDict>()?;
    let action = |kind: &str| -> PyResult<ErrAction> {
        let name: String = state.as_any().get_item(kind)?.extract()?;
        ErrAction::parse(&name).map_err(|e| to_pyerr(py, e, "errstate"))
    };
    Ok(ErrState {
        divide: action("divide")?,
        over: action("over")?,
        under: action("under")?,
        invalid: action("invalid")?,
    })
}

/// Runs `f`, then treats its floating-point errors as `numers.errstate` says and raises its error
/// as [`to_pyerr`] does. `op` names the operation in the messages (`"divide"`, `"sum"`).
///
/// `f` runs with the GIL held, so that Python threads do not write the arguments meanwhile.
pub fn guard<T>(py: Python<'_>, op: &str, f: impl FnOnce() -> numers::Result<T>) -> PyResult<T> {
    let state = err_state(py)?;
    let ignored = [state.divide, state.over, state.under, state.invalid]
        .iter()
        .all(|&a| a == ErrAction::Ignore);
    let action = match ignored {
        true => ErrAction::Ignore,
        false => ErrAction::Warn,
    };
    // Collect every event: what to do about each is decided by `signal`.
    let (out, events) = capture_events(|| with_errstate(ErrState::all(action), f));
    let out = out.map_err(|e| to_pyerr(py, e, op))?;
    if !events.is_empty() {
        signal(py, &state, op, events)?;
    }
    Ok(out)
}

/// Handles the floating-point events of `op` as `state` says, each kind once and in NumPy's
/// order: divide, over, under, invalid.
pub fn signal(
    py: Python<'_>,
    state: &ErrState,
    op: &str,
    mut events: Vec<FpEvent>,
) -> PyResult<()> {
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

/// The exception that numers raises for `e`, raised by the operation `op`: `LinAlgError` is
/// `numers.linalg.LinAlgError`.
pub fn to_pyerr(py: Python<'_>, e: Error, op: &str) -> PyErr {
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
        Error::Io(m) if m.starts_with("bad .npz archive") => {
            match py
                .import("zipfile")
                .and_then(|z| z.getattr("BadZipFile")?.call1((m,)))
            {
                Ok(e) => PyErr::from_value(e),
                Err(e) => e,
            }
        }
        Error::Io(_) => PyOSError::new_err(msg),
        Error::Runtime(_) => PyRuntimeError::new_err(msg),
        Error::Bounds(_) => PyOverflowError::new_err(msg),
        Error::Memory(_) => PyMemoryError::new_err(msg),
        Error::Recursion(_) => PyRecursionError::new_err(msg),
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
