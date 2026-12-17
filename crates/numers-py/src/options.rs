//! The thread's floating-point error policy (`seterr`/`geterr`) and print options
//! (`set_printoptions`/`get_printoptions`, `array2string`), on the core's thread-local state.
#![forbid(unsafe_code)]

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use numers::{ErrAction, ErrState, FloatMode, PrintOptions, Sign};

use crate::convert::to_array;

type Policy = (&'static str, &'static str, &'static str, &'static str);

fn policy(s: ErrState) -> Policy {
    (
        s.divide.as_str(),
        s.over.as_str(),
        s.under.as_str(),
        s.invalid.as_str(),
    )
}

/// `(divide, over, under, invalid)` of the thread's `ErrState`.
#[pyfunction]
pub fn _geterr() -> Policy {
    policy(numers::get_err())
}

/// Sets the given parts of the thread's `ErrState`; returns the previous one as `_geterr`.
#[pyfunction]
#[pyo3(signature = (divide=None, over=None, under=None, invalid=None))]
pub fn _seterr(
    divide: Option<&str>,
    over: Option<&str>,
    under: Option<&str>,
    invalid: Option<&str>,
) -> PyResult<Policy> {
    let mut s = numers::get_err();
    for (slot, v) in [
        (&mut s.divide, divide),
        (&mut s.over, over),
        (&mut s.under, under),
        (&mut s.invalid, invalid),
    ] {
        if let Some(v) = v {
            *slot = ErrAction::parse(v).map_err(|_| {
                PyValueError::new_err(format!(
                    "{v:?} is not a valid error handling mode; use one of \
                     'ignore', 'warn', 'raise', 'print' or 'call'"
                ))
            })?;
        }
    }
    Ok(policy(numers::set_err(s)))
}

fn sign_str(s: Sign) -> &'static str {
    match s {
        Sign::Plus => "+",
        Sign::Space => " ",
        _ => "-",
    }
}

fn mode_str(m: FloatMode) -> &'static str {
    match m {
        FloatMode::Fixed => "fixed",
        FloatMode::Unique => "unique",
        FloatMode::MaxPrecEqual => "maxprec_equal",
        _ => "maxprec",
    }
}

/// The thread's print options as NumPy's `get_printoptions()` dict.
#[pyfunction]
pub fn _get_printoptions(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let o = numers::get_printoptions();
    let d = PyDict::new(py);
    d.set_item("edgeitems", o.edgeitems)?;
    d.set_item("threshold", o.threshold)?;
    d.set_item("floatmode", mode_str(o.floatmode))?;
    d.set_item("precision", o.precision)?;
    d.set_item("suppress", o.suppress)?;
    d.set_item("linewidth", o.linewidth)?;
    d.set_item("nanstr", o.nanstr)?;
    d.set_item("infstr", o.infstr)?;
    d.set_item("sign", sign_str(o.sign))?;
    d.set_item("formatter", py.None())?;
    d.set_item("legacy", false)?;
    d.set_item("override_repr", py.None())?;
    Ok(d)
}

/// Sets the given print options on this thread.
#[pyfunction]
#[pyo3(signature = (precision=None, threshold=None, edgeitems=None, linewidth=None, suppress=None, nanstr=None, infstr=None, sign=None, floatmode=None))]
#[allow(clippy::too_many_arguments)]
pub fn _set_printoptions(
    precision: Option<usize>,
    threshold: Option<usize>,
    edgeitems: Option<usize>,
    linewidth: Option<usize>,
    suppress: Option<bool>,
    nanstr: Option<String>,
    infstr: Option<String>,
    sign: Option<&str>,
    floatmode: Option<&str>,
) -> PyResult<()> {
    let mut o: PrintOptions = numers::get_printoptions();
    o.precision = precision.unwrap_or(o.precision);
    o.threshold = threshold.unwrap_or(o.threshold);
    o.edgeitems = edgeitems.unwrap_or(o.edgeitems);
    o.linewidth = linewidth.unwrap_or(o.linewidth);
    o.suppress = suppress.unwrap_or(o.suppress);
    o.nanstr = nanstr.unwrap_or(o.nanstr);
    o.infstr = infstr.unwrap_or(o.infstr);
    if let Some(s) = sign {
        o.sign = match s {
            "-" => Sign::Minus,
            "+" => Sign::Plus,
            " " => Sign::Space,
            _ => {
                return Err(PyValueError::new_err(
                    "sign option must be one of ' ', '+', or '-'",
                ));
            }
        };
    }
    if let Some(m) = floatmode {
        o.floatmode = match m {
            "fixed" => FloatMode::Fixed,
            "unique" => FloatMode::Unique,
            "maxprec" => FloatMode::MaxPrec,
            "maxprec_equal" => FloatMode::MaxPrecEqual,
            _ => {
                return Err(PyValueError::new_err(
                    "floatmode option must be one of 'fixed', 'unique', 'maxprec', or \
                     'maxprec_equal'",
                ));
            }
        };
    }
    numers::set_printoptions(o);
    Ok(())
}

/// `numers.array2string(a, separator=, prefix=)` with the thread's print options.
#[pyfunction]
pub fn _array2string(a: &Bound<'_, PyAny>, separator: &str, prefix: &str) -> PyResult<String> {
    let a = to_array(a, None)?.0;
    Ok(numers::array2string(
        &a,
        &numers::get_printoptions(),
        separator,
        prefix,
    ))
}
