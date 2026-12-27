//! The thread's floating-point error policy (`seterr`/`geterr`) and print options
//! (`set_printoptions`/`get_printoptions`, `array2string`): the first in a context variable, as NumPy
//! keeps it, the second in the core's thread-local state.
#![forbid(unsafe_code)]

use std::cell::{Cell, RefCell};

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyDict, PyString, PyTuple};

use numers::{DType, Element, ErrAction, ErrState, FloatMode, Formatter, PrintOptions, Sign};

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

/// The context variable that holds the error state, as NumPy keeps it: each thread and each
/// `asyncio` task has its own.
fn state_var(py: Python<'_>) -> PyResult<&Bound<'_, PyAny>> {
    static VAR: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
    let var = VAR.get_or_try_init(py, || {
        let default = PyDict::new(py);
        default.set_item("default", policy(ErrState::default()))?;
        py.import("contextvars")?
            .call_method("ContextVar", ("numers.errstate",), Some(&default))
            .map(Bound::unbind)
    })?;
    Ok(var.bind(py))
}

/// The error state of the running context.
pub fn err_state(py: Python<'_>) -> PyResult<ErrState> {
    let state = state_var(py)?.call_method0(pyo3::intern!(py, "get"))?;
    let state = state.cast::<PyTuple>()?;
    let action = |i: usize| -> PyResult<ErrAction> {
        ErrAction::parse(state.get_borrowed_item(i)?.cast::<PyString>()?.to_str()?)
            .map_err(|e| crate::error::to_py(py, e, "errstate"))
    };
    Ok(ErrState {
        divide: action(0)?,
        over: action(1)?,
        under: action(2)?,
        invalid: action(3)?,
    })
}

/// Whether the context ignores every error, without making its `ErrState`.
pub fn all_ignored(py: Python<'_>) -> PyResult<bool> {
    let state = state_var(py)?.call_method0(pyo3::intern!(py, "get"))?;
    for action in state.try_iter()? {
        if action?.cast::<PyString>()?.to_str()? != "ignore" {
            return Ok(false);
        }
    }
    Ok(true)
}

/// `(divide, over, under, invalid)` of the context's `ErrState`.
#[pyfunction]
pub fn _geterr(py: Python<'_>) -> PyResult<Policy> {
    Ok(policy(err_state(py)?))
}

/// Sets the given parts of the context's `ErrState`; returns the previous one as `_geterr`.
#[pyfunction]
#[pyo3(signature = (divide=None, over=None, under=None, invalid=None))]
pub fn _seterr(
    py: Python<'_>,
    divide: Option<&str>,
    over: Option<&str>,
    under: Option<&str>,
    invalid: Option<&str>,
) -> PyResult<Policy> {
    let old = err_state(py)?;
    let mut s = old;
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
                     'ignore', 'warn', 'raise', 'print', 'log' or 'call'"
                ))
            })?;
        }
    }
    state_var(py)?.call_method1("set", (policy(s),))?;
    Ok(policy(old))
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

thread_local! {
    /// The dict behind the thread's `PrintOptions::formatter`, for `get_printoptions`.
    static FORMATTER: RefCell<Option<Py<PyDict>>> = const { RefCell::new(None) };
    /// What a Python formatter raised while the core was printing.
    static RAISED: Cell<Option<PyErr>> = const { Cell::new(None) };
}

/// `str(a)`.
pub fn array_text(a: &numers::Array) -> PyResult<String> {
    printable(a)?;
    printed(numers::array_str(a, &numers::get_printoptions()))
}

/// An error for the few arrays that cannot be printed, as in NumPy.
pub fn printable(a: &numers::Array) -> PyResult<()> {
    numers::element::printable(a)
        .map_err(|e| Python::attach(|py| crate::error::to_py(py, e, "repr")))
}

/// The text the core printed, or the exception that a Python formatter raised meanwhile.
pub fn printed(text: String) -> PyResult<String> {
    RAISED.take().map_or(Ok(text), Err)
}

/// NumPy's `formatter` dict for the dtypes that numers has: `all`, then `int_kind`, `float_kind` and
/// `complex_kind`, then `bool`, `int`, `float`, `complexfloat`, `datetime`, `timedelta` and `numpystr`,
/// the later ones first.
fn formatter(d: &Bound<'_, PyDict>) -> PyResult<Formatter> {
    let find = |keys: &[&str]| -> PyResult<Option<Py<PyAny>>> {
        for k in keys {
            if let Some(f) = d.get_item(k)?.filter(|f| !f.is_none()) {
                return Ok(Some(f.unbind()));
            }
        }
        Ok(None)
    };
    let of_bool = find(&["bool", "all"])?;
    let of_int = find(&["int", "int_kind", "all"])?;
    let of_float = find(&["float", "float_kind", "all"])?;
    let of_complex = find(&["complexfloat", "complex_kind", "all"])?;
    let of_datetime = find(&["datetime", "all"])?;
    let of_timedelta = find(&["timedelta", "all"])?;
    let of_text = find(&["numpystr", "str_kind", "all"])?;
    Ok(Formatter::of_elements(move |x: &Element| {
        let f = match x.dtype() {
            DType::Bool => &of_bool,
            DType::Datetime(_) => &of_datetime,
            DType::Timedelta(_) => &of_timedelta,
            d if d.is_text() => &of_text,
            d if !d.is_numeric() => return None,
            d if d.is_float() => &of_float,
            d if d.is_complex() => &of_complex,
            _ => &of_int,
        };
        let f = f.as_ref()?;
        let word = Python::attach(|py| {
            let a = x.to_array(x.dtype());
            let a = a.map_err(|e| crate::error::to_py(py, e, "array2string"))?;
            let word = f
                .bind(py)
                .call1((crate::scalar::element_to_py(py, a, None)?,))?;
            Ok(word.cast_into::<PyString>()?.to_string())
        });
        Some(word.unwrap_or_else(|e| {
            RAISED.set(Some(e));
            String::new()
        }))
    }))
}

thread_local! {
    /// `override_repr=` of `set_printoptions`.
    static REPR: std::cell::RefCell<Option<Py<PyAny>>> = const { std::cell::RefCell::new(None) };
}

/// The `repr` of an array by the function that `set_printoptions(override_repr=)` was given.
pub fn override_repr(a: &Bound<'_, PyAny>) -> PyResult<Option<String>> {
    let f = REPR.with_borrow(|f| f.as_ref().map(|f| f.clone_ref(a.py())));
    f.map(|f| f.bind(a.py()).call1((a,))?.extract()).transpose()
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
    let formatter = FORMATTER.with_borrow(|f| f.as_ref().map(|f| f.clone_ref(py)));
    d.set_item("formatter", formatter)?;
    d.set_item("legacy", false)?;
    let repr = REPR.with_borrow(|f| f.as_ref().map(|f| f.clone_ref(py)));
    d.set_item("override_repr", repr)?;
    Ok(d)
}

/// Sets the given print options on this thread; `formatter` is reset if it is not given, as in NumPy.
#[pyfunction]
#[pyo3(signature = (precision=None, threshold=None, edgeitems=None, linewidth=None, suppress=None, nanstr=None, infstr=None, sign=None, floatmode=None, formatter=None, override_repr=None))]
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
    formatter: Option<Bound<'_, PyDict>>,
    override_repr: Option<Py<PyAny>>,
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
    REPR.set(override_repr);
    o.formatter = formatter.as_ref().map(self::formatter).transpose()?;
    numers::set_printoptions(o);
    FORMATTER.set(formatter.map(Bound::unbind));
    Ok(())
}

/// `numers.array2string(a, separator=, prefix=)` with the thread's print options.
#[pyfunction]
pub fn _array2string(a: &Bound<'_, PyAny>, separator: &str, prefix: &str) -> PyResult<String> {
    let a = to_array(a, None)?.0;
    printable(&a)?;
    printed(numers::array2string(
        &a,
        &numers::get_printoptions(),
        separator,
        prefix,
    ))
}
