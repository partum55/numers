//! Statistics and the `nan*` functions: `nansum`..., `median`, `percentile`, `quantile`,
//! `average`, `ptp`, `cumulative_sum`/`prod`.
#![forbid(unsafe_code)]

use pyo3::exceptions::{
    PyIndexError, PyRuntimeWarning, PyTypeError, PyValueError, PyZeroDivisionError,
};
use pyo3::prelude::*;
use pyo3::types::{PyFloat, PyInt, PyTuple};

use numers::Error;
use numers::reduce::NanOp;
use numers::sort::{QuantileMethod, QuantileOptions};

use crate::array::{PyArray, axes_of, result};
use crate::convert::to_array;
use crate::error::guard;
use crate::methods::{dtype_opt, into_out, write_out};

type Obj<'py> = Bound<'py, PyAny>;

/// `nansum`, `nanprod`, `nanmin`, `nanmax`, `nanmean`, `nanvar`, `nanstd` and `ptp`.
#[pyfunction]
#[pyo3(signature = (kind, a, axis=None, keepdims=false, ddof=0))]
pub fn _nan(
    py: Python<'_>,
    kind: &str,
    a: &Obj<'_>,
    axis: Option<&Obj<'_>>,
    keepdims: bool,
    ddof: i64,
) -> PyResult<Py<PyAny>> {
    let what = match kind {
        "nansum" => NanOp::Sum,
        "nanprod" => NanOp::Prod,
        "nanmin" => NanOp::Min,
        "nanmax" => NanOp::Max,
        "nanmean" => NanOp::Mean,
        "nanvar" => NanOp::Var,
        "nanstd" => NanOp::Std,
        _ => NanOp::Ptp,
    };
    let (x, axes) = (to_array(a, None)?.0, axes_of(axis)?);
    let r = guard(py, kind, || {
        numers::reduce::nan_reduce(&x, what, axes.as_deref(), keepdims, ddof)
    })?;
    result(py, r, None)
}

/// `nanargmin`/`nanargmax`.
#[pyfunction]
pub fn _nanarg(
    py: Python<'_>,
    a: &Obj<'_>,
    axis: Option<isize>,
    keepdims: bool,
    largest: bool,
) -> PyResult<Py<PyAny>> {
    let x = to_array(a, None)?.0;
    let r = guard(py, "nanarg", || {
        numers::reduce::nan_arg(&x, axis, keepdims, largest)
    })
    .map_err(|e| match e.is_instance_of::<PyValueError>(py) {
        true => PyValueError::new_err("All-NaN slice encountered"),
        false => e,
    })?;
    result(py, r, None)
}

/// `nancumsum`/`nancumprod`.
#[pyfunction]
pub fn _nancum(
    py: Python<'_>,
    a: &Obj<'_>,
    axis: Option<isize>,
    multiply: bool,
) -> PyResult<Py<PyAny>> {
    let x = to_array(a, None)?.0;
    let r = guard(py, "nancum", || {
        numers::reduce::nan_cumulate(&x, axis, multiply)
    })?;
    result(py, r, None)
}

/// `cumulative_sum`/`cumulative_prod`.
#[pyfunction]
#[pyo3(signature = (x, axis, multiply, include_initial, dtype=None, out=None))]
pub fn _cumulative(
    py: Python<'_>,
    x: &Obj<'_>,
    axis: Option<isize>,
    multiply: bool,
    include_initial: bool,
    dtype: Option<&Obj<'_>>,
    out: Option<Bound<'_, PyArray>>,
) -> PyResult<Py<PyAny>> {
    let a = to_array(x, None)?.0;
    let axis = match axis {
        Some(ax) => ax,
        None if a.ndim() == 1 => 0,
        None => {
            return Err(PyValueError::new_err(
                "For arrays which have more than one dimension \"axis\" argument is required.",
            ));
        }
    };
    let (dtype, o) = (
        dtype_opt(dtype)?,
        out.as_ref().map(|o| o.borrow().inner.clone()),
    );
    let r = guard(py, "cumulative", || {
        numers::reduce::cumulative(&a, axis, multiply, include_initial, dtype, o.as_ref())
    })?;
    result(py, r, out)
}

/// `median`/`nanmedian`.
#[pyfunction]
pub fn _median(
    py: Python<'_>,
    a: &Obj<'_>,
    axis: Option<&Obj<'_>>,
    keepdims: bool,
    nan: bool,
    out: Option<Bound<'_, PyArray>>,
) -> PyResult<Py<PyAny>> {
    let (x, axes) = (to_array(a, None)?.0, axes_of(axis)?);
    let (r, events) = py.detach(|| {
        numers::capture_events(|| numers::sort::median_with(&x, axes.as_deref(), keepdims, nan))
    });
    let r = r.map_err(|e| crate::error::to_py(py, e, "divide"))?;
    if !events.is_empty() {
        let lanes_empty = x.is_empty();
        let category = py.get_type::<PyRuntimeWarning>();
        PyErr::warn(
            py,
            &category,
            match lanes_empty {
                true => c"Mean of empty slice",
                false => c"All-NaN slice encountered",
            },
            1,
        )?;
        if !nan {
            PyErr::warn(
                py,
                &category,
                match r.ndim() {
                    0 => c"invalid value encountered in scalar divide",
                    _ => c"invalid value encountered in divide",
                },
                1,
            )?;
        }
    }
    into_out(py, r, out)
}

/// `percentile`/`quantile` and their `nan` forms (`percent`: `q` in percent).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn _quantile(
    py: Python<'_>,
    a: &Obj<'_>,
    q: &Obj<'_>,
    axis: Option<&Obj<'_>>,
    out: Option<&Obj<'_>>,
    method: &str,
    keepdims: bool,
    weights: Option<&Obj<'_>>,
    percent: bool,
    nan: bool,
) -> PyResult<Py<PyAny>> {
    let x = to_array(a, None)?.0;
    if x.dtype().is_complex() {
        return Err(PyTypeError::new_err("a must be an array of real numbers"));
    }
    let qa = to_array(q, None)?.0;
    let mut in_range = true;
    let top = if percent { 100.0 } else { 1.0 };
    guard(py, "quantile", || {
        qa.for_each_scalar(|_, s| {
            in_range &= s.to_f64().is_some_and(|q| (0.0..=top).contains(&q));
        })
    })?;
    if !in_range {
        return Err(PyValueError::new_err(if percent {
            "Percentiles must be in the range [0, 100]"
        } else {
            "Quantiles must be in the range [0, 1]"
        }));
    }
    let axes = axes_of(axis)?;
    let weights = weights
        .filter(|w| !w.is_none())
        .map(|w| to_array(w, None).map(|w| w.0))
        .transpose()?;
    if let Some(w) = &weights {
        if method != "inverted_cdf" {
            return Err(PyValueError::new_err(format!(
                "Only method 'inverted_cdf' supports weights. Got: {method}."
            )));
        }
        if w.shape() != x.shape() && axes.is_none() {
            return Err(PyTypeError::new_err(
                "Axis must be specified when shapes of a and weights differ.",
            ));
        }
        let mut negative = false;
        guard(py, "quantile", || {
            w.for_each_scalar(|_, s| negative |= s.to_f64().is_some_and(|w| w < 0.0))
        })?;
        if negative {
            return Err(PyValueError::new_err("Weights must be non-negative."));
        }
    }
    let Some(method) = QuantileMethod::parse(method) else {
        let names: Vec<String> = QuantileMethod::ALL
            .iter()
            .map(|m| format!("'{}'", m.0))
            .collect();
        return Err(PyValueError::new_err(format!(
            "'{method}' is not a valid method. Use one of: dict_keys([{}])",
            names.join(", ")
        )));
    };
    if qa.ndim() > 2 {
        return Err(PyValueError::new_err("q must be a scalar or 1d"));
    }
    let opts = QuantileOptions {
        method,
        percent,
        keepdims,
        ignore_nan: nan,
        weights: weights.as_ref(),
        weak_q: q.is_exact_instance_of::<PyFloat>() || q.is_exact_instance_of::<PyInt>(),
    };
    let (r, events) = py.detach(|| {
        numers::capture_events(|| numers::sort::quantile_with(&x, &qa, axes.as_deref(), opts))
    });
    let r = r.map_err(|e| match e {
        Error::Empty => PyIndexError::new_err("index -1 is out of bounds for axis 0 with size 0"),
        Error::UnsupportedDType { .. } => PyTypeError::new_err(
            "numpy boolean subtract, the `-` operator, is not supported, use the bitwise_xor, the \
             `^` operator, or the logical_xor function instead.",
        ),
        Error::ShapeMismatch => PyValueError::new_err(
            "Shape of weights must be consistent with shape of a along specified axis.",
        ),
        Error::InvalidValue if weights.is_some() => {
            PyValueError::new_err("Weights included NaN, inf or were all zero.")
        }
        e => crate::error::to_py(py, e, "quantile"),
    })?;
    if !events.is_empty() {
        let msg = c"All-NaN slice encountered";
        PyErr::warn(py, &py.get_type::<PyRuntimeWarning>(), msg, 1)?;
    }
    let Some(out) = crate::ufunc::out_of(out.cloned())? else {
        return result(py, r, None);
    };
    if !method.is_discrete() {
        write_out(py, &r, &out, "add", "")?;
        return Ok(out.into_any().unbind());
    }
    let shape = out.borrow().inner.shape().to_vec();
    if shape != r.shape() {
        return Err(PyValueError::new_err(format!(
            "Wrong shape of argument 'out', shape={} is required; got shape={}.",
            crate::error::shape_text(r.shape()),
            crate::error::shape_text(&shape)
        )));
    }
    into_out(py, r, Some(out))
}

#[pyfunction]
#[pyo3(signature = (a, axis=None, weights=None, returned=false, *, keepdims=false))]
pub fn average(
    py: Python<'_>,
    a: &Obj<'_>,
    axis: Option<&Obj<'_>>,
    weights: Option<&Obj<'_>>,
    returned: bool,
    keepdims: bool,
) -> PyResult<Py<PyAny>> {
    let x = to_array(a, None)?.0;
    let w = weights
        .filter(|w| !w.is_none())
        .map(|w| to_array(w, None).map(|a| a.0))
        .transpose()?;
    let axes = axes_of(axis)?;
    let (avg, sum) = guard(py, "average", || {
        let aligned = match (&w, &axes) {
            (Some(w), Some(axes)) if w.shape() != x.shape() => {
                numers::math_fn::weights_along(w, &x, axes)?
            }
            _ => None,
        };
        let aligned = aligned.map(|w| w.broadcast_to(x.shape())).transpose()?;
        numers::reduce::average(
            &x,
            aligned.as_ref().or(w.as_ref()),
            axes.as_deref(),
            keepdims,
        )
    })
    .map_err(|e| {
        let Some(w) = &w else { return e };
        match e.value(py).to_string().as_str() {
            _ if w.shape() != x.shape() && axes.is_none() => {
                PyTypeError::new_err("Axis must be specified when shapes of a and weights differ.")
            }
            "operands could not be broadcast together" => PyValueError::new_err(
                "Shape of weights must be consistent with shape of a along specified axis.",
            ),
            "invalid value" => {
                PyZeroDivisionError::new_err("Weights sum to zero, can't be normalized")
            }
            _ => e,
        }
    })?;
    let avg = result(py, avg, None)?;
    if returned {
        return Ok(PyTuple::new(py, [avg, result(py, sum, None)?])?
            .into_any()
            .unbind());
    }
    Ok(avg)
}
