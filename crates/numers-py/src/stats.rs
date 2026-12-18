//! Statistics and the `nan*` functions: `nansum`..., `median`, `percentile`, `quantile`,
//! `average`, `ptp`, `cumulative_sum`/`prod`.
#![forbid(unsafe_code)]

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyTuple;

use numers::reduce::NanOp;
use numers::sort::QuantileMethod;

use crate::array::{PyArray, axes_of, result};
use crate::convert::to_array;
use crate::error::guard;
use crate::methods::dtype_opt;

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

fn method(m: &str) -> PyResult<QuantileMethod> {
    Ok(match m {
        "linear" => QuantileMethod::Linear,
        "lower" => QuantileMethod::Lower,
        "higher" => QuantileMethod::Higher,
        "midpoint" => QuantileMethod::Midpoint,
        "nearest" => QuantileMethod::Nearest,
        _ => {
            return Err(PyValueError::new_err(format!(
                "numers: quantile method '{m}' is not supported (linear, lower, higher, midpoint, nearest)"
            )));
        }
    })
}

/// `median`/`nanmedian`.
#[pyfunction]
pub fn _median(
    py: Python<'_>,
    a: &Obj<'_>,
    axis: Option<isize>,
    keepdims: bool,
    nan: bool,
) -> PyResult<Py<PyAny>> {
    let x = to_array(a, None)?.0;
    let r = guard(py, "median", || {
        if nan {
            numers::reduce::nan_median(&x, axis, keepdims)
        } else {
            numers::sort::median(&x, axis, keepdims)
        }
    })?;
    result(py, r, None)
}

/// `percentile`/`quantile` and their `nan` forms (`percent`: `q` in percent).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn _quantile(
    py: Python<'_>,
    a: &Obj<'_>,
    q: &Obj<'_>,
    axis: Option<isize>,
    method_name: &str,
    keepdims: bool,
    percent: bool,
    nan: bool,
) -> PyResult<Py<PyAny>> {
    let x = to_array(a, None)?.0;
    let qa = to_array(q, None)?.0;
    let r = if nan {
        if method_name != "linear" {
            return Err(PyValueError::new_err(
                "numers: nan quantiles support method='linear' only",
            ));
        }
        let many = qa.ndim() > 0;
        let qs: Vec<f64> = guard(py, "quantile", || qa.astype(numers::DType::F64))?
            .to_vec::<f64>()
            .unwrap_or_default();
        guard(py, "quantile", || {
            if percent {
                numers::reduce::nan_percentile(&x, &qs, many, axis, keepdims)
            } else {
                numers::reduce::nan_quantile(&x, &qs, many, axis, keepdims)
            }
        })?
    } else {
        let m = method(method_name)?;
        guard(py, "quantile", || {
            if percent {
                numers::sort::percentile(&x, &qa, axis, m, keepdims)
            } else {
                numers::sort::quantile(&x, &qa, axis, m, keepdims)
            }
        })?
    };
    result(py, r, None)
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
        numers::reduce::average(&x, w.as_ref(), axes.as_deref(), keepdims)
    })?;
    let avg = result(py, avg, None)?;
    if returned {
        return Ok(PyTuple::new(py, [avg, result(py, sum, None)?])?
            .into_any()
            .unbind());
    }
    Ok(avg)
}
