//! Statistics and the `nan*` functions: `nansum`..., `median`, `percentile`, `quantile`,
//! `average`, `ptp`, `cumulative_sum`/`prod`.
#![forbid(unsafe_code)]

use pyo3::exceptions::{
    PyIndexError, PyRuntimeWarning, PyTypeError, PyValueError, PyZeroDivisionError,
};
use pyo3::prelude::*;
use pyo3::types::{PyFloat, PyInt, PyTuple};

use numers::Error;
use numers::reduce::{NanOp, ReduceOptions};
use numers::sort::{QuantileMethod, QuantileOptions};

use crate::array::{PyArray, axes_of, reduction_axes, result};
use crate::convert::to_array;
use crate::error::{capture, check_imaginary, guard, signal};
use crate::ffi::shared_mut;
use crate::methods::{dtype_opt, into_out, no_numbers_in_text, write_out};

type Obj<'py> = Bound<'py, PyAny>;

/// `msg` with the name that a missing value has in `dtype`.
fn nat_if_time(msg: &str, dtype: numers::DType) -> String {
    match dtype.is_time() {
        true => msg.replace("NaN", "NaT"),
        false => msg.into(),
    }
}

/// `nansum`, `nanprod`, `nanmin`, `nanmax`, `nanmean`, `nanvar`, `nanstd` and `ptp`.
#[pyfunction]
#[pyo3(signature = (kind, a, axis=None, keepdims=false, ddof=0.0, dtype=None, out=None, initial=None, r#where=None))]
#[allow(clippy::too_many_arguments)]
pub fn _nan(
    py: Python<'_>,
    kind: &str,
    a: &Obj<'_>,
    axis: Option<&Obj<'_>>,
    keepdims: bool,
    ddof: f64,
    dtype: Option<&Obj<'_>>,
    out: Option<Obj<'_>>,
    initial: Option<&Obj<'_>>,
    r#where: Option<&Obj<'_>>,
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
    let x = to_array(a, None)?.0;
    let axes = reduction_axes(py, axis, x.ndim(), false)?;
    let initial = initial
        .filter(|i| !i.is_none())
        .map(|i| match crate::methods::initial_of(i)? {
            // ponytail: a float128 as the nearest float64 here; `reduce_from` if its digits matter.
            (_, Some(x)) => Ok(numers::Scalar::F64(x.to_f64())),
            (s, _) => s.ok_or_else(|| PyTypeError::new_err("initial must be a number")),
        })
        .transpose()?;
    let mask = crate::ufunc::mask_of(r#where)?;
    let out = crate::ufunc::out_of(out)?;
    if let Some(o) = &out {
        no_numbers_in_text(x.dtype(), o)?;
    }
    let o = out.as_ref().map(|o| o.borrow().inner.clone());
    let opts = ReduceOptions {
        keepdims,
        ddof,
        dtype: dtype_opt(dtype)?,
        out: o.as_ref().map(shared_mut),
        initial,
        where_: mask.as_ref(),
    };
    if let Some(d) = opts.dtype {
        check_imaginary(py, x.dtype(), d)?;
    }
    let (r, mut events) = capture(py, x.len(), || {
        numers::reporting_casts("reduce", || {
            numers::reduce::nan_reduce_with(&x, what, axes.as_deref(), opts)
        })
    });
    if r.is_ok() {
        // An invalid value here is a slice with nothing in it, which NumPy words by function.
        if let Some(msg) = what.empty_slice_warning()
            && events.iter().any(|e| e.op == kind)
        {
            events.retain(|e| e.flags != numers::FpFlags::INVALID);
            let msg = nat_if_time(msg, x.dtype());
            let msg = std::ffi::CString::new(msg).expect("no NUL in a message");
            PyErr::warn(py, &py.get_type::<PyRuntimeWarning>(), &msg, 1)?;
        }
        signal(py, what.ufunc_name(), events)?;
    }
    let r = r.map_err(|e| match e {
        Error::UnsupportedDType { .. } if matches!(what, NanOp::Mean | NanOp::Var | NanOp::Std) => {
            PyTypeError::new_err("If a is inexact, then dtype must be inexact")
        }
        e => crate::error::to_py(py, e, kind),
    })?;
    result(py, r, out)
}

/// `var`, `std`, `nanvar` and `nanstd` (`kind`) with `mean=`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn _var_about(
    py: Python<'_>,
    kind: &str,
    a: &Obj<'_>,
    mean: &Obj<'_>,
    axis: Option<&Obj<'_>>,
    keepdims: bool,
    ddof: f64,
    dtype: Option<&Obj<'_>>,
    out: Option<Obj<'_>>,
    r#where: Option<&Obj<'_>>,
) -> PyResult<Py<PyAny>> {
    let (x, mean) = (to_array(a, None)?.0, to_array(mean, None)?.0);
    let axes = reduction_axes(py, axis, x.ndim(), false)?;
    let mask = crate::ufunc::mask_of(r#where)?;
    let out = crate::ufunc::out_of(out)?;
    let o = out.as_ref().map(|o| o.borrow().inner.clone());
    let opts = ReduceOptions {
        keepdims,
        ddof,
        dtype: dtype_opt(dtype)?,
        out: o.as_ref().map(shared_mut),
        initial: None,
        where_: mask.as_ref(),
    };
    let (root, skip_nan) = (kind.ends_with("std"), kind.starts_with("nan"));
    let (r, bad) = guard(py, kind, || {
        numers::reduce::var_about(&x, &mean, axes.as_deref(), opts, root, skip_nan)
    })?;
    if bad {
        let msg = match skip_nan {
            true => c"Degrees of freedom <= 0 for slice.",
            false => c"Degrees of freedom <= 0 for slice",
        };
        PyErr::warn(py, &py.get_type::<PyRuntimeWarning>(), msg, 1)?;
    }
    result(py, r, out)
}

/// `nanargmin`/`nanargmax`.
#[pyfunction]
pub fn _nanarg(
    py: Python<'_>,
    a: &Obj<'_>,
    axis: Option<isize>,
    keepdims: bool,
    largest: bool,
    out: Option<Obj<'_>>,
) -> PyResult<Py<PyAny>> {
    let x = to_array(a, None)?.0;
    let r = guard(py, "nanarg", || {
        numers::reduce::nan_arg(&x, axis, keepdims, largest)
    })
    .map_err(
        |e| match e.is_instance_of::<PyValueError>(py) && !x.is_empty() {
            true => PyValueError::new_err(nat_if_time("All-NaN slice encountered", x.dtype())),
            false if e.value(py).to_string() == "nothing is given" => {
                PyValueError::new_err(format!(
                    "attempt to get {} of an empty sequence",
                    if largest { "argmax" } else { "argmin" }
                ))
            }
            false => e,
        },
    )?;
    into_out(py, r, crate::ufunc::out_of(out)?)
}

/// `nancumsum`/`nancumprod`.
#[pyfunction]
pub fn _nancum(
    py: Python<'_>,
    a: &Obj<'_>,
    axis: Option<isize>,
    multiply: bool,
    dtype: Option<&Obj<'_>>,
    out: Option<Obj<'_>>,
) -> PyResult<Py<PyAny>> {
    let x = to_array(a, None)?.0;
    let out = crate::ufunc::out_of(out)?;
    let (dtype, o) = (
        dtype_opt(dtype)?,
        out.as_ref().map(|o| o.borrow().inner.clone()),
    );
    if let Some(d) = dtype {
        check_imaginary(py, x.dtype(), d)?;
    }
    let r = guard(py, "accumulate", || {
        numers::reporting_casts("accumulate", || match (dtype, &o) {
            (None, None) => numers::reduce::nan_cumulate(&x, axis, multiply),
            _ => numers::reduce::nan_cumulate_with(
                &x,
                axis,
                multiply,
                dtype,
                o.as_ref().map(shared_mut),
            ),
        })
    })?;
    result(py, r, out)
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
    if let Some(d) = dtype {
        check_imaginary(py, a.dtype(), d)?;
    }
    let r = guard(py, "accumulate", || {
        numers::reporting_casts("accumulate", || {
            numers::reduce::cumulative(
                &a,
                axis,
                multiply,
                include_initial,
                dtype,
                o.as_ref().map(shared_mut),
            )
        })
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
    let (r, events) = capture(py, x.len(), || {
        numers::sort::median_with(&x, axes.as_deref(), keepdims, nan)
    });
    let r = r.map_err(|e| crate::error::to_py(py, e, "divide"))?;
    if !events.is_empty() {
        let lanes_empty = x.is_empty();
        let category = py.get_type::<PyRuntimeWarning>();
        // NumPy's `nanmedian` warns once for every slice of NaN alone.
        let mut slices = 0;
        if nan && !lanes_empty {
            let near = match r.dtype() {
                numers::DType::F128 => r.astype(numers::DType::F64),
                _ => Ok(r.clone()),
            };
            near.and_then(|r| r.for_each_scalar(|_, s| slices += usize::from(s.is_nan())))
                .map_err(|e| crate::error::to_py(py, e, "divide"))?;
        }
        for _ in 0..slices.max(1) {
            PyErr::warn(
                py,
                &category,
                match lanes_empty {
                    true => c"Mean of empty slice",
                    false if x.dtype().is_time() => c"All-NaT slice encountered",
                    false => c"All-NaN slice encountered",
                },
                1,
            )?;
        }
        if !nan {
            let op = match r.ndim() {
                0 => "scalar divide",
                _ => "divide",
            };
            signal(py, op, events)?;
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
    let near = match qa.dtype() {
        numers::DType::F128 => guard(py, "quantile", || qa.astype(numers::DType::F64))?,
        _ => qa.clone(),
    };
    guard(py, "quantile", || {
        near.for_each_scalar(|_, s| {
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
        .map(|w| match to_array(w, None)?.0 {
            w if w.dtype() == numers::DType::F128 => {
                guard(py, "quantile", || w.astype(numers::DType::F64))
            }
            w => Ok(w),
        })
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
            "'{method}' is not a valid method. Use one of: {}",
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
    let (r, events) = capture(py, x.len(), || {
        numers::sort::quantile_with(&x, &qa, axes.as_deref(), opts)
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
        let msg = match x.dtype().is_time() {
            true => c"All-NaT slice encountered",
            false => c"All-NaN slice encountered",
        };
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

/// The errors NumPy raises for weights that do not fit `shape`, or sum to zero.
pub(crate) fn average_error(
    py: Python<'_>,
    e: PyErr,
    shape: &[usize],
    weights: Option<&numers::Array>,
    with_axes: bool,
) -> PyErr {
    let Some(w) = weights else { return e };
    match e.value(py).to_string().as_str() {
        _ if w.shape() != shape && !with_axes => {
            PyTypeError::new_err("Axis must be specified when shapes of a and weights differ.")
        }
        "operands could not be broadcast together" => PyValueError::new_err(
            "Shape of weights must be consistent with shape of a along specified axis.",
        ),
        "invalid value" => PyZeroDivisionError::new_err("Weights sum to zero, can't be normalized"),
        _ => e,
    }
}

/// The weighted average along the given axes.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.average.html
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
    .map_err(|e| average_error(py, e, x.shape(), w.as_ref(), axes.is_some()))?;
    let avg = result(py, avg, None)?;
    if returned {
        return Ok(PyTuple::new(py, [avg, result(py, sum, None)?])?
            .into_any()
            .unbind());
    }
    Ok(avg)
}
