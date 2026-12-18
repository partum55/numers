//! Elementwise and numerical helpers: `isclose`, `nan_to_num`, `diff`, `gradient`, `convolve`,
//! `interp`, `cov`, `digitize`, histograms, complex helpers.
#![forbid(unsafe_code)]

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyList, PyString, PyTuple};

use numers::math_fn::{self, Bins, ConvolveMode, Spacing};
use numers::{Array, DType};

use crate::array::result;
use crate::convert::to_array;
use crate::error::guard;
use crate::methods::dtype_opt;

type Obj<'py> = Bound<'py, PyAny>;

fn arr(o: &Obj<'_>) -> PyResult<Array> {
    Ok(to_array(o, None)?.0)
}

fn opt(o: Option<&Obj<'_>>) -> PyResult<Option<Array>> {
    o.filter(|o| !o.is_none()).map(arr).transpose()
}

fn floats(o: &Obj<'_>) -> PyResult<Vec<f64>> {
    let a = arr(o)?;
    let f = guard(o.py(), "astype", || a.astype(DType::F64))?;
    Ok(f.copy(numers::Order::C).to_vec::<f64>().unwrap_or_default())
}

fn tuple(py: Python<'_>, parts: Vec<Py<PyAny>>) -> PyResult<Py<PyAny>> {
    Ok(PyTuple::new(py, parts)?.into_any().unbind())
}

fn new(py: Python<'_>, a: Array) -> PyResult<Py<PyAny>> {
    result(py, a, None)
}

/// `isclose`, `allclose`, `array_equal`, `array_equiv`.
#[pyfunction]
#[pyo3(signature = (kind, a, b, rtol=1e-05, atol=1e-08, equal_nan=false))]
pub fn _compare(
    py: Python<'_>,
    kind: &str,
    a: &Obj<'_>,
    b: &Obj<'_>,
    rtol: f64,
    atol: f64,
    equal_nan: bool,
) -> PyResult<Py<PyAny>> {
    let (x, y) = (arr(a)?, arr(b)?);
    let flag = |r: numers::Result<bool>| -> PyResult<Py<PyAny>> {
        let v = guard(py, kind, || r)?;
        Ok(pyo3::types::PyBool::new(py, v)
            .to_owned()
            .into_any()
            .unbind())
    };
    match kind {
        "isclose" => new(
            py,
            guard(py, kind, || math_fn::isclose(&x, &y, rtol, atol, equal_nan))?,
        ),
        "allclose" => flag(math_fn::allclose(&x, &y, rtol, atol, equal_nan)),
        "array_equal" => flag(math_fn::array_equal(&x, &y, equal_nan)),
        _ => flag(math_fn::array_equiv(&x, &y)),
    }
}

/// One-array elementwise helpers: `isposinf`, `isneginf`, `sinc`, `i0`, `fix`, `iscomplex`,
/// `isreal`, `sort_complex`, `angle` (`deg`).
#[pyfunction]
#[pyo3(signature = (kind, x, deg=false))]
pub fn _unary(py: Python<'_>, kind: &str, x: &Obj<'_>, deg: bool) -> PyResult<Py<PyAny>> {
    let a = arr(x)?;
    let r = guard(py, kind, || match kind {
        "isposinf" => math_fn::isposinf(&a),
        "isneginf" => math_fn::isneginf(&a),
        "sinc" => math_fn::sinc(&a),
        "i0" => math_fn::i0(&a),
        "fix" => numers::misc::fix(&a, None),
        "iscomplex" => numers::complex::iscomplex(&a),
        "isreal" => numers::complex::isreal(&a),
        "sort_complex" => numers::complex::sort_complex(&a),
        _ => numers::complex::angle(&a, deg),
    })?;
    new(py, r)
}

#[pyfunction]
pub fn iscomplexobj(x: &Obj<'_>) -> PyResult<bool> {
    Ok(numers::complex::iscomplexobj(&arr(x)?))
}

#[pyfunction]
pub fn isrealobj(x: &Obj<'_>) -> PyResult<bool> {
    Ok(numers::complex::isrealobj(&arr(x)?))
}

#[pyfunction]
#[pyo3(signature = (a, tol=100.0))]
pub fn real_if_close(py: Python<'_>, a: &Obj<'_>, tol: f64) -> PyResult<Py<PyAny>> {
    let x = arr(a)?;
    let r = guard(py, "real_if_close", || math_or_self(&x, tol))?;
    new(py, r)
}

fn math_or_self(x: &Array, tol: f64) -> numers::Result<Array> {
    Ok(numers::complex::real_if_close(x, tol)?.unwrap_or_else(|| x.clone()))
}

#[pyfunction]
#[pyo3(signature = (x, copy=true, nan=0.0, posinf=None, neginf=None))]
pub fn nan_to_num(
    py: Python<'_>,
    x: &Obj<'_>,
    copy: bool,
    nan: f64,
    posinf: Option<f64>,
    neginf: Option<f64>,
) -> PyResult<Py<PyAny>> {
    let a = arr(x)?;
    if !copy {
        guard(py, "nan_to_num", || {
            math_fn::nan_to_num_in_place(&a, nan, posinf, neginf)
        })?;
        return Ok(x.clone().unbind());
    }
    new(
        py,
        guard(py, "nan_to_num", || {
            math_fn::nan_to_num(&a, nan, posinf, neginf)
        })?,
    )
}

#[pyfunction]
#[pyo3(signature = (p, discont=None, axis=-1, *, period=std::f64::consts::TAU))]
pub fn unwrap(
    py: Python<'_>,
    p: &Obj<'_>,
    discont: Option<f64>,
    axis: isize,
    period: f64,
) -> PyResult<Py<PyAny>> {
    let a = arr(p)?;
    new(
        py,
        guard(py, "unwrap", || math_fn::unwrap(&a, discont, axis, period))?,
    )
}

#[pyfunction]
#[pyo3(signature = (a, n=1, axis=-1, prepend=None, append=None))]
pub fn diff(
    py: Python<'_>,
    a: &Obj<'_>,
    n: i64,
    axis: isize,
    prepend: Option<&Obj<'_>>,
    append: Option<&Obj<'_>>,
) -> PyResult<Py<PyAny>> {
    let n = usize::try_from(n)
        .map_err(|_| PyValueError::new_err(format!("order must be non-negative but got {n}")))?;
    let (x, pre, app) = (arr(a)?, opt(prepend)?, opt(append)?);
    new(
        py,
        guard(py, "diff", || {
            math_fn::diff(&x, n, axis, pre.as_ref(), app.as_ref())
        })?,
    )
}

#[pyfunction]
#[pyo3(signature = (ary, to_end=None, to_begin=None))]
pub fn ediff1d(
    py: Python<'_>,
    ary: &Obj<'_>,
    to_end: Option<&Obj<'_>>,
    to_begin: Option<&Obj<'_>>,
) -> PyResult<Py<PyAny>> {
    let (x, end, begin) = (arr(ary)?, opt(to_end)?, opt(to_begin)?);
    new(
        py,
        guard(py, "ediff1d", || {
            math_fn::ediff1d(&x, end.as_ref(), begin.as_ref())
        })?,
    )
}

#[pyfunction]
#[pyo3(signature = (f, *varargs, axis=None, edge_order=1))]
pub fn gradient(
    py: Python<'_>,
    f: &Obj<'_>,
    varargs: &Bound<'_, PyTuple>,
    axis: Option<&Obj<'_>>,
    edge_order: usize,
) -> PyResult<Py<PyAny>> {
    let a = arr(f)?;
    let axes: Vec<isize> = match crate::array::axes_of(axis)? {
        Some(v) => v,
        None => (0..a.ndim() as isize).collect(),
    };
    let mut spacing = Vec::new();
    for v in varargs.iter() {
        spacing.push(match v.extract::<f64>() {
            Ok(d) => Spacing::Uniform(d),
            Err(_) => Spacing::Coords(floats(&v)?),
        });
    }
    if spacing.len() == 1 && axes.len() > 1 {
        let s = spacing[0].clone();
        spacing = vec![s; axes.len()];
    }
    if spacing.is_empty() {
        spacing = vec![Spacing::Uniform(1.0); axes.len()];
    }
    let parts = guard(py, "gradient", || {
        math_fn::gradient(&a, &spacing, &axes, edge_order)
    })?;
    let parts = parts
        .into_iter()
        .map(|p| new(py, p))
        .collect::<PyResult<Vec<_>>>()?;
    if parts.len() == 1 {
        return Ok(parts.into_iter().next().expect("one"));
    }
    tuple(py, parts)
}

#[pyfunction]
#[pyo3(signature = (y, x=None, dx=1.0, axis=-1))]
pub fn trapezoid(
    py: Python<'_>,
    y: &Obj<'_>,
    x: Option<&Obj<'_>>,
    dx: f64,
    axis: isize,
) -> PyResult<Py<PyAny>> {
    let (ya, xa) = (arr(y)?, opt(x)?);
    new(
        py,
        guard(py, "trapezoid", || {
            math_fn::trapezoid(&ya, xa.as_ref(), dx, axis)
        })?,
    )
}

fn conv_mode(m: &str) -> PyResult<ConvolveMode> {
    Ok(match m {
        "full" | "f" => ConvolveMode::Full,
        "same" | "s" => ConvolveMode::Same,
        "valid" | "v" => ConvolveMode::Valid,
        _ => {
            return Err(PyValueError::new_err(format!(
                "mode must be one of 'valid', 'same', or 'full' (got '{m}')"
            )));
        }
    })
}

#[pyfunction]
#[pyo3(signature = (a, v, mode="full"))]
pub fn convolve(py: Python<'_>, a: &Obj<'_>, v: &Obj<'_>, mode: &str) -> PyResult<Py<PyAny>> {
    let (x, y, m) = (arr(a)?, arr(v)?, conv_mode(mode)?);
    new(py, guard(py, "convolve", || math_fn::convolve(&x, &y, m))?)
}

#[pyfunction]
#[pyo3(signature = (a, v, mode="valid"))]
pub fn correlate(py: Python<'_>, a: &Obj<'_>, v: &Obj<'_>, mode: &str) -> PyResult<Py<PyAny>> {
    let (x, y, m) = (arr(a)?, arr(v)?, conv_mode(mode)?);
    new(
        py,
        guard(py, "correlate", || math_fn::correlate(&x, &y, m))?,
    )
}

#[pyfunction]
#[pyo3(signature = (x, xp, fp, left=None, right=None, period=None))]
pub fn interp(
    py: Python<'_>,
    x: &Obj<'_>,
    xp: &Obj<'_>,
    fp: &Obj<'_>,
    left: Option<f64>,
    right: Option<f64>,
    period: Option<f64>,
) -> PyResult<Py<PyAny>> {
    let (xa, xp, fp) = (arr(x)?, floats(xp)?, floats(fp)?);
    new(
        py,
        guard(py, "interp", || {
            math_fn::interp(&xa, &xp, &fp, left, right, period)
        })?,
    )
}

#[pyfunction]
#[pyo3(signature = (m, y=None, rowvar=true, bias=false, ddof=None, fweights=None, aweights=None, *, dtype=None))]
#[allow(clippy::too_many_arguments)]
pub fn cov(
    py: Python<'_>,
    m: &Obj<'_>,
    y: Option<&Obj<'_>>,
    rowvar: bool,
    bias: bool,
    ddof: Option<isize>,
    fweights: Option<&Obj<'_>>,
    aweights: Option<&Obj<'_>>,
    dtype: Option<&Obj<'_>>,
) -> PyResult<Py<PyAny>> {
    let (x, ya) = (arr(m)?, opt(y)?);
    let ddof = ddof.unwrap_or(if bias { 0 } else { 1 });
    let fw = fweights.filter(|w| !w.is_none()).map(floats).transpose()?;
    let aw = aweights.filter(|w| !w.is_none()).map(floats).transpose()?;
    let dtype = dtype_opt(dtype)?;
    let r = guard(py, "cov", || {
        math_fn::cov(
            &x,
            ya.as_ref(),
            rowvar,
            ddof,
            fw.as_deref(),
            aw.as_deref(),
            dtype,
        )
    })?;
    // A 0-d result stays an array here, as in NumPy.
    Ok(Py::new(py, crate::array::PyArray::new(r))?.into_any())
}

#[pyfunction]
#[pyo3(signature = (x, y=None, rowvar=true, *, dtype=None))]
pub fn corrcoef(
    py: Python<'_>,
    x: &Obj<'_>,
    y: Option<&Obj<'_>>,
    rowvar: bool,
    dtype: Option<&Obj<'_>>,
) -> PyResult<Py<PyAny>> {
    let (xa, ya, dtype) = (arr(x)?, opt(y)?, dtype_opt(dtype)?);
    new(
        py,
        guard(py, "corrcoef", || {
            math_fn::corrcoef(&xa, ya.as_ref(), rowvar, dtype)
        })?,
    )
}

#[pyfunction]
#[pyo3(signature = (x, bins, right=false))]
pub fn digitize(py: Python<'_>, x: &Obj<'_>, bins: &Obj<'_>, right: bool) -> PyResult<Py<PyAny>> {
    let (xa, b) = (arr(x)?, arr(bins)?);
    new(
        py,
        guard(py, "digitize", || math_fn::digitize(&xa, &b, right))?,
    )
}

/// The `bins=` argument: a count, an estimator name or the edges (held in `edges`).
fn bins_of<'a>(b: &Obj<'_>, edges: &'a mut Option<Array>) -> PyResult<Bins<'a>> {
    if let Ok(s) = b.cast::<PyString>() {
        return Ok(match s.to_str()? {
            "auto" => Bins::Auto,
            "fd" => Bins::Fd,
            "doane" => Bins::Doane,
            "scott" => Bins::Scott,
            "stone" => Bins::Stone,
            "rice" => Bins::Rice,
            "sturges" => Bins::Sturges,
            "sqrt" => Bins::Sqrt,
            other => {
                return Err(PyValueError::new_err(format!(
                    "'{other}' is not a valid estimator for `bins`"
                )));
            }
        });
    }
    if let Ok(n) = b.extract::<i64>() {
        return usize::try_from(n)
            .ok()
            .filter(|&n| n > 0)
            .map(Bins::Count)
            .ok_or_else(|| PyValueError::new_err("`bins` must be positive, when an integer"));
    }
    *edges = Some(arr(b)?);
    Ok(Bins::Array(edges.as_ref().expect("just set")))
}

fn range_of(r: Option<&Obj<'_>>) -> PyResult<Option<(f64, f64)>> {
    r.filter(|r| !r.is_none()).map(|r| r.extract()).transpose()
}

#[pyfunction]
#[pyo3(signature = (a, bins=None, range=None, density=None, weights=None))]
pub fn histogram(
    py: Python<'_>,
    a: &Obj<'_>,
    bins: Option<&Obj<'_>>,
    range: Option<&Obj<'_>>,
    density: Option<bool>,
    weights: Option<&Obj<'_>>,
) -> PyResult<Py<PyAny>> {
    let x = arr(a)?;
    let mut held = None;
    let bins = match bins.filter(|b| !b.is_none()) {
        Some(b) => bins_of(b, &mut held)?,
        None => Bins::Count(10),
    };
    let (range, w) = (range_of(range)?, opt(weights)?);
    let (h, e) = guard(py, "histogram", || {
        math_fn::histogram(&x, bins, range, density.unwrap_or(false), w.as_ref())
    })?;
    tuple(py, vec![new(py, h)?, new(py, e)?])
}

#[pyfunction]
#[pyo3(signature = (a, bins=None, range=None, weights=None))]
pub fn histogram_bin_edges(
    py: Python<'_>,
    a: &Obj<'_>,
    bins: Option<&Obj<'_>>,
    range: Option<&Obj<'_>>,
    weights: Option<&Obj<'_>>,
) -> PyResult<Py<PyAny>> {
    if weights.is_some_and(|w| !w.is_none()) {
        return Err(PyTypeError::new_err(
            "numers: histogram_bin_edges takes no weights=",
        ));
    }
    let x = arr(a)?;
    let mut held = None;
    let bins = match bins.filter(|b| !b.is_none()) {
        Some(b) => bins_of(b, &mut held)?,
        None => Bins::Count(10),
    };
    let range = range_of(range)?;
    new(
        py,
        guard(py, "histogram_bin_edges", || {
            math_fn::histogram_bin_edges(&x, bins, range)
        })?,
    )
}

/// `histogramdd(sample, bins)` with `sample` a sequence of D 1-d arrays (`histogram2d` in Python).
#[pyfunction]
#[pyo3(signature = (samples, bins, range=None, density=false, weights=None))]
pub fn _histogramdd(
    py: Python<'_>,
    samples: Vec<Bound<'_, PyAny>>,
    bins: Vec<Bound<'_, PyAny>>,
    range: Option<Vec<(f64, f64)>>,
    density: bool,
    weights: Option<&Obj<'_>>,
) -> PyResult<Py<PyAny>> {
    let xs = samples.iter().map(arr).collect::<PyResult<Vec<_>>>()?;
    let mut held: Vec<Option<Array>> = vec![None; bins.len()];
    let mut specs = Vec::with_capacity(bins.len());
    for (b, slot) in bins.iter().zip(held.iter_mut()) {
        specs.push(bins_of(b, slot)?);
    }
    let w = opt(weights)?;
    let (h, edges) = guard(py, "histogramdd", || {
        math_fn::histogramdd(&xs, &specs, range.as_deref(), density, w.as_ref())
    })?;
    let edges = edges
        .into_iter()
        .map(|e| new(py, e))
        .collect::<PyResult<Vec<_>>>()?;
    tuple(
        py,
        vec![new(py, h)?, PyList::new(py, edges)?.into_any().unbind()],
    )
}
