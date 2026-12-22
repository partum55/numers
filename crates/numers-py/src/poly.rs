//! Polynomials: the legacy `poly*` functions and the `numpy.polynomial` series functions.
#![forbid(unsafe_code)]

use pyo3::exceptions::{PyValueError, PyZeroDivisionError};
use pyo3::prelude::*;
use pyo3::types::PyTuple;

use numers::poly::{self, Basis, Cov};
use numers::{Array, DType, Error, Scalar};

use crate::array::{PyArray, result};
use crate::convert::{sized, to_array};
use crate::error::{guard, run, to_py};
use crate::scalar::Operand;

type Obj<'py> = Bound<'py, PyAny>;

fn arr(o: &Obj<'_>) -> PyResult<Array> {
    Ok(to_array(o, None)?.0)
}

fn new(py: Python<'_>, a: Array) -> PyResult<Py<PyAny>> {
    Ok(Py::new(py, PyArray::new(a))?.into_any())
}

/// `poly`, `roots`, `polyval`, `polyadd`, `polysub`, `polymul`, `polydiv` (legacy, highest power first).
#[pyfunction]
#[pyo3(signature = (kind, a, b=None))]
pub fn _legacy(
    py: Python<'_>,
    kind: &str,
    a: &Obj<'_>,
    b: Option<&Obj<'_>>,
) -> PyResult<Py<PyAny>> {
    let x = arr(a)?;
    let y = b.map(arr).transpose()?;
    let other = || {
        y.as_ref()
            .ok_or_else(|| PyValueError::new_err("two operands needed"))
    };
    let r = match kind {
        "poly" => guard(py, kind, || poly::poly(&x))?,
        "roots" => guard(py, kind, || poly::roots(&x))?,
        "polyval" => {
            let v = other()?;
            return result(py, guard(py, kind, || poly::polyval(&x, v))?, None);
        }
        "polyadd" => {
            let v = other()?;
            guard(py, kind, || poly::polyadd(&x, v))?
        }
        "polysub" => {
            let v = other()?;
            guard(py, kind, || poly::polysub(&x, v))?
        }
        "polymul" => {
            let v = other()?;
            guard(py, kind, || poly::polymul(&x, v))?
        }
        _ => {
            let v = other()?;
            let (q, r) = guard(py, kind, || poly::polydiv(&x, v))?;
            return Ok(PyTuple::new(py, [new(py, q)?, new(py, r)?])?
                .into_any()
                .unbind());
        }
    };
    new(py, r)
}

/// The derivative of a polynomial.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.polyder.html
#[pyfunction]
#[pyo3(signature = (p, m=1))]
pub fn polyder(py: Python<'_>, p: &Obj<'_>, m: usize) -> PyResult<Py<PyAny>> {
    let x = arr(p)?;
    new(py, guard(py, "polyder", || poly::polyder(&x, m))?)
}

/// The antiderivative of a polynomial.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.polyint.html
#[pyfunction]
#[pyo3(signature = (p, m=1, k=None))]
pub fn polyint(py: Python<'_>, p: &Obj<'_>, m: usize, k: Option<&Obj<'_>>) -> PyResult<Py<PyAny>> {
    let x = arr(p)?;
    // A constant for each step.
    numers::memory::fits::<[f64; 2]>(m).map_err(|e| to_py(py, e, "polyint"))?;
    let k: Vec<f64> = match k.filter(|k| !k.is_none()) {
        Some(k) => k
            .extract::<f64>()
            .map(|v| vec![v; m])
            .or_else(|_| sized(k))?,
        None => vec![0.0; m],
    };
    new(py, guard(py, "polyint", || poly::polyint(&x, m, &k))?)
}

fn basis(name: &str) -> PyResult<Basis> {
    Ok(match name {
        "poly" => Basis::Power,
        "cheb" => Basis::Chebyshev,
        "leg" => Basis::Legendre,
        "lag" => Basis::Laguerre,
        "herm" => Basis::Hermite,
        "herme" => Basis::HermiteE,
        _ => return Err(PyValueError::new_err(format!("unknown basis {name}"))),
    })
}

/// `polyfit` (`prefix=None`, legacy) or `<prefix>fit` of `numpy.polynomial`:
/// `(coef, residuals, rank, singular_values, rcond, cov or None)`. `deg` is one degree for `polyfit`,
/// else those of all terms.
#[pyfunction]
#[pyo3(signature = (prefix, x, y, deg, rcond=None, w=None, cov="none"))]
#[allow(clippy::too_many_arguments)]
pub fn _fit(
    py: Python<'_>,
    prefix: Option<&str>,
    x: &Obj<'_>,
    y: &Obj<'_>,
    #[pyo3(from_py_with = sized)] deg: Vec<usize>,
    rcond: Option<f64>,
    w: Option<&Obj<'_>>,
    cov: &str,
) -> PyResult<Py<PyAny>> {
    let (xa, ya) = (arr(x)?, arr(y)?);
    let wa = w.filter(|w| !w.is_none()).map(arr).transpose()?;
    let f = match prefix {
        None => {
            let c = match cov {
                "scaled" => Cov::Scaled,
                "unscaled" => Cov::Unscaled,
                _ => Cov::None,
            };
            guard(py, "polyfit", || {
                poly::polyfit(&xa, &ya, deg[0], rcond, wa.as_ref(), c)
            })?
        }
        Some(p) => {
            let b = basis(p)?;
            guard(py, "fit", || {
                poly::fit_terms(b, &xa, &ya, &deg, rcond, wa.as_ref())
            })?
        }
    };
    let cov = match f.cov {
        Some(c) => new(py, c)?,
        None => py.None(),
    };
    let items: [Py<PyAny>; 6] = [
        new(py, f.coef)?,
        new(py, f.residuals)?,
        f.rank.into_pyobject(py)?.into_any().unbind(),
        new(py, f.singular_values)?,
        f.rcond.into_pyobject(py)?.into_any().unbind(),
        cov,
    ];
    Ok(PyTuple::new(py, items)?.into_any().unbind())
}

/// Coefficients of a series: not empty, 0-d or 1-d, and not boolean.
fn series_arg(o: &Obj<'_>) -> PyResult<Array> {
    let a = arr(o)?;
    Err(PyValueError::new_err(if a.is_empty() {
        "Coefficient array is empty"
    } else if a.ndim() > 1 {
        "Coefficient array is not 1-d"
    } else if a.dtype().is_bool() {
        "Coefficient arrays have no common type"
    } else {
        return Ok(a);
    }))
}

/// A point or points; a Python number is weak, and takes the dtype of the coefficients `c`.
fn points_arg(x: &Obj<'_>, c: &Array) -> PyResult<Array> {
    let a = arr(x)?;
    let dtype = if c.dtype().is_float() || c.dtype().is_complex() {
        c.dtype()
    } else {
        DType::F64
    };
    let weak = match Operand::of(x)? {
        Some(Operand::Int(_) | Operand::BigInt(_) | Operand::Float(_)) => dtype,
        Some(Operand::Complex(_)) => numers::complex::complex_dtype(dtype).unwrap_or(dtype),
        _ => return Ok(a),
    };
    guard(x.py(), "val", || a.astype(weak))
}

/// `polyutils.as_series`.
#[pyfunction]
pub fn _as_series(
    py: Python<'_>,
    #[pyo3(from_py_with = sized)] arrays: Vec<Obj<'_>>,
    trim: bool,
) -> PyResult<Vec<Py<PyAny>>> {
    let held = arrays
        .iter()
        .map(series_arg)
        .collect::<PyResult<Vec<_>>>()?;
    let refs: Vec<&Array> = held.iter().collect();
    guard(py, "as_series", || poly::as_series(&refs, trim))?
        .into_iter()
        .map(|a| new(py, a))
        .collect()
}

/// `polyutils.trimcoef`.
#[pyfunction]
pub fn _trimcoef(py: Python<'_>, c: &Obj<'_>, tol: f64) -> PyResult<Py<PyAny>> {
    let c = series_arg(c)?;
    new(py, guard(py, "trimcoef", || poly::trimcoef(&c, tol))?)
}

/// `<prefix><kind>` of `numpy.polynomial` for the functions of one or two series.
#[pyfunction]
#[pyo3(signature = (prefix, kind, a, b=None))]
pub fn _series(
    py: Python<'_>,
    prefix: &str,
    kind: &str,
    a: &Obj<'_>,
    b: Option<&Obj<'_>>,
) -> PyResult<Py<PyAny>> {
    let on = basis(prefix)?;
    if kind == "weight" {
        let x = arr(a)?;
        return result(py, guard(py, kind, || poly::weight(on, &x))?, None);
    }
    if kind == "fromroots" {
        let r = arr(a)?;
        return new(py, guard(py, kind, || poly::from_roots(on, &r))?);
    }
    let a = series_arg(a)?;
    let b = b.map(series_arg).transpose()?;
    let r = match (kind, &b) {
        ("add", Some(b)) => guard(py, kind, || poly::add(&a, b)),
        ("sub", Some(b)) => guard(py, kind, || poly::sub(&a, b)),
        ("mul", Some(b)) => guard(py, kind, || poly::mul(on, &a, b)),
        ("mulx", _) => guard(py, kind, || poly::mulx(on, &a)),
        ("companion", _) => guard(py, kind, || poly::companion(on, &a)),
        ("roots", _) => guard(py, kind, || poly::series_roots(on, &a)),
        _ => Err(PyValueError::new_err(format!("no series function {kind}"))),
    };
    new(py, r?)
}

/// `<prefix>div`.
#[pyfunction]
pub fn _series_div(
    py: Python<'_>,
    prefix: &str,
    a: &Obj<'_>,
    b: &Obj<'_>,
) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
    let on = basis(prefix)?;
    let (a, b) = (series_arg(a)?, series_arg(b)?);
    let (q, r) = run(py, "div", || poly::div(on, &a, &b))?.map_err(|e| match e {
        Error::InvalidValue => PyZeroDivisionError::new_err(()),
        e => to_py(py, e, "div"),
    })?;
    Ok((new(py, q)?, new(py, r)?))
}

/// `<prefix>pow`.
#[pyfunction]
pub fn _series_pow(py: Python<'_>, prefix: &str, c: &Obj<'_>, n: usize) -> PyResult<Py<PyAny>> {
    let (on, c) = (basis(prefix)?, series_arg(c)?);
    new(py, guard(py, "pow", || poly::pow(on, &c, n))?)
}

/// The series `c` of one basis as one of the basis `to`, or composed with the polynomial `inner`
/// in that basis.
#[pyfunction]
#[pyo3(signature = (prefix, c, to, inner=None))]
pub fn _series_convert(
    py: Python<'_>,
    prefix: &str,
    c: &Obj<'_>,
    to: &str,
    inner: Option<&Obj<'_>>,
) -> PyResult<Py<PyAny>> {
    let (from, to, c) = (basis(prefix)?, basis(to)?, series_arg(c)?);
    let inner = inner.map(series_arg).transpose()?;
    let r = guard(py, "convert", || match &inner {
        Some(inner) => poly::compose(from, &c, to, inner),
        None => poly::convert(from, to, &c),
    })?;
    new(py, r)
}

/// `<prefix>val`.
#[pyfunction]
pub fn _series_val(
    py: Python<'_>,
    prefix: &str,
    x: &Obj<'_>,
    c: &Obj<'_>,
    tensor: bool,
) -> PyResult<Py<PyAny>> {
    let (on, c) = (basis(prefix)?, arr(c)?);
    let x = points_arg(x, &c)?;
    let r = guard(py, "val", || match tensor {
        true => poly::val(on, &c, &x),
        false => poly::val_pointwise(on, &c, &x),
    })?;
    result(py, r, None)
}

/// `<prefix>valnd`, or `<prefix>grid2d` and `<prefix>grid3d` with `grid`.
#[pyfunction]
pub fn _series_val_nd(
    py: Python<'_>,
    prefix: &str,
    #[pyo3(from_py_with = sized)] points: Vec<Obj<'_>>,
    c: &Obj<'_>,
    grid: bool,
) -> PyResult<Py<PyAny>> {
    let (on, c) = (basis(prefix)?, arr(c)?);
    let held = points
        .iter()
        .map(|x| points_arg(x, &c))
        .collect::<PyResult<Vec<_>>>()?;
    let refs: Vec<&Array> = held.iter().collect();
    let r = guard(py, "val", || match grid {
        true => poly::grid_nd(on, &refs, &c),
        false => poly::val_nd(on, &refs, &c),
    })?;
    result(py, r, None)
}

/// `polyvalfromroots`.
#[pyfunction]
pub fn _val_from_roots(
    py: Python<'_>,
    x: &Obj<'_>,
    r: &Obj<'_>,
    tensor: bool,
) -> PyResult<Py<PyAny>> {
    let r = arr(r)?;
    let x = points_arg(x, &r)?;
    let y = guard(py, "val", || poly::polyvalfromroots(&x, &r, tensor))?;
    result(py, y, None)
}

/// `<prefix>der` along the first axis.
#[pyfunction]
pub fn _series_der(
    py: Python<'_>,
    prefix: &str,
    c: &Obj<'_>,
    m: usize,
    scl: f64,
) -> PyResult<Py<PyAny>> {
    let (on, c) = (basis(prefix)?, arr(c)?);
    new(py, guard(py, "der", || poly::der(on, &c, m, scl))?)
}

/// `<prefix>int` along the first axis.
#[pyfunction]
pub fn _series_int(
    py: Python<'_>,
    prefix: &str,
    c: &Obj<'_>,
    m: usize,
    #[pyo3(from_py_with = sized)] k: Vec<Obj<'_>>,
    lbnd: &Obj<'_>,
    scl: &Obj<'_>,
) -> PyResult<Py<PyAny>> {
    let (on, c) = (basis(prefix)?, arr(c)?);
    let number = |o: &Obj<'_>| -> PyResult<Scalar> {
        let a = arr(o)?;
        if a.ndim() > 0 {
            return Err(PyValueError::new_err("k, lbnd and scl must be scalars."));
        }
        guard(py, "int", || a.get_scalar(&[]))
    };
    let k = k.iter().map(number).collect::<PyResult<Vec<_>>>()?;
    let (lbnd, scl) = (number(lbnd)?, number(scl)?);
    new(
        py,
        guard(py, "int", || poly::int(on, &c, m, &k, lbnd, scl))?,
    )
}

/// `<prefix>vander`, `<prefix>vander2d` and `<prefix>vander3d`.
#[pyfunction]
pub fn _series_vander(
    py: Python<'_>,
    prefix: &str,
    #[pyo3(from_py_with = sized)] points: Vec<Obj<'_>>,
    #[pyo3(from_py_with = sized)] degs: Vec<usize>,
) -> PyResult<Py<PyAny>> {
    let on = basis(prefix)?;
    let held = points.iter().map(arr).collect::<PyResult<Vec<_>>>()?;
    let refs: Vec<&Array> = held.iter().collect();
    new(
        py,
        guard(py, "vander", || poly::vander_nd(on, &refs, &degs))?,
    )
}

/// `<prefix>gauss`: points and weights.
#[pyfunction]
pub fn _series_gauss(py: Python<'_>, prefix: &str, deg: usize) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
    let on = basis(prefix)?;
    let (x, w) = guard(py, "gauss", || poly::gauss(on, deg))?;
    Ok((new(py, x)?, new(py, w)?))
}

/// `chebpts1` (`kind` 1) and `chebpts2`.
#[pyfunction]
pub fn _chebpts(py: Python<'_>, kind: u8, n: usize) -> PyResult<Py<PyAny>> {
    let x = guard(py, "chebpts", || match kind {
        1 => poly::chebpts1(n),
        _ => poly::chebpts2(n),
    })?;
    new(py, x)
}
