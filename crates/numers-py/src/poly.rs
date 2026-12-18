//! Polynomials: the legacy `poly*` functions and the `numpy.polynomial` series functions.
#![forbid(unsafe_code)]

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyTuple;

use numers::Array;
use numers::poly::{self, Basis, Cov};

use crate::array::{PyArray, result};
use crate::convert::to_array;
use crate::error::guard;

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

#[pyfunction]
#[pyo3(signature = (p, m=1))]
pub fn polyder(py: Python<'_>, p: &Obj<'_>, m: usize) -> PyResult<Py<PyAny>> {
    let x = arr(p)?;
    new(py, guard(py, "polyder", || poly::polyder(&x, m))?)
}

#[pyfunction]
#[pyo3(signature = (p, m=1, k=None))]
pub fn polyint(py: Python<'_>, p: &Obj<'_>, m: usize, k: Option<&Obj<'_>>) -> PyResult<Py<PyAny>> {
    let x = arr(p)?;
    let k: Vec<f64> = match k.filter(|k| !k.is_none()) {
        Some(k) => k
            .extract::<f64>()
            .map(|v| vec![v; m])
            .or_else(|_| k.extract())?,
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
/// `(coef, residuals, rank, singular_values, rcond, cov or None)`.
#[pyfunction]
#[pyo3(signature = (prefix, x, y, deg, rcond=None, w=None, cov="none"))]
#[allow(clippy::too_many_arguments)]
pub fn _fit(
    py: Python<'_>,
    prefix: Option<&str>,
    x: &Obj<'_>,
    y: &Obj<'_>,
    deg: usize,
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
                poly::polyfit(&xa, &ya, deg, rcond, wa.as_ref(), c)
            })?
        }
        Some(p) => {
            let b = basis(p)?;
            guard(py, "fit", || {
                poly::fit(b, &xa, &ya, deg, rcond, wa.as_ref())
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

/// `<prefix>val`, `<prefix>add`, `<prefix>sub`, `<prefix>der`, `<prefix>vander` of `numpy.polynomial`.
#[pyfunction]
#[pyo3(signature = (prefix, kind, c, other=None, m=1, scl=1.0, deg=0))]
#[allow(clippy::too_many_arguments)]
pub fn _series(
    py: Python<'_>,
    prefix: &str,
    kind: &str,
    c: &Obj<'_>,
    other: Option<&Obj<'_>>,
    m: usize,
    scl: f64,
    deg: usize,
) -> PyResult<Py<PyAny>> {
    let b = basis(prefix)?;
    let ca = arr(c)?;
    let o = other.map(arr).transpose()?;
    let need = || {
        o.as_ref()
            .ok_or_else(|| PyValueError::new_err("two operands needed"))
    };
    let r = match kind {
        "val" => {
            // `<prefix>val(x, c)`: `c` here is `x`, `other` the coefficients.
            let coef = need()?;
            return result(py, guard(py, "val", || poly::val(b, coef, &ca))?, None);
        }
        "add" => {
            let v = need()?;
            guard(py, "add", || poly::add(&ca, v))?
        }
        "sub" => {
            let v = need()?;
            guard(py, "sub", || poly::sub(&ca, v))?
        }
        "der" => guard(py, "der", || poly::der(b, &ca, m, scl))?,
        _ => guard(py, "vander", || poly::vander(b, &ca, deg))?,
    };
    new(py, r)
}
