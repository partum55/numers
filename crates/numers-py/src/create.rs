//! Creation functions: `*_like`, `linspace`/`logspace`/`geomspace`, `eye`, `tri*`, `diag`,
//! `vander`, `meshgrid`, `indices` and the `*_indices` helpers, windows.
#![forbid(unsafe_code)]

use pyo3::exceptions::{PyOverflowError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use numers::create::{self, Indexing, Space};
use numers::reporting_casts;
use numers::{Array, DType, Order, Scalar};

use crate::array::{PyArray, result};
use crate::convert::{
    fill_scalar, like_call, other_like, parse_order, sized, to_array, to_array_kept,
};
use crate::dtype::{shaped_dtype, to_dtype};
use crate::error::{Lenient, deprecated, guard};
use crate::scalar::infer;

type Obj<'py> = Bound<'py, PyAny>;

fn dt(d: Option<&Obj<'_>>) -> PyResult<Option<DType>> {
    d.filter(|d| !d.is_none()).map(to_dtype).transpose()
}

fn dims(shape: Option<&Obj<'_>>) -> PyResult<Option<Vec<usize>>> {
    match shape.filter(|s| !s.is_none()) {
        None => Ok(None),
        Some(s) => Ok(Some(
            s.extract::<usize>()
                .map(|n| vec![n])
                .or_else(|_| sized(s))?,
        )),
    }
}

fn new(py: Python<'_>, a: Array) -> PyResult<Py<PyAny>> {
    Ok(Py::new(py, PyArray::new(a))?.into_any())
}

fn pair(py: Python<'_>, (x, y): (Array, Array)) -> PyResult<Py<PyAny>> {
    Ok(PyTuple::new(py, [new(py, x)?, new(py, y)?])?
        .into_any()
        .unbind())
}

fn tuple(py: Python<'_>, parts: Vec<Array>) -> PyResult<Py<PyAny>> {
    let items = parts
        .into_iter()
        .map(|p| new(py, p))
        .collect::<PyResult<Vec<_>>>()?;
    Ok(PyTuple::new(py, items)?.into_any().unbind())
}

/// `zeros_like`/`ones_like`/`empty_like`/`full_like` (`kind` is the name's first word).
#[pyfunction]
#[pyo3(signature = (kind, a, dtype=None, order="K", shape=None, fill_value=None))]
pub fn _like(
    py: Python<'_>,
    kind: &str,
    a: &Obj<'_>,
    dtype: Option<&Obj<'_>>,
    order: &str,
    shape: Option<&Obj<'_>>,
    fill_value: Option<&Obj<'_>>,
) -> PyResult<Py<PyAny>> {
    let x = to_array_kept(a, None)?.0;
    let (order, shape) = (parse_order(Some(order))?, dims(shape)?);
    // A subarray dtype adds its axes to those of `a`.
    let (dtype, shape) = match dtype.filter(|d| !d.is_none()) {
        Some(d) => match shaped_dtype(d, false)? {
            (_, sub) if sub.is_empty() => (dt(Some(d))?, shape),
            (d, sub) => {
                let full = [shape.unwrap_or_else(|| x.shape().to_vec()), sub].concat();
                (Some(d), Some(full))
            }
        },
        None => (None, shape),
    };
    if !dtype.unwrap_or(x.dtype()).is_numeric()
        && let Some(v) = fill_value
    {
        let r = guard(py, kind, || {
            create::empty_like(&x, dtype, order, shape.as_deref())
        })?;
        let v = crate::convert::nan_is_nat(r.dtype(), v);
        crate::convert::set(py, &r, &[numers::index::IndexItem::Ellipsis], &v)?;
        return new(py, r);
    }
    let fill = match fill_value {
        Some(v) => Some(fill_scalar(py, v, dtype.unwrap_or(x.dtype()))?),
        None => None,
    };
    let r = guard(py, kind, || match (kind, fill) {
        ("empty", _) => create::empty_like(&x, dtype, order, shape.as_deref()),
        ("ones", _) => create::ones_like(&x, dtype, order, shape.as_deref()),
        ("full", Some(v)) => create::full_like(&x, v, dtype, order, shape.as_deref()),
        _ => create::zeros_like(&x, dtype, order, shape.as_deref()),
    })?;
    new(py, r)
}

/// `linspace`/`logspace`/`geomspace` between numbers or arrays.
#[pyfunction]
#[pyo3(signature = (kind, start, stop, num, endpoint=true, retstep=false, dtype=None, axis=0, base=None))]
#[allow(clippy::too_many_arguments)]
pub fn _space(
    py: Python<'_>,
    kind: &str,
    start: &Obj<'_>,
    stop: &Obj<'_>,
    num: i64,
    endpoint: bool,
    retstep: bool,
    dtype: Option<&Obj<'_>>,
    axis: isize,
    base: Option<&Obj<'_>>,
) -> PyResult<Py<PyAny>> {
    let num = usize::try_from(num).map_err(|_| {
        PyValueError::new_err(format!("Number of samples, {num}, must be non-negative."))
    })?;
    let dtype = dt(dtype)?;
    // Finite numbers in double precision, which need no arrays.
    let plain = |o: Option<&Obj<'_>>| -> PyResult<Option<Scalar>> {
        let Some(o) = o else {
            return Ok(Some(Scalar::F64(10.0)));
        };
        let exact = |d: DType| d.is_integer() || matches!(d, DType::F64 | DType::C128);
        Ok(infer(o)?.filter(|s| s.is_finite() && exact(s.dtype())))
    };
    if let (Some(a), Some(b), Some(base), 0 | -1) =
        (plain(Some(start))?, plain(Some(stop))?, plain(base)?, axis)
    {
        let same_sign = a.to_f64().zip(b.to_f64()).is_some_and(|(a, b)| a * b > 0.0);
        if kind == "linspace" {
            let (r, step) = guard(py, kind, || {
                reporting_casts("cast", || create::linspace_with(a, b, num, endpoint, dtype))
            })?;
            let r = new(py, r)?;
            if retstep {
                let step = crate::scalar::to_py(py, step)?;
                return Ok(PyTuple::new(py, [r, step])?.into_any().unbind());
            }
            return Ok(r);
        }
        if kind == "logspace" || same_sign {
            let r = guard(py, kind, || {
                reporting_casts("cast", || match kind {
                    "logspace" => create::logspace(a, b, num, endpoint, base, dtype),
                    _ => create::geomspace(a, b, num, endpoint, dtype),
                })
            })?;
            return new(py, r);
        }
    }
    let (a, b) = (to_array(start, None)?.0, to_array(stop, None)?.0);
    let space = Space {
        num,
        endpoint,
        dtype,
        axis,
    };
    if kind == "linspace" {
        let (r, step) = guard(py, "multiply", || {
            reporting_casts("cast", || create::linspace_arrays(&a, &b, space))
        })?;
        let r = new(py, r)?;
        if !retstep {
            return Ok(r);
        }
        let step = match step {
            Some(s) => result(py, s, None)?,
            None => f64::NAN.into_pyobject(py)?.into_any().unbind(),
        };
        return Ok(PyTuple::new(py, [r, step])?.into_any().unbind());
    }
    let r = if kind == "logspace" {
        let base = match base {
            Some(base) => to_array(base, None)?.0,
            None => guard(py, kind, || Array::from_scalar(Scalar::F64(10.0)))?,
        };
        guard(py, "power", || {
            reporting_casts("cast", || create::logspace_arrays(&a, &b, &base, space))
        })?
    } else {
        guard(py, "log10", || {
            reporting_casts("cast", || create::geomspace_arrays(&a, &b, space))
        })?
    };
    new(py, r)
}

/// A 2-D array with ones on a diagonal and zeros elsewhere.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.eye.html
#[pyfunction]
#[pyo3(signature = (N, M=None, k=0, dtype=None, order="C", *, device=None, like=None))]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub fn eye(
    py: Python<'_>,
    N: usize,
    M: Option<usize>,
    k: isize,
    dtype: Option<&Obj<'_>>,
    order: &str,
    device: Option<crate::convert::Cpu>,
    like: Option<&Obj<'_>>,
) -> PyResult<Py<PyAny>> {
    if let Some(like) = other_like(like) {
        let kw = PyDict::new(py);
        kw.set_item("M", M)?;
        kw.set_item("k", (k != 0).then_some(k))?;
        kw.set_item("dtype", dtype)?;
        kw.set_item("order", (order != "C").then_some(order))?;
        kw.set_item("device", device.map(|_| "cpu"))?;
        return like_call("eye", like, (N,), &kw);
    }
    let _ = device;
    let dtype = dt(dtype)?.unwrap_or(DType::F64);
    let order = if matches!(parse_order(Some(order))?, numers::CopyOrder::F) {
        Order::F
    } else {
        Order::C
    };
    new(py, guard(py, "eye", || create::eye(N, M, k, dtype, order))?)
}

/// The identity matrix.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.identity.html
#[pyfunction]
#[pyo3(signature = (n, dtype=None, *, like=None))]
pub fn identity(
    py: Python<'_>,
    n: usize,
    dtype: Option<&Obj<'_>>,
    like: Option<&Obj<'_>>,
) -> PyResult<Py<PyAny>> {
    if let Some(like) = other_like(like) {
        let kw = PyDict::new(py);
        kw.set_item("dtype", dtype)?;
        return like_call("identity", like, (n,), &kw);
    }
    let dtype = dt(dtype)?.unwrap_or(DType::F64);
    new(py, guard(py, "identity", || create::identity(n, dtype))?)
}

/// A number of rows or columns of `tri` and its relatives; a negative one is none.
fn size(py: Python<'_>, n: &Lenient) -> PyResult<usize> {
    match *n {
        Lenient::Int(i) => Ok(i.max(0) as usize),
        Lenient::Huge => Err(PyValueError::new_err("Maximum allowed size exceeded")),
        Lenient::Float(n, _) => {
            create::float_size(n).map_err(|e| crate::error::to_py(py, e, "arange"))
        }
    }
}

fn long_overflow() -> PyErr {
    PyOverflowError::new_err("Python int too large to convert to C long")
}

/// The columns and the diagonal of `tri(n, m, k)`; with `upper`, the diagonal from which `triu`
/// keeps, which NumPy takes from `tri` of `k - 1`.
fn triangle(py: Python<'_>, m: &Lenient, k: &Lenient, upper: bool) -> PyResult<(usize, isize)> {
    use Lenient::{Float, Huge, Int};
    if let (Int(_) | Huge, Int(_) | Huge) = (m, k) {
        let columns = size(py, m)?;
        let Int(k) = *k else {
            return Err(long_overflow());
        };
        // NumPy computes `-k`, and `k - 1` for `triu`.
        let fits = if upper { k.checked_sub(1) } else { Some(k) };
        fits.and_then(isize::checked_neg)
            .ok_or_else(long_overflow)?;
        return Ok((columns, k));
    }
    let m = match *m {
        Int(i) => i as f64,
        Float(m, _) => m,
        Huge => size(py, m)? as f64,
    };
    let k = match *k {
        Int(i) => i as f64,
        Float(k, _) => k,
        Huge => return Err(long_overflow()),
    };
    let k = if upper { k - 1.0 } else { k };
    let (columns, k) = create::float_tri(m, k).map_err(|e| crate::error::to_py(py, e, "arange"))?;
    Ok((columns, if upper { k.saturating_add(1) } else { k }))
}

/// The deprecation warning of the first argument that has one.
fn warn_once(py: Python<'_>, args: &[Option<&Lenient>]) -> PyResult<()> {
    let warning = args.iter().flatten().find_map(|a| match a {
        Lenient::Float(_, warning) => Some(warning),
        _ => None,
    });
    match warning {
        Some(msg) => deprecated(py, msg),
        None => Ok(()),
    }
}

/// An array with ones at and below a diagonal and zeros elsewhere.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.tri.html
#[pyfunction]
#[pyo3(
    signature = (N, M=None, k=Lenient::Int(0), dtype=None, *, like=None),
    text_signature = "(N, M=None, k=0, dtype=None, *, like=None)"
)]
#[allow(non_snake_case)]
pub fn tri(
    py: Python<'_>,
    N: Lenient,
    M: Option<Lenient>,
    k: Lenient,
    dtype: Option<&Obj<'_>>,
    like: Option<&Obj<'_>>,
) -> PyResult<Py<PyAny>> {
    warn_once(py, &[Some(&N), M.as_ref(), Some(&k)])?;
    let (columns, k) = triangle(py, M.as_ref().unwrap_or(&N), &k, false)?;
    let rows = size(py, &N)?;
    if let Some(like) = other_like(like) {
        let kw = PyDict::new(py);
        kw.set_item("M", M.is_some().then_some(columns))?;
        kw.set_item("k", (k != 0).then_some(k))?;
        kw.set_item("dtype", dtype)?;
        return like_call("tri", like, (rows,), &kw);
    }
    let (N, M) = (rows, Some(columns));
    let dtype = dt(dtype)?.unwrap_or(DType::F64);
    new(py, guard(py, "tri", || create::tri(N, M, k, dtype))?)
}

/// `tril`, `triu`, `diag`, `diagflat`: an array and an offset `k`.
#[pyfunction]
pub fn _offset(py: Python<'_>, kind: &str, m: &Obj<'_>, k: Lenient) -> PyResult<Py<PyAny>> {
    // `diag` and `diagflat` keep the byte order; `tril` and `triu` compute, as in NumPy.
    let read = if kind.starts_with("diag") {
        to_array_kept
    } else {
        to_array
    };
    let a = read(m, None)?.0;
    // Only `tril` and `triu`, which go through `tri`, take a float.
    let k = match (kind, &k) {
        ("tril" | "triu", _) => {
            warn_once(py, &[Some(&k)])?;
            let cols = a.shape().last().copied().unwrap_or(0);
            let (columns, k) = triangle(py, &Lenient::Int(cols as isize), &k, kind == "triu")?;
            if columns != cols {
                return Err(PyValueError::new_err(
                    "operands could not be broadcast together",
                ));
            }
            k
        }
        (_, Lenient::Int(k)) => *k,
        _ => return Err(PyTypeError::new_err("k must be an integer")),
    };
    let r = guard(py, kind, || match kind {
        "tril" => create::tril(&a, k),
        "triu" => create::triu(&a, k),
        "diag" => create::diag(&a, k),
        _ => create::diagflat(&a, k),
    })?;
    result(py, r, None)
}

/// The Vandermonde matrix of a vector.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.vander.html
#[pyfunction]
#[pyo3(signature = (x, N=None, increasing=false))]
#[allow(non_snake_case)]
pub fn vander(
    py: Python<'_>,
    x: &Obj<'_>,
    N: Option<usize>,
    increasing: bool,
) -> PyResult<Py<PyAny>> {
    let a = to_array(x, None)?.0;
    new(
        py,
        guard(py, "vander", || create::vander(&a, N, increasing))?,
    )
}

/// The coordinate matrices of coordinate vectors.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.meshgrid.html
#[pyfunction]
#[pyo3(signature = (*xi, copy=true, sparse=false, indexing="xy"))]
pub fn meshgrid(
    py: Python<'_>,
    xi: &Bound<'_, PyTuple>,
    copy: bool,
    sparse: bool,
    indexing: &str,
) -> PyResult<Py<PyAny>> {
    let _ = copy;
    let indexing = match indexing {
        "xy" => Indexing::Xy,
        "ij" => Indexing::Ij,
        _ => {
            return Err(PyValueError::new_err(
                "Valid values for `indexing` are 'xy' and 'ij'.",
            ));
        }
    };
    let all = xi
        .iter()
        .map(|x| to_array_kept(&x, None).map(|a| a.0))
        .collect::<PyResult<Vec<_>>>()?;
    let refs: Vec<&Array> = all.iter().collect();
    tuple(
        py,
        guard(py, "meshgrid", || create::meshgrid(&refs, indexing, sparse))?,
    )
}

/// An array of the indices of a grid.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.indices.html
#[pyfunction]
#[pyo3(signature = (dimensions, dtype=None, sparse=false))]
pub fn indices(
    py: Python<'_>,
    #[pyo3(from_py_with = sized)] dimensions: Vec<usize>,
    dtype: Option<&Obj<'_>>,
    sparse: bool,
) -> PyResult<Py<PyAny>> {
    let dtype = dt(dtype)?.unwrap_or(numers::INTP);
    if sparse {
        return tuple(
            py,
            guard(py, "indices", || create::indices_sparse(&dimensions, dtype))?,
        );
    }
    new(
        py,
        guard(py, "indices", || create::indices(&dimensions, dtype))?,
    )
}

/// The indices of the lower triangle of an (n, m) array.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.tril_indices.html
#[pyfunction]
#[pyo3(
    signature = (n, k=Lenient::Int(0), m=None),
    text_signature = "(n, k=0, m=None)"
)]
pub fn tril_indices(
    py: Python<'_>,
    n: Lenient,
    k: Lenient,
    m: Option<Lenient>,
) -> PyResult<Py<PyAny>> {
    warn_once(py, &[Some(&n), Some(&k), m.as_ref()])?;
    let (m, k) = triangle(py, m.as_ref().unwrap_or(&n), &k, false)?;
    let (n, m) = (size(py, &n)?, Some(m));
    pair(
        py,
        guard(py, "tril_indices", || create::tril_indices(n, k, m))?,
    )
}

/// The indices of the upper triangle of an (n, m) array.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.triu_indices.html
#[pyfunction]
#[pyo3(
    signature = (n, k=Lenient::Int(0), m=None),
    text_signature = "(n, k=0, m=None)"
)]
pub fn triu_indices(
    py: Python<'_>,
    n: Lenient,
    k: Lenient,
    m: Option<Lenient>,
) -> PyResult<Py<PyAny>> {
    warn_once(py, &[Some(&n), Some(&k), m.as_ref()])?;
    let (m, k) = triangle(py, m.as_ref().unwrap_or(&n), &k, true)?;
    let (n, m) = (size(py, &n)?, Some(m));
    pair(
        py,
        guard(py, "triu_indices", || create::triu_indices(n, k, m))?,
    )
}

/// The indices of the lower triangle of the given array.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.tril_indices_from.html
#[pyfunction]
#[pyo3(signature = (arr, k=Lenient::Int(0)), text_signature = "(arr, k=0)")]
pub fn tril_indices_from(py: Python<'_>, arr: &Obj<'_>, k: Lenient) -> PyResult<Py<PyAny>> {
    let a = to_array(arr, None)?.0;
    warn_once(py, &[Some(&k)])?;
    // An array that is not 2-d is the core's to refuse.
    let k = match *a.shape() {
        [_, m] => triangle(py, &Lenient::Int(m as isize), &k, false)?.1,
        _ => 0,
    };
    pair(
        py,
        guard(py, "tril_indices_from", || create::tril_indices_from(&a, k))?,
    )
}

/// The indices of the upper triangle of the given array.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.triu_indices_from.html
#[pyfunction]
#[pyo3(signature = (arr, k=Lenient::Int(0)), text_signature = "(arr, k=0)")]
pub fn triu_indices_from(py: Python<'_>, arr: &Obj<'_>, k: Lenient) -> PyResult<Py<PyAny>> {
    let a = to_array(arr, None)?.0;
    warn_once(py, &[Some(&k)])?;
    // An array that is not 2-d is the core's to refuse.
    let k = match *a.shape() {
        [_, m] => triangle(py, &Lenient::Int(m as isize), &k, true)?.1,
        _ => 0,
    };
    pair(
        py,
        guard(py, "triu_indices_from", || create::triu_indices_from(&a, k))?,
    )
}

/// The indices of the main diagonal of an n-D array.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.diag_indices.html
#[pyfunction]
#[pyo3(signature = (n, ndim=2))]
pub fn diag_indices(py: Python<'_>, n: usize, ndim: usize) -> PyResult<Py<PyAny>> {
    tuple(
        py,
        guard(py, "diag_indices", || create::diag_indices(n, ndim))?,
    )
}

/// The indices of the main diagonal of the given array.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.diag_indices_from.html
#[pyfunction]
pub fn diag_indices_from(py: Python<'_>, arr: &Obj<'_>) -> PyResult<Py<PyAny>> {
    let a = to_array(arr, None)?.0;
    tuple(
        py,
        guard(py, "diag_indices_from", || create::diag_indices_from(&a))?,
    )
}

/// `bartlett`, `blackman`, `hamming`, `hanning`, `kaiser` windows of `m` points.
#[pyfunction]
#[pyo3(signature = (kind, m, beta=0.0))]
pub fn _window(py: Python<'_>, kind: &str, m: &Obj<'_>, beta: f64) -> PyResult<Py<PyAny>> {
    let quad = crate::scalar::float128_array(m)?.is_some();
    let m: f64 = m.extract()?;
    if m.fract() != 0.0 {
        return Err(PyTypeError::new_err(format!(
            "the number of points must be whole, got {m}"
        )));
    }
    let m = m.max(0.0) as usize;
    let window = match kind {
        "bartlett" => create::Window::Bartlett,
        "blackman" => create::Window::Blackman,
        "hamming" => create::Window::Hamming,
        "hanning" => create::Window::Hanning,
        _ => create::Window::Kaiser(beta),
    };
    let r = guard(py, kind, || match quad {
        true => create::window_f128(window, m),
        false => create::window(window, m),
    })?;
    new(py, r)
}
