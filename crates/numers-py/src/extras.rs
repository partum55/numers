//! `numers.emath` and the core of `numers.lib`: strided views, axes and `.npy` headers.
#![forbid(unsafe_code)]

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyTuple};

use numers::ufunc::Ufunc;
use numers::{io, scimath, stride_tricks};

use crate::array::{PyArray, result};
use crate::convert::{_asarray, to_array};
use crate::dtype::{PyDType, to_dtype};
use crate::error::guard;

type Obj<'py> = Bound<'py, PyAny>;

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(_scimath, m)?)?;
    m.add_function(wrap_pyfunction!(_as_strided, m)?)?;
    m.add_function(wrap_pyfunction!(_sliding_window_view, m)?)?;
    m.add_function(wrap_pyfunction!(byte_bounds, m)?)?;
    m.add_function(wrap_pyfunction!(_npy_header, m)?)?;
    m.add_function(wrap_pyfunction!(_parse_npy_header, m)?)?;
    m.add_function(wrap_pyfunction!(_parse_npy_descr, m)?)?;
    Ok(())
}

/// A function of `numpy.emath`; `y` is the exponent of `power` and the argument of `logn`.
#[pyfunction]
#[pyo3(signature = (name, x, y=None))]
fn _scimath(py: Python<'_>, name: &str, x: &Obj<'_>, y: Option<&Obj<'_>>) -> PyResult<Py<PyAny>> {
    let x = to_array(x, None)?.0;
    let y = y.map(|y| to_array(y, None)).transpose()?.map(|y| y.0);
    let r = guard(py, name, || match (name, &y) {
        ("logn", Some(y)) => scimath::logn(&x, y),
        ("power", Some(y)) => scimath::power(&x, y),
        _ => scimath::unary(
            match name {
                "sqrt" => Ufunc::Sqrt,
                "log" => Ufunc::Log,
                "log2" => Ufunc::Log2,
                "log10" => Ufunc::Log10,
                "arccos" => Ufunc::Arccos,
                "arcsin" => Ufunc::Arcsin,
                "arctanh" => Ufunc::Arctanh,
                _ => return Err(numers::Error::InvalidValue),
            },
            &x,
        ),
    })?;
    result(py, r, None)
}

/// `x` as an array: itself if it is one.
fn array<'py>(x: &Obj<'py>) -> PyResult<Bound<'py, PyArray>> {
    Ok(_asarray(x, None, None, None, 0, numers::MAX_NDIM as isize)?.cast_into()?)
}

fn view(
    x: &Bound<'_, PyArray>,
    writeable: bool,
    f: impl FnOnce(&numers::Array) -> numers::Result<numers::Array> + Send,
) -> PyResult<Py<PyArray>> {
    let a = x.borrow().inner.clone();
    let mut v = guard(x.py(), "as_strided", || f(&a))?;
    if !writeable {
        v.set_read_only();
    }
    Py::new(x.py(), PyArray::derived(x, v))
}

#[pyfunction]
fn _as_strided(
    x: &Obj<'_>,
    shape: Option<Vec<usize>>,
    strides: Option<Vec<isize>>,
    writeable: bool,
) -> PyResult<Py<PyArray>> {
    view(&array(x)?, writeable, |a| {
        stride_tricks::as_strided(a, shape.as_deref(), strides.as_deref())
    })
}

#[pyfunction]
fn _sliding_window_view(
    x: &Obj<'_>,
    window: Vec<isize>,
    axes: Option<Vec<isize>>,
    writeable: bool,
) -> PyResult<Py<PyArray>> {
    view(&array(x)?, writeable, |a| {
        stride_tricks::sliding_window_view(a, &window, axes.as_deref())
    })
}

/// The addresses of the first byte of an array and of the one past its last.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.lib.array_utils.byte_bounds.html
#[pyfunction]
fn byte_bounds(a: &Obj<'_>) -> PyResult<(usize, usize)> {
    Ok(stride_tricks::byte_bounds(&array(a)?.borrow().inner))
}

/// The start of a `.npy` file, up to the data.
#[pyfunction]
fn _npy_header<'py>(
    dtype: &Obj<'py>,
    fortran: bool,
    shape: Vec<usize>,
    version: Option<(u8, u8)>,
) -> PyResult<Bound<'py, PyBytes>> {
    let header = io::npy_header(to_dtype(dtype)?, fortran, &shape, version)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(PyBytes::new(dtype.py(), &header))
}

/// `(shape, fortran_order, dtype, native)` of the text of a `.npy` header.
#[pyfunction]
fn _parse_npy_header<'py>(
    py: Python<'py>,
    text: &str,
) -> PyResult<(Bound<'py, PyTuple>, bool, PyDType, bool)> {
    let h = io::parse_npy_header(text).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let shape = PyTuple::new(py, &h.shape)?;
    Ok((shape, h.fortran, h.dtype.into(), h.is_native()))
}

/// The dtype of the text of a `descr`.
#[pyfunction]
fn _parse_npy_descr(text: &str) -> PyResult<PyDType> {
    let d = io::parse_npy_descr(text);
    d.map(Into::into)
        .ok_or_else(|| PyValueError::new_err(format!("{text} is not a valid dtype descriptor")))
}
