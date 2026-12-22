//! `numers.emath` and the core of `numers.lib`: strided views, axes and `.npy` headers.
#![forbid(unsafe_code)]

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyList, PyTuple};

use numers::ufunc::Ufunc;
use numers::{io, scimath, stride_tricks};

use crate::array::{PyArray, result};
use crate::convert::{_asarray, check_len, sized, to_array};
use crate::dtype::{PyDType, to_dtype};
use crate::error::guard;

type Obj<'py> = Bound<'py, PyAny>;

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(_scimath, m)?)?;
    m.add_function(wrap_pyfunction!(_as_strided, m)?)?;
    m.add_function(wrap_pyfunction!(_sliding_window_view, m)?)?;
    m.add_function(wrap_pyfunction!(byte_bounds, m)?)?;
    m.add_function(wrap_pyfunction!(normalize_axis_index, m)?)?;
    m.add_function(wrap_pyfunction!(normalize_axis_tuple, m)?)?;
    m.add_function(wrap_pyfunction!(_arrayterator_slice, m)?)?;
    m.add_function(wrap_pyfunction!(_arrayterator_block, m)?)?;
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
    Ok(_asarray(x, None, None, None, 0, numers::MAX_NDIM as isize, false)?.cast_into()?)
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
    #[pyo3(from_py_with = sized)] shape: Option<Vec<usize>>,
    #[pyo3(from_py_with = sized)] strides: Option<Vec<isize>>,
    writeable: bool,
) -> PyResult<Py<PyArray>> {
    view(&array(x)?, writeable, |a| {
        stride_tricks::as_strided(a, shape.as_deref(), strides.as_deref())
    })
}

#[pyfunction]
fn _sliding_window_view(
    x: &Obj<'_>,
    #[pyo3(from_py_with = sized)] window: Vec<isize>,
    #[pyo3(from_py_with = sized)] axes: Option<Vec<isize>>,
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

/// `axis` of an array of `ndim` dimensions, counted from the first one.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.lib.array_utils.normalize_axis_index.html
#[pyfunction]
#[pyo3(signature = (axis, ndim, msg_prefix=None))]
fn normalize_axis_index(
    py: Python<'_>,
    axis: isize,
    ndim: usize,
    msg_prefix: Option<&str>,
) -> PyResult<usize> {
    numers::resolve_axis(axis, ndim).or_else(|_| {
        let error = py.import("numers.exceptions")?.getattr("AxisError")?;
        Err(PyErr::from_value(error.call1((axis, ndim, msg_prefix))?))
    })
}

/// A tuple of axes, or one axis, as a tuple of axes counted from the first one.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.lib.array_utils.normalize_axis_tuple.html
#[pyfunction]
#[pyo3(signature = (axis, ndim, argname=None, allow_duplicate=false))]
fn normalize_axis_tuple<'py>(
    axis: &Obj<'py>,
    ndim: usize,
    argname: Option<&str>,
    allow_duplicate: bool,
) -> PyResult<Bound<'py, PyTuple>> {
    let py = axis.py();
    // One index, unless it is a tuple or list, or not an index at all.
    let one = (!axis.is_instance_of::<PyTuple>() && !axis.is_instance_of::<PyList>())
        .then(|| axis.extract::<isize>().ok())
        .flatten();
    let given = match one {
        Some(i) => vec![i],
        None => {
            check_len(axis)?;
            axis.try_iter()?
                .map(|i| i?.extract())
                .collect::<PyResult<Vec<isize>>>()?
        }
    };
    let axes = given
        .iter()
        .map(|&a| normalize_axis_index(py, a, ndim, argname))
        .collect::<PyResult<Vec<_>>>()?;
    if !allow_duplicate && (1..axes.len()).any(|i| axes[..i].contains(&axes[i])) {
        return Err(PyValueError::new_err(match argname {
            Some(name) => format!("repeated axis in `{name}` argument"),
            None => "repeated axis".into(),
        }));
    }
    PyTuple::new(py, axes)
}

/// The window of one axis of an `Arrayterator` narrowed by a slice.
#[pyfunction]
fn _arrayterator_slice(
    window: stride_tricks::Window,
    slice: (Option<isize>, Option<isize>, Option<isize>),
) -> stride_tricks::Window {
    stride_tricks::arrayterator_slice(window, slice)
}

/// The `k`-th block of an `Arrayterator`, or `None` past the last.
#[pyfunction]
#[pyo3(signature = (window, buf_size, k))]
fn _arrayterator_block(
    window: Vec<stride_tricks::Window>,
    buf_size: Option<usize>,
    k: usize,
) -> Option<Vec<stride_tricks::Window>> {
    stride_tricks::arrayterator_block(&window, buf_size, k)
}

/// The start of a `.npy` file, up to the data.
#[pyfunction]
fn _npy_header<'py>(
    dtype: &Obj<'py>,
    fortran: bool,
    #[pyo3(from_py_with = sized)] shape: Vec<usize>,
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
