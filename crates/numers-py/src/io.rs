//! I/O: `.npy`/`.npz`, text (`loadtxt`, `genfromtxt`, `savetxt`, `fromstring`) and binary
//! (`frombuffer`, `fromfile`). Python opens the files and passes their bytes; the formats are core.
#![forbid(unsafe_code)]

use std::io::Cursor;

use pyo3::exceptions::{PyOSError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyList, PyString};

use numers::io_text::{self, Encoding, Fmt, GenFromTxt, LoadTxt, SaveTxt};
use numers::{Array, DType, io_binary, io_npz};

use crate::array::PyArray;
use crate::convert::to_array;
use crate::dtype::to_dtype;
use crate::error::guard;
use crate::scalar::infer;

type Obj<'py> = Bound<'py, PyAny>;

fn new(py: Python<'_>, a: Array) -> PyResult<Py<PyAny>> {
    Ok(Py::new(py, PyArray::new(a))?.into_any())
}

fn dtype_or_f64(d: Option<&Obj<'_>>) -> PyResult<DType> {
    d.filter(|d| !d.is_none()).map_or(Ok(DType::F64), to_dtype)
}

fn encoding(e: Option<&str>) -> PyResult<Encoding> {
    match e.map(str::to_ascii_lowercase).as_deref() {
        None | Some("utf-8" | "utf8" | "bytes") => Ok(Encoding::Utf8),
        Some("latin1" | "latin-1" | "iso-8859-1") => Ok(Encoding::Latin1),
        Some(o) => Err(PyValueError::new_err(format!(
            "numers: encoding {o:?} is not supported (utf-8, latin1)"
        ))),
    }
}

fn count(c: i64) -> Option<usize> {
    usize::try_from(c).ok()
}

#[pyfunction]
pub fn _load_npy(py: Python<'_>, data: &[u8]) -> PyResult<Py<PyAny>> {
    let a = numers::read_npy(&mut Cursor::new(data))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    new(py, a)
}

#[pyfunction]
pub fn _save_npy<'py>(py: Python<'py>, arr: &Obj<'py>) -> PyResult<Bound<'py, PyBytes>> {
    let a = to_array(arr, None)?.0;
    let mut out = Vec::new();
    numers::write_npy(&mut out, &a).map_err(|e| PyOSError::new_err(e.to_string()))?;
    Ok(PyBytes::new(py, &out))
}

/// The arrays of a `.npz` archive, as `[(name, array), ...]` in archive order.
#[pyfunction]
pub fn _load_npz<'py>(py: Python<'py>, data: &[u8]) -> PyResult<Bound<'py, PyList>> {
    let all = guard(py, "load", || io_npz::load_npz(Cursor::new(data)))?;
    let items = all
        .into_iter()
        .map(|(n, a)| Ok((n, new(py, a)?)))
        .collect::<PyResult<Vec<_>>>()?;
    PyList::new(py, items)
}

#[pyfunction]
pub fn _savez<'py>(
    py: Python<'py>,
    arrays: Vec<(String, Bound<'py, PyAny>)>,
    compressed: bool,
) -> PyResult<Bound<'py, PyBytes>> {
    let held = arrays
        .iter()
        .map(|(n, a)| Ok((n.as_str(), to_array(a, None)?.0)))
        .collect::<PyResult<Vec<_>>>()?;
    let refs: Vec<(&str, &Array)> = held.iter().map(|(n, a)| (*n, a)).collect();
    let mut out = Vec::new();
    guard(py, "savez", || {
        if compressed {
            io_npz::savez_compressed(&mut out, &refs)
        } else {
            io_npz::savez(&mut out, &refs)
        }
    })?;
    Ok(PyBytes::new(py, &out))
}

#[pyfunction]
#[pyo3(signature = (data, dtype, comments, delimiter, skiprows, usecols, unpack, ndmin, encoding_name, max_rows))]
#[allow(clippy::too_many_arguments)]
pub fn _loadtxt(
    py: Python<'_>,
    data: &[u8],
    dtype: Option<&Obj<'_>>,
    comments: Vec<String>,
    delimiter: Option<String>,
    skiprows: usize,
    usecols: Option<Vec<isize>>,
    unpack: bool,
    ndmin: usize,
    encoding_name: Option<&str>,
    max_rows: Option<usize>,
) -> PyResult<Py<PyAny>> {
    let o = LoadTxt {
        dtype: dtype_or_f64(dtype)?,
        comments,
        delimiter,
        skiprows,
        usecols,
        unpack,
        ndmin,
        encoding: encoding(encoding_name)?,
        max_rows,
    };
    let r = guard(py, "loadtxt", || io_text::loadtxt(data, &o)).map_err(as_value_error)?;
    new(py, r)
}

/// Text parse failures are `ValueError`s in NumPy, not `OSError`s.
fn as_value_error(e: PyErr) -> PyErr {
    Python::attach(|py| {
        if e.is_instance_of::<PyOSError>(py) {
            PyValueError::new_err(e.value(py).to_string())
        } else {
            e
        }
    })
}

#[pyfunction]
#[pyo3(signature = (data, dtype, comments, delimiter, skip_header, skip_footer, usecols, missing_values, filling_values, ndmin, encoding_name))]
#[allow(clippy::too_many_arguments)]
pub fn _genfromtxt(
    py: Python<'_>,
    data: &[u8],
    dtype: Option<&Obj<'_>>,
    comments: String,
    delimiter: Option<String>,
    skip_header: usize,
    skip_footer: usize,
    usecols: Option<Vec<isize>>,
    missing_values: Vec<String>,
    filling_values: Option<&Obj<'_>>,
    ndmin: usize,
    encoding_name: Option<&str>,
) -> PyResult<Py<PyAny>> {
    let fill = match filling_values.filter(|f| !f.is_none()) {
        Some(f) => Some(
            infer(f)?.ok_or_else(|| PyValueError::new_err("filling_values must be a number"))?,
        ),
        None => None,
    };
    let o = GenFromTxt {
        dtype: dtype_or_f64(dtype)?,
        comments,
        delimiter,
        skip_header,
        skip_footer,
        usecols,
        missing_values,
        filling_values: fill,
        ndmin,
        encoding: encoding(encoding_name)?,
    };
    let r = guard(py, "genfromtxt", || io_text::genfromtxt(data, &o)).map_err(as_value_error)?;
    new(py, r)
}

#[pyfunction]
#[pyo3(signature = (x, fmt, delimiter, newline, header, footer, comments))]
#[allow(clippy::too_many_arguments)]
pub fn _savetxt<'py>(
    py: Python<'py>,
    x: &Obj<'py>,
    fmt: &Obj<'py>,
    delimiter: String,
    newline: String,
    header: String,
    footer: String,
    comments: String,
) -> PyResult<Bound<'py, PyBytes>> {
    let a = to_array(x, None)?.0;
    let fmt = match fmt.cast::<PyString>() {
        Ok(s) => Fmt::Str(s.to_string()),
        Err(_) => Fmt::Columns(fmt.extract()?),
    };
    let o = SaveTxt {
        fmt,
        delimiter,
        newline,
        header,
        footer,
        comments,
    };
    let mut out = Vec::new();
    guard(py, "savetxt", || io_text::savetxt(&mut out, &a, &o)).map_err(as_value_error)?;
    Ok(PyBytes::new(py, &out))
}

#[pyfunction]
#[pyo3(signature = (string, dtype=None, count=-1, sep=" "))]
pub fn fromstring(
    py: Python<'_>,
    string: &str,
    dtype: Option<&Obj<'_>>,
    count: i64,
    sep: &str,
) -> PyResult<Py<PyAny>> {
    if sep.is_empty() {
        return Err(PyValueError::new_err(
            "The binary mode of fromstring is removed, use frombuffer instead",
        ));
    }
    let d = dtype_or_f64(dtype)?;
    new(
        py,
        guard(py, "fromstring", || {
            io_text::fromstring(string, d, self::count(count), sep)
        })
        .map_err(as_value_error)?,
    )
}

#[pyfunction]
pub fn _fromfile(
    py: Python<'_>,
    data: &[u8],
    dtype: Option<&Obj<'_>>,
    count: i64,
    sep: &str,
    offset: usize,
) -> PyResult<Py<PyAny>> {
    let d = dtype_or_f64(dtype)?;
    new(
        py,
        guard(py, "fromfile", || {
            io_binary::fromfile(data, d, self::count(count), sep, offset)
        })?,
    )
}

/// `frombuffer`: a view of `buffer`'s memory (read-only if the buffer is), `base` set to it.
#[pyfunction]
#[pyo3(signature = (buffer, dtype=None, count=-1, offset=0))]
pub fn frombuffer(
    py: Python<'_>,
    buffer: &Obj<'_>,
    dtype: Option<&Obj<'_>>,
    count: i64,
    offset: usize,
) -> PyResult<Py<PyAny>> {
    let d = dtype_or_f64(dtype)?;
    let raw = crate::ffi::from_buffer(buffer)?
        .ok_or_else(|| pyo3::exceptions::PyTypeError::new_err("a bytes-like object is required"))?;
    if !raw.is_c_contiguous() {
        return Err(PyValueError::new_err("buffer is not contiguous"));
    }
    let nbytes = raw.nbytes();
    if offset > nbytes {
        return Err(PyValueError::new_err(
            "offset must be non-negative and no greater than buffer length",
        ));
    }
    let size = d.size();
    let n = match self::count(count) {
        Some(n) => n,
        None if !(nbytes - offset).is_multiple_of(size) => {
            return Err(PyValueError::new_err(
                "buffer size must be a multiple of element size",
            ));
        }
        None => (nbytes - offset) / size,
    };
    if n * size > nbytes - offset {
        return Err(PyValueError::new_err(
            "buffer is smaller than requested size",
        ));
    }
    let inner = guard(py, "frombuffer", || {
        raw.view_with_dtype(DType::U8, 0, &[nbytes], &[1])?
            .view_with_dtype(d, offset as isize, &[n], &[size as isize])
    })?;
    Ok(Py::new(
        py,
        PyArray {
            inner,
            base: Some(buffer.clone().unbind()),
        },
    )?
    .into_any())
}
