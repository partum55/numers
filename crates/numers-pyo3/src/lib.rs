//! `numers.Array` objects of the Python package numers as [`Array`]s and back, without copying.
//!
//! The package is a library of its own, with its own copy of the numers crate, so an extension
//! module cannot open its objects. numers has a table of C functions for that, which costs about
//! as much as making a small array does. What it does not cover (subclasses, more than 8 axes,
//! arrays without elements), and a numers without the table, goes by the buffer protocol (PEP 3118).
//!
//! - [`Arg`] takes whatever `numers.asarray` takes, of a numeric or `bool` dtype;
//! - [`to_python`] gives an [`Array`] to Python;
//! - [`guard`] runs a computation under `numers.errstate`;
//! - [`to_pyerr`] raises a [`numers::Error`] as the exception that numers raises.
//!
//! ```no_run
//! use numers::linalg;
//! use numers_pyo3::{Arg, guard, to_python};
//! use pyo3::prelude::*;
//!
//! #[pyfunction]
//! fn solve<'py>(py: Python<'py>, a: Arg, b: Arg) -> PyResult<Bound<'py, PyAny>> {
//!     let x = guard(py, "solve", || linalg::solve(&a.0, &b.0))?;
//!     to_python(py, x)
//! }
//! ```
//!
//! With `abi3`, the module needs Python 3.11 or later, for the buffer protocol.

mod api;
mod errors;

use std::ffi::{CString, c_int};
use std::ptr::{self, NonNull};
use std::sync::Arc;

use numers::{Array, DType, Order, Storage};
use pyo3::buffer::PyUntypedBuffer;
use pyo3::exceptions::{PyBufferError, PyTypeError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;

pub use errors::{err_state, guard, to_pyerr};
#[doc(hidden)]
pub use errors::{numers_error, signal};

/// `numers.asarray`.
fn asarray(py: Python<'_>) -> PyResult<&Bound<'_, PyAny>> {
    static ASARRAY: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
    ASARRAY
        .get_or_try_init(py, || Ok(py.import("numers")?.getattr("asarray")?.unbind()))
        .map(|f| f.bind(py))
}

/// An argument of a function: anything that `numers.asarray` takes (an array of numers or NumPy, a
/// list, a number) as a read-only [`Array`].
///
/// The array is on the memory of the Python object, without a copy; only memory that is not aligned
/// for the dtype is copied, by `numers.asarray`. So, as with any buffer of Python, Python code
/// must not write the object while a slice of the array is borrowed: a function that keeps the GIL
/// and calls no Python meanwhile is safe from that.
pub struct Arg(pub Array);

impl<'py> FromPyObject<'_, 'py> for Arg {
    type Error = PyErr;

    fn extract(obj: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        if let Some(array) = api::get(obj)? {
            return Ok(Arg(array));
        }
        let array = asarray(obj.py())?.call1((obj,))?;
        from_buffer(&array).map(Arg)
    }
}

/// An array on the memory of the `numers.Array` `obj`.
fn from_buffer(obj: &Bound<'_, PyAny>) -> PyResult<Array> {
    let py = obj.py();
    let name: String = obj.getattr("dtype")?.getattr("str")?.extract()?;
    let dtype = DType::parse(&name)
        .ok()
        .filter(|d| d.is_numeric())
        .ok_or_else(|| PyTypeError::new_err(format!("unsupported dtype: {name}")))?;
    let buf = PyUntypedBuffer::get(obj)?;
    if buf.item_size() != dtype.size() || buf.suboffsets().is_some() {
        return Err(PyBufferError::new_err("unexpected layout of the buffer"));
    }
    let (shape, strides) = (buf.shape().to_vec(), buf.strides().to_vec());
    let err = |e| to_pyerr(py, e, "asarray");
    if shape.contains(&0) {
        return Array::zeros(dtype, &shape, Order::C).map_err(err);
    }
    // The bytes that the elements span, from the lowest address on.
    let (mut low, mut high) = (0isize, 0isize);
    for (&n, &s) in shape.iter().zip(&strides) {
        let end = (n as isize - 1) * s;
        if end < 0 { low += end } else { high += end }
    }
    let len = (high - low) as usize + dtype.size();
    let start = NonNull::new(buf.buf_ptr().cast::<u8>().wrapping_offset(low))
        .ok_or_else(|| PyBufferError::new_err("the buffer has a null pointer"))?;
    // SAFETY: the exporter promises that the elements, which are `len` bytes from `start` at
    // most, are initialized and stay in place as long as `buf` lives. The array is read-only.
    let storage = Arc::new(unsafe { Storage::foreign(start, len, Box::new(buf)) });
    let offset = low.unsigned_abs();
    Array::new(storage, offset, dtype, &shape, &strides, false).map_err(err)
}

/// The owner of a result while `numers.Array` objects look at its memory.
#[pyclass(frozen)]
struct Owner {
    array: Array,
    shape: Vec<ffi::Py_ssize_t>,
    strides: Vec<ffi::Py_ssize_t>,
    format: CString,
}

#[pymethods]
impl Owner {
    unsafe fn __getbuffer__(
        slf: Bound<'_, Self>,
        view: *mut ffi::Py_buffer,
        flags: c_int,
    ) -> PyResult<()> {
        let has = |want: c_int| flags & want == want;
        let this = slf.get();
        let (c, f) = (this.array.is_c_contiguous(), this.array.is_f_contiguous());
        let refused = (has(ffi::PyBUF_WRITABLE) && !this.array.is_writeable())
            || (has(ffi::PyBUF_C_CONTIGUOUS) && !c)
            || (has(ffi::PyBUF_F_CONTIGUOUS) && !f)
            || (has(ffi::PyBUF_ANY_CONTIGUOUS) && !c && !f)
            || (!has(ffi::PyBUF_STRIDES) && !c);
        if refused {
            return Err(PyBufferError::new_err("the array cannot be exported so"));
        }
        let or_null = |on: bool, v: &Vec<ffi::Py_ssize_t>| match on {
            true => v.as_ptr().cast_mut(),
            false => ptr::null_mut(),
        };
        // SAFETY: CPython gives a Py_buffer to fill. All its pointers go to memory that `slf`
        // owns and never changes or moves, and `obj` takes a new reference to `slf`.
        unsafe {
            let v = &mut *view;
            v.buf = this.array.as_ptr().cast();
            v.len = this.array.nbytes() as ffi::Py_ssize_t;
            v.itemsize = this.array.itemsize() as ffi::Py_ssize_t;
            v.readonly = c_int::from(!this.array.is_writeable());
            v.ndim = this.array.ndim() as c_int;
            v.format = match has(ffi::PyBUF_FORMAT) {
                true => this.format.as_ptr().cast_mut(),
                false => ptr::null_mut(),
            };
            v.shape = or_null(has(ffi::PyBUF_ND), &this.shape);
            v.strides = or_null(has(ffi::PyBUF_STRIDES), &this.strides);
            v.suboffsets = ptr::null_mut();
            v.internal = ptr::null_mut();
            v.obj = slf.into_any().into_ptr();
        }
        Ok(())
    }
}

/// `array` as a `numers.Array`, on the same memory if `array` is the only one that uses it.
///
/// An array whose memory Rust still reaches through a view or a clone is copied, so that Python
/// cannot write under a slice that Rust holds. A read-only array stays read-only.
pub fn to_python(py: Python<'_>, mut array: Array) -> PyResult<Bound<'_, PyAny>> {
    if array.writer().is_err() {
        array = array.copy(Order::C);
    }
    let array = match api::make(py, array)? {
        Ok(made) => return Ok(made),
        Err(array) => array,
    };
    let format = array
        .dtype()
        .buffer_format()
        .ok_or_else(|| PyTypeError::new_err(format!("no buffers of {}", array.dtype())))?
        .to_owned();
    let owner = Owner {
        shape: array.shape().iter().map(|&n| n as _).collect(),
        strides: array.strides().to_vec(),
        format,
        array,
    };
    asarray(py)?.call1((Bound::new(py, owner)?,))
}
