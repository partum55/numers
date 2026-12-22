//! `numers.memmap`: arrays on memory-mapped files, and `numpy.lib.format.open_memmap`.
#![forbid(unsafe_code)]

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;

use numers::memmap::{MapMode, NewNpy};
use numers::{Array, CopyOrder, DType, Order};

use crate::array::PyArray;
use crate::convert::{parse_order, shape_of};
use crate::dtype::to_dtype;
use crate::error::{guard, to_py};

type Obj<'py> = Bound<'py, PyAny>;

/// An array on the bytes of a file, which are read when needed; writes reach the file.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.memmap.html
#[pyclass(name = "memmap", module = "numers", extends = PyArray, subclass)]
pub struct Memmap {
    filename: Option<Py<PyAny>>,
    offset: u64,
    mode: MapMode,
}

fn parse_mode(py: Python<'_>, mode: &str) -> PyResult<MapMode> {
    MapMode::parse(mode).map_err(|e| to_py(py, e, "memmap"))
}

fn is_open(file: &Obj<'_>) -> PyResult<bool> {
    file.hasattr("read")
}

/// Calls `f` with `filename` opened for `mode`, and closes the file after; one that is open already
/// is used as it is.
fn with_file<'py, T>(
    filename: &Obj<'py>,
    mode: MapMode,
    f: impl FnOnce(&Obj<'py>) -> PyResult<T>,
) -> PyResult<T> {
    if is_open(filename)? {
        return f(filename);
    }
    let py = filename.py();
    let path = py.import("os")?.call_method1("fspath", (filename,))?;
    let open = py.import("builtins")?.getattr("open")?;
    let file = open.call1((path, mode.open_mode()))?;
    let done = f(&file);
    file.call_method0("close")?;
    done
}

/// The `filename` attribute: a resolved path for a path object, an absolute path for a name.
fn name_of<'py>(filename: &Obj<'py>, file: &Obj<'py>) -> PyResult<Option<Py<PyAny>>> {
    let py = file.py();
    if filename.hasattr("__fspath__")? && filename.hasattr("resolve")? {
        return Ok(Some(filename.call_method0("resolve")?.unbind()));
    }
    let name = file.getattr("name").ok();
    let Some(name) = name.filter(|n| n.is_instance_of::<pyo3::types::PyString>()) else {
        return Ok(None);
    };
    let path = py.import("os.path")?.call_method1("abspath", (name,))?;
    Ok(Some(path.unbind()))
}

impl Memmap {
    /// `view`, an array on the memory of `parent`, as a memmap of the same file.
    pub fn of(parent: &Bound<'_, Memmap>, view: PyArray) -> PyResult<Py<PyArray>> {
        let py = parent.py();
        let p = parent.borrow();
        let me = Memmap {
            filename: p.filename.as_ref().map(|f| f.clone_ref(py)),
            offset: p.offset,
            mode: p.mode,
        };
        let me = PyClassInitializer::from(view).add_subclass(me);
        Ok(Bound::new(py, me)?.into_super().unbind())
    }
}

#[pymethods]
impl Memmap {
    #[new]
    #[pyo3(signature = (filename, dtype=None, mode="r+", offset=0, shape=None, order="C"))]
    fn py_new(
        filename: &Obj<'_>,
        dtype: Option<&Obj<'_>>,
        mode: &str,
        offset: i64,
        shape: Option<&Obj<'_>>,
        order: &str,
    ) -> PyResult<PyClassInitializer<Self>> {
        let py = filename.py();
        let mode = parse_mode(py, mode)?;
        let dtype = dtype.map_or(Ok(DType::U8), to_dtype)?;
        let order = match parse_order(Some(order))? {
            CopyOrder::F => Order::F,
            _ => Order::C,
        };
        let shape = shape.filter(|s| !s.is_none()).map(shape_of).transpose()?;
        let offset = u64::try_from(offset)
            .map_err(|_| PyValueError::new_err("memory mapped offset must be positive"))?;
        // Before the file is opened, which empties it for `w+`.
        if mode == MapMode::Create {
            let Some(shape) = &shape else {
                return Err(PyValueError::new_err("shape must be given if mode == 'w+'"));
            };
            numers::memmap::check_extent(dtype, offset, shape)
                .map_err(|e| to_py(py, e, "memmap"))?;
        }
        with_file(filename, mode, |file| {
            // Also writes out what a file object still buffers.
            file.call_method1("seek", (0, 2))?;
            let inner = crate::ffi::map_file(file, dtype, mode, offset, shape.as_deref(), order)?;
            let me = Memmap {
                filename: name_of(filename, file)?,
                offset,
                mode,
            };
            Ok(PyClassInitializer::from(PyArray::new(inner)).add_subclass(me))
        })
    }

    /// The path of the file, or None if it has none.
    #[getter]
    fn filename(&self, py: Python<'_>) -> Option<Py<PyAny>> {
        self.filename.as_ref().map(|f| f.clone_ref(py))
    }

    /// Where in the file the mapped array starts, in bytes.
    #[getter]
    fn offset(&self) -> u64 {
        self.offset
    }

    /// The mode the file was mapped in: `r`, `r+`, `w+` or `c`.
    #[getter]
    fn mode(&self) -> &'static str {
        self.mode.name()
    }

    /// Writes any changes in the array to the file on disk.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.memmap.flush.html
    fn flush(slf: &Bound<'_, Self>) -> PyResult<()> {
        let a: Array = slf.as_super().borrow().inner.clone();
        guard(slf.py(), "flush", || a.storage().flush())
    }
}

/// `numpy.lib.format.open_memmap`: the array of an existing `.npy` file, or a new file's.
#[pyfunction]
#[pyo3(signature = (filename, mode, dtype, shape, fortran_order, version))]
pub fn _open_memmap<'py>(
    filename: &Obj<'py>,
    mode: &str,
    dtype: Option<&Obj<'py>>,
    shape: Option<&Obj<'py>>,
    fortran_order: bool,
    version: Option<(u8, u8)>,
) -> PyResult<Bound<'py, Memmap>> {
    let py = filename.py();
    if is_open(filename)? {
        return Err(PyValueError::new_err(
            "Filename must be a string or a path-like object.  Memmap cannot use existing file \
             handles.",
        ));
    }
    let mode = parse_mode(py, mode)?;
    let new = match (mode, shape) {
        (MapMode::Create, Some(s)) => {
            let dtype = dtype.map(to_dtype).transpose()?;
            let new = NewNpy::new(dtype, shape_of(s)?, fortran_order, version);
            Some(new.map_err(|e| to_py(py, e, "memmap"))?)
        }
        (MapMode::Create, None) => {
            return Err(PyTypeError::new_err("shape must be given for a new file"));
        }
        _ => None,
    };
    with_file(filename, mode, |file| {
        let (inner, offset) = crate::ffi::map_npy(file, mode, new)?;
        let me = Memmap {
            filename: name_of(filename, file)?,
            offset,
            mode: mode.reopened(),
        };
        Bound::new(
            py,
            PyClassInitializer::from(PyArray::new(inner)).add_subclass(me),
        )
    })
}
