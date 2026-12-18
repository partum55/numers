//! `numers.dtype`: the one place that maps Python names and types to [`DType`] and back.
//! Wave C6 extends only this file (and the core) with new dtypes.
#![forbid(unsafe_code)]

use std::hash::{Hash, Hasher};

use pyo3::exceptions::{
    PyAttributeError, PyKeyError, PyNotImplementedError, PyTypeError, PyValueError,
};
use pyo3::prelude::*;
use pyo3::types::{
    PyBool, PyComplex, PyDict, PyFloat, PyInt, PyMappingProxy, PyString, PyTuple, PyType,
};

use numers::{DType, INTP};

use crate::error::repr;

#[pyclass(name = "dtype", module = "numers", frozen, mapping)]
pub struct PyDType(pub DType, Option<Py<PyDict>>);

impl From<DType> for PyDType {
    fn from(dtype: DType) -> Self {
        PyDType(dtype, None)
    }
}

/// The `metadata=` argument: a `dict` if given, so `metadata=None` is an error as in NumPy.
struct Metadata<'py>(Option<Bound<'py, PyDict>>);

impl<'py> FromPyObject<'_, 'py> for Metadata<'py> {
    type Error = PyErr;

    fn extract(obj: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        match obj.cast::<PyDict>() {
            Ok(d) => Ok(Metadata(Some((*d).clone()))),
            Err(_) => Err(PyTypeError::new_err(format!(
                "must be dict, not {}",
                obj.get_type().name()?
            ))),
        }
    }
}

/// What `numers.dtype(obj)` understands: dtypes, names and codes (`'f8'`, `'float64'`, `'<i4'`,
/// `'?'`), `float`/`int`/`complex`/`bool`, numers scalar types, NumPy's scalar types, objects whose
/// `.dtype` is a numers dtype (numers scalars, but no arrays, as in NumPy) and anything with a NumPy
/// typestr in `.str` or `.descr` (a NumPy dtype, without importing NumPy).
pub fn to_dtype(obj: &Bound<'_, PyAny>) -> PyResult<DType> {
    let py = obj.py();
    if let Ok(d) = obj.cast::<PyDType>() {
        return Ok(d.get().0);
    }
    if obj.is_none() {
        return Ok(DType::F64);
    }
    if obj.is_instance_of::<crate::array::PyArray>() {
        return Err(PyTypeError::new_err(
            "Cannot construct a dtype from an array",
        ));
    }
    let parsed = if let Ok(s) = obj.cast::<PyString>() {
        DType::parse(s.to_str()?).ok()
    } else if let Ok(t) = obj.cast::<PyType>() {
        if t.is(py.get_type::<PyFloat>()) {
            Some(DType::F64)
        } else if t.is(py.get_type::<PyInt>()) {
            Some(INTP)
        } else if t.is(py.get_type::<PyComplex>()) {
            Some(DType::C128)
        } else if t.is(py.get_type::<PyBool>()) {
            Some(DType::Bool)
        } else if let Ok(d) = t.getattr("dtype")
            && let Ok(d) = d.cast::<PyDType>()
        {
            Some(d.get().0) // a numers scalar type
        } else if t.module()?.to_str()?.starts_with("numpy") {
            DType::parse(t.name()?.to_str()?).ok() // numpy.float64 and friends
        } else {
            None
        }
    } else if let Ok(d) = obj.getattr("dtype")
        && let Ok(d) = d.cast::<PyDType>()
    {
        Some(d.get().0)
    } else if let Ok(s) = obj.getattr("str")
        && let Ok(s) = s.cast::<PyString>()
    {
        DType::parse(s.to_str()?).ok()
    } else if let Ok(descr) = obj.getattr("descr") {
        // [('', '<f8')]: one unnamed field is a plain dtype.
        descr
            .get_item(0)
            .and_then(|f| f.cast_into::<PyTuple>().map_err(Into::into))
            .and_then(|f| f.get_item(1))
            .ok()
            .and_then(|s| DType::parse(&s.extract::<String>().ok()?).ok())
    } else {
        None
    };
    parsed.ok_or_else(|| PyTypeError::new_err(format!("data type {} not understood", repr(obj))))
}

/// The dtype of PEP-3118 buffer items of `format` and `itemsize` bytes (`'d'`, `'<i'`, `'Zf'`).
/// The size comes from `itemsize`, since standard (`'<l'`, 4 bytes) and native sizes differ.
pub fn from_buffer_format(format: &str, itemsize: usize) -> Option<DType> {
    let code = format.trim_start_matches(['@', '=', '<', '>', '!']);
    if format.starts_with(['>', '!']) && itemsize > 1 && cfg!(target_endian = "little") {
        return None;
    }
    let kind = match code {
        "?" => 'b',
        "b" | "h" | "i" | "l" | "q" | "n" => 'i',
        "B" | "H" | "I" | "L" | "Q" | "N" => 'u',
        "e" | "f" | "d" | "g" => 'f',
        "Zf" | "Zd" | "Zg" => 'c',
        _ => return None,
    };
    DType::parse(&format!("{kind}{itemsize}")).ok()
}

/// The `TypeError` of an element of `dtype` that numers cannot hold as a Python object yet.
pub fn check_numeric(dtype: DType) -> PyResult<DType> {
    if dtype.is_opaque() {
        return Err(crate::error::unsupported(dtype.name()));
    }
    Ok(dtype)
}

#[pymethods]
impl PyDType {
    /// `align` and `copy` change nothing: they matter for structured dtypes only.
    #[new]
    #[pyo3(signature = (dtype, align=false, copy=false, metadata=Metadata(None)))]
    #[allow(unused_variables)]
    fn py_new<'py>(
        dtype: &Bound<'py, PyAny>,
        align: bool,
        copy: bool,
        metadata: Metadata<'py>,
    ) -> PyResult<Bound<'py, Self>> {
        let py = dtype.py();
        let old = dtype.cast::<PyDType>().ok();
        let metadata = match (metadata.0, old) {
            (None, Some(d)) => return Ok(d.clone()),
            (None, None) => None,
            (Some(new), old) => {
                // A copy; what the dtype already has wins.
                let all = match old.and_then(|d| d.get().1.as_ref()) {
                    Some(m) => m.bind(py).copy()?,
                    None => PyDict::new(py),
                };
                all.update_if_missing(new.as_mapping())?;
                Some(all.unbind())
            }
        };
        Bound::new(py, PyDType(to_dtype(dtype)?, metadata))
    }

    #[getter]
    fn metadata<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyMappingProxy>> {
        let m = self.1.as_ref()?.bind(py);
        Some(PyMappingProxy::new(py, m.as_mapping()))
    }

    /// What `numpy.dtype(numers_dtype)` asks for: the same `numpy.dtype`. NumPy must already be
    /// loaded, which it is whenever it asks; numers never imports it.
    #[getter(__numpy_dtype__)]
    fn numpy_dtype<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        match py
            .import("sys")?
            .getattr("modules")?
            .cast_into::<PyDict>()?
            .get_item("numpy")?
        {
            Some(numpy) => numpy.getattr("dtype")?.call1((self.0.typestr(),)),
            None => Err(PyAttributeError::new_err("NumPy is not loaded")),
        }
    }

    #[getter]
    fn name(&self) -> &'static str {
        self.0.name()
    }

    #[getter]
    fn kind(&self) -> char {
        self.0.kind_char()
    }

    #[getter]
    fn char(&self) -> char {
        self.0.char_code()
    }

    #[getter]
    fn itemsize(&self) -> usize {
        self.0.size()
    }

    #[getter]
    fn alignment(&self) -> usize {
        self.0.align()
    }

    #[getter]
    fn str(&self) -> String {
        self.0.typestr()
    }

    #[getter]
    fn descr(&self) -> Vec<(&'static str, String)> {
        vec![("", self.0.typestr())]
    }

    #[getter]
    fn byteorder(&self) -> &'static str {
        if self.0.typestr().starts_with('|') {
            "|"
        } else {
            "="
        }
    }

    #[getter]
    fn num(&self) -> usize {
        self.0.num()
    }

    #[getter]
    fn isnative(&self) -> bool {
        true
    }

    #[getter]
    fn isbuiltin(&self) -> i32 {
        1
    }

    #[getter]
    fn isalignedstruct(&self) -> bool {
        false
    }

    #[getter]
    fn hasobject(&self) -> bool {
        false
    }

    #[getter]
    fn flags(&self) -> i32 {
        0
    }

    #[getter]
    fn names(&self) -> Option<bool> {
        None
    }

    #[getter]
    fn fields(&self) -> Option<bool> {
        None
    }

    #[getter]
    fn subdtype(&self) -> Option<bool> {
        None
    }

    #[getter]
    fn base(slf: Bound<'_, Self>) -> Bound<'_, Self> {
        slf
    }

    #[getter]
    fn ndim(&self) -> usize {
        0
    }

    #[getter]
    fn shape<'py>(&self, py: Python<'py>) -> Bound<'py, PyTuple> {
        PyTuple::empty(py)
    }

    /// This dtype in another byte order; numers has the native one only.
    #[pyo3(signature = (new_order=None, /))]
    fn newbyteorder<'py>(
        slf: Bound<'py, Self>,
        new_order: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, Self>> {
        let order = match new_order {
            None => "S".to_string(),
            Some(o) => o
                .cast::<PyString>()
                .map_err(|_| match o.get_type().name() {
                    Ok(t) => PyTypeError::new_err(format!("byteorder must be str, not {t}")),
                    Err(e) => e,
                })?
                .to_string(),
        };
        slf.get()
            .0
            .newbyteorder(&order)
            .map_err(|e| crate::error::to_py(slf.py(), e, "newbyteorder"))?;
        Ok(slf)
    }

    // No fields, as there are no structured dtypes; still true, unlike other empty containers.
    fn __len__(&self) -> usize {
        0
    }

    fn __bool__(&self) -> bool {
        true
    }

    fn __getitem__(&self, _key: &Bound<'_, PyAny>) -> PyResult<()> {
        Err(PyKeyError::new_err(format!(
            "There are no fields in dtype {}.",
            self.0.name()
        )))
    }

    /// `dtype * n` is a subarray dtype in NumPy.
    fn __mul__(&self, n: isize) -> PyResult<()> {
        Err(if n < 0 {
            PyValueError::new_err(format!("Array length must be >= 0, not {n}"))
        } else {
            PyNotImplementedError::new_err("numers has no subarray dtypes")
        })
    }

    fn __rmul__(&self, n: isize) -> PyResult<()> {
        self.__mul__(n)
    }

    /// The scalar type: `numers.float64` for `dtype('float64')`.
    #[getter]
    fn r#type<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        crate::scalar::class_of(py, self.0)
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        !other.is_none() && to_dtype(other).is_ok_and(|d| d == self.0)
    }

    fn __ne__(&self, other: &Bound<'_, PyAny>) -> bool {
        !self.__eq__(other)
    }

    fn __hash__(&self) -> u64 {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        self.0.hash(&mut h);
        h.finish()
    }

    fn __repr__(&self) -> String {
        format!("dtype('{}')", self.0.name())
    }

    fn __str__(&self) -> &'static str {
        self.0.name()
    }

    fn __reduce__<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyType>, Bound<'py, PyTuple>)> {
        let s = self.0.typestr();
        let args = match &self.1 {
            Some(m) => (s, false, false, m).into_pyobject(py)?,
            None => (s,).into_pyobject(py)?,
        };
        Ok((py.get_type::<PyDType>(), args))
    }
}
