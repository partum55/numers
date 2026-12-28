//! `StringDType` across the border: the `na_object`s, which stay Python objects here (the core
//! knows each by number), and Python values as strings.
#![forbid(unsafe_code)]

use std::sync::Mutex;

use numers::{Array, DType, Na, NaKind, VString};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::sync::MutexExt;
use pyo3::types::{PyBytes, PyDict, PyFloat, PyString};

use crate::dtype::PyDType;

/// The objects behind the core's [`Na`]s, by their numbers.
// ponytail: kept for the life of the process; a program makes a handful.
static OBJECTS: Mutex<Vec<(Na, Py<PyAny>)>> = Mutex::new(Vec::new());

fn objects(py: Python<'_>) -> Vec<(Na, Py<PyAny>)> {
    let all = OBJECTS
        .lock_py_attached(py)
        .unwrap_or_else(|e| e.into_inner());
    all.iter().map(|(na, o)| (*na, o.clone_ref(py))).collect()
}

/// The object of `na`.
pub fn object(py: Python<'_>, na: Na) -> Py<PyAny> {
    let all = objects(py);
    let found = all.iter().find(|(n, _)| *n == na);
    found.map_or_else(|| py.None(), |(_, o)| o.clone_ref(py))
}

fn is_nan(obj: &Bound<'_, PyAny>) -> bool {
    // Not only `float`: the scalars of numers and NumPy too, but no arrays or text.
    let number = obj.is_instance_of::<PyFloat>() || obj.hasattr("is_integer").unwrap_or(false);
    number && obj.extract::<f64>().is_ok_and(f64::is_nan)
}

/// The [`Na`] of `obj`: the same one for the same object, any float NaN, or equal strings.
fn na_of(obj: &Bound<'_, PyAny>) -> PyResult<Na> {
    let py = obj.py();
    let text = obj.cast::<PyString>().ok();
    for (na, o) in objects(py) {
        let o = o.bind(py);
        let same = o.is(obj)
            || is_nan(obj) && is_nan(o)
            || text.is_some() && o.is_instance_of::<PyString>() && o.eq(obj)?;
        if same {
            return Ok(na);
        }
    }
    let kind = if text.is_some() {
        NaKind::Text
    } else {
        // What is not equal to itself is like NaN; so is `pandas.NA`, whose answer is no truth.
        match obj.ne(obj) {
            Ok(false) => NaKind::Other,
            _ => NaKind::Nan,
        }
    };
    let repr = obj.repr()?.to_string();
    let word = obj.str()?.to_string();
    let na = Na::new(kind, &repr, &word);
    let mut all = OBJECTS
        .lock_py_attached(py)
        .unwrap_or_else(|e| e.into_inner());
    all.push((na, obj.clone().unbind()));
    Ok(na)
}

/// `numpy.dtypes.StringDType(*, na_object=..., coerce=True)`.
#[pyfunction]
#[pyo3(signature = (**kwargs))]
pub fn _string_dtype(kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<PyDType> {
    let mut spec = VString::default();
    for (name, value) in kwargs.into_iter().flatten() {
        match name.extract::<String>()?.as_str() {
            "na_object" => spec.na = Some(na_of(&value)?),
            "coerce" => spec.coerce = value.is_truthy()?,
            other => {
                return Err(PyTypeError::new_err(format!(
                    "StringDType() got an unexpected keyword argument '{other}'"
                )));
            }
        }
    }
    Ok(PyDType::from(DType::VString(spec)))
}

/// The dtype of a NumPy `StringDType`.
pub fn from_numpy(obj: &Bound<'_, PyAny>) -> PyResult<DType> {
    let kwargs = PyDict::new(obj.py());
    if let Some(na) = obj.getattr_opt("na_object")? {
        kwargs.set_item("na_object", na)?;
    }
    kwargs.set_item("coerce", obj.getattr("coerce")?)?;
    Ok(_string_dtype(Some(&kwargs))?.0)
}

/// `obj` as an element of a `StringDType` array; `None` is a missing value.
pub fn value(obj: &Bound<'_, PyAny>, spec: VString) -> PyResult<Option<String>> {
    let py = obj.py();
    if let Some(na) = spec.na {
        let held = object(py, na);
        let held = held.bind(py);
        // Any NaN is missing where the missing value is like NaN, as `pandas.NA` is.
        if na.kind() != NaKind::Text && held.is(obj) || na.kind() == NaKind::Nan && is_nan(obj) {
            return Ok(None);
        }
    }
    if let Ok(s) = obj.cast::<PyString>() {
        return Ok(Some(s.to_str()?.into()));
    }
    if !spec.coerce {
        return Err(PyValueError::new_err(
            "StringDType only allows string data when string coercion is disabled.",
        ));
    }
    if let Ok(b) = obj.cast::<PyBytes>() {
        let text = std::str::from_utf8(b.as_bytes())
            .ok()
            .filter(|s| s.is_ascii());
        let text = match text {
            Some(t) => t.to_string(),
            None => obj.call_method1("decode", ("ascii",))?.extract()?,
        };
        return Ok(Some(text));
    }
    Ok(Some(obj.str()?.to_string()))
}

/// Whether `obj` is one string of a `StringDType` array, as NumPy sees it: anything that is no
/// array and no sequence.
pub fn is_leaf(obj: &Bound<'_, PyAny>) -> PyResult<bool> {
    if obj.is_instance_of::<PyString>()
        || obj.is_instance_of::<PyBytes>()
        || crate::scalar::is_scalar(obj)?
        || obj.is_instance_of::<PyDict>()
    {
        return Ok(true);
    }
    Ok(!(obj.is_instance_of::<crate::array::PyArray>()
        || obj.hasattr("__array__")?
        || obj.get_type().hasattr("__len__")? && obj.get_type().hasattr("__getitem__")?))
}

/// The array of `shape` holding the strings of `leaves`.
pub fn array(
    py: Python<'_>,
    values: &[Option<String>],
    spec: VString,
    shape: &[usize],
) -> PyResult<Array> {
    Array::from_vstrings(spec, values, shape).map_err(|e| crate::error::to_py(py, e, "array"))
}
