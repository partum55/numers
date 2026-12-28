//! `numers.dtype`: the one place that maps Python names, types and field lists to [`DType`] and back.
#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::Mutex;

use pyo3::exceptions::{
    PyAttributeError, PyIndexError, PyKeyError, PyNotImplementedError, PyRecursionError,
    PyTypeError, PyValueError,
};
use pyo3::prelude::*;
use pyo3::sync::MutexExt;
use pyo3::types::{
    PyBool, PyBytes, PyComplex, PyDict, PyFloat, PyGenericAlias, PyInt, PyList, PyMapping,
    PyMappingProxy, PyMemoryView, PySequence, PyString, PyTuple, PyType,
};
use std::cell::Cell;

use numers::structured::MAX_DTYPE_DEPTH;
use numers::{DType, Field, INTP, StructLayout, VString};

use crate::convert::{check_len, sized};
use crate::error::{deprecated, repr};

/// A dtype, its `metadata`, and the shape that a field of several elements has in each record
/// (empty for every dtype an array can have).
#[pyclass(name = "dtype", module = "numers", frozen, mapping, subclass)]
pub struct PyDType(pub DType, Option<Py<PyDict>>, Vec<usize>);

/// The one object for `dtype` that arrays give as their dtype: `a.dtype is b.dtype`, as in NumPy.
pub fn shared(py: Python<'_>, dtype: DType) -> PyResult<Py<PyDType>> {
    static MADE: Mutex<Option<HashMap<DType, Py<PyDType>>>> = Mutex::new(None);
    let mut made = MADE.lock_py_attached(py).unwrap_or_else(|e| e.into_inner());
    let made = made.get_or_insert_default();
    if let Some(d) = made.get(&dtype) {
        return Ok(d.clone_ref(py));
    }
    let d = Py::new(py, PyDType::from(dtype))?;
    made.insert(dtype, d.clone_ref(py));
    Ok(d)
}

impl PyDType {
    /// The same dtype, metadata included, in native byte order.
    pub fn native(&self) -> Self {
        Python::attach(|py| {
            let metadata = self.1.as_ref().map(|m| m.clone_ref(py));
            PyDType(self.0.native(), metadata, self.2.clone())
        })
    }
}

impl From<DType> for PyDType {
    fn from(dtype: DType) -> Self {
        PyDType(dtype, None, Vec::new())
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

fn subarray() -> PyErr {
    PyNotImplementedError::new_err("numers has no subarray dtypes outside structured dtypes")
}

/// What `numers.dtype(obj)` understands: dtypes, names and codes (`'f8'`, `'float64'`, `'<i4'`,
/// `'?'`, `'U5'`, `'i4,f8'`), the types `float`/`int`/`complex`/`bool`/`str`/`bytes`, numers scalar
/// types, NumPy's scalar types, lists and dicts of fields, objects whose `.dtype` is a numers dtype
/// (numers scalars, but no arrays, as in NumPy), NumPy dtypes (without importing NumPy) and
/// anything with a NumPy typestr in `.str` or `.descr`.
pub fn to_dtype(obj: &Bound<'_, PyAny>) -> PyResult<DType> {
    match shaped_dtype(obj, false)? {
        (d, shape) if shape.is_empty() => Ok(d),
        _ => Err(subarray()),
    }
}

/// `align=` of `dtype()`: NumPy takes any truth value, but warns for one that is not a boolean.
fn align_of(align: Option<&Bound<'_, PyAny>>, copy: Option<&Bound<'_, PyAny>>) -> PyResult<bool> {
    let Some(align) = align else {
        return Ok(false);
    };
    let on = align.is_truthy()?;
    let boolean = align.is_instance_of::<PyBool>() || align.get_type().name()? == "bool";
    // Old pickles pass `0` and `1`.
    let is = |o: &Bound<'_, PyAny>, v: i64| {
        o.is_exact_instance_of::<PyInt>() && o.extract::<i64>().is_ok_and(|i| i == v)
    };
    if !boolean && !(is(align, 0) && copy.is_some_and(|c| is(c, 1))) {
        let msg = std::ffi::CString::new(format!(
            "dtype(): align should be passed as Python or NumPy boolean but got `align={}`. Did \
             you mean to pass a tuple to create a subarray type? (Deprecated NumPy 2.4)",
            repr(align)
        ))?;
        let class = align
            .py()
            .import("numers.exceptions")?
            .getattr("VisibleDeprecationWarning")?;
        PyErr::warn(align.py(), &class, &msg, 1)?;
    }
    Ok(on)
}

/// The element dtype of `obj` for a new array, which takes the axes of a subarray dtype after its
/// own `shape`.
pub fn array_dtype(obj: Option<&Bound<'_, PyAny>>, shape: &mut Vec<usize>) -> PyResult<DType> {
    let Some(obj) = obj else {
        return Ok(DType::F64);
    };
    let (d, sub) = shaped_dtype(obj, false)?;
    shape.extend(sub);
    Ok(d)
}

thread_local! {
    static DEPTH: Cell<u8> = const { Cell::new(0) };
}

/// One level of recursion into a dtype spec, until dropped. A spec may hold itself, so this
/// counts on the thread and not down one chain of calls, which objects can restart.
struct Deeper;

impl Deeper {
    fn enter() -> PyResult<Deeper> {
        let depth = DEPTH.get();
        if depth >= MAX_DTYPE_DEPTH {
            return Err(PyRecursionError::new_err(
                "maximum recursion depth exceeded while reading a dtype",
            ));
        }
        DEPTH.set(depth + 1);
        Ok(Deeper)
    }
}

impl Drop for Deeper {
    fn drop(&mut self) {
        DEPTH.set(DEPTH.get() - 1);
    }
}

/// [`to_dtype`] that also takes what only a field can be: several elements of a dtype, with their
/// shape. With `align`, fields without offsets are placed as in C.
pub(crate) fn shaped_dtype(obj: &Bound<'_, PyAny>, align: bool) -> PyResult<(DType, Vec<usize>)> {
    let _deeper = Deeper::enter()?;
    let py = obj.py();
    let one = |d: DType| Ok((d, Vec::new()));
    if let Ok(d) = obj.cast::<PyDType>() {
        return Ok((d.get().0, d.get().2.clone()));
    }
    if obj.is_none() {
        return one(DType::F64);
    }
    // Python's own types are the most common, as in `dtype=float`: before all tests by attributes.
    let own = [
        (py.get_type::<PyFloat>(), DType::F64),
        (py.get_type::<PyInt>(), INTP),
        (py.get_type::<PyComplex>(), DType::C128),
        (py.get_type::<PyBool>(), DType::Bool),
        (py.get_type::<PyString>(), DType::Str(0)),
        (py.get_type::<PyBytes>(), DType::Bytes(0)),
    ];
    if let Some((_, d)) = own.iter().find(|(t, _)| obj.is(t)) {
        return one(*d);
    }
    if obj.is_instance_of::<crate::array::PyArray>() {
        return Err(PyTypeError::new_err(
            "Cannot construct a dtype from an array",
        ));
    }
    let core = |e: numers::Error| crate::error::to_py(py, e, "dtype");
    if let Ok(s) = obj.cast::<PyString>() {
        let (d, shape) = match numers::structured::parse_subarray(s.to_str()?) {
            Some(found) => found.map_err(core)?,
            None => (DType::parse(s.to_str()?).map_err(core)?, Vec::new()),
        };
        if numers::structured::parenthesized_count(s.to_str()?) {
            deprecated(
                py,
                "Passing in a parenthesized single number for repeats is deprecated; pass either a \
                 single number or indicate a tuple with a comma, like \"(2,)\".",
            )?;
        }
        let d = match d.fields() {
            Some(f) if align => StructLayout::packed(f.fields().to_vec(), true).map_err(core)?,
            _ => d,
        };
        return Ok((d, shape));
    }
    if let Ok(b) = obj.cast::<PyBytes>()
        && let Ok(s) = std::str::from_utf8(b.as_bytes())
    {
        return shaped_dtype(PyString::new(py, s).as_any(), align);
    }
    // A numers scalar type, the common `view(numers.int64)`: before the slower tests below.
    if let Ok(t) = obj.cast::<PyType>()
        && let Some(d) = t.getattr_opt(pyo3::intern!(py, "dtype"))?
        && let Ok(d) = d.cast::<PyDType>()
    {
        return Ok((d.get().0, d.get().2.clone()));
    }
    if let Ok(t) = obj.cast::<PyType>()
        && let Some(found) = from_ctypes(t)?
    {
        return Ok(found);
    }
    if let Ok(list) = obj.cast::<PyList>() {
        let fields = list
            .iter()
            .map(|f| field(&f, align))
            .collect::<PyResult<_>>()?;
        return one(StructLayout::packed(fields, align).map_err(core)?);
    }
    if let Ok(d) = obj.cast::<PyDict>() {
        return one(from_dict(d, align)?);
    }
    // `dtype.fields` is read-only: the same dict behind a proxy.
    if let Ok(proxy) = obj.cast::<PyMappingProxy>() {
        let d = PyDict::new(py);
        d.update(proxy.cast::<PyMapping>()?)?;
        return one(from_dict(&d, align)?);
    }
    if let Ok(t) = obj.cast::<PyTuple>()
        && t.len() == 2
    {
        return from_pair(&t.get_item(0)?, &t.get_item(1)?, align);
    }
    if !obj.is_instance_of::<PyType>() {
        // A value of a ctypes type has the dtype of its type.
        if let Some(found) = from_ctypes(&obj.get_type())? {
            return Ok(found);
        }
        if let Some(d) = obj.getattr_opt("__numpy_dtype__")? {
            if let Ok(d) = d.cast::<PyDType>() {
                return Ok((d.get().0, d.get().2.clone()));
            }
            // A NumPy object's gives a NumPy dtype, which is read below.
            if !d.hasattr("kind")? {
                return Err(PyValueError::new_err(
                    "__numpy_dtype__ must be a numers.dtype instance",
                ));
            }
        }
    }
    // A `dtype` attribute that is a class would be read in turn, and may be itself.
    if obj
        .getattr("dtype")
        .is_ok_and(|d| d.is_instance_of::<PyType>())
    {
        return Err(PyValueError::new_err(
            "dtype attribute is not a valid dtype instance",
        ));
    }
    let parsed = if let Ok(t) = obj.cast::<PyType>() {
        if t.is(py.get_type::<PyDType>()) {
            return Err(PyTypeError::new_err(
                "Cannot convert np.dtype into a dtype.",
            ));
        }
        let of = |name: &str| match t.getattr(name) {
            Ok(d) => d.cast::<PyDType>().ok().map(|d| d.get().0),
            Err(_) => None,
        };
        if let Some(d) = of("dtype").or_else(|| of("_dtype")) {
            Some(d) // a numers scalar type; those of no fixed size have `_dtype`
        } else if t.module()?.to_str()?.starts_with("numpy") {
            DType::parse(t.name()?.to_str()?).ok() // numpy.float64 and friends
        } else {
            None
        }
    } else if let Ok(d) = obj.getattr("dtype")
        && let Ok(d) = d.cast::<PyDType>()
    {
        Some(d.get().0)
    } else if let Ok(kind) = obj.getattr("kind")
        && kind.extract::<String>().is_ok_and(|k| k == "T")
    {
        return one(crate::vstring::from_numpy(obj)?); // numpy.dtypes.StringDType()
    } else if let Ok(names) = obj.getattr("names")
        && let Ok(names) = names.cast::<PyTuple>()
    {
        return one(from_numpy_struct(obj, names)?);
    } else if let Ok(sub) = obj.getattr("subdtype")
        && let Ok(sub) = sub.cast::<PyTuple>()
    {
        return from_pair(&sub.get_item(0)?, &sub.get_item(1)?, align);
    } else if let Ok(s) = obj.getattr("str")
        && let Ok(s) = s.cast::<PyString>()
    {
        DType::parse(s.to_str()?).ok()
    } else if let Ok(descr) = obj.getattr("descr") {
        return match descr.cast::<PyList>() {
            Ok(descr) => one(from_descr(descr)?),
            Err(_) => Err(not_understood(obj)),
        };
    } else {
        None
    };
    parsed.map_or_else(|| Err(not_understood(obj)), one)
}

/// The dtype of a `ctypes` type: a number, an array of them, a `Structure` or a `Union`; `None`
/// for other types.
fn from_ctypes(t: &Bound<'_, PyType>) -> PyResult<Option<(DType, Vec<usize>)>> {
    let is_record = t.hasattr("_fields_")?;
    if !is_record && !t.hasattr("_type_")? {
        return Ok(None);
    }
    let py = t.py();
    let ctypes = py.import("ctypes")?;
    let is = |base: &str| -> PyResult<bool> { t.is_subclass(&ctypes.getattr(base)?) };
    let size = || -> PyResult<usize> { ctypes.call_method1("sizeof", (t,))?.extract() };
    if is("Array")? {
        let inner = t.getattr("_type_")?;
        let inner = inner.cast::<PyType>()?;
        let Some((d, mut shape)) = from_ctypes(inner)? else {
            return Err(not_understood(t));
        };
        shape.insert(0, t.getattr("_length_")?.extract()?);
        return Ok(Some((d, shape)));
    }
    if is("Structure")? || is("Union")? {
        let union = is("Union")?;
        let mut fields = Vec::new();
        for item in t.getattr("_fields_")?.try_iter()? {
            let item = item?;
            let Ok((name, kind)) = item.extract::<(String, Bound<'_, PyType>)>() else {
                return Err(PyTypeError::new_err("ctypes bitfields have no dtype"));
            };
            let Some((dtype, shape)) = from_ctypes(&kind)? else {
                return Err(not_understood(&kind));
            };
            let offset = t.getattr(name.as_str())?.getattr("offset")?.extract()?;
            fields.push(Field {
                shape,
                offset,
                ..Field::new(&name, dtype)
            });
        }
        let align = !union && !t.hasattr("_pack_")?;
        let d = StructLayout::placed(fields, Some(size()?), align)
            .map_err(|e| crate::error::to_py(py, e, "dtype"))?;
        return Ok(Some((d, Vec::new())));
    }
    if !is("_SimpleCData")? {
        return Ok(None);
    }
    let code: String = t.getattr("_type_")?.extract()?;
    let name = match code.as_str() {
        "?" => "?".to_string(),
        "c" => "S1".to_string(),
        "f" => "f4".to_string(),
        "d" => "f8".to_string(),
        "F" | "D" => format!("c{}", size()?),
        "b" | "h" | "i" | "l" | "q" => format!("i{}", size()?),
        "B" | "H" | "I" | "L" | "Q" | "P" => format!("u{}", size()?),
        _ => return Err(not_understood(t)),
    };
    // A byte-swapped type (`c_int.__ctype_be__`) is not the machine's.
    let other = if cfg!(target_endian = "little") {
        "__ctype_be__"
    } else {
        "__ctype_le__"
    };
    let swapped = size()? > 1 && t.getattr(other).is_ok_and(|o| o.is(t));
    let d = DType::parse(&name).map_err(|e| crate::error::to_py(py, e, "dtype"))?;
    let d = if swapped { d.swapped() } else { d };
    Ok(Some((d, Vec::new())))
}

fn not_understood(obj: &Bound<'_, PyAny>) -> PyErr {
    // The attribute of an instance, not the property of a class that makes one.
    if let Ok(d) = obj.getattr("dtype")
        && !d.hasattr("__get__").unwrap_or(false)
    {
        return PyValueError::new_err(format!(
            "Could not convert {} to a NumPy dtype (via `.dtype` value {}).",
            repr(obj),
            repr(&d)
        ));
    }
    PyTypeError::new_err(format!("data type {} not understood", repr(obj)))
}

/// `(base, n)`: the width of a string or void without one, else a shape.
fn from_pair(
    base: &Bound<'_, PyAny>,
    n: &Bound<'_, PyAny>,
    align: bool,
) -> PyResult<(DType, Vec<usize>)> {
    let (d, mut inner) = shaped_dtype(base, align)?;
    // `(numpy.void, fields)`: raw bytes read as the record the second item describes.
    let fields = n.is_instance_of::<PyDType>()
        || n.is_instance_of::<PyMappingProxy>()
        || n.cast::<PyList>()
            .is_ok_and(|l| l.get_item(0).is_ok_and(|f| f.is_instance_of::<PyTuple>()));
    if fields && d.kind_char() == 'V' && d.size() == 0 {
        return shaped_dtype(n, align);
    }
    // An int, or any sequence of ints: a tuple, a list, an array.
    let bad = || PyValueError::new_err("invalid shape in fixed-type tuple.");
    let dims = match n.extract::<isize>() {
        Ok(n) => vec![n],
        Err(_) if n.is_instance_of::<PyDict>() => return Err(bad()),
        Err(_) => n
            .try_iter()
            .and_then(|items| items.map(|i| i?.extract()).collect())
            .map_err(|_| bad())?,
    };
    if dims.iter().any(|&n| i32::try_from(n).is_err()) {
        return Err(PyValueError::new_err(
            "invalid shape in fixed-type tuple: dimension does not fit into a C int.",
        ));
    }
    let shape = dims
        .into_iter()
        .map(usize::try_from)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| {
            PyValueError::new_err("invalid shape in fixed-type tuple: dimension smaller than zero.")
        })?;
    if let [n] = shape[..]
        && d.size() == 0
        && !d.is_numeric()
        && d.fields().is_none()
    {
        let code = format!("{}{n}", d.kind_char());
        let d = DType::parse(&code)
            .map_err(|_| PyValueError::new_err("invalid itemsize in generic type tuple"))?;
        return Ok((d, Vec::new()));
    }
    let mut shape = shape;
    shape.append(&mut inner);
    Ok((d, shape))
}

/// `('name', dtype)`, `('name', dtype, shape)` or `(('title', 'name'), dtype)`.
fn field(item: &Bound<'_, PyAny>, align: bool) -> PyResult<Field> {
    let Some(t) = item
        .cast::<PyTuple>()
        .ok()
        .filter(|t| (2..=3).contains(&t.len()))
    else {
        return Err(PyTypeError::new_err(format!(
            "Field elements must be 2- or 3-tuples, got '{}'",
            repr(item)
        )));
    };
    let first = t.get_item(0)?;
    let (title, name) = match (
        first.extract::<String>(),
        first.extract::<(String, String)>(),
    ) {
        (Ok(name), _) => (None, name),
        (_, Ok((title, name))) => (Some(title), name),
        _ => {
            return Err(PyTypeError::new_err(
                "First element of field tuple is neither a tuple nor str",
            ));
        }
    };
    let (dtype, shape) = match t.len() {
        2 => shaped_dtype(&t.get_item(1)?, align)?,
        _ => from_pair(&t.get_item(1)?, &t.get_item(2)?, align)?,
    };
    Ok(Field {
        title,
        shape,
        ..Field::new(&name, dtype)
    })
}

/// `{'names': ..., 'formats': ..., 'offsets': ..., 'titles': ..., 'itemsize': ..., 'aligned': ...}`
/// or `{'name': (dtype, offset[, title])}`.
fn from_dict(d: &Bound<'_, PyDict>, align: bool) -> PyResult<DType> {
    let core = |e: numers::Error| crate::error::to_py(d.py(), e, "dtype");
    let get = |key: &str| -> PyResult<Option<Bound<'_, PyAny>>> {
        Ok(d.get_item(key)?.filter(|v| !v.is_none()))
    };
    let mut fields = Vec::new();
    let (Some(names), Some(formats)) = (get("names")?, get("formats")?) else {
        for (name, spec) in d.iter() {
            let bad = || PyValueError::new_err("entry not a 2- or 3- tuple");
            let spec = spec.cast::<PyTuple>().map_err(|_| bad())?;
            if !(2..=3).contains(&spec.len()) {
                return Err(bad());
            }
            let (dtype, shape) = shaped_dtype(&spec.get_item(0)?, align)?;
            let title = match spec.len() {
                3 => spec.get_item(2)?.extract()?,
                _ => None,
            };
            fields.push(Field {
                title,
                shape,
                offset: spec.get_item(1)?.extract()?,
                ..Field::new(&name.extract::<String>()?, dtype)
            });
        }
        fields.sort_by_key(|f| f.offset);
        return StructLayout::placed(fields, None, align).map_err(core);
    };
    let aligned = match get("aligned")? {
        Some(a) => a.is_truthy()? || align,
        None => align,
    };
    check_len(&names)?;
    check_len(&formats)?;
    // Sequences only: a set has no order to give the fields.
    let names = names
        .cast::<PySequence>()?
        .try_iter()?
        .map(|n| n?.extract())
        .collect::<PyResult<Vec<String>>>()?;
    let formats = formats
        .cast::<PySequence>()?
        .try_iter()?
        .collect::<PyResult<Vec<_>>>()?;
    let offsets: Option<Vec<isize>> = get("offsets")?.map(|o| sized(&o)).transpose()?;
    let offsets = offsets
        .map(|o| {
            o.into_iter()
                .map(|o| {
                    usize::try_from(o).map_err(|_| {
                        PyValueError::new_err(format!("offset {o} cannot be negative"))
                    })
                })
                .collect::<PyResult<Vec<_>>>()
        })
        .transpose()?;
    let titles: Option<Vec<Option<String>>> = get("titles")?.map(|t| sized(&t)).transpose()?;
    if formats.len() != names.len()
        || offsets.as_ref().is_some_and(|o| o.len() != names.len())
        || titles.as_ref().is_some_and(|t| t.len() != names.len())
    {
        return Err(PyValueError::new_err(
            "'names', 'formats', 'offsets', and 'titles' dict entries must have the same length",
        ));
    }
    for (i, (name, format)) in names.iter().zip(&formats).enumerate() {
        let (dtype, shape) = shaped_dtype(format, align)?;
        fields.push(Field {
            title: titles.as_ref().and_then(|t| t[i].clone()),
            shape,
            offset: offsets.as_ref().map_or(0, |o| o[i]),
            ..Field::new(name, dtype)
        });
    }
    let size = get("itemsize")?.map(|n| n.extract()).transpose()?;
    if offsets.is_none() {
        let packed = StructLayout::packed(fields, aligned).map_err(core)?;
        if size.is_none() {
            return Ok(packed);
        }
        fields = packed.fields().expect("just made").fields().to_vec();
    }
    StructLayout::placed(fields, size, aligned).map_err(core)
}

/// A NumPy structured dtype: its `str` is only the size, so the fields are read one by one.
fn from_numpy_struct(obj: &Bound<'_, PyAny>, names: &Bound<'_, PyTuple>) -> PyResult<DType> {
    let all = obj.getattr("fields")?;
    let mut fields = Vec::with_capacity(names.len());
    for name in names.iter() {
        let spec = all.get_item(&name)?.cast_into::<PyTuple>()?;
        let (dtype, shape) = shaped_dtype(&spec.get_item(0)?, false)?;
        let title = match spec.len() {
            3 => Some(spec.get_item(2)?.extract()?),
            _ => None,
        };
        fields.push(Field {
            title,
            shape,
            offset: spec.get_item(1)?.extract()?,
            ..Field::new(&name.extract::<String>()?, dtype)
        });
    }
    let size = obj.getattr("itemsize")?.extract()?;
    let aligned = obj.getattr("isalignedstruct")?.is_truthy()?;
    StructLayout::placed(fields, Some(size), aligned)
        .map_err(|e| crate::error::to_py(obj.py(), e, "dtype"))
}

/// The `descr` of an array interface: one unnamed field is a plain dtype.
pub fn from_descr(descr: &Bound<'_, PyList>) -> PyResult<DType> {
    if descr.len() == 1
        && let Ok((name, code)) = descr.get_item(0)?.extract::<(String, String)>()
        && name.is_empty()
    {
        return DType::parse(&code).map_err(|_| not_understood(descr.as_any()));
    }
    to_dtype(descr.as_any())
}

/// The fields of `layout` as the dict that both `numers.dtype` and `numpy.dtype` take.
fn spec<'py>(
    py: Python<'py>,
    layout: &StructLayout,
    of: &dyn Fn(DType) -> PyResult<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    let fields = layout.fields();
    let mut formats = Vec::with_capacity(fields.len());
    for f in fields {
        let one = of(f.dtype)?;
        formats.push(match f.shape[..] {
            [] => one,
            _ => (one, PyTuple::new(py, &f.shape)?)
                .into_pyobject(py)?
                .into_any(),
        });
    }
    d.set_item("names", fields.iter().map(|f| &f.name).collect::<Vec<_>>())?;
    d.set_item("formats", formats)?;
    d.set_item(
        "offsets",
        fields.iter().map(|f| f.offset).collect::<Vec<_>>(),
    )?;
    if fields.iter().any(|f| f.title.is_some()) {
        d.set_item(
            "titles",
            fields.iter().map(|f| &f.title).collect::<Vec<_>>(),
        )?;
    }
    d.set_item("itemsize", layout.size())?;
    d.set_item("aligned", layout.is_aligned())?;
    Ok(d)
}

/// `numpy.dtype` for `d`; `numpy` is the module.
pub fn to_numpy<'py>(numpy: &Bound<'py, PyAny>, d: DType) -> PyResult<Bound<'py, PyAny>> {
    let dtype = numpy.getattr("dtype")?;
    if let DType::VString(spec) = d {
        let of = PyDict::new(numpy.py());
        of.set_item("coerce", spec.coerce)?;
        if let Some(na) = spec.na {
            of.set_item("na_object", crate::vstring::object(numpy.py(), na))?;
        }
        return numpy
            .getattr("dtypes")?
            .call_method("StringDType", (), Some(&of));
    }
    match d.fields() {
        None => dtype.call1((d.typestr(),)),
        Some(layout) => dtype.call1((spec(numpy.py(), layout, &|f| to_numpy(numpy, f))?,)),
    }
}

/// NumPy's `dtype.descr`: `[('', '<f8')]`, or the fields with the gaps between them as unnamed
/// void fields.
pub fn descr(py: Python<'_>, d: DType) -> PyResult<Bound<'_, PyList>> {
    let Some(layout) = d.fields() else {
        return PyList::new(py, [("", d.typestr())]);
    };
    let pieces = layout.pieces().ok_or_else(|| {
        PyValueError::new_err(
            "dtype.descr is not defined for types with overlapping or out-of-order fields",
        )
    })?;
    let out = PyList::empty(py);
    for p in pieces {
        let f = match p {
            Ok(f) => f,
            Err(gap) => {
                out.append(("", format!("|V{gap}")))?;
                continue;
            }
        };
        let name = match &f.title {
            Some(t) => (t, &f.name).into_pyobject(py)?.into_any(),
            None => PyString::new(py, &f.name).into_any(),
        };
        let code = match f.dtype.fields() {
            Some(_) => descr(py, f.dtype)?.into_any(),
            None => PyString::new(py, &f.dtype.typestr()).into_any(),
        };
        match f.shape[..] {
            [] => out.append((name, code))?,
            _ => out.append((name, code, PyTuple::new(py, &f.shape)?))?,
        }
    }
    Ok(out)
}

/// The dtype of PEP-3118 buffer items of `format` and `itemsize` bytes (`'d'`, `'<i'`, `'Zf'`).
/// The size comes from `itemsize`, since standard (`'<l'`, 4 bytes) and native sizes differ.
pub fn from_buffer_format(format: &str, itemsize: usize) -> Option<DType> {
    if let Some(d) = numers::structured::from_pep3118(format, itemsize) {
        return Some(d);
    }
    let code = format.trim_start_matches(['@', '=', '<', '>', '!']);
    let kind = match code {
        "?" => 'b',
        "b" | "h" | "i" | "l" | "q" | "n" => 'i',
        "B" | "H" | "I" | "L" | "Q" | "N" => 'u',
        "e" | "f" | "d" | "g" => 'f',
        "Zf" | "Zd" | "Zg" => 'c',
        _ => return None,
    };
    let order = match format.as_bytes().first() {
        Some(b'>' | b'!') => ">",
        Some(b'<') => "<",
        _ => "",
    };
    DType::parse(&format!("{order}{kind}{itemsize}")).ok()
}

/// The dtype of the elements of a ctypes object (or array of them) that are structures or unions,
/// whose buffer format says too little: a union exports plain bytes. `None` for other elements.
pub fn ctypes_record(obj: &Bound<'_, PyAny>) -> PyResult<Option<DType>> {
    let mut t = obj.get_type().into_any();
    while t.hasattr("_length_")? {
        t = t.getattr("_type_")?;
    }
    if !t.hasattr("_fields_")? {
        return Ok(None);
    }
    to_dtype(&ctypes_spec(&t)?).map(Some)
}

/// What `numers.dtype` takes for the ctypes type `t` (NumPy's `_dtype_from_ctypes_type`).
fn ctypes_spec<'py>(t: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let _deeper = Deeper::enter()?;
    let py = t.py();
    let mut base = t.clone();
    let mut shape: Vec<usize> = Vec::new();
    while base.hasattr("_length_")? {
        shape.push(base.getattr("_length_")?.extract()?);
        base = base.getattr("_type_")?;
    }
    if !shape.is_empty() {
        let shape = PyTuple::new(py, shape)?;
        return Ok((ctypes_spec(&base)?, shape).into_pyobject(py)?.into_any());
    }
    let size: usize = py
        .import("ctypes")?
        .call_method1("sizeof", (t,))?
        .extract()?;
    let Ok(fields) = t.getattr("_fields_") else {
        let format: String = PyMemoryView::from(&t.call0()?)?
            .getattr("format")?
            .extract()?;
        let d = from_buffer_format(&format, size).ok_or_else(|| {
            PyTypeError::new_err(format!("ctypes type of format '{format}' has no dtype"))
        })?;
        return Ok(Bound::new(py, PyDType::from(d))?.into_any());
    };
    let (names, formats, offsets) = (PyList::empty(py), PyList::empty(py), PyList::empty(py));
    for field in fields.try_iter()? {
        let field = field?.cast_into::<PyTuple>()?;
        if field.len() > 2 {
            return Err(PyTypeError::new_err(
                "ctypes bitfields have no dtype equivalent",
            ));
        }
        let name: String = field.get_item(0)?.extract()?;
        // Padding, as `as_ctypes_type` writes it.
        if name.is_empty() {
            continue;
        }
        offsets.append(t.getattr(name.as_str())?.getattr("offset")?)?;
        formats.append(ctypes_spec(&field.get_item(1)?)?)?;
        names.append(name)?;
    }
    let spec = PyDict::new(py);
    spec.set_item("names", names)?;
    spec.set_item("formats", formats)?;
    spec.set_item("offsets", offsets)?;
    spec.set_item("itemsize", size)?;
    Ok(spec.into_any())
}

/// `d` as its equality sees it: `m8[1000ps]` is `m8[ns]`.
fn step(d: DType) -> DType {
    match d {
        DType::Datetime(u) => DType::Datetime(u.canonical()),
        DType::Timedelta(u) => DType::Timedelta(u.canonical()),
        d => d,
    }
}

#[pymethods]
impl PyDType {
    /// `align` places the fields of a structured dtype as in C; `copy` changes nothing.
    #[new]
    #[pyo3(
        signature = (dtype, align=None, copy=None, metadata=Metadata(None)),
        text_signature = "(dtype, align=False, copy=False, **kwargs)"
    )]
    #[allow(unused_variables)]
    fn py_new<'py>(
        dtype: &Bound<'py, PyAny>,
        align: Option<&Bound<'py, PyAny>>,
        copy: Option<&Bound<'py, PyAny>>,
        metadata: Metadata<'py>,
    ) -> PyResult<Bound<'py, Self>> {
        let py = dtype.py();
        let align = align_of(align, copy)?;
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
        let (d, shape) = shaped_dtype(dtype, align)?;
        Bound::new(py, PyDType(d, metadata, shape))
    }

    /// `dtype[float64]` in annotations.
    #[classmethod]
    fn __class_getitem__<'py>(
        cls: &Bound<'py, PyType>,
        item: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyGenericAlias>> {
        if let Ok(t) = item.cast::<PyTuple>()
            && t.len() != 1
        {
            let which = if t.is_empty() { "few" } else { "many" };
            return Err(PyTypeError::new_err(format!(
                "Too {which} arguments for {}",
                cls.name()?
            )));
        }
        PyGenericAlias::new(cls.py(), cls.as_any(), item)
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
            Some(_) if !self.2.is_empty() => Err(subarray()),
            Some(numpy) => to_numpy(&numpy, self.0),
            None => Err(PyAttributeError::new_err("NumPy is not loaded")),
        }
    }

    #[getter]
    fn name(&self) -> String {
        match self.2[..] {
            [] => self.0.full_name(),
            _ => format!("void{}", 8 * self.itemsize()),
        }
    }

    #[getter]
    fn kind(&self) -> char {
        match self.2[..] {
            [] => self.0.kind_char(),
            _ => 'V',
        }
    }

    #[getter]
    fn char(&self) -> char {
        match self.2[..] {
            [] => self.0.char_code(),
            _ => 'V',
        }
    }

    #[getter]
    fn itemsize(&self) -> usize {
        self.0.size() * self.2.iter().product::<usize>()
    }

    #[getter]
    fn alignment(&self) -> usize {
        self.0.align()
    }

    #[getter]
    fn str(&self) -> String {
        match self.2[..] {
            [] => self.0.typestr(),
            _ => format!("|V{}", self.itemsize()),
        }
    }

    #[getter]
    fn descr<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        match self.2[..] {
            [] => descr(py, self.0),
            _ => PyList::new(py, [("", self.str())]),
        }
    }

    #[getter]
    fn byteorder(&self) -> &'static str {
        match self.str().as_bytes()[0] {
            b'|' => "|",
            _ if self.0.is_native() => "=",
            b'<' => "<",
            _ => ">",
        }
    }

    #[getter]
    fn num(&self) -> usize {
        match self.2[..] {
            [] => self.0.num(),
            _ => 20, // NumPy's `void`
        }
    }

    #[getter]
    fn isnative(&self) -> bool {
        self.0.is_native()
    }

    #[getter]
    fn isbuiltin(&self) -> i32 {
        let open = self.0.size() == 0 && (self.0.is_text() || self.0.is_opaque());
        i32::from((self.0.is_numeric() || open) && self.2.is_empty())
    }

    #[getter]
    fn isalignedstruct(&self) -> bool {
        self.0.fields().is_some_and(StructLayout::is_aligned)
    }

    #[getter]
    fn hasobject(&self) -> bool {
        self.0.is_vstring()
    }

    /// NumPy's documented bits: `NEEDS_INIT` (8), `USE_GETITEM` (16) and, for `align=True`, 128.
    #[getter]
    fn flags(&self) -> i32 {
        fn of(d: DType) -> i32 {
            match (d, d.fields()) {
                (DType::Str(_), _) => 8,
                (_, Some(l)) => {
                    let inner = l.fields().iter().fold(0, |all, f| all | of(f.dtype) & 8);
                    16 | inner | if l.is_aligned() { 128 } else { 0 }
                }
                _ => 0,
            }
        }
        if self.0.is_vstring() {
            return 107;
        }
        of(self.0.native())
    }

    /// The missing value of a `StringDType` that has one.
    #[getter]
    fn na_object(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        match self.0 {
            DType::VString(VString { na: Some(na), .. }) => Ok(crate::vstring::object(py, na)),
            _ => Err(PyAttributeError::new_err("na_object")),
        }
    }

    /// Whether a `StringDType` makes strings of other values.
    #[getter]
    fn coerce(&self) -> PyResult<bool> {
        match self.0 {
            DType::VString(spec) => Ok(spec.coerce),
            _ => Err(PyAttributeError::new_err("coerce")),
        }
    }

    #[getter]
    fn names<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyTuple>>> {
        let Some(layout) = self.layout() else {
            return Ok(None);
        };
        PyTuple::new(py, layout.fields().iter().map(|f| &f.name)).map(Some)
    }

    /// `{name: (dtype, offset)}`, with the title as a third item and a second key.
    #[getter]
    fn fields<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyMappingProxy>>> {
        let Some(layout) = self.layout().filter(|l| !l.fields().is_empty()) else {
            return Ok(None);
        };
        let out = PyDict::new(py);
        for f in layout.fields() {
            let d = field_dtype(py, f)?;
            match &f.title {
                None => out.set_item(&f.name, (d, f.offset))?,
                Some(t) => {
                    out.set_item(&f.name, (&d, f.offset, t))?;
                    out.set_item(t, (d, f.offset, t))?;
                }
            }
        }
        Ok(Some(PyMappingProxy::new(py, out.as_mapping())))
    }

    /// `(dtype, shape)` of a field with several elements.
    #[getter]
    fn subdtype<'py>(&self, py: Python<'py>) -> PyResult<Option<(Py<Self>, Bound<'py, PyTuple>)>> {
        match self.2[..] {
            [] => Ok(None),
            _ => Ok(Some((Py::new(py, Self::from(self.0))?, self.shape(py)?))),
        }
    }

    #[getter]
    fn base(slf: Bound<'_, Self>) -> PyResult<Bound<'_, Self>> {
        match slf.get().2[..] {
            [] => Ok(slf),
            _ => Bound::new(slf.py(), Self::from(slf.get().0)),
        }
    }

    #[getter]
    fn ndim(&self) -> usize {
        self.2.len()
    }

    #[getter]
    fn shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, &self.2)
    }

    /// This dtype in another byte order: `'S'`wapped (the default), `'<'`, `'>'`, `'='` native or
    /// `'|'` as it is.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.dtype.newbyteorder.html
    #[pyo3(signature = (new_order=None, /), text_signature = "($self, new_order='S', /)")]
    fn newbyteorder(&self, py: Python<'_>, new_order: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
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
        let d = self
            .0
            .newbyteorder(&order)
            .map_err(|e| crate::error::to_py(py, e, "newbyteorder"))?;
        let metadata = self.1.as_ref().map(|m| m.clone_ref(py));
        Ok(PyDType(d, metadata, self.2.clone()))
    }

    // True even without fields, unlike other empty containers.
    fn __len__(&self) -> usize {
        self.layout().map_or(0, |l| l.fields().len())
    }

    fn __bool__(&self) -> bool {
        true
    }

    /// The dtype of the field with this name, title or number, or the dtype of some of the fields.
    fn __getitem__(&self, py: Python<'_>, key: &Bound<'_, PyAny>) -> PyResult<Py<Self>> {
        let Some(layout) = self.layout() else {
            return Err(PyKeyError::new_err(format!(
                "There are no fields in dtype {}.",
                self.__str__()
            )));
        };
        let fields = layout.fields();
        let by_name = |name: &str| {
            layout
                .field(name)
                .ok_or_else(|| PyKeyError::new_err(format!("Field named '{name}' not found.")))
        };
        if let Ok(name) = key.extract::<String>() {
            return Ok(field_dtype(py, by_name(&name)?)?.unbind());
        }
        if let Ok(i) = key.extract::<isize>() {
            let at = if i < 0 { i + fields.len() as isize } else { i };
            let f = usize::try_from(at).ok().and_then(|at| fields.get(at));
            let f =
                f.ok_or_else(|| PyIndexError::new_err(format!("Field index {i} out of range.")))?;
            return Ok(field_dtype(py, f)?.unbind());
        }
        check_len(key)?;
        let bad = || {
            PyTypeError::new_err(
                "Field key must be an integer field offset, single field name, or list of field names.",
            )
        };
        if !key.is_instance_of::<PyList>() {
            return Err(bad());
        }
        let names = key.extract::<Vec<String>>().map_err(|_| bad())?;
        let some = names
            .iter()
            .map(|n| {
                // A list takes names only, no titles, as in NumPy.
                by_name(n).and_then(|f| match f.name == *n {
                    true => Ok(f.clone()),
                    false => Err(PyKeyError::new_err(n.clone())),
                })
            })
            .collect::<PyResult<_>>()?;
        let d = StructLayout::placed(some, Some(layout.size()), layout.is_aligned())
            .map_err(|e| crate::error::to_py(py, e, "dtype"))?;
        Py::new(py, Self::from(d))
    }

    /// `dtype * n`: a subarray dtype, or a flexible dtype of length `n`.
    fn __mul__(slf: Bound<'_, Self>, n: isize) -> PyResult<Bound<'_, Self>> {
        if n < 0 {
            return Err(PyValueError::new_err(format!(
                "Array length must be >= 0, not {n}"
            )));
        }
        let py = slf.py();
        let (d, shape) = from_pair(slf.as_any(), PyInt::new(py, n).as_any(), false)?;
        Bound::new(py, PyDType(d, None, shape))
    }

    fn __rmul__(slf: Bound<'_, Self>, n: isize) -> PyResult<Bound<'_, Self>> {
        Self::__mul__(slf, n)
    }

    /// The scalar type: `numers.float64` for `dtype('float64')`.
    #[getter]
    fn r#type<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        match self.2[..] {
            [] => crate::scalar::class_of(py, self.0),
            _ => crate::scalar::class_of(py, DType::Opaque { size: 0, align: 1 }),
        }
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        !other.is_none()
            && shaped_dtype(other, false)
                .is_ok_and(|(d, shape)| step(d) == step(self.0) && shape == self.2)
    }

    fn __ne__(&self, other: &Bound<'_, PyAny>) -> bool {
        !self.__eq__(other)
    }

    fn __hash__(&self) -> u64 {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        (step(self.0), &self.2).hash(&mut h);
        h.finish()
    }

    fn __repr__(&self) -> String {
        if self.0.is_vstring() {
            return self.0.repr_text();
        }
        match self.2[..] {
            [] => format!("dtype({})", self.0.repr_text()),
            _ => format!("dtype({})", self.__str__()),
        }
    }

    fn __str__(&self) -> String {
        match self.2[..] {
            [] => self.0.to_string(),
            [n] => format!("({}, ({n},))", self.0.field_text()),
            _ => {
                let dims: Vec<String> = self.2.iter().map(ToString::to_string).collect();
                format!("({}, ({}))", self.0.field_text(), dims.join(", "))
            }
        }
    }

    fn __reduce__<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyTuple>)> {
        if let DType::VString(spec) = self.0 {
            let make = py
                .import("numers.dtypes")?
                .getattr("_restore_string_dtype")?;
            let na = spec.na.map(|na| (crate::vstring::object(py, na),));
            return Ok((make, (spec.coerce, na).into_pyobject(py)?));
        }
        let s = match self.0.fields() {
            None => PyString::new(py, &self.0.typestr()).into_any(),
            Some(layout) => {
                let nested = |d| Ok(Bound::new(py, Self::from(d))?.into_any());
                spec(py, layout, &nested)?.into_any()
            }
        };
        let s = match self.2.is_empty() {
            true => s,
            false => (s, self.shape(py)?).into_pyobject(py)?.into_any(),
        };
        let args = match &self.1 {
            Some(m) => (s, false, false, m).into_pyobject(py)?,
            None => (s,).into_pyobject(py)?,
        };
        Ok((py.get_type::<PyDType>().into_any(), args))
    }
}

impl PyDType {
    /// Whether this object can stand for `out`, the result of a promotion.
    pub fn is_promotion(&self, out: DType) -> bool {
        let flexible = out.is_text() || out.is_opaque();
        self.0 == out && self.2.is_empty() && (self.1.is_none() || flexible)
    }

    /// The dtype of a field or subarray of several elements of `dtype`.
    pub fn is_subarray(&self) -> bool {
        !self.2.is_empty()
    }

    pub fn shaped(dtype: DType, shape: Vec<usize>) -> Self {
        PyDType(dtype, None, shape)
    }

    /// The fields, unless this is the dtype of a field with several elements.
    fn layout(&self) -> Option<&'static StructLayout> {
        self.0.fields().filter(|_| self.2.is_empty())
    }
}

fn field_dtype<'py>(py: Python<'py>, f: &Field) -> PyResult<Bound<'py, PyDType>> {
    Bound::new(py, PyDType(f.dtype, None, f.shape.clone()))
}
