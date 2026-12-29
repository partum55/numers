//! Python objects to arrays and back: `asarray` (zero-copy for buffers and
//! `__array_interface__`), nested sequences with NumPy's dtype discovery, `tolist`, index keys and
//! the creation functions.
#![forbid(unsafe_code)]

use pyo3::conversion::FromPyObjectOwned;
use pyo3::exceptions::{
    PyIndexError, PyMemoryError, PyOverflowError, PyRuntimeError, PyTypeError, PyValueError,
    PyZeroDivisionError,
};
use pyo3::prelude::*;
use pyo3::types::{
    PyBool, PyBytes, PyComplex, PyDict, PyEllipsis, PyFloat, PyInt, PyList, PySequence, PySlice,
    PyString, PyTuple, PyType,
};

use numers::index::IndexItem;
use numers::{
    Array, CopyOrder, DType, Element, Field, INTP, MAX_NDIM, Order, Scalar, StructLayout, TimeUnit,
};

use crate::array::PyArray;
use crate::dtype::{array_dtype, shaped_dtype, to_dtype};
use crate::error::{check_imaginary, guard, guard_casts, guard_sized, unsupported};
use crate::ffi::shared_mut;
use crate::scalar::{
    assigned_scalar, builtin, coerce, element_builtin, element_of, infer, is_number, is_scalar,
};

/// `obj` as an array to compute with: [`to_array_kept`], with elements in the other byte order
/// converted to native (a copy, which nothing owns).
pub fn to_array(
    obj: &Bound<'_, PyAny>,
    dtype: Option<DType>,
) -> PyResult<(Array, Option<Py<PyAny>>)> {
    let (a, base) = to_array_kept(obj, dtype)?;
    let base = base.filter(|_| a.dtype().is_native());
    Ok((native(obj.py(), a)?, base))
}

/// `a` in native byte order: itself, at no cost, if it is.
pub fn native(py: Python<'_>, a: Array) -> PyResult<Array> {
    if a.dtype().is_native() {
        return Ok(a);
    }
    guard(py, "array", || a.to_native())
}

/// `obj` as an array, without copying buffers and `__array_interface__` data; the second item is
/// the object that owns the memory, if it is not the new array. `dtype` is only used for Python
/// numbers and sequences, which are made in its native byte order; other inputs keep their dtype.
pub fn to_array_kept(
    obj: &Bound<'_, PyAny>,
    dtype: Option<DType>,
) -> PyResult<(Array, Option<Py<PyAny>>)> {
    to_array_asked(obj, dtype, None)
}

/// NumPy's error where `copy=False` cannot be had.
pub const NO_COPY: &str = "Unable to avoid copy while creating an array as requested.\nIf using \
    `np.array(obj, copy=False)` replace it with `np.asarray(obj)` to allow a copy when needed (no \
    behavior change in NumPy 1.x).\nFor more details, see https://numpy.org/devdocs/\
    numpy_2_0_migration_guide.html#adapting-to-changes-in-the-copy-keyword.";

/// What the `__array__` of an object gives; it is told of `copy=`, if there is one. A method from
/// before NumPy 2 does not take that: then the copy (and not the array it gave) comes back.
fn array_method(
    obj: &Bound<'_, PyAny>,
    method: &Bound<'_, PyAny>,
    copy: Option<bool>,
) -> PyResult<(Array, Option<Py<PyAny>>)> {
    let py = obj.py();
    let mut old = false;
    let made = match copy {
        None => method.call0()?,
        Some(copy) => {
            let kw = PyDict::new(py);
            kw.set_item("copy", copy)?;
            match method.call((), Some(&kw)) {
                Err(e)
                    if e.is_instance_of::<PyTypeError>(py)
                        && e.to_string().contains("unexpected keyword argument 'copy'") =>
                {
                    old = true;
                    crate::error::deprecated(
                        py,
                        "__array__ implementation doesn't accept a copy keyword, so passing \
                         copy=False failed. __array__ must implement 'dtype' and 'copy' keyword \
                         arguments. To learn more, see the migration guide \
                         https://numpy.org/devdocs/numpy_2_0_migration_guide.html\
                         #adapting-to-changes-in-the-copy-keyword",
                    )?;
                    if !copy {
                        return Err(PyValueError::new_err(NO_COPY));
                    }
                    method.call0()?
                }
                r => r?,
            }
        }
    };
    // A class of NumPy's arrays may have an `__array__` that gives the array itself.
    let own = made
        .cast::<PyArray>()
        .ok()
        .map(|a| a.borrow().inner.clone());
    let a = own
        .map_or_else(|| foreign(&made), |a| Ok(Some(a)))?
        .ok_or_else(|| PyValueError::new_err("object __array__ method not producing an array"))?;
    if old {
        let a = guard(py, "array", || a.try_copy_with(CopyOrder::K))?;
        return Ok((a, None));
    }
    Ok((a, Some(made.unbind())))
}

/// [`to_array_kept`] for a call with `copy=`, which only an `__array__` method needs to know: what
/// that gives is not copied again.
fn to_array_asked(
    obj: &Bound<'_, PyAny>,
    dtype: Option<DType>,
    copy: Option<bool>,
) -> PyResult<(Array, Option<Py<PyAny>>)> {
    let py = obj.py();
    let dtype = dtype.map(DType::native);
    if let Ok(a) = obj.cast::<PyArray>() {
        return Ok((a.borrow().inner.clone(), Some(obj.clone().unbind())));
    }
    if let Some(DType::VString(spec)) = dtype
        && crate::vstring::is_leaf(obj)?
    {
        let value = crate::vstring::value(obj, spec)?;
        return Ok((crate::vstring::array(py, &[value], spec, &[])?, None));
    }
    if let Some(a) = plain_numbers(obj, dtype)? {
        return Ok((a, None));
    }
    // `array(scalar, dtype)` of a numers scalar casts it, as `astype` does.
    if let Some(d) = dtype.filter(|d| d.is_numeric() || d.is_time())
        && is_scalar(obj)?
        && let Some(s) = infer(obj)?
        && (d.is_numeric() || s.dtype().is_numeric())
    {
        check_imaginary(py, s.dtype(), d)?;
        let a = guard_casts(py, "astype", 1, || Array::from_scalar(s)?.astype(d))?;
        return Ok((a, None));
    }
    if let Some(d) = dtype.filter(|d| !d.is_numeric())
        && is_leaf(obj, Some(d))?
    {
        let d = resolve(d, std::slice::from_ref(obj))?;
        let mut bytes = Vec::with_capacity(d.size());
        write_value(obj, d, &mut bytes)?;
        return Ok((
            guard(py, "array", || Array::from_bytes(d, &[], &bytes))?,
            None,
        ));
    }
    // A numers scalar goes into raw bytes as it is laid out.
    if let Some(d) = dtype.filter(|d| is_raw(*d) && d.size() > 0)
        && is_scalar(obj)?
    {
        let mut bytes = Vec::new();
        write_value(obj, d, &mut bytes)?;
        let a = guard(py, "array", || Array::from_bytes(d, &[], &bytes))?;
        return Ok((a, None));
    }
    let number = match dtype {
        Some(d) if is_number(obj)? => Some(coerce(obj, d)?),
        Some(_) => None,
        None => infer(obj)?,
    };
    if let Some(s) = number {
        let a = Array::from_scalar(s).map_err(|e| numers_err(py, e))?;
        return Ok((a, None));
    }
    if let Some(e) = element_of(obj)? {
        let a = match (dtype, e) {
            // A number from text, as Python reads it.
            (Some(d), Element::Str(_) | Element::Bytes(_)) => {
                let s = coerce(obj, d)?;
                guard(py, "array", || Array::from_scalar(s))?
            }
            (_, Element::Record(r)) => return Ok((r, Some(obj.clone().unbind()))),
            (Some(d), e @ Element::Float128(_)) => {
                guard(py, "array", || e.to_array(DType::F128)?.astype(d))?
            }
            (None, e) => guard(py, "array", || e.to_array(e.dtype()))?,
            (Some(_), Element::Scalar(_) | Element::Missing(_)) => {
                unreachable!("infer takes every Scalar, and no Python value is missing")
            }
        };
        return Ok((a, None));
    }
    if let Ok(it) = obj.cast::<crate::flat::FlatIter>() {
        return it.borrow().ravel(py);
    }
    // A NumPy array of variable-width strings, which has no buffer to share.
    if let Some(of) = obj.getattr_opt("dtype")?
        && let Some(kind) = of.getattr_opt("kind")?
        && kind.extract::<String>().is_ok_and(|k| k == "T")
    {
        let of = to_dtype(&of)?;
        return to_array_kept(&obj.call_method0("tolist")?, Some(of));
    }
    if let Some(a) = foreign(obj)? {
        return Ok((a, Some(obj.clone().unbind())));
    }
    // What `__array__` raises is the caller's to see; a class only has it for its instances.
    if !obj.is_instance_of::<PyType>()
        && let Some(method) = obj.getattr_opt("__array__")?
    {
        return array_method(obj, &method, copy);
    }
    // A sequence, as NumPy sees one: registered as such, or with `__len__` and `__getitem__`.
    let kind = obj.get_type();
    if !obj.is_instance_of::<PyDict>()
        && (obj.cast::<PySequence>().is_ok()
            || kind.hasattr("__len__")? && kind.hasattr("__getitem__")?)
    {
        // Without a length its items would be read for ever.
        if obj.len().is_err() {
            return Err(PyValueError::new_err(
                "setting an array element with a sequence.",
            ));
        }
        return Ok((from_sequence(obj, dtype, MAX_NDIM)?, None));
    }
    Err(PyTypeError::new_err(format!(
        "unsupported dtype: object (cannot make an array of {})",
        crate::error::repr(&obj.get_type().into_any())
    )))
}

/// The kind of Python number an array from lists holds so far: NumPy's `bool < int64 < float64`.
#[derive(Clone, Copy, PartialEq, PartialOrd)]
enum Plain {
    Bool,
    Int,
    Float,
}

/// Nested lists and tuples of Python `float`, `int` (within int64) and `bool` objects only, of
/// one shape, read straight into an array as NumPy reads them, when `dtype` is none or the dtype
/// they make (or float64). None for anything else, which the general path takes, errors included.
fn plain_numbers(obj: &Bound<'_, PyAny>, dtype: Option<DType>) -> PyResult<Option<Array>> {
    let nested = |o: &Bound<'_, PyAny>| {
        o.is_exact_instance_of::<PyList>() || o.is_exact_instance_of::<PyTuple>()
    };
    if !nested(obj) || dtype.is_some_and(|d| !matches!(d, DType::F64 | DType::I64 | DType::Bool)) {
        return Ok(None);
    }
    // The shape along the first items.
    let mut shape = Vec::new();
    let mut at = obj.clone();
    while nested(&at) {
        let n = at.len()?;
        if n == 0 || shape.len() == MAX_NDIM {
            return Ok(None);
        }
        shape.push(n);
        at = at.get_item(0)?;
    }
    let mut kind = Plain::Bool;
    // Bits of f64 or i64 by `kind`, or 0 and 1.
    let n = fits_elements(obj.py(), &shape)?;
    let mut bits: Vec<u64> = Vec::with_capacity(n);
    if !gather(obj, &shape, &mut kind, &mut bits)? {
        return Ok(None);
    }
    let made = match kind {
        Plain::Bool => DType::Bool,
        Plain::Int => DType::I64,
        Plain::Float => DType::F64,
    };
    let want = dtype.unwrap_or(made);
    let err = |e| numers_err(obj.py(), e);
    let a = match (want, kind) {
        (DType::F64, Plain::Float) => {
            Array::from_vec(bits.into_iter().map(f64::from_bits).collect(), &shape)
        }
        (DType::F64, _) => {
            Array::from_vec(bits.into_iter().map(|b| b as i64 as f64).collect(), &shape)
        }
        (DType::I64, Plain::Int | Plain::Bool) => {
            Array::from_vec(bits.into_iter().map(|b| b as i64).collect(), &shape)
        }
        (DType::Bool, Plain::Bool) => Array::from_vec(
            bits.into_iter().map(|b| numers::RawBool(b as u8)).collect(),
            &shape,
        ),
        _ => return Ok(None),
    };
    a.map(Some).map_err(err)
}

/// Appends the numbers in `obj`, whose shape must be `shape`, to `bits`; false at anything else.
fn gather(
    obj: &Bound<'_, PyAny>,
    shape: &[usize],
    kind: &mut Plain,
    bits: &mut Vec<u64>,
) -> PyResult<bool> {
    let Some((&n, inner)) = shape.split_first() else {
        let (k, b) = if obj.is_exact_instance_of::<PyFloat>() {
            (Plain::Float, obj.cast::<PyFloat>()?.value().to_bits())
        } else if obj.is_exact_instance_of::<PyBool>() {
            (Plain::Bool, u64::from(obj.is_truthy()?))
        } else if obj.is_exact_instance_of::<PyInt>() {
            match obj.extract::<i64>() {
                Ok(v) => (Plain::Int, v as u64),
                Err(_) => return Ok(false),
            }
        } else {
            return Ok(false);
        };
        if k > *kind {
            // Widen what came before: bools and ints to ints, then to floats.
            if k == Plain::Float {
                for b in bits.iter_mut() {
                    *b = (*b as i64 as f64).to_bits();
                }
            }
            *kind = k;
        }
        bits.push(match (*kind, k) {
            (Plain::Float, Plain::Bool | Plain::Int) => (b as i64 as f64).to_bits(),
            _ => b,
        });
        return Ok(true);
    };
    macro_rules! each {
        ($seq:expr) => {{
            if $seq.len() != n {
                return Ok(false);
            }
            for item in $seq.iter() {
                if !gather(&item, inner, kind, bits)? {
                    return Ok(false);
                }
            }
        }};
    }
    if let Ok(l) = obj.cast_exact::<PyList>() {
        each!(l)
    } else if let Ok(t) = obj.cast_exact::<PyTuple>() {
        each!(t)
    } else {
        return Ok(false);
    }
    Ok(true)
}

/// Whether `obj` is one element of an array of `dtype` and not a sequence of them: a number, `str`,
/// `bytes` or record, a tuple for a structured dtype, a `datetime` object or `None` for a time.
fn is_leaf(obj: &Bound<'_, PyAny>, dtype: Option<DType>) -> PyResult<bool> {
    let special = match dtype {
        Some(DType::VString(_)) => return crate::vstring::is_leaf(obj),
        Some(DType::Struct(_)) => obj.is_instance_of::<PyTuple>(),
        Some(d) if d.is_time() => obj.is_none() || is_time_object(obj)?,
        // An int of any size.
        Some(DType::F128) => {
            obj.is_instance_of::<PyInt>() && !obj.is_instance_of::<pyo3::types::PyBool>()
        }
        _ => false,
    };
    Ok(special || element_of(obj)?.is_some())
}

/// Whether `obj` is a `datetime.datetime`, `date` or `timedelta`.
fn is_time_object(obj: &Bound<'_, PyAny>) -> PyResult<bool> {
    let module = obj.py().import("datetime")?;
    Ok(obj.is_instance(&module.getattr("date")?)?
        || obj.is_instance(&module.getattr("timedelta")?)?)
}

/// A `datetime.datetime`, `date` or `timedelta` as a value with NumPy's unit for it.
fn time_object(obj: &Bound<'_, PyAny>, warn: bool) -> PyResult<Option<Element>> {
    let py = obj.py();
    let module = py.import("datetime")?;
    let is = |name: &str| obj.is_instance(&module.getattr(name)?);
    let unit = |u: &str| TimeUnit::parse(u).map_err(|e| numers_err(py, e));
    let micro = unit("us")?;
    if is("timedelta")? {
        let part = |name: &str| obj.getattr(name)?.extract::<i64>();
        let (days, seconds, us) = (part("days")?, part("seconds")?, part("microseconds")?);
        let total = (i128::from(days) * 86_400 + i128::from(seconds)) * 1_000_000 + i128::from(us);
        let v = i64::try_from(total)
            .map_err(|_| PyOverflowError::new_err("timedelta is too large for numers"))?;
        return Ok(Some(Element::Scalar(Scalar::Timedelta(v, micro))));
    }
    let mut obj = obj.clone();
    let unit = if is("datetime")? {
        let zone = obj.getattr("tzinfo")?;
        if !zone.is_none() {
            let offset = zone.call_method1("utcoffset", (&obj,))?;
            let far = !offset.is_none()
                && offset
                    .call_method0("total_seconds")?
                    .extract::<f64>()?
                    .abs()
                    > f64::from(i32::MAX);
            if warn || far {
                let msg = c"no explicit representation of timezones available for np.datetime64";
                PyErr::warn(
                    py,
                    &py.get_type::<pyo3::exceptions::PyUserWarning>(),
                    msg,
                    1,
                )?;
            }
            if far {
                return Err(PyValueError::new_err("timezone offset is out of range"));
            }
            // The time in UTC.
            let kwargs = PyDict::new(py);
            kwargs.set_item("tzinfo", py.None())?;
            obj = obj.call_method("replace", (), Some(&kwargs))?;
            if !offset.is_none() {
                obj = obj.sub(offset)?;
            }
        }
        micro
    } else if is("date")? {
        unit("D")?
    } else {
        return Ok(None);
    };
    let text: String = obj.call_method0("isoformat")?.extract()?;
    let (v, unit) =
        numers::datetime::parse_iso(&text, Some(unit)).map_err(|e| numers_err(py, e))?;
    Ok(Some(Element::Scalar(Scalar::Datetime(v, unit))))
}

/// Appends the bytes of one element of `dtype` with the value `obj`, by NumPy's rules for
/// `a[i] = obj`.
pub fn write_value(obj: &Bound<'_, PyAny>, dtype: DType, out: &mut Vec<u8>) -> PyResult<()> {
    let py = obj.py();
    let err = |e| numers_err(py, e);
    if let numers::DType::Swapped(_) = dtype {
        let at = out.len();
        write_value(obj, dtype.native(), out)?;
        numers::byteorder::swap_bytes(dtype, &mut out[at..]);
        return Ok(());
    }
    if let Some(layout) = dtype.fields() {
        if let Some(Element::Record(r)) = element_of(obj)? {
            return Element::Record(r).write(dtype, out).map_err(err);
        }
        let tuple = obj.cast::<PyTuple>().ok();
        let fields = layout.fields();
        if let Some(t) = tuple
            && t.len() != fields.len()
        {
            return Err(PyValueError::new_err(format!(
                "could not assign tuple of length {} to structure with {} fields.",
                t.len(),
                fields.len()
            )));
        }
        let mut parts = Vec::with_capacity(fields.len());
        for (i, f) in fields.iter().enumerate() {
            // Anything but a tuple is the value of every field.
            let item = match tuple {
                Some(t) => t.get_item(i)?,
                None => obj.clone(),
            };
            let mut part = Vec::with_capacity(f.size());
            write_subarray(&item, f.dtype, &f.shape, &mut part)?;
            parts.push(part);
        }
        return numers::structured::write_record(layout, &parts, out).map_err(err);
    }
    if dtype.is_numeric() {
        let s = assigned_scalar(obj, dtype)?;
        return Element::Scalar(s).write(dtype, out).map_err(err);
    }
    if is_raw(dtype) && is_scalar(obj)? {
        let a = to_array(obj, None)?.0;
        return Element::Bytes(a.element_bytes().concat())
            .write(dtype, out)
            .map_err(err);
    }
    if dtype == DType::F128
        && obj.is_instance_of::<PyInt>()
        && !obj.is_instance_of::<pyo3::types::PyBool>()
    {
        // Of any size, every digit read.
        let digits = obj.str()?.to_string_lossy().into_owned();
        return Element::Str(digits).write(dtype, out).map_err(err);
    }
    let e = match element_of(obj)? {
        Some(e @ Element::Float128(_)) if dtype.is_time() => guard(py, "array", || {
            e.to_array(DType::F128)?.astype(dtype)?.element(&[])
        })?,
        Some(e) => e,
        None if dtype.is_time() && obj.is_none() => Element::Str("NaT".into()),
        None => {
            let time = if dtype.is_time() {
                time_object(obj, true)?
            } else {
                None
            };
            match time {
                Some(e) => e,
                None => {
                    // A 0-d array, or an array of one element.
                    let a = to_array(obj, None)?.0;
                    if a.len() != 1 {
                        return Err(PyValueError::new_err(
                            "setting an array element with a sequence.",
                        ));
                    }
                    let a = guard(py, "setitem", || {
                        a.reshape(&[1])
                            .ok_or(numers::Error::InvalidValue)?
                            .element(&[0])
                    })?;
                    return a.write(dtype, out).map_err(err);
                }
            }
        }
    };
    e.write(dtype, out).map_err(err)
}

/// Raw bytes without fields (`V8`).
fn is_raw(d: DType) -> bool {
    d.kind_char() == 'V' && d.fields().is_none()
}

/// Appends the bytes of a subarray of `shape` with the value `obj`: one element in every place,
/// or a sequence broadcast over them.
fn write_subarray(
    obj: &Bound<'_, PyAny>,
    dtype: DType,
    shape: &[usize],
    out: &mut Vec<u8>,
) -> PyResult<()> {
    if shape.is_empty() || is_leaf(obj, Some(dtype))? {
        let mut one = Vec::with_capacity(dtype.size());
        write_value(obj, dtype, &mut one)?;
        out.extend(one.repeat(shape.iter().product()));
    } else {
        let a = to_array(obj, Some(dtype))?.0;
        let a = guard(obj.py(), "setitem", || a.astype(dtype)?.broadcast_to(shape))?;
        out.extend(a.element_bytes().concat());
    }
    Ok(())
}

/// A new array for the subarray dtype `(dtype, sub)`: each element of `obj`, where a tuple is one
/// element, fills a subarray, whose axes come last.
fn subarrays(obj: &Bound<'_, PyAny>, dtype: DType, sub: &[usize], ndmax: usize) -> PyResult<Array> {
    let py = obj.py();
    let err = |e| numers_err(py, e);
    if !(obj.is_instance_of::<PyList>() || obj.is_instance_of::<PyTuple>()) {
        let a = to_array(obj, None)?.0;
        check_imaginary(py, a.dtype(), dtype)?;
        return guard_casts(py, "array", a.len(), || {
            numers::structured::into_subarray(&a, dtype, sub)
        });
    }
    // Read as records are, so that a tuple is an element and not a dimension.
    let element = Field {
        shape: sub.to_vec(),
        ..Field::new("", dtype)
    };
    let record = StructLayout::packed(vec![element], false).map_err(err)?;
    let (mut shape, mut leaf_depth, mut leaves) = (Vec::new(), None, Vec::new());
    discover(
        obj,
        Some(record),
        0,
        ndmax,
        &mut shape,
        &mut leaf_depth,
        &mut leaves,
    )?;
    let count = sub.iter().product();
    let mut bytes = Vec::new();
    for leaf in &leaves {
        let element = match leaf {
            Leaf::Obj(o) => {
                write_subarray(o, dtype, sub, &mut bytes)?;
                continue;
            }
            Leaf::Elem(s) => Element::Scalar(*s),
            Leaf::Item(e) => e.clone(),
        };
        let mut one = Vec::with_capacity(dtype.size());
        element.write(dtype, &mut one).map_err(err)?;
        bytes.extend(one.repeat(count));
    }
    shape.extend_from_slice(sub);
    if bytes.is_empty() {
        return guard(py, "array", || Array::zeros(dtype, &shape, Order::C));
    }
    guard(py, "array", || Array::from_bytes(dtype, &shape, &bytes))
}

/// `dtype` with the width or unit that NumPy finds in `leaves`, where it has none itself.
pub fn resolve(dtype: DType, leaves: &[Bound<'_, PyAny>]) -> PyResult<DType> {
    let Some(first) = leaves.first() else {
        return Ok(dtype);
    };
    let err = |e| numers_err(first.py(), e);
    let mut width = 0usize;
    match dtype {
        DType::Str(0) | DType::Bytes(0) => {
            for leaf in leaves {
                let n = match element_of(leaf)? {
                    Some(Element::Str(s)) => s.chars().count(),
                    Some(Element::Bytes(b)) => b.len(),
                    Some(Element::Scalar(s)) if strong(leaf)? => {
                        let d = s.dtype();
                        let n = numers::strings::width(d).ok_or_else(|| {
                            err(numers::Error::NotYet {
                                op: "strings without a width",
                                dtype: d,
                            })
                        })?;
                        n as usize
                    }
                    Some(Element::Scalar(s)) => numers::strings::scalar_text(s).len(),
                    Some(Element::Float128(_)) => 48,
                    Some(Element::Record(_) | Element::Missing(_)) | None => {
                        return Err(unsupported(format!(
                            "object ({})",
                            crate::error::repr(leaf)
                        )));
                    }
                };
                width = width.max(n);
            }
            let n = u32::try_from(width.max(1))
                .map_err(|_| PyValueError::new_err("string is too long"))?;
            Ok(match dtype {
                DType::Str(_) => DType::Str(n),
                _ => DType::Bytes(n),
            })
        }
        DType::Opaque { size: 0, .. } => {
            let mut found = None;
            for leaf in leaves {
                let n = match element_of(leaf)? {
                    Some(Element::Bytes(b)) => b.len(),
                    Some(Element::Record(r)) => r.itemsize(),
                    _ => continue, // refused when it is written
                };
                if found.replace(n).is_some_and(|m| m != n) {
                    return Err(err(numers::Error::Promotion(
                        "Invalid type promotion with void datatypes of different lengths. Use the \
                         `bytes_` datatype instead to pad the shorter value with trailing zero \
                         bytes."
                            .into(),
                    )));
                }
            }
            DType::opaque(found.unwrap_or(0), 1).map_err(err)
        }
        DType::Datetime(unit) | DType::Timedelta(unit) if unit.is_generic() => {
            let mut found = dtype;
            for leaf in leaves {
                let e = match element_of(leaf)? {
                    Some(e) => Some(e),
                    None if leaf.is_none() => None,
                    None => time_object(leaf, false)?, // the warning comes with the value
                };
                let text = match &e {
                    Some(Element::Str(s)) => s.clone(),
                    Some(Element::Bytes(b)) => String::from_utf8_lossy(b).into_owned(),
                    _ => String::new(),
                };
                let d = match e {
                    Some(Element::Scalar(s @ (Scalar::Datetime(..) | Scalar::Timedelta(..)))) => {
                        s.dtype()
                    }
                    Some(Element::Str(_) | Element::Bytes(_))
                        if matches!(dtype, DType::Datetime(_)) =>
                    {
                        DType::Datetime(numers::datetime::parse_iso(&text, None).map_err(err)?.1)
                    }
                    _ => continue,
                };
                found = numers::promote_types(found, d).map_err(err)?;
            }
            Ok(found)
        }
        d => Ok(d),
    }
}

/// Whether a number keeps its dtype when it becomes text: numers and NumPy scalars do, and so get
/// the width that any value of their dtype needs.
fn strong(obj: &Bound<'_, PyAny>) -> PyResult<bool> {
    Ok(is_scalar(obj)? || obj.hasattr("dtype")?)
}

/// A zero-copy array on the PEP 3118 buffer or the `__array_interface__` of `obj`.
pub fn foreign(obj: &Bound<'_, PyAny>) -> PyResult<Option<Array>> {
    // NumPy's dtypes without a buffer format, and records, whose format loses things.
    let dtype = obj.getattr("dtype");
    // A dtype another library registered in NumPy's C code (`rational`) is not just its bytes.
    let registered = dtype
        .as_ref()
        .ok()
        .and_then(|d| d.getattr("isbuiltin").ok());
    if registered.is_some_and(|n| n.extract::<u8>().is_ok_and(|n| n == 2)) {
        return Err(unsupported("user-defined dtypes"));
    }
    let kind = dtype.and_then(|d| d.getattr("kind"));
    if kind.is_ok_and(|k| k.extract::<char>().is_ok_and(|k| "MmV".contains(k))) {
        if obj.hasattr("ctypes")? {
            return crate::ffi::from_interface(obj);
        }
        // A NumPy scalar's interface points at memory that is gone by now.
        let made = obj.call_method0("__array__")?;
        return crate::ffi::from_interface(&made);
    }
    if let Some(a) = crate::ffi::from_buffer(obj)? {
        return Ok(Some(a));
    }
    crate::ffi::from_interface(obj)
}

enum Leaf<'py> {
    Obj(Bound<'py, PyAny>),
    Elem(Scalar),
    /// An element of an array inside the sequence that is no number.
    Item(Element),
}

fn ragged(shape: &[usize], depth: usize) -> PyErr {
    let dims: Vec<String> = shape[..depth].iter().map(ToString::to_string).collect();
    let comma = if depth == 1 { "," } else { "" };
    PyValueError::new_err(format!(
        "setting an array element with a sequence. The requested array has an inhomogeneous \
         shape after {depth} dimensions. The detected shape was ({}{comma}) + inhomogeneous part.",
        dims.join(", ")
    ))
}

/// Walks nested lists and tuples: the shape, and the leaves in C order. `want` is the dtype asked
/// for, if any.
#[allow(clippy::too_many_arguments)]
fn discover<'py>(
    obj: &Bound<'py, PyAny>,
    want: Option<DType>,
    depth: usize,
    ndmax: usize,
    shape: &mut Vec<usize>,
    leaf_depth: &mut Option<usize>,
    leaves: &mut Vec<Leaf<'py>>,
) -> PyResult<()> {
    let too_deep = || {
        PyValueError::new_err(format!(
            "setting an array element with a sequence. The requested array would exceed the \
             maximum number of dimension of {ndmax}."
        ))
    };
    let record = want.is_some_and(|d| d.fields().is_some()) && obj.is_instance_of::<PyTuple>();
    if obj.is_instance_of::<PyList>() || obj.is_instance_of::<PyTuple>() && !record {
        let seq = obj.cast::<PySequence>()?;
        let n = seq.len()?;
        if depth == ndmax {
            return Err(too_deep());
        }
        if depth == MAX_NDIM {
            return Err(numers_err(obj.py(), numers::Error::TooManyDims(depth + 1)));
        }
        if leaf_depth.is_some_and(|d| d <= depth) {
            return Err(ragged(shape, depth));
        }
        if depth == shape.len() {
            shape.push(n);
            fits_elements(obj.py(), shape)?;
        } else if shape[depth] != n {
            return Err(ragged(shape, depth));
        }
        if n == 0 {
            check_leaf(depth + 1, &[], shape, leaf_depth)?;
        }
        for item in seq.try_iter()? {
            discover(&item?, want, depth + 1, ndmax, shape, leaf_depth, leaves)?;
            // An item may change the list it is in while it is read.
            if seq.len()? != n {
                return Err(PyRuntimeError::new_err(
                    "a sequence changed its length while an array was made from it",
                ));
            }
        }
        return Ok(());
    }
    if record || is_leaf(obj, want)? {
        check_leaf(depth, &[], shape, leaf_depth)?;
        leaves.push(Leaf::Obj(obj.clone()));
        return Ok(());
    }
    if let Some(x) = masked_element(obj, want)? {
        check_leaf(depth, &[], shape, leaf_depth)?;
        leaves.push(Leaf::Obj(x));
        return Ok(());
    }
    let a = to_array(obj, None)?.0;
    if depth + a.ndim() > ndmax {
        return Err(too_deep());
    }
    check_leaf(depth, a.shape(), shape, leaf_depth)?;
    // Room for its elements first: a view may have more of them than there is memory for.
    leaves
        .try_reserve(a.len())
        .map_err(|_| PyMemoryError::new_err(format!("Unable to allocate {} elements", a.len())))?;
    if !a.dtype().is_numeric() {
        let flat = guard(obj.py(), "array", || a.ravel(Order::C))?;
        for i in 0..flat.len() {
            leaves.push(Leaf::Item(guard(obj.py(), "array", || flat.element(&[i]))?));
        }
        return Ok(());
    }
    a.for_each_scalar(|_, s| leaves.push(Leaf::Elem(s)))
        .map_err(|e| numers_err(obj.py(), e))
}

/// `numers.ma.masked` as an element of an array of `dtype`: NaN, or an error for integers.
fn masked_element<'py>(
    obj: &Bound<'py, PyAny>,
    dtype: Option<DType>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    if !obj.is_instance_of::<PyArray>() || obj.is_exact_instance_of::<PyArray>() {
        return Ok(None);
    }
    match obj.getattr_opt("_element")? {
        Some(f) => f.call1((dtype.is_some_and(|d| d.is_integer()),)).map(Some),
        None => Ok(None),
    }
}

/// A leaf of `sub` shape at `depth`: all leaves must end at the same depth with the same shape.
fn check_leaf(
    depth: usize,
    sub: &[usize],
    shape: &mut Vec<usize>,
    leaf_depth: &mut Option<usize>,
) -> PyResult<()> {
    match *leaf_depth {
        None if shape.len() == depth => {
            shape.extend_from_slice(sub);
            *leaf_depth = Some(depth + sub.len());
            Ok(())
        }
        Some(d) if d == depth + sub.len() && shape[depth..] == *sub => Ok(()),
        _ => Err(ragged(shape, depth.min(shape.len()))),
    }
}

/// A new array from nested sequences, in `dtype` or the one NumPy would find
/// (`bool < int64 < uint64 < float64 < complex128` by promotion).
/// How many elements nested lists of `shape` hold, if there is memory to read them: a list may
/// hold the same list many times over.
fn fits_elements(py: Python<'_>, shape: &[usize]) -> PyResult<usize> {
    let n = shape.iter().fold(1usize, |n, &d| n.saturating_mul(d));
    // NumPy: a `MemoryError`, even where the bytes are past what can be counted.
    numers::memory::fits::<u64>(n).map_err(|e| match e {
        numers::Error::Memory(_) => numers_err(py, e),
        _ => PyMemoryError::new_err(format!("Unable to allocate {n} elements")),
    })?;
    Ok(n)
}

/// Fails where `obj` says it holds more items than there is memory for. PyO3 makes room for
/// `len(obj)` items before it reads one, which aborts, and a huge view yields items until memory
/// is gone.
pub fn check_len(obj: &Bound<'_, PyAny>) -> PyResult<()> {
    if obj.is_none() {
        return Ok(());
    }
    match obj.len() {
        // An item of these sequences takes at most four words.
        Ok(n) => fits_elements(obj.py(), &[n.saturating_mul(4)]).map(drop),
        // More than `isize` counts: a `range` can say so.
        Err(e) if e.is_instance_of::<PyOverflowError>(obj.py()) => Err(e),
        Err(_) => Ok(()),
    }
}

/// `obj.extract()` for a sequence of the caller's, after [`check_len`].
pub fn sized<'py, T: FromPyObjectOwned<'py>>(obj: &Bound<'py, PyAny>) -> PyResult<T> {
    check_len(obj)?;
    obj.extract::<T>().map_err(Into::into)
}

fn from_sequence(obj: &Bound<'_, PyAny>, dtype: Option<DType>, ndmax: usize) -> PyResult<Array> {
    let py = obj.py();
    // `dtype="V"` of records is their common dtype with fields.
    if let Some(DType::Opaque { size: 0, .. }) = dtype
        && let Ok(a) = from_sequence(obj, None, ndmax)
        && matches!(a.dtype(), DType::Struct(_))
    {
        return Ok(a);
    }
    if let Some(a) = stacked_arrays(obj, dtype, ndmax)? {
        return Ok(a);
    }
    let (mut shape, mut leaf_depth, mut leaves) = (Vec::new(), None, Vec::new());
    if obj.is_instance_of::<PyList>() || obj.is_instance_of::<PyTuple>() {
        discover(
            obj,
            dtype,
            0,
            ndmax,
            &mut shape,
            &mut leaf_depth,
            &mut leaves,
        )?;
    } else {
        // Another sequence (a `range`): its items, one level.
        if let Ok(n) = obj.len() {
            fits_elements(py, &[n])?;
        }
        let list = PyList::new(py, obj.try_iter()?.collect::<PyResult<Vec<_>>>()?)?;
        discover(
            list.as_any(),
            dtype,
            0,
            ndmax,
            &mut shape,
            &mut leaf_depth,
            &mut leaves,
        )?;
    }
    let dtype = match dtype {
        Some(d) => d,
        None => {
            let mut found: Option<DType> = None;
            for leaf in &leaves {
                let d = match leaf {
                    Leaf::Obj(o) => element_of(o)?.expect("checked in discover").dtype(),
                    Leaf::Elem(s) => s.dtype(),
                    Leaf::Item(e) => e.dtype(),
                };
                found = Some(match found {
                    Some(f) if f == d => d,
                    // NumPy makes an object array of such a mix.
                    Some(f) => numers::promote_types(f, d).map_err(|e| {
                        unsupported(format!("object (the elements have no common dtype: {e})"))
                    })?,
                    None => d,
                });
            }
            found.unwrap_or(DType::F64)
        }
    };
    if !dtype.is_numeric() {
        return from_leaves(py, dtype, &shape, &leaves);
    }
    let out = guard(py, "array", || Array::zeros(dtype, &shape, Order::C))?;
    let flat = out
        .reshape(&[out.len()])
        .expect("a new array is contiguous");
    for (i, leaf) in leaves.iter().enumerate() {
        let s = match leaf {
            Leaf::Obj(o) => assigned_scalar(o, dtype)?,
            Leaf::Elem(s) => s.cast_unsafe(dtype).map_err(|e| numers_err(py, e))?,
            Leaf::Item(e) => {
                let mut bytes = Vec::new();
                e.write(dtype, &mut bytes).map_err(|e| numers_err(py, e))?;
                unreachable!("only numbers and times write to numbers, and times refuse")
            }
        };
        shared_mut(&flat)
            .set_scalar(&[i], s)
            .map_err(|e| numers_err(py, e))?;
    }
    Ok(out)
}

/// A list or tuple of numers arrays of one shape holding numbers (`[x < 0, x >= 0]`), stacked
/// with one cast per array instead of one per element: what [`from_sequence`] makes of it.
/// `None` for anything else.
fn stacked_arrays(
    obj: &Bound<'_, PyAny>,
    dtype: Option<DType>,
    ndmax: usize,
) -> PyResult<Option<Array>> {
    let items = match obj.cast::<PyList>() {
        Ok(l) => l.iter().collect::<Vec<_>>(),
        Err(_) => match obj.cast::<PyTuple>() {
            Ok(t) => t.iter().collect(),
            Err(_) => return Ok(None),
        },
    };
    let mut arrays = Vec::with_capacity(items.len());
    for item in &items {
        match item.cast_exact::<PyArray>() {
            Ok(a) => {
                arrays.push(native(obj.py(), a.borrow().inner.clone())?);
            }
            Err(_) => return Ok(None),
        }
    }
    let Some(first) = arrays.first() else {
        return Ok(None);
    };
    // Numbers, or variable-width strings, whose dtype their elements alone would not keep.
    let numeric = |a: &Array| a.dtype().is_numeric() || a.dtype().is_vstring();
    if first.ndim() + 1 > ndmax
        || !arrays
            .iter()
            .all(|a| numeric(a) && a.shape() == first.shape())
        || dtype.is_some_and(|d| !(d.is_numeric() || d.is_vstring()))
    {
        return Ok(None);
    }
    let py = obj.py();
    let target = match dtype {
        Some(d) => d,
        None => {
            let mut d = first.dtype();
            for a in &arrays[1..] {
                if a.dtype() != d {
                    d = numers::promote_types(d, a.dtype()).map_err(|e| numers_err(py, e))?;
                }
            }
            d
        }
    };
    let work = arrays.iter().map(Array::len).sum();
    guard_sized(py, "array", work, || {
        let cast = arrays
            .iter()
            .map(|a| a.astype(target))
            .collect::<numers::Result<Vec<_>>>()?;
        let refs: Vec<&Array> = cast.iter().collect();
        numers::shape::stack(&refs, 0)
    })
    .map(Some)
}

/// [`from_sequence`] for dtypes without numbers.
fn from_leaves(
    py: Python<'_>,
    dtype: DType,
    shape: &[usize],
    leaves: &[Leaf<'_>],
) -> PyResult<Array> {
    if let DType::VString(spec) = dtype {
        let values = leaves
            .iter()
            .map(|leaf| match leaf {
                Leaf::Obj(o) => crate::vstring::value(o, spec),
                Leaf::Elem(s) => Ok(Some(numers::strings::scalar_text(*s))),
                Leaf::Item(Element::Missing(from)) => Ok(from
                    .na
                    .map(|na| na.text().to_string())
                    .filter(|_| spec.na.is_none())),
                Leaf::Item(e) => e.text().map(Some).map_err(|e| numers_err(py, e)),
            })
            .collect::<PyResult<Vec<_>>>()?;
        return crate::vstring::array(py, &values, spec, shape);
    }
    let objects: Vec<Bound<'_, PyAny>> = leaves
        .iter()
        .filter_map(|l| match l {
            Leaf::Obj(o) => Some(o.clone()),
            _ => None,
        })
        .collect();
    // `array([], dtype="V")` has NumPy's default width.
    let mut dtype = match dtype {
        DType::Opaque { size: 0, .. } if leaves.is_empty() => {
            DType::opaque(8, 1).map_err(|e| numers_err(py, e))?
        }
        _ => resolve(dtype, &objects)?,
    };
    for leaf in leaves {
        // Elements of arrays have their own widths and units.
        let d = match leaf {
            Leaf::Obj(_) => continue,
            Leaf::Elem(s) => s.dtype(),
            Leaf::Item(e) => e.dtype(),
        };
        dtype = match (dtype, d) {
            (DType::Str(n), d) => numers::strings::width(d).map_or(dtype, |m| DType::Str(n.max(m))),
            (DType::Bytes(n), d) => {
                numers::strings::width(d).map_or(dtype, |m| DType::Bytes(n.max(m)))
            }
            (DType::Datetime(u), DType::Datetime(_))
            | (DType::Timedelta(u), DType::Timedelta(_))
                if u.is_generic() =>
            {
                d
            }
            _ => dtype,
        };
    }
    let mut bytes = Vec::with_capacity(leaves.len() * dtype.size());
    for leaf in leaves {
        match leaf {
            Leaf::Obj(o) => write_value(o, dtype, &mut bytes)?,
            Leaf::Elem(s) => Element::Scalar(*s)
                .write(dtype, &mut bytes)
                .map_err(|e| numers_err(py, e))?,
            Leaf::Item(e) => e.write(dtype, &mut bytes).map_err(|e| numers_err(py, e))?,
        }
    }
    if leaves.is_empty() {
        return guard(py, "array", || Array::zeros(dtype, shape, Order::C));
    }
    guard(py, "array", || Array::from_bytes(dtype, shape, &bytes))
}

fn numers_err(py: Python<'_>, e: numers::Error) -> PyErr {
    crate::error::to_py(py, e, "array")
}

pub fn parse_order(order: Option<&str>) -> PyResult<CopyOrder> {
    Ok(match order.unwrap_or("K") {
        "C" | "c" => CopyOrder::C,
        "F" | "f" => CopyOrder::F,
        "A" | "a" => CopyOrder::A,
        "K" | "k" => CopyOrder::K,
        o => {
            return Err(PyValueError::new_err(format!(
                "order must be one of 'C', 'F', 'A', or 'K' (got '{o}')"
            )));
        }
    })
}

/// Any object as the truth value it has.
pub fn truth(o: &Bound<'_, PyAny>) -> PyResult<bool> {
    o.is_truthy()
}

/// `copy=`: `None` (or `_CopyMode.IF_NEEDED`, whose value is 2) copies only when needed.
pub fn copy_arg(o: &Bound<'_, PyAny>) -> PyResult<Option<bool>> {
    if o.is_none() {
        return Ok(None);
    }
    if o.is_instance_of::<PyString>() {
        return Err(PyValueError::new_err(
            "strings are not allowed for 'copy' keyword. Use True/False/None instead.",
        ));
    }
    if o.get_type().name()? == "_CopyMode" {
        let mode: i64 = o.getattr("value")?.extract()?;
        return Ok((mode != 2).then_some(mode != 0));
    }
    truth(o).map(Some)
}

/// `numers.array` and `numers.asarray`: `copy=None` copies only when needed, `False` never.
/// Without `subok` a subclass of `Array` (a `memmap`, a masked array) comes back as a plain view.
#[pyfunction]
#[pyo3(signature = (obj, dtype=None, copy=None, order=None, ndmin=0, ndmax=MAX_NDIM as isize, subok=false))]
#[allow(clippy::too_many_arguments)]
pub fn _asarray<'py>(
    obj: &Bound<'py, PyAny>,
    dtype: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = copy_arg)] copy: Option<bool>,
    order: Option<&str>,
    ndmin: usize,
    ndmax: isize,
    #[pyo3(from_py_with = truth)] subok: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let py = obj.py();
    // An array that is wanted as it is.
    if dtype.is_none()
        && copy != Some(true)
        && let Ok(a) = obj.cast_exact::<PyArray>()
        && ndmin <= a.borrow().inner.ndim()
        && ndmax == MAX_NDIM as isize
        && match order {
            None => true,
            Some("C") => a.borrow().inner.is_c_contiguous(),
            Some("F") => a.borrow().inner.is_f_contiguous(),
            Some(_) => false,
        }
    {
        return Ok(obj.clone());
    }
    // NumPy's legacy `c`: a text is a sequence of its characters, each a `S1`.
    let (obj, dtype) = match dtype {
        Some(d) if d.cast::<PyString>().is_ok_and(|d| d == "c") => (
            &characters(obj, 0)?,
            Some(&PyString::new(py, "S1").into_any()),
        ),
        _ => (obj, dtype),
    };
    let (want, sub) = match dtype {
        Some(d) => {
            let (d, sub) = shaped_dtype(d, false)?;
            (Some(d), sub)
        }
        None => (None, Vec::new()),
    };
    let order = parse_order(order)?;
    let ndmax = usize::try_from(ndmax)
        .ok()
        .filter(|&n| n <= MAX_NDIM)
        .ok_or_else(|| {
            PyValueError::new_err(format!(
                "ndmax must be in the range [0, NPY_MAXDIMS ({MAX_NDIM})] "
            ))
        })?;
    if ndmin > ndmax {
        return Err(PyValueError::new_err(format!(
            "ndmin must be <= ndmax ({ndmax})"
        )));
    }
    let record = want.is_some_and(|d| d.fields().is_some());
    let nested = obj.is_instance_of::<PyList>() || obj.is_instance_of::<PyTuple>() && !record;
    let (a, base) = if let Some(d) = want.filter(|_| !sub.is_empty()) {
        (subarrays(obj, d.native(), &sub, ndmax)?, None)
    } else if nested && ndmax < MAX_NDIM {
        (from_sequence(obj, want.map(DType::native), ndmax)?, None)
    } else {
        to_array_asked(obj, want, copy)?
    };
    // An array that `__array__` gave: whether it had to be a copy was for that to see to.
    let made = base
        .as_ref()
        .map(|b| b.bind(py).clone())
        .filter(|b| !b.is(obj) && !obj.is_instance_of::<crate::flat::FlatIter>())
        .filter(|_| obj.cast::<PyArray>().is_err());
    let copy = if made.is_some() && copy == Some(true) {
        None
    } else {
        copy
    };
    // `U`, `S`, `V` and `M8` ask for a kind of dtype and take any width or unit.
    let open = |d: DType| match d {
        DType::Str(0) | DType::Bytes(0) | DType::Opaque { size: 0, .. } => true,
        DType::Datetime(u) | DType::Timedelta(u) => u.is_generic(),
        _ => false,
    };
    let cast = want.is_some_and(|d| {
        let same_kind = d.kind_char() == a.dtype().kind_char();
        let raw = a.dtype().fields().is_some() && !matches!(d, DType::Opaque { size: 0, .. });
        d != a.dtype() && !(open(d) && same_kind && !raw)
    });
    let reorder = match order {
        CopyOrder::C => !a.is_c_contiguous(),
        CopyOrder::F => !a.is_f_contiguous(),
        _ => false,
    };
    let new = base.is_none() && obj.cast::<PyArray>().is_err();
    if copy == Some(false) && (cast || reorder || new || !sub.is_empty()) {
        return Err(PyValueError::new_err(NO_COPY));
    }
    // Numbers and text made into timedeltas without a unit.
    if matches!(a.dtype(), DType::Timedelta(u) if u.is_generic())
        && want.is_some()
        && obj.cast::<PyArray>().is_err()
        && !is_scalar(obj)?
    {
        crate::error::deprecated(py, numers::GENERIC_TIMEDELTA)?;
    }
    let mut out = a.clone();
    if cast {
        let want = want.expect("cast");
        check_imaginary(py, out.dtype(), want)?;
        out = guard_casts(py, "astype", out.len(), || out.astype(want))?;
    }
    if reorder || (copy == Some(true) && base.is_some() && !cast) {
        out = guard(py, "array", || out.try_copy_with(order))?;
    }
    let changed = cast
        || !sub.is_empty()
        || reorder
        || (copy == Some(true) && base.is_some())
        || out.ndim() < ndmin;
    if out.ndim() < ndmin {
        let pad = ndmin - out.ndim();
        let shape: Vec<usize> = std::iter::repeat_n(1, pad)
            .chain(out.shape().iter().copied())
            .collect();
        let strides: Vec<isize> = std::iter::repeat_n(0, pad)
            .chain(out.strides().iter().copied())
            .collect();
        out = guard(py, "array", || out.view(0, &shape, &strides))?;
    }
    match obj.cast::<PyArray>() {
        Ok(_) if !changed && (subok || obj.is_exact_instance_of::<PyArray>()) => Ok(obj.clone()),
        Ok(arr) => Ok(Bound::new(py, PyArray::derived(arr, out))?.into_any()),
        Err(_) => {
            if let Some(made) = made.filter(|m| !changed && m.is_exact_instance_of::<PyArray>()) {
                return Ok(made);
            }
            let base = base.filter(|_| out.shares_storage(&a));
            Ok(Bound::new(py, PyArray { inner: out, base })?.into_any())
        }
    }
}

/// `a.tolist()`: nested lists of Python numbers.
pub fn tolist<'py>(py: Python<'py>, a: &Array) -> PyResult<Bound<'py, PyAny>> {
    // A list for each row, even of no elements.
    let outer = a.shape().split_last().map_or(&[][..], |(_, outer)| outer);
    fits_elements(py, outer)?;
    fits_elements(py, &[a.len()])?;
    if let Some(list) = plain_lists(py, a)? {
        return Ok(list);
    }
    let mut flat = Vec::with_capacity(a.len());
    let mut err = None;
    if a.dtype().is_numeric() {
        a.for_each_scalar(|_, s| match builtin(py, s) {
            Ok(v) => flat.push(v),
            Err(e) => err = Some(e),
        })
        .map_err(|e| numers_err(py, e))?;
    } else {
        let r = guard(py, "tolist", || a.ravel(Order::C))?;
        for i in 0..r.len() {
            let e = r.element(&[i]).map_err(|e| numers_err(py, e))?;
            flat.push(element_builtin(py, e)?);
        }
    }
    if let Some(e) = err {
        return Err(e);
    }
    fn nest<'py>(
        py: Python<'py>,
        shape: &[usize],
        items: &[Bound<'py, PyAny>],
    ) -> PyResult<Bound<'py, PyAny>> {
        match shape {
            [] => Ok(items[0].clone()),
            [n, rest @ ..] => {
                let step = if *n == 0 { 0 } else { items.len() / n };
                let parts = (0..*n)
                    .map(|i| nest(py, rest, &items[i * step..(i + 1) * step]))
                    .collect::<PyResult<Vec<_>>>()?;
                Ok(PyList::new(py, parts)?.into_any())
            }
        }
    }
    nest(py, a.shape(), &flat)
}

/// The nested lists of the usual numbers, made straight from the elements; `None` for others and
/// for one element without axes.
fn plain_lists<'py>(py: Python<'py>, a: &Array) -> PyResult<Option<Bound<'py, PyAny>>> {
    fn lists<'py, T: Copy, P: IntoPyObject<'py>>(
        py: Python<'py>,
        shape: &[usize],
        items: &[T],
        number: impl Fn(T) -> P + Copy,
    ) -> PyResult<Bound<'py, PyAny>> {
        let list = match shape {
            [] | [_] => PyList::new(py, items.iter().map(|&x| number(x)))?,
            [n, rest @ ..] => {
                let step = items.len() / (*n).max(1);
                let rows = (0..*n)
                    .map(|i| lists(py, rest, &items[i * step..(i + 1) * step], number))
                    .collect::<PyResult<Vec<_>>>()?;
                PyList::new(py, rows)?
            }
        };
        Ok(list.into_any())
    }
    if a.ndim() == 0 {
        return Ok(None);
    }
    let copy;
    let a = match a.is_c_contiguous() {
        true => a,
        false if a.dtype().is_numeric() => {
            copy = guard_sized(py, "tolist", a.len(), || a.try_copy(Order::C))?;
            &copy
        }
        false => return Ok(None),
    };
    macro_rules! of {
        ($t:ty, $number:expr) => {
            match a.as_slice::<$t>() {
                Some(items) => lists(py, a.shape(), items, $number).map(Some),
                None => Ok(None),
            }
        };
    }
    match a.dtype() {
        DType::Bool => of!(numers::RawBool, bool::from),
        DType::I8 => of!(i8, |x| x),
        DType::U8 => of!(u8, |x| x),
        DType::I16 => of!(i16, |x| x),
        DType::U16 => of!(u16, |x| x),
        DType::I32 => of!(i32, |x| x),
        DType::U32 => of!(u32, |x| x),
        DType::I64 => of!(i64, |x| x),
        DType::U64 => of!(u64, |x| x),
        DType::F32 => of!(f32, f64::from),
        DType::F64 => of!(f64, |x| x),
        _ => Ok(None),
    }
}

/// An index key (`a[1, ::2, None, ..., mask]`) as core index items.
pub fn index_key(key: &Bound<'_, PyAny>) -> PyResult<Vec<IndexItem>> {
    match key.cast::<PyTuple>() {
        Ok(t) => {
            let items: PyResult<_> = t.iter().map(|k| index_item(&k)).collect();
            // NumPy looks at what stands in each place before it reads the slices.
            items.map_err(|e| match t.iter().find(|k| k.is_instance_of::<PyFloat>()) {
                Some(k) => index_item(&k).err().unwrap_or(e),
                None => e,
            })
        }
        Err(_) => Ok(vec![index_item(key)?]),
    }
}

pub fn index_item(k: &Bound<'_, PyAny>) -> PyResult<IndexItem> {
    if k.is_none() {
        return Ok(IndexItem::NewAxis);
    }
    if k.is_instance_of::<PyEllipsis>() {
        return Ok(IndexItem::Ellipsis);
    }
    if let Ok(s) = k.cast::<PySlice>() {
        let [start, stop, step] = crate::ffi::slice_parts(s)?.map(Some);
        return Ok(IndexItem::Slice { start, stop, step });
    }
    // An array before a number: `__index__` of one is an exception, which costs more than the rest.
    if let Ok(a) = k.cast_exact::<PyArray>() {
        let a = &a.borrow().inner;
        if a.ndim() > 0 {
            match a.dtype() {
                DType::Bool => return Ok(IndexItem::BoolMask(a.clone())),
                d if d.is_integer() => return Ok(IndexItem::IntArray(a.clone())),
                _ => {}
            }
        }
    }
    let integral = !k.is_instance_of::<PyFloat>()
        && !k.is_instance_of::<PyComplex>()
        && !k.is_instance_of::<PyBool>()
        && (k.is_instance_of::<PyInt>() || k.hasattr("__index__")?);
    if integral && let Ok(i) = k.extract::<isize>() {
        return Ok(IndexItem::Int(i));
    }
    let invalid = || {
        PyIndexError::new_err(
            "only integers, slices (`:`), ellipsis (`...`), numpy.newaxis (`None`) and integer \
             or boolean arrays are valid indices",
        )
    };
    let a = to_array(k, None).map_err(|_| invalid())?.0;
    match a.dtype() {
        DType::Bool => Ok(IndexItem::BoolMask(a)),
        // As a 0-d array itself, one that an object gives picks a single element.
        d if d.is_integer() && a.ndim() == 0 => {
            let i = a.astype(INTP).and_then(|a| a.element(&[]));
            match i.map_err(|_| invalid())? {
                Element::Scalar(Scalar::I64(i)) => Ok(IndexItem::Int(i as isize)),
                _ => Err(invalid()),
            }
        }
        d if d.is_integer() => Ok(IndexItem::IntArray(a)),
        _ if a.is_empty() && !is_scalar(k)? => {
            Ok(IndexItem::IntArray(guard(k.py(), "index", || {
                a.astype(INTP)
            })?))
        }
        _ => Err(invalid()),
    }
}

fn is_bool(n: &Bound<'_, PyAny>) -> bool {
    n.is_instance_of::<PyBool>()
}

/// An integer for a size or an axis, which NumPy does not take from a `bool`.
pub fn whole<'py, T: FromPyObjectOwned<'py>>(n: &Bound<'py, PyAny>) -> PyResult<T> {
    if is_bool(n) {
        return Err(PyTypeError::new_err("an integer is required"));
    }
    n.extract().map_err(Into::into)
}

/// A sequence of [`whole`] numbers.
pub fn whole_list<'py, T: FromPyObjectOwned<'py>>(obj: &Bound<'py, PyAny>) -> PyResult<Vec<T>> {
    sized::<Vec<Bound<'py, PyAny>>>(obj)?
        .iter()
        .map(whole)
        .collect()
}

/// `axis=` of the functions that NumPy has in C, where a `bool` is no axis.
pub fn c_axis(axis: &Bound<'_, PyAny>) -> PyResult<Option<isize>> {
    if is_bool(axis) {
        return Err(PyTypeError::new_err("an integer is required for the axis"));
    }
    axis.extract()
}

pub fn shape_of(shape: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
    // A tuple first: a failed `extract::<i64>` makes an exception, which costs more than the rest.
    let size = |n: Bound<'_, PyAny>| {
        whole::<i64>(&n).map_err(|e| match n.is_instance_of::<PyInt>() && !is_bool(&n) {
            true => PyValueError::new_err("Maximum allowed dimension exceeded"),
            false => e,
        })
    };
    let dims: Vec<i64> = match shape.cast::<PyTuple>() {
        Ok(t) => t.iter().map(size).collect::<PyResult<_>>()?,
        Err(_) if is_bool(shape) => {
            return Err(PyTypeError::new_err(format!(
                "expected a sequence of integers or a single integer, got '{}'",
                shape.repr()?
            )));
        }
        Err(_) => match shape.extract::<i64>() {
            Ok(n) => vec![n],
            Err(_) if shape.is_instance_of::<PyInt>() => {
                return Err(size(shape.clone()).unwrap_err());
            }
            Err(_) => whole_list(shape)?,
        },
    };
    dims.into_iter()
        .map(|n| {
            usize::try_from(n)
                .map_err(|_| PyValueError::new_err("negative dimensions are not allowed"))
        })
        .collect()
}

fn layout(order: &str) -> PyResult<Order> {
    match parse_order(Some(order))? {
        CopyOrder::F => Ok(Order::F),
        CopyOrder::C => Ok(Order::C),
        _ => Err(PyValueError::new_err("only 'C' or 'F' order is permitted")),
    }
}

fn new_array(py: Python<'_>, a: Array) -> PyResult<Py<PyArray>> {
    Py::new(py, PyArray::new(a))
}

fn size_of(shape: &[usize]) -> usize {
    shape.iter().fold(1, |n, &d| n.saturating_mul(d))
}

/// `device=` of the functions that make arrays: `'cpu'` is the only one there is.
pub struct Cpu;

impl<'a, 'py> FromPyObject<'a, 'py> for Cpu {
    type Error = PyErr;

    fn extract(obj: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        match obj.extract::<String>() {
            Ok(d) if d == "cpu" => Ok(Cpu),
            _ => Err(PyValueError::new_err(format!(
                "Device not understood. Only \"cpu\" is allowed, but received: {}",
                obj.str()?
            ))),
        }
    }
}

/// A new array of the given shape and dtype, filled with zeros.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.zeros.html
#[pyfunction]
#[pyo3(signature = (shape, dtype=None, order="C", *, device=None, like=None))]
pub fn zeros(
    py: Python<'_>,
    shape: &Bound<'_, PyAny>,
    dtype: Option<&Bound<'_, PyAny>>,
    order: &str,
    device: Option<Cpu>,
    like: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyAny>> {
    if let Some(like) = other_like(like) {
        let kw = PyDict::new(py);
        kw.set_item("dtype", dtype)?;
        kw.set_item("order", (order != "C").then_some(order))?;
        kw.set_item("device", device.map(|_| "cpu"))?;
        return like_call("zeros", like, (shape,), &kw);
    }
    let _ = device;
    let (mut shape, order) = (shape_of(shape)?, layout(order)?);
    let dtype = array_dtype(dtype, &mut shape)?;
    any_array(
        py,
        guard_sized(py, "zeros", size_of(&shape), || {
            Array::zeros(dtype, &shape, order)
        })?,
    )
}

/// A new array of the given shape and dtype, filled with ones.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.ones.html
#[pyfunction]
#[pyo3(signature = (shape, dtype=None, order="C", *, device=None, like=None))]
pub fn ones(
    py: Python<'_>,
    shape: &Bound<'_, PyAny>,
    dtype: Option<&Bound<'_, PyAny>>,
    order: &str,
    device: Option<Cpu>,
    like: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyAny>> {
    if let Some(like) = other_like(like) {
        let kw = PyDict::new(py);
        kw.set_item("dtype", dtype)?;
        kw.set_item("order", (order != "C").then_some(order))?;
        kw.set_item("device", device.map(|_| "cpu"))?;
        return like_call("ones", like, (shape,), &kw);
    }
    let _ = device;
    let (mut shape, order) = (shape_of(shape)?, layout(order)?);
    let dtype = array_dtype(dtype, &mut shape)?;
    any_array(py, {
        if matches!(dtype, DType::Timedelta(u) if u.is_generic()) {
            crate::error::deprecated(py, numers::GENERIC_TIMEDELTA)?;
        }
        guard_sized(py, "ones", size_of(&shape), || {
            Array::ones(dtype, &shape, order)
        })?
    })
}

/// A new array of the given shape and dtype, without initializing the elements.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.empty.html
#[pyfunction]
#[pyo3(signature = (shape, dtype=None, order="C", *, device=None, like=None))]
pub fn empty(
    py: Python<'_>,
    shape: &Bound<'_, PyAny>,
    dtype: Option<&Bound<'_, PyAny>>,
    order: &str,
    device: Option<Cpu>,
    like: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyAny>> {
    if let Some(like) = other_like(like) {
        let kw = PyDict::new(py);
        kw.set_item("dtype", dtype)?;
        kw.set_item("order", (order != "C").then_some(order))?;
        kw.set_item("device", device.map(|_| "cpu"))?;
        return like_call("empty", like, (shape,), &kw);
    }
    let _ = device;
    let (mut shape, order) = (shape_of(shape)?, layout(order)?);
    let dtype = array_dtype(dtype, &mut shape)?;
    any_array(
        py,
        guard_sized(py, "empty", size_of(&shape), || {
            Array::empty(dtype, &shape, order)
        })?,
    )
}

/// The shape, dtype and contiguous order of an array to be made, without making one.
pub(crate) fn described(
    shape: &Bound<'_, PyAny>,
    dtype: Option<&Bound<'_, PyAny>>,
    order: &str,
) -> PyResult<(Vec<usize>, DType, Order)> {
    let (mut shape, order) = (shape_of(shape)?, layout(order)?);
    let dtype = array_dtype(dtype, &mut shape)?;
    Ok((shape, dtype, order))
}

/// A `like=` argument that is not a plain array, which has its say in what is made (NEP 35).
pub fn other_like<'a, 'py>(like: Option<&'a Bound<'py, PyAny>>) -> Option<&'a Bound<'py, PyAny>> {
    like.filter(|l| !l.is_exact_instance_of::<PyArray>())
}

/// The call of the creation function `name` handed to `like`; keywords that are `None` were not
/// passed. Python runs the protocol (`numers._interop._like`).
pub fn like_call<'py>(
    name: &str,
    like: &Bound<'py, PyAny>,
    args: impl IntoPyObject<'py, Target = PyTuple, Output = Bound<'py, PyTuple>>,
    kwargs: &Bound<'py, PyDict>,
) -> PyResult<Py<PyAny>> {
    let py = like.py();
    for (key, value) in kwargs.copy()? {
        if value.is_none() {
            kwargs.del_item(key)?;
        }
    }
    let func = py.import("numers")?.getattr(name)?;
    let dispatch = py.import("numers._interop")?.getattr("_like")?;
    let args = args.into_pyobject(py).map_err(Into::into)?;
    Ok(dispatch.call1((func, like, args, kwargs))?.unbind())
}

fn any_array(py: Python<'_>, a: Array) -> PyResult<Py<PyAny>> {
    Ok(new_array(py, a)?.into_any())
}

/// A new array of the given shape and dtype, filled with a value.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.full.html
#[pyfunction]
#[pyo3(signature = (shape, fill_value, dtype=None, order="C", *, device=None, like=None))]
pub fn full(
    py: Python<'_>,
    shape: &Bound<'_, PyAny>,
    fill_value: &Bound<'_, PyAny>,
    dtype: Option<&Bound<'_, PyAny>>,
    order: &str,
    device: Option<Cpu>,
    like: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyAny>> {
    if let Some(like) = other_like(like) {
        let kw = PyDict::new(py);
        kw.set_item("dtype", dtype)?;
        kw.set_item("order", (order != "C").then_some(order))?;
        kw.set_item("device", device.map(|_| "cpu"))?;
        return like_call("full", like, (shape, fill_value), &kw);
    }
    let _ = device;
    let (mut shape, order) = (shape_of(shape)?, layout(order)?);
    let dtype = match dtype {
        Some(d) => array_dtype(Some(d), &mut shape)?,
        None => to_array(fill_value, None)?.0.dtype(),
    };
    if dtype.is_numeric() && is_number(fill_value)? {
        let value = fill_scalar(py, fill_value, dtype)?;
        let out = guard_sized(py, "full", size_of(&shape), || {
            Array::full(dtype, &shape, value, order)
        })?;
        return any_array(py, out);
    }
    let out = guard(py, "full", || Array::empty(dtype, &shape, order))?;
    set(
        py,
        &out,
        &[IndexItem::Ellipsis],
        &nan_is_nat(dtype, fill_value),
    )?;
    any_array(py, out)
}

/// `fill_value` of `full` as `dtype`. NumPy copies it with `casting="unsafe"`, so what setting
/// an element refuses, an imaginary part or a NaN into integers, only warns here.
pub fn fill_scalar(py: Python<'_>, fill: &Bound<'_, PyAny>, dtype: DType) -> PyResult<Scalar> {
    // Integers are `coerce`'s: those that no integer dtype holds are floats next to floats.
    if !fill.is_instance_of::<PyInt>()
        && let Some(s) = infer(fill)?
        && (s.dtype().is_float() || s.dtype().is_complex())
    {
        check_imaginary(py, s.dtype(), dtype)?;
        let a = guard_casts(py, "full", 1, || Array::from_scalar(s)?.astype(dtype))?;
        return a
            .item_flat(0)
            .map_err(|e| crate::error::to_py(py, e, "full"));
    }
    coerce(fill, dtype)
}

/// `full` casts its value rather than assigning it, so a NaN is a NaT in an array of times.
pub fn nan_is_nat<'py>(dtype: DType, value: &Bound<'py, PyAny>) -> Bound<'py, PyAny> {
    if dtype.is_time() && value.extract::<f64>().is_ok_and(f64::is_nan) {
        return PyString::new(value.py(), "NaT").into_any();
    }
    value.clone()
}

/// `a[key] = value` on the core array.
pub fn set(py: Python<'_>, a: &Array, key: &[IndexItem], value: &Bound<'_, PyAny>) -> PyResult<()> {
    use numers::index::IndexValue;
    let held = masked_element(value, Some(a.dtype()))?;
    let value = held.as_ref().unwrap_or(value);
    if a.dtype().is_numeric() && is_number(value)? {
        let s = assigned_scalar(value, a.dtype())?;
        return guard_sized(py, "setitem", a.len(), || {
            shared_mut(a).set(key, IndexValue::Scalar(s))
        });
    }
    let v = assigned(py, a, key, value, a.dtype())?;
    let work = v.len();
    guard_casts(py, "setitem", work, || {
        shared_mut(a).set(key, IndexValue::Array(&v))
    })
}

/// `value` as `a[key] = value` converts it to `dtype`, at its own shape.
pub fn assigned(
    py: Python<'_>,
    a: &Array,
    key: &[IndexItem],
    value: &Bound<'_, PyAny>,
    dtype: DType,
) -> PyResult<Array> {
    let held = masked_element(value, Some(dtype))?;
    let value = held.as_ref().unwrap_or(value);
    let record = dtype.fields().is_some();
    let element = key.len() == a.ndim() && key.iter().all(|k| matches!(k, IndexItem::Int(_)));
    let nested = !element
        && (value.is_instance_of::<PyList>() || value.is_instance_of::<PyTuple>() && !record);
    let check = |depth| guard(py, "setitem", || a.check_sequence_assignment(key, depth));
    // Text without a width takes any value and holds none of it.
    let empty = matches!(dtype, DType::Str(0) | DType::Bytes(0));
    let v = match to_array(value, (!empty).then_some(dtype)) {
        Ok(v) => v.0,
        Err(e) => {
            if nested {
                check(nesting(value, 0)?)?;
            }
            return Err(e);
        }
    };
    // A record takes an array of one record, as NumPy broadcasts it.
    let v = match element && record && v.ndim() > 0 && v.len() == 1 {
        true => guard(py, "setitem", || {
            v.reshape(&[]).ok_or(numers::Error::InvalidValue)
        })?,
        false => v,
    };
    if v.ndim() > 0 && element {
        return Err(PyValueError::new_err(
            "setting an array element with a sequence.",
        ));
    }
    if nested {
        check(v.ndim())?;
    }
    check_imaginary(py, v.dtype(), dtype)?;
    // NumPy assigns the real parts, with the warning above; the core refuses.
    Ok(match numers::discards_imaginary(v.dtype(), dtype) {
        true => guard_casts(py, "setitem", v.len(), || v.astype(dtype))?,
        false => v,
    })
}

/// `obj` with every `str` and `bytes` that is not one character made a list of its characters.
fn characters<'py>(obj: &Bound<'py, PyAny>, depth: usize) -> PyResult<Bound<'py, PyAny>> {
    let py = obj.py();
    let text = obj.is_instance_of::<PyString>() || obj.is_instance_of::<PyBytes>();
    let items = if text && obj.len()? != 1 {
        (0..obj.len()?)
            .map(|i| obj.get_item(PySlice::new(py, i as isize, i as isize + 1, 1)))
            .collect::<PyResult<Vec<_>>>()?
    } else if (obj.is_instance_of::<PyList>() || obj.is_instance_of::<PyTuple>())
        // Past the most dimensions the array refuses it, and a list may hold itself.
        && depth <= MAX_NDIM
    {
        obj.try_iter()?
            .map(|item| characters(&item?, depth + 1))
            .collect::<PyResult<_>>()?
    } else {
        return Ok(obj.clone());
    };
    Ok(PyList::new(py, items)?.into_any())
}

/// How many axes nested lists and tuples reach, counting those of arrays inside them: deeper
/// than the shape NumPy would find where they are ragged.
fn nesting(obj: &Bound<'_, PyAny>, depth: usize) -> PyResult<usize> {
    // Past the most dimensions there is nothing to learn, and a list may hold itself.
    let list = obj.is_instance_of::<PyList>() || obj.is_instance_of::<PyTuple>();
    if list && depth <= MAX_NDIM {
        let mut deepest = 0;
        for item in obj.try_iter()? {
            deepest = deepest.max(nesting(&item?, depth + 1)?);
        }
        return Ok(deepest + 1);
    }
    match obj.getattr("ndim").and_then(|n| n.extract::<usize>()) {
        Ok(n) if !obj.is_instance_of::<PyString>() => Ok(n),
        _ => Ok(0),
    }
}

/// `axis` of an array with `ndim` axes, counted from the first.
pub fn axis_index(py: Python<'_>, axis: isize, ndim: usize) -> PyResult<usize> {
    numers::layout::resolve_axis(axis, ndim).map_err(|e| crate::error::to_py(py, e, ""))
}

/// Evenly spaced values within a half-open interval.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.arange.html
#[pyfunction]
#[pyo3(signature = (start_or_stop=None, /, stop=None, step=None, dtype=None, *, start=None, device=None, like=None))]
#[allow(clippy::too_many_arguments)]
pub fn arange(
    py: Python<'_>,
    start_or_stop: Option<&Bound<'_, PyAny>>,
    stop: Option<&Bound<'_, PyAny>>,
    step: Option<&Bound<'_, PyAny>>,
    dtype: Option<&Bound<'_, PyAny>>,
    start: Option<&Bound<'_, PyAny>>,
    device: Option<Cpu>,
    like: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyAny>> {
    if start.is_some() && start_or_stop.is_some() {
        return Err(PyTypeError::new_err(
            "argument for arange() given by name ('start') and position (position 0)",
        ));
    }
    if start.is_some() && stop.is_none() {
        return Err(PyTypeError::new_err(
            "arange() requires stop to be specified.",
        ));
    }
    let start = start_or_stop.or(start);
    if let Some(like) = other_like(like) {
        // `arange(stop)` is passed on as it was called.
        let args = PyTuple::new(
            py,
            [start, stop, step]
                .into_iter()
                .map_while(|x| x)
                .collect::<Vec<_>>(),
        )?;
        let kw = PyDict::new(py);
        kw.set_item("stop", stop.filter(|_| start.is_none()))?;
        kw.set_item("step", step.filter(|_| start.is_none() || stop.is_none()))?;
        kw.set_item("dtype", dtype)?;
        kw.set_item("device", device.map(|_| "cpu"))?;
        return like_call("arange", like, args, &kw);
    }
    let _ = device;
    let dtype = match dtype.map(|d| shaped_dtype(d, false)).transpose()? {
        Some((d, sub)) if sub.is_empty() => Some(d),
        Some(_) => {
            return Err(PyTypeError::new_err(
                "arange() not supported for inputs with DType <class 'numers.dtype'>",
            ));
        }
        None => None,
    };
    // A float128 is no `Scalar`.
    let given = [start, stop, step];
    let mut quad = false;
    for o in given.into_iter().flatten() {
        quad |= crate::scalar::float128_array(o)?.is_some();
    }
    if quad && dtype.is_none_or(|d| d == DType::F128) {
        let number = |o: Option<&Bound<'_, PyAny>>, default: u64| match o {
            Some(o) => {
                let a = to_array(o, Some(DType::F128))?.0;
                let v = a.to_vec::<numers::f128>().unwrap_or_default();
                v.first()
                    .copied()
                    .ok_or_else(|| PyTypeError::new_err("unsupported arange value"))
            }
            None => Ok(numers::f128::from(default)),
        };
        let (start, stop) = match (start, stop) {
            (Some(start), None) => (None, Some(start)),
            both => both,
        };
        let (first, last, gap) = (number(start, 0)?, number(stop, 0)?, number(step, 1)?);
        return any_array(
            py,
            guard(py, "arange", || {
                numers::create::arange_f128(first, last, gap)
            })?,
        );
    }
    let number = |o: &Bound<'_, PyAny>, dated: bool| {
        // Dates as text, for a datetime dtype or after a datetime start.
        let dated = dated || matches!(dtype, Some(DType::Datetime(_)));
        if let (true, Ok(text)) = (dated, o.cast::<PyString>()) {
            let (v, unit) = numers::datetime::parse_iso(&text.to_cow()?, None)
                .map_err(|e| crate::error::to_py(py, e, "arange"))?;
            return Ok(Scalar::Datetime(v, unit));
        }
        // A 0-d array stands for its element, a datetime one too.
        let element = o.cast::<PyArray>().ok().and_then(|a| {
            let a = a.borrow();
            (a.inner.ndim() == 0)
                .then(|| a.inner.get_scalar(&[]).ok())
                .flatten()
        });
        let s = match element {
            Some(s) => Some(s),
            None => infer(o).map_err(|e| match e.is_instance_of::<PyOverflowError>(py) {
                true => PyValueError::new_err("Maximum allowed size exceeded"),
                false => e,
            })?,
        };
        s.ok_or_else(|| {
            if o.is_instance_of::<PyString>() || o.is_instance_of::<PyBytes>() {
                return PyTypeError::new_err(
                    "arange() not supported for inputs with DType <class 'numers.dtype'>",
                );
            }
            let text = format!("unsupported arange value {}", crate::error::repr(o));
            match o.is_instance_of::<PyList>() || o.is_instance_of::<PyArray>() {
                true => PyValueError::new_err(text),
                false => PyTypeError::new_err(text),
            }
        })
    };
    let (start, stop) = match (start, stop) {
        (Some(start), Some(stop)) => {
            let start = number(start, false)?;
            let stop = number(stop, matches!(start, Scalar::Datetime(..)))?;
            (Some(start), stop)
        }
        (None, Some(stop)) | (Some(stop), None) => (None, number(stop, false)?),
        (None, None) => {
            return Err(PyTypeError::new_err(
                "arange() requires stop to be specified.",
            ));
        }
    };
    let step = step.map_or(Ok(Scalar::I64(1)), |s| number(s, false))?;
    any_array(
        py,
        crate::error::run(py, "arange", || match start {
            Some(start) => numers::create::arange(start, stop, step, dtype),
            None => numers::create::arange_to(stop, step, dtype),
        })?
        .map_err(|e| match e {
            numers::Error::ZeroStep => PyZeroDivisionError::new_err("division by zero"),
            e => crate::error::to_py(py, e, "arange"),
        })?,
    )
}

/// The array of `shape` and `typestr` on a copy of `data` (`numers._reconstruct`, pickle).
#[pyfunction]
pub fn _frombytes(
    py: Python<'_>,
    data: &[u8],
    typestr: &Bound<'_, PyAny>,
    shape: Vec<usize>,
) -> PyResult<Py<PyArray>> {
    let dtype = to_dtype(typestr)?;
    let mut bytes = guard(py, "frombuffer", || {
        Array::zeros(DType::U8, &[data.len()], Order::C)
    })?;
    bytes
        .as_mut_slice::<u8>()
        .expect("a new array is unique and contiguous")
        .copy_from_slice(data);
    let strides = numers::contiguous_strides(&shape, dtype.size(), Order::C)
        .map_err(|e| numers_err(py, e))?;
    new_array(
        py,
        guard(py, "frombuffer", || {
            bytes.view_with_dtype(dtype, 0, &shape, &strides)
        })?,
    )
}
