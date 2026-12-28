//! numers scalars (`numers.float64(1.0)`, defined in `numers/_scalars.py`) and Python numbers as
//! core [`Scalar`]s, and NEP 50: Python `int`/`float`/`complex` are weak, numers scalars strong.
#![forbid(unsafe_code)]

use pyo3::exceptions::{PyOverflowError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{
    PyBool, PyBytes, PyComplex, PyComplexMethods, PyDict, PyFloat, PyInt, PyString, PyTuple, PyType,
};

use numers::datetime::NAT;
use numers::ufunc::{Input, Ufunc};
use numers::{Array, Complex, DType, Element, Error, Scalar, TimeBase, TimeUnit};

use crate::array::PyArray;
use crate::convert::{native, to_array, write_value};
use crate::dtype::PyDType;

/// `numers.generic` and the concrete scalar types by dtype name, given by `_scalars.py`.
static SCALARS: PyOnceLock<(Py<PyType>, Py<PyDict>)> = PyOnceLock::new();

#[pyfunction]
pub fn _register_scalars(generic: Bound<'_, PyType>, classes: Bound<'_, PyDict>) {
    let _ = SCALARS.set(generic.py(), (generic.unbind(), classes.unbind()));
}

fn scalars(py: Python<'_>) -> PyResult<&(Py<PyType>, Py<PyDict>)> {
    if SCALARS.get(py).is_none() {
        py.import("numers._scalars")?;
    }
    SCALARS
        .get(py)
        .ok_or_else(|| PyTypeError::new_err("numers._scalars did not register"))
}

/// The numers scalar type of `dtype` (`numers.float64`).
pub fn class_of(py: Python<'_>, dtype: DType) -> PyResult<Bound<'_, PyAny>> {
    if dtype.is_vstring() {
        return Ok(py.get_type::<PyString>().into_any());
    }
    scalars(py)?
        .1
        .bind(py)
        .get_item(dtype.name())?
        .ok_or_else(|| crate::error::unsupported(dtype.name()))
}

/// `s` as the Python object `item()` and `tolist()` give: `bool`, `int`, `float`, `complex`, or a
/// `datetime` object where Python has one that holds the time (else its count, `None` for NaT).
pub fn builtin(py: Python<'_>, s: Scalar) -> PyResult<Bound<'_, PyAny>> {
    Ok(match s {
        Scalar::Bool(v) => PyBool::new(py, v).to_owned().into_any(),
        Scalar::U64(v) => v.into_pyobject(py)?.into_any(),
        Scalar::F32(v) => PyFloat::new(py, v.into()).into_any(),
        Scalar::F16(v) => PyFloat::new(py, v.to_f64()).into_any(),
        Scalar::F64(v) => PyFloat::new(py, v).into_any(),
        Scalar::C64(_) | Scalar::C128(_) => {
            let c = s.to_c128().expect("a complex number");
            PyComplex::from_doubles(py, c.re, c.im).into_any()
        }
        Scalar::Datetime(v, unit) => datetime_object(py, v, unit)?,
        Scalar::Timedelta(v, unit) => timedelta_object(py, v, unit)?,
        s => match s.to_i64() {
            Some(v) if s.dtype().is_integer() => v.into_pyobject(py)?.into_any(),
            _ => return Err(crate::error::unsupported(s.dtype().name())),
        },
    })
}

fn datetime_object(py: Python<'_>, v: i64, unit: TimeUnit) -> PyResult<Bound<'_, PyAny>> {
    if v == NAT {
        return Ok(py.None().into_bound(py));
    }
    let count = || Ok(v.into_pyobject(py)?.into_any());
    let Some(c) = numers::datetime::civil(v, unit).filter(|c| (1..=9999).contains(&c.year)) else {
        return count();
    };
    let module = py.import("datetime")?;
    if unit.base() <= TimeBase::Day {
        return module.getattr("date")?.call1((c.year, c.month, c.day));
    }
    if unit.base() > TimeBase::Micro {
        return count();
    }
    module.getattr("datetime")?.call1((
        c.year,
        c.month,
        c.day,
        c.hour,
        c.minute,
        c.second,
        c.microsecond,
    ))
}

fn timedelta_object(py: Python<'_>, v: i64, unit: TimeUnit) -> PyResult<Bound<'_, PyAny>> {
    if v == NAT {
        return Ok(py.None().into_bound(py));
    }
    const DAY: i64 = 86_400_000_000;
    let fixed = (TimeBase::Week..=TimeBase::Micro).contains(&unit.base());
    let micro = TimeUnit::new(TimeBase::Micro, 1).expect("a valid unit");
    match numers::datetime::convert_timedelta(v, unit, micro) {
        // Python's limit of 999999999 days.
        Ok(us) if fixed && (us.div_euclid(DAY)).abs() <= 999_999_999 => {
            let parts = (us.div_euclid(DAY), 0, us.rem_euclid(DAY));
            py.import("datetime")?.getattr("timedelta")?.call1(parts)
        }
        _ => Ok(v.into_pyobject(py)?.into_any()),
    }
}

/// `s` as a numers scalar (`numers.int8(3)`): what indexing and full reductions give.
pub fn to_py(py: Python<'_>, s: Scalar) -> PyResult<Py<PyAny>> {
    let class = match number_slot(&s) {
        Some(i) => number_classes(py)?[i].bind(py).clone(),
        None => class_of(py, s.dtype())?,
    };
    Ok(match s {
        Scalar::Datetime(v, _) | Scalar::Timedelta(v, _) => {
            class.call_method1("_of", (v, PyDType::from(s.dtype())))?
        }
        // What `class(builtin(s))` makes, without the Python `__new__`: the value is already the
        // one `_scalar_value` would give back for its own dtype.
        _ => {
            let (object_new, float_new, complex_new) = constructors(py)?;
            if let Scalar::Bool(b) = s {
                // `numers.True_` and `numers.False_`: one object each, as in NumPy.
                return Ok(bools(py, &class)?[usize::from(b)].clone_ref(py));
            }
            let v = builtin(py, s)?;
            match s {
                Scalar::F64(_) => float_new.bind(py).call1((class, v))?,
                Scalar::C128(_) => complex_new.bind(py).call1((class, v))?,
                _ => {
                    let obj = object_new.bind(py).call1((class,))?;
                    obj.setattr(pyo3::intern!(py, "_v"), v)?;
                    obj
                }
            }
        }
    }
    .unbind())
}

/// The dtypes of the numbers, in the order of [`number_slot`].
const NUMBER_DTYPES: [DType; 14] = [
    DType::Bool,
    DType::I8,
    DType::U8,
    DType::I16,
    DType::U16,
    DType::I32,
    DType::U32,
    DType::I64,
    DType::U64,
    DType::F16,
    DType::F32,
    DType::F64,
    DType::C64,
    DType::C128,
];

/// The place of float64 in [`NUMBER_DTYPES`].
const FLOAT64: usize = 11;

/// Where the class of a number `s` is in [`number_classes`].
fn number_slot(s: &Scalar) -> Option<usize> {
    Some(match s {
        Scalar::Bool(_) => 0,
        Scalar::I8(_) => 1,
        Scalar::U8(_) => 2,
        Scalar::I16(_) => 3,
        Scalar::U16(_) => 4,
        Scalar::I32(_) => 5,
        Scalar::U32(_) => 6,
        Scalar::I64(_) => 7,
        Scalar::U64(_) => 8,
        Scalar::F16(_) => 9,
        Scalar::F32(_) => 10,
        Scalar::F64(_) => 11,
        Scalar::C64(_) => 12,
        Scalar::C128(_) => 13,
        _ => return None,
    })
}

/// The numers scalar classes of [`NUMBER_DTYPES`], looked up once.
fn number_classes(py: Python<'_>) -> PyResult<&Vec<Py<PyAny>>> {
    static CLASSES: PyOnceLock<Vec<Py<PyAny>>> = PyOnceLock::new();
    CLASSES.get_or_try_init(py, || {
        NUMBER_DTYPES
            .iter()
            .map(|&d| Ok(class_of(py, d)?.unbind()))
            .collect()
    })
}

/// `numers.False_` and `numers.True_`, as `class` (`numers.bool`) makes them.
fn bools(py: Python<'_>, class: &Bound<'_, PyAny>) -> PyResult<&'static [Py<PyAny>; 2]> {
    static BOOLS: PyOnceLock<[Py<PyAny>; 2]> = PyOnceLock::new();
    BOOLS.get_or_try_init(py, || {
        Ok([
            class.call1((false,))?.unbind(),
            class.call1((true,))?.unbind(),
        ])
    })
}

/// `object.__new__`, `float.__new__` and `complex.__new__`.
fn constructors(py: Python<'_>) -> PyResult<&(Py<PyAny>, Py<PyAny>, Py<PyAny>)> {
    static NEW: PyOnceLock<(Py<PyAny>, Py<PyAny>, Py<PyAny>)> = PyOnceLock::new();
    NEW.get_or_try_init(py, || {
        let new = |t: Bound<'_, PyType>| Ok::<_, PyErr>(t.getattr("__new__")?.unbind());
        Ok((
            new(py.get_type::<pyo3::types::PyAny>())?,
            new(py.get_type::<PyFloat>())?,
            new(py.get_type::<PyComplex>())?,
        ))
    })
}

/// The element of the 0-d `a` as a numers scalar. A record keeps the memory of `a`, as in NumPy;
/// `parent` is the array that `a` is a view of.
pub fn element_to_py(
    py: Python<'_>,
    a: Array,
    parent: Option<&Bound<'_, PyArray>>,
) -> PyResult<Py<PyAny>> {
    if a.dtype().is_vstring() {
        // NumPy gives a `str`, or the `na_object`.
        let e = a
            .element(&[])
            .map_err(|e| crate::error::to_py(py, e, "item"))?;
        return Ok(element_builtin(py, e)?.unbind());
    }
    let class = class_of(py, a.dtype())?;
    let e = match a.dtype() {
        DType::Struct(_) | DType::Opaque { .. } => {
            let held = match parent {
                Some(p) => PyArray::derived(p, a),
                None => PyArray::new(a),
            };
            return Ok(class.call_method1("_of", (held,))?.unbind());
        }
        // A scalar of its own, as NumPy's numbers: not a view.
        DType::F128 => {
            let held = a
                .try_copy(numers::Order::C)
                .map_err(|e| crate::error::to_py(py, e, "item"))?;
            return Ok(class.call_method1("_of", (PyArray::new(held),))?.unbind());
        }
        _ => a
            .element(&[])
            .map_err(|e| crate::error::to_py(py, e, "item"))?,
    };
    match e {
        Element::Scalar(s) => to_py(py, s),
        Element::Str(s) => Ok(class.call1((s,))?.unbind()),
        Element::Bytes(b) => Ok(class.call1((PyBytes::new(py, &b),))?.unbind()),
        Element::Record(_) | Element::Float128(_) => Err(crate::error::unsupported("record")),
        e @ Element::Missing(_) => Ok(element_builtin(py, e)?.unbind()),
    }
}

/// `e` as the Python object `item()` and `tolist()` give: `str`, `bytes`, or a tuple for a record.
pub fn element_builtin(py: Python<'_>, e: Element) -> PyResult<Bound<'_, PyAny>> {
    Ok(match e {
        Element::Scalar(s) => builtin(py, s)?,
        Element::Missing(spec) => match spec.na {
            Some(na) => crate::vstring::object(py, na).into_bound(py),
            None => PyString::new(py, "").into_any(),
        },
        Element::Str(s) => PyString::new(py, &s).into_any(),
        Element::Bytes(b) => PyBytes::new(py, &b).into_any(),
        // No Python number holds it: `item()` gives the scalar, as NumPy's long double does.
        Element::Float128(x) => {
            let held = numers::Array::from_vec(vec![x], &[])
                .map_err(|e| crate::error::to_py(py, e, "item"))?;
            class_of(py, DType::F128)?.call_method1("_of", (PyArray::new(held),))?
        }
        Element::Record(r) if r.dtype().fields().is_none() => {
            PyBytes::new(py, &r.element_bytes().concat()).into_any()
        }
        Element::Record(r) => {
            let fields = numers::structured::field_values(&r)
                .map_err(|e| crate::error::to_py(py, e, "item"))?;
            let items = fields
                .into_iter()
                .map(|v| {
                    if v.ndim() > 0 {
                        return Ok(Bound::new(py, PyArray::new(v))?.into_any());
                    }
                    let e = v
                        .element(&[])
                        .map_err(|e| crate::error::to_py(py, e, "item"))?;
                    element_builtin(py, e)
                })
                .collect::<PyResult<Vec<_>>>()?;
            PyTuple::new(py, items)?.into_any()
        }
    })
}

pub fn is_scalar(obj: &Bound<'_, PyAny>) -> PyResult<bool> {
    obj.is_instance(scalars(obj.py())?.0.bind(obj.py()))
}

/// The value of a numers scalar that the core holds as a [`Scalar`]; `None` for strings and records.
fn scalar_of(obj: &Bound<'_, PyAny>) -> PyResult<Option<Scalar>> {
    let dtype = obj.getattr("dtype")?.cast_into::<PyDType>()?.get().0;
    Ok(match dtype {
        DType::Datetime(unit) => Some(Scalar::Datetime(obj.getattr("_i")?.extract()?, unit)),
        DType::Timedelta(unit) => Some(Scalar::Timedelta(obj.getattr("_i")?.extract()?, unit)),
        d if d.is_numeric() => Some(coerce(&obj.getattr("_v")?, d)?),
        _ => None,
    })
}

/// The 0-d array of a float128 scalar.
pub(crate) fn float128_array(obj: &Bound<'_, PyAny>) -> PyResult<Option<numers::Array>> {
    if !is_scalar(obj)? || obj.getattr("dtype")?.cast_into::<PyDType>()?.get().0 != DType::F128 {
        return Ok(None);
    }
    let a = obj.getattr("_a")?.cast_into::<PyArray>()?;
    let a = a.borrow().inner.clone();
    Ok(Some(a))
}

/// The value of a Python or numers scalar of any dtype: a number, `str`, `bytes`, a numers record.
/// `None` for anything else, sequences and foreign arrays included.
pub fn element_of(obj: &Bound<'_, PyAny>) -> PyResult<Option<Element>> {
    // Before `infer`: a float128 is no `Scalar`.
    if let Some(a) = float128_array(obj)? {
        let value = a.element(&[]);
        return value
            .map(Some)
            .map_err(|e| crate::error::to_py(obj.py(), e, "array"));
    }
    if let Some(s) = infer(obj)? {
        return Ok(Some(Element::Scalar(s)));
    }
    if let Ok(s) = obj.cast::<PyString>() {
        return Ok(Some(Element::Str(s.to_str()?.into())));
    }
    if let Ok(b) = obj.cast::<PyBytes>() {
        return Ok(Some(Element::Bytes(b.as_bytes().to_vec())));
    }
    if is_scalar(obj)? {
        let a = obj.getattr("_a")?.cast_into::<PyArray>()?;
        return Ok(Some(Element::Record(a.borrow().inner.clone())));
    }
    Ok(None)
}

fn big_int(v: &Bound<'_, PyAny>) -> PyErr {
    PyOverflowError::new_err(format!("Python integer {v} is too large for numers"))
}

/// NumPy's error for a Python `int` that no integer dtype holds.
pub fn too_big() -> PyErr {
    PyOverflowError::new_err("Python int too large to convert to C long")
}

/// `v` as `int64`, else `uint64`, if it fits one.
fn whole(v: i128) -> Option<Scalar> {
    let signed = i64::try_from(v).map(Scalar::I64);
    signed.or_else(|_| u64::try_from(v).map(Scalar::U64)).ok()
}

/// A Python `int` (or anything with `__index__`) as a core scalar: `int64`, else `uint64`.
fn int_scalar(obj: &Bound<'_, PyAny>) -> PyResult<(i128, Scalar)> {
    let v: i128 = obj.extract().map_err(|_| big_int(obj))?;
    Ok((v, whole(v).ok_or_else(|| big_int(obj))?))
}

/// The value of a number whose class is exactly a numers one or Python's `float` or `int`, for
/// which no class of its own has a say in the result; `None` for anything else.
pub(crate) fn plain<'a>(obj: &Bound<'_, PyAny>) -> PyResult<Option<Input<'a>>> {
    let py = obj.py();
    let class = obj.get_type();
    if class.is(py.get_type::<PyFloat>()) {
        return Ok(Some(Input::Float(obj.cast::<PyFloat>()?.value())));
    }
    if class.is(py.get_type::<PyInt>()) {
        return Ok(obj.extract().ok().map(Input::Int));
    }
    let classes = number_classes(py)?;
    if class.is(&classes[FLOAT64]) {
        return Ok(Some(Input::Scalar(Scalar::F64(
            obj.cast::<PyFloat>()?.value(),
        ))));
    }
    let i = classes.iter().position(|c| class.is(c));
    // The others have no quick operators, so that their values need not be read.
    let Some(i) = i.filter(|&i| NUMBER_DTYPES[i].is_integer() || NUMBER_DTYPES[i] == DType::F32)
    else {
        return Ok(None);
    };
    let v = obj.getattr(pyo3::intern!(py, "_v"))?;
    Ok(Some(Input::Scalar(match NUMBER_DTYPES[i] {
        DType::I8 => Scalar::I8(v.extract()?),
        DType::U8 => Scalar::U8(v.extract()?),
        DType::I16 => Scalar::I16(v.extract()?),
        DType::U16 => Scalar::U16(v.extract()?),
        DType::I32 => Scalar::I32(v.extract()?),
        DType::U32 => Scalar::U32(v.extract()?),
        DType::I64 => Scalar::I64(v.extract()?),
        DType::U64 => Scalar::U64(v.extract()?),
        DType::F32 => Scalar::F32(v.extract::<f64>()? as f32),
        _ => return Ok(None),
    })))
}

/// The operators of Python in the order of the numbers that [`_scalar_op`] knows them by.
const OPERATORS: [Ufunc; 19] = [
    Ufunc::Add,
    Ufunc::Subtract,
    Ufunc::Multiply,
    Ufunc::Divide,
    Ufunc::FloorDivide,
    Ufunc::Remainder,
    Ufunc::Power,
    Ufunc::BitwiseAnd,
    Ufunc::BitwiseOr,
    Ufunc::BitwiseXor,
    Ufunc::Equal,
    Ufunc::NotEqual,
    Ufunc::Less,
    Ufunc::LessEqual,
    Ufunc::Greater,
    Ufunc::GreaterEqual,
    Ufunc::Negative,
    Ufunc::Positive,
    Ufunc::Absolute,
];

/// The names of the operators of [`_scalar_op`], in order.
#[pyfunction]
pub fn _scalar_ops() -> Vec<&'static str> {
    let name = |op: &Ufunc| op.name().to_str().expect("ufunc names are ASCII");
    OPERATORS.iter().map(name).collect()
}

/// `a op b`, or `op a`, of plain numbers without the machinery of a ufunc call; `None` where only
/// `_ufunc` has the answer, or a warning to give.
#[pyfunction]
#[pyo3(signature = (op, a, b=None, /))]
pub fn _scalar_op(
    op: usize,
    a: &Bound<'_, PyAny>,
    b: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<Py<PyAny>>> {
    let (Some(&op), Some(x)) = (OPERATORS.get(op), plain(a)?) else {
        return Ok(None);
    };
    // Not of 0-d arrays, whose results are scalars and may have to warn.
    if let Some(b) = b
        && let Ok(array) = b.cast_exact::<PyArray>()
        && array.try_borrow().is_ok_and(|b| b.inner.ndim() > 0)
    {
        return crate::array::usual_call(a.py(), op, &[a, b], numers::Casting::SameKind);
    }
    let r = match (x, b) {
        (_, Some(b)) => plain(b)?.and_then(|y| op.on_numbers(x, y)),
        (Input::Scalar(x), None) => op.on_number(x),
        _ => None,
    };
    r.map(|r| to_py(a.py(), r)).transpose()
}

/// Whether [`coerce`] takes `obj` as a number: all that [`infer`] does, and an `int` of any size.
pub fn is_number(obj: &Bound<'_, PyAny>) -> PyResult<bool> {
    if is_scalar(obj)? {
        return Ok(scalar_of(obj)?.is_some());
    }
    Ok(obj.is_instance_of::<PyInt>()
        || obj.is_instance_of::<PyFloat>()
        || obj.is_instance_of::<PyComplex>())
}

/// The scalar a Python number or numers scalar stands for, with NumPy's default dtype (`int` is
/// `int64`, or `uint64` above it); `None` for anything else, strings and records included.
pub fn infer(obj: &Bound<'_, PyAny>) -> PyResult<Option<Scalar>> {
    if is_scalar(obj)? {
        return scalar_of(obj);
    }
    Ok(Some(if let Ok(b) = obj.cast::<PyBool>() {
        Scalar::Bool(b.is_true())
    } else if obj.is_instance_of::<PyInt>() {
        int_scalar(obj)?.1
    } else if obj.is_instance_of::<PyFloat>() {
        Scalar::F64(obj.extract()?)
    } else if let Ok(c) = obj.cast::<PyComplex>() {
        Scalar::C128(Complex::new(c.real(), c.imag()))
    } else {
        return Ok(None);
    }))
}

/// `obj` as an element of `dtype`, by NumPy's rules for `a[i] = obj`, `fill` and scalar
/// constructors: Python integers must fit, floats are truncated, NaN is no integer.
pub fn coerce(obj: &Bound<'_, PyAny>, dtype: DType) -> PyResult<Scalar> {
    if let DType::Datetime(unit) | DType::Timedelta(unit) = dtype {
        let mut bytes = Vec::with_capacity(8);
        write_value(obj, dtype, &mut bytes)?;
        let v = i64::from_ne_bytes(bytes.try_into().expect("one i64"));
        return Ok(match dtype {
            DType::Datetime(_) => Scalar::Datetime(v, unit),
            _ => Scalar::Timedelta(v, unit),
        });
    }
    if !dtype.is_numeric() {
        let e = Error::NotYet {
            op: "this function",
            dtype,
        };
        return Err(crate::error::to_py(obj.py(), e, "setitem"));
    }
    // Cast from the array: an integer keeps every digit.
    if let Some(a) = float128_array(obj)? {
        let value = a.astype(dtype).and_then(|a| a.element(&[]));
        return match value.map_err(|e| crate::error::to_py(obj.py(), e, "setitem"))? {
            Element::Scalar(s) => Ok(s),
            _ => unreachable!("a numeric dtype gives a Scalar"),
        };
    }
    let s = if obj.is_instance_of::<PyInt>() && !obj.is_instance_of::<PyBool>() && !is_scalar(obj)?
    {
        if !dtype.is_integer() && obj.extract::<i64>().is_err() {
            if dtype == DType::Bool {
                return Ok(Scalar::Bool(true));
            }
            let v = Scalar::F64(obj.extract()?);
            crate::error::check_scalar_cast(obj.py(), v, dtype, true)?;
            return v
                .cast_unsafe(dtype)
                .map_err(|e| crate::error::to_py(obj.py(), e, "setitem"));
        }
        let (v, s) = int_scalar(obj)?;
        if dtype.is_integer() && !dtype.holds_int(v) {
            return Err(PyOverflowError::new_err(format!(
                "Python integer {v} out of bounds for {}",
                dtype.name()
            )));
        }
        s
    } else if let Some(s) = infer(obj)? {
        s
    } else if obj.is_instance_of::<PyString>() || obj.is_instance_of::<PyBytes>() {
        let kind = match dtype.kind_char() {
            'b' => "bool",
            'i' | 'u' => "int",
            'c' => "complex",
            _ => "float",
        };
        let parsed = obj.py().import("builtins")?.getattr(kind)?.call1((obj,))?;
        return coerce(&parsed, dtype);
    } else {
        let a = to_array(obj, None)?.0;
        if a.len() != 1 || a.ndim() > 0 && !a.shape().iter().all(|&n| n == 1) {
            return Err(PyValueError::new_err(
                "setting an array element with a sequence.",
            ));
        }
        a.item_flat(0)
            .map_err(|e| crate::error::to_py(obj.py(), e, "setitem"))?
    };
    // A time goes into a number as its count, and into an integer only where NumPy's `int()`
    // reads it.
    if let Scalar::Datetime(count, _) | Scalar::Timedelta(count, _) = s
        && dtype.is_numeric()
    {
        if dtype.is_integer() && s.time_count().is_none() {
            return Err(PyTypeError::new_err(
                "int() argument must be a string, a bytes-like object or a real number, not a \
                 datetime object",
            ));
        }
        return Scalar::I64(count)
            .cast_unsafe(dtype)
            .map_err(|e| crate::error::to_py(obj.py(), e, "setitem"));
    }
    match s {
        Scalar::F16(_) | Scalar::F32(_) | Scalar::F64(_)
            if dtype.is_integer()
                && !s.is_finite()
                // NumPy casts its own float scalars into unsigned integers, with a warning.
                && !(dtype.kind_char() == 'u' && is_scalar(obj)?) =>
        {
            Err(if s.is_nan() {
                PyValueError::new_err("cannot convert float NaN to integer")
            } else {
                PyOverflowError::new_err("cannot convert float infinity to integer")
            })
        }
        // A numers complex scalar loses its imaginary part with a warning, as NumPy's do.
        Scalar::C64(_) | Scalar::C128(_) if !dtype.is_complex() && !is_scalar(obj)? => Err(
            PyTypeError::new_err(format!("cannot convert complex to {}", dtype.name())),
        ),
        _ => {
            if numers::discards_imaginary(s.dtype(), dtype) {
                crate::error::complex_warning(obj.py())?;
            }
            let python = obj.is_instance_of::<PyFloat>() || obj.is_instance_of::<PyComplex>();
            crate::error::check_scalar_cast(obj.py(), s, dtype, python && !is_scalar(obj)?)?;
            s.cast_unsafe(dtype)
                .map_err(|e| crate::error::to_py(obj.py(), e, "setitem"))
        }
    }
}

/// [`coerce`] for `a[i] = obj`: a numers scalar goes into a signed integer only if it fits,
/// while into an unsigned one it wraps, as NumPy's scalars do.
pub fn assigned_scalar(obj: &Bound<'_, PyAny>, dtype: DType) -> PyResult<Scalar> {
    if dtype.kind_char() == 'i'
        && is_scalar(obj)?
        && let Some(s) = infer(obj)?
        && (s.dtype().is_integer() || s.dtype().is_float() && s.is_finite())
        && s.cast_checked(dtype).is_err()
    {
        return Err(PyOverflowError::new_err(format!(
            "Python integer too large for {}",
            dtype.name()
        )));
    }
    coerce(obj, dtype)
}

/// An operand of a ufunc, as NEP 50 sees it.
pub enum Operand {
    Array(Array),
    /// numers scalars and Python `bool`: strong, they keep their dtype.
    Scalar(Scalar),
    /// Python `int`, `float`, `complex`: weak, they take the dtype of the other operands.
    Int(i128),
    /// A Python `int` past `i128`, as the nearest float: infinite if no float comes near it.
    BigInt(f64),
    Float(f64),
    Complex(Complex<f64>),
}

impl Operand {
    /// `obj` as an operand; `None` if numers cannot take it (the operator returns
    /// `NotImplemented`). Only exact Python numbers are weak: `numpy.float64` keeps its dtype.
    pub fn of(obj: &Bound<'_, PyAny>) -> PyResult<Option<Operand>> {
        if let Ok(a) = obj.cast::<crate::array::PyArray>() {
            // A subclass that takes ufunc calls itself (a masked array) handles the operator.
            if crate::ufunc::hook(obj).is_some() {
                return Ok(None);
            }
            let a = native(obj.py(), a.borrow().inner.clone())?;
            return Ok(Some(Operand::Array(a)));
        }
        if is_scalar(obj)? || obj.is_instance_of::<PyBool>() {
            if let Some(s) = infer(obj)? {
                return Ok(Some(Operand::Scalar(s)));
            }
            return Ok(Some(Operand::Array(to_array(obj, None)?.0)));
        }
        if obj.is_instance_of::<PyInt>() {
            // Of a subclass, an `IntEnum` say, NumPy makes an array: it is not weak.
            if !obj.is_exact_instance_of::<PyInt>()
                && let Some(s @ (Scalar::I64(_) | Scalar::U64(_))) = infer(obj)?
            {
                return Ok(Some(Operand::Scalar(s)));
            }
            return Ok(Some(match obj.extract::<i128>() {
                Ok(v) => Operand::Int(v),
                Err(_) => Operand::BigInt(match obj.extract::<f64>() {
                    Ok(v) => v,
                    Err(_) if obj.lt(0)? => f64::NEG_INFINITY,
                    Err(_) => f64::INFINITY,
                }),
            }));
        }
        if obj.is_exact_instance_of::<PyFloat>() {
            return Ok(Some(Operand::Float(obj.extract()?)));
        }
        if let Ok(c) = obj.cast_exact::<PyComplex>() {
            return Ok(Some(Operand::Complex(Complex::new(c.real(), c.imag()))));
        }
        // NEP 13: an object with `__array_ufunc__ = None`, or with one of its own (written in
        // Python, unlike that of NumPy's arrays), handles the operator.
        if obj
            .get_type()
            .getattr("__array_ufunc__")
            .is_ok_and(|u| u.is_none() || u.is_instance_of::<pyo3::types::PyFunction>())
        {
            return Ok(None);
        }
        match to_array(obj, None) {
            Ok((a, _)) => Ok(Some(Operand::Array(a))),
            Err(e) if e.is_instance_of::<PyTypeError>(obj.py()) => Ok(None),
            Err(e) => Err(e),
        }
    }

    pub fn as_array(&self) -> Option<&Array> {
        match self {
            Operand::Array(a) => Some(a),
            _ => None,
        }
    }

    /// Whether this is a numers scalar or a Python number (NumPy says `scalar add` for those).
    pub fn is_scalar(&self) -> bool {
        !matches!(self, Operand::Array(_))
    }

    /// The core input once the loop dtype `run` is known (`None` while finding it).
    pub fn input(&self, run: Option<DType>) -> numers::ufunc::Input<'_> {
        use numers::ufunc::Input;
        match *self {
            Operand::Array(ref a) => Input::Array(a),
            Operand::Scalar(s) => Input::Scalar(s),
            Operand::Int(v) => match (i64::try_from(v), run) {
                (Ok(i), _) => Input::Int(i),
                (Err(_), None) => Input::Int(0),
                // It fits `run` (checked by the caller): a uint64 or a float.
                (Err(_), Some(d)) if d.is_integer() => Input::Scalar(Scalar::U64(v as u64)),
                (Err(_), Some(_)) => Input::Float(v as f64),
            },
            Operand::BigInt(_) if run.is_none() => Input::Int(0),
            Operand::BigInt(v) => Input::Float(v),
            Operand::Float(v) => Input::Float(v),
            Operand::Complex(v) => Input::Complex(v),
        }
    }

    /// Python numbers as the dtypes `numers.asarray` gives them, when no operand is typed
    /// (`numers.add(1, 2)` is `int64`, as in NumPy). An `int` past `uint64` stays weak.
    pub fn strong(self) -> Operand {
        match self {
            Operand::Int(v) => whole(v).map_or(Operand::Int(v), Operand::Scalar),
            Operand::Float(v) => Operand::Scalar(Scalar::F64(v)),
            Operand::Complex(v) => Operand::Scalar(Scalar::C128(v)),
            o => o,
        }
    }

    /// A strong 0-d array for core functions that take only arrays (`matmul`, `divmod`).
    pub fn to_array(&self) -> PyResult<Array> {
        let s = match *self {
            Operand::Array(ref a) => return Ok(a.clone()),
            Operand::Scalar(s) => s,
            Operand::Int(v) => whole(v).ok_or_else(too_big)?,
            Operand::BigInt(_) => return Err(too_big()),
            Operand::Float(v) => Scalar::F64(v),
            Operand::Complex(v) => Scalar::C128(v),
        };
        Array::from_scalar(s).map_err(|e| PyValueError::new_err(e.to_string()))
    }
}

/// `numers.int8(value)` and friends: the Python value of `value` as an element of `dtype`.
#[pyfunction]
pub fn _scalar_value<'py>(
    dtype: &Bound<'py, PyAny>,
    value: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let dtype = crate::dtype::to_dtype(dtype)?;
    builtin(value.py(), coerce(value, dtype)?)
}

/// `str()` of a numers scalar, as NumPy prints it (`1.0`, `0.1` for float32, `(1+2j)`).
#[pyfunction]
pub fn _scalar_str(obj: &Bound<'_, PyAny>) -> PyResult<String> {
    crate::options::array_text(&to_array(obj, None)?.0)
}

/// What `numers.datetime64(value, unit)` (`kind` `'M'`) and `timedelta64` (`'m'`) hold: the count
/// and the dtype. Without a unit, the value decides.
#[pyfunction]
#[pyo3(signature = (kind, value, unit=None))]
pub fn _time_scalar(
    kind: &str,
    value: &Bound<'_, PyAny>,
    unit: Option<&str>,
) -> PyResult<(i64, PyDType)> {
    let core = |e| crate::error::to_py(value.py(), e, "datetime");
    let code = match unit {
        Some(u) => format!("{kind}8[{u}]"),
        None => format!("{kind}8"),
    };
    let dtype = crate::convert::resolve(
        DType::parse(&code).map_err(core)?,
        std::slice::from_ref(value),
    )?;
    // `None` alone says "no time" for a timedelta, but NumPy warns for a datetime without one.
    let generic = matches!(dtype, DType::Datetime(u) | DType::Timedelta(u) if u.is_generic());
    if generic && (kind == "M" || !value.is_none()) {
        crate::error::deprecated(value.py(), numers::GENERIC_TIMEDELTA)?;
    }
    match coerce(value, dtype)? {
        Scalar::Datetime(v, _) | Scalar::Timedelta(v, _) => Ok((v, dtype.into())),
        _ => Err(PyTypeError::new_err("not a time")),
    }
}

/// `==` of two numers scalars that are times or records; `None` where NumPy refuses to compare.
#[pyfunction]
pub fn _same_element(a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<Option<bool>> {
    let (Some(x), Some(y)) = (element_of(a)?, element_of(b)?) else {
        return Ok(None);
    };
    Ok(match (&x, &y) {
        (Element::Record(r), Element::Record(s)) => (r.dtype() == s.dtype()).then_some(x == y),
        (Element::Record(_), _) | (_, Element::Record(_)) => None,
        _ => Some(x == y),
    })
}

/// A hash that equal times share.
#[pyfunction]
pub fn _time_hash(obj: &Bound<'_, PyAny>) -> PyResult<u64> {
    let value = infer(obj)?;
    match value {
        // Each NaT hashes as itself, as NumPy's do.
        Some(Scalar::Datetime(i64::MIN, _) | Scalar::Timedelta(i64::MIN, _)) => {
            Ok(obj.as_ptr() as u64)
        }
        Some(Scalar::Timedelta(_, unit)) if unit.is_generic() => {
            Err(PyValueError::new_err("Can't hash generic timedelta64"))
        }
        _ => Ok(value.map_or(0, Scalar::hash_bits)),
    }
}
